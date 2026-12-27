import json
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import hf_hub_download
from mlx_lm.models.qwen2_moe import Attention, ModelArgs
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache
from transformers import AutoTokenizer
from ..dispatcher.dispatcher import ExpertDispatcher
from .chat_checkpoint import CHECKPOINT_DIR, MODEL_ID
from .shared_experts import SharedExperts


class NonExpertParts:
    def __init__(self, num_layers=24):
        params_path = CHECKPOINT_DIR / "non_expert_parameters.safetensors"
        if not params_path.is_file():
            raise FileNotFoundError(
                f"Chat weights missing at {params_path}. Run "
                "python -m implementation.base_station.preprocessing.splitting_model first."
            )
        config_path = Path(hf_hub_download(repo_id=MODEL_ID, filename="config.json"))
        config = json.loads(config_path.read_text(encoding="utf-8"))

        self.args = ModelArgs.from_dict(config)
        self.quantization = config["quantization"]
        self.saved_params = mx.load(str(params_path))
        eos = config["eos_token_id"]
        self.stop_token_ids = {eos} if isinstance(eos, int) else set(eos)

        self.create_embedder()
        self.create_output_layers()

        self.num_layers = num_layers
        self.reset_cache()
        self.dispatcher = ExpertDispatcher(self.args)
        self.shared_experts = SharedExperts(self.args, num_layers, self.quantization)
        for layer in range(self.num_layers):
            setattr(self, f"attention_{layer}", self.creating_attention_part(layer))

            (input_layernorm, 
             post_attention_layernorm, 
             gate,
             shared_gate) = self.create_gate_and_norm_layers(layer)
            setattr(self, f"input_layernorm_{layer}", input_layernorm)
            setattr(self, f"post_attention_layernorm_{layer}", post_attention_layernorm)
            setattr(self, f"gate_{layer}", gate)
            setattr(self, f"shared_gate_{layer}", shared_gate)

            
    def creating_attention_part(self, layer):
        attention = Attention(self.args)
        nn.quantize(
            attention,
            bits=self.quantization["bits"],
            group_size=self.quantization["group_size"],
        )
        prefix = f"model.layers.{layer}.self_attn."

        attention_weights = [
            (name.removeprefix(prefix), tensor)
            for name, tensor in self.saved_params.items()
            if name.startswith(prefix)
        ]

        attention.load_weights(attention_weights, strict=True)

        return attention


    def create_gate_and_norm_layers(self, layer):
        input_layernorm = nn.RMSNorm(self.args.hidden_size, eps=self.args.rms_norm_eps)
        post_attention_layernorm = nn.RMSNorm(self.args.hidden_size, eps=self.args.rms_norm_eps)

        gate = nn.QuantizedLinear(
            self.args.hidden_size,
            self.args.num_experts,
            bias=False,
            group_size=self.quantization["group_size"],
            bits=self.quantization["bits"],
        )
        shared_gate = nn.QuantizedLinear(
            self.args.hidden_size,
            1,
            bias=False,
            group_size=self.quantization["group_size"],
            bits=self.quantization["bits"],
        )

        for module, prefix in [
            (input_layernorm, f"model.layers.{layer}.input_layernorm."),
            (post_attention_layernorm, f"model.layers.{layer}.post_attention_layernorm."),
            (gate, f"model.layers.{layer}.mlp.gate."),
            (shared_gate, f"model.layers.{layer}.mlp.shared_expert_gate."),
        ]:
            weights = [
                (name.removeprefix(prefix), tensor)
                for name, tensor in self.saved_params.items()
                if name.startswith(prefix)
            ]
            module.load_weights(weights, strict=True)

        return input_layernorm, post_attention_layernorm, gate, shared_gate

    def create_embedder(self):

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

        self.embed_tokens = nn.Embedding(self.args.vocab_size, self.args.hidden_size)
        prefix = "model.embed_tokens."

        if prefix + "scales" in self.saved_params:
            self.embed_tokens = self.embed_tokens.to_quantized(
                group_size=self.quantization["group_size"],
                bits=self.quantization["bits"],
            )

        self.embedding_weights = [
            (name.removeprefix(prefix), tensor)
            for name, tensor in self.saved_params.items()
            if name.startswith(prefix)
        ]
        self.embed_tokens.load_weights(self.embedding_weights, strict=True)

    def create_output_layers(self):
        self.final_norm = nn.RMSNorm(
            self.args.hidden_size, eps=self.args.rms_norm_eps
        )
        self.final_norm.load_weights(
            [("weight", self.saved_params["model.norm.weight"])],
            strict=True,
        )

        if "lm_head.weight" in self.saved_params:
            self.lm_head = nn.Linear(
                self.args.hidden_size, self.args.vocab_size, bias=False
            )

            if "lm_head.scales" in self.saved_params:
                self.lm_head = self.lm_head.to_quantized(
                    group_size=self.quantization["group_size"],
                    bits=self.quantization["bits"],
                )

            head_weights = [
                (name.removeprefix("lm_head."), tensor)
                for name, tensor in self.saved_params.items()
                if name.startswith("lm_head.")
            ]
            self.lm_head.load_weights(head_weights, strict=True)

    def reset_cache(self):
        """Start a fresh sequence with an empty cache for each layer."""
        self._cache = [KVCache() for _ in range(self.num_layers)]

    def next_token_logits(self, token_ids):
        """Process fresh tokens and update this sequence's layer caches."""
        x = self.embed_tokens(mx.array([token_ids]))
        mask = create_attention_mask(x, self._cache[0] if self._cache else None)

        for layer, layer_cache in enumerate(self._cache):
            attention = getattr(self, f"attention_{layer}")
            input_norm = getattr(self, f"input_layernorm_{layer}")
            x = x + attention(input_norm(x), mask, layer_cache)
            post_attention_norm = getattr(self, f"post_attention_layernorm_{layer}")
            hidden_states = post_attention_norm(x)
            gate = getattr(self, f"gate_{layer}")
            shared_gate = getattr(self, f"shared_gate_{layer}")
            shared_output = self.shared_experts.output(
                hidden_states, layer, shared_gate(hidden_states)
            )
            routed_output = self.dispatcher.routed_output(hidden_states, layer, gate(hidden_states))
            expert_output = shared_output if routed_output is None else shared_output + routed_output
            x = x + expert_output

        last_hidden_state = self.final_norm(x[:, -1:, :])
        return self.lm_head(last_hidden_state)[0, 0]

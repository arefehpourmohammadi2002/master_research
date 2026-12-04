import json
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import hf_hub_download
from mlx_lm.models.qwen2_moe import Attention, ModelArgs
from mlx_lm.models.base import create_attention_mask
from transformers import AutoTokenizer
from whole_model import AssignerDispatcher


class NonExpertParts:
    def __init__(self, num_layers=24, num_edge_nodes=1):
        config_path = Path(hf_hub_download(repo_id="mlx-community/Qwen1.5-MoE-A2.7B-4bit",filename="config.json"))
        config = json.loads(config_path.read_text(encoding="utf-8"))

        self.args = ModelArgs.from_dict(config)
        self.quantization = config["quantization"]
        params_path = Path(__file__).resolve().parents[1] / "model_params" / "non_expert_parameters.safetensors"
        self.saved_params = mx.load(str(params_path))

        self.create_embedder()
        self.create_output_layers()

        self.num_layers = num_layers
        self.dispatcher = AssignerDispatcher(
            self.args, num_layers, self.quantization, num_edge_nodes
        )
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

        self.tokenizer = AutoTokenizer.from_pretrained(
            "mlx-community/Qwen1.5-MoE-A2.7B-4bit"
        )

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



def next_token_logits(model, token_ids, cache=None):
    """Return logits after processing fresh tokens and updating the layer caches."""
    x = model.embed_tokens(mx.array([token_ids]))
    mask = create_attention_mask(x, cache[0] if cache is not None else None)

    for layer in range(model.num_layers):
        attention = getattr(model, f"attention_{layer}")
        input_norm = getattr(model, f"input_layernorm_{layer}")
        layer_cache = cache[layer] if cache is not None else None
        x = x + attention(input_norm(x), mask, layer_cache)
        post_attention_norm = getattr(model, f"post_attention_layernorm_{layer}")
        hidden_states = post_attention_norm(x)
        gate = getattr(model, f"gate_{layer}")
        shared_gate = getattr(model, f"shared_gate_{layer}")
        x = x + model.dispatcher.expert_output(
            hidden_states, layer, gate(hidden_states), shared_gate(hidden_states)
        )

    last_hidden_state = model.final_norm(x[:, -1:, :])
    return model.lm_head(last_hidden_state)[0, 0]

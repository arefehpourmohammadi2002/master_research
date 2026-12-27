import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
import mlx.core as mx
from mlx_lm.models.qwen2_moe import Model as QwenMoeModel, ModelArgs
from mlx_lm.utils import load_model, load_tokenizer

from implementation.base_station.model.chat_checkpoint import MODEL_ID


class Model(QwenMoeModel):
    """Build the complete Qwen MoE architecture with randomly initialized weights."""

    def __init__(self, args=None):
        if args is None:
            config_path = Path(hf_hub_download(repo_id=MODEL_ID, filename="config.json"))
            config = json.loads(config_path.read_text(encoding="utf-8"))
            args = ModelArgs.from_dict(config)
        super().__init__(args)

    @classmethod
    def from_pretrained(cls):
        """Load the trained Chat model and its tokenizer."""
        path = Path(snapshot_download(
            MODEL_ID, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]
        ))
        model, config = load_model(path, lazy=True, get_model_classes=lambda config: (cls, ModelArgs))
        tokenizer = load_tokenizer(path, eos_token_ids=config.get("eos_token_id"))
        return model, tokenizer

    def forward_with_experts(self, inputs, cache=None, *, return_weights=False):
        """Return logits and expert IDs with optional weights shaped [batch, token, layer, expert slot]."""
        blocks = [layer.mlp for layer in self.layers]
        switches = [block.switch_mlp for block in blocks]
        selected = [None] * len(blocks)

        gates = [block.gate for block in blocks]
        weights = [None] * len(blocks)

        def observe_gate(layer_id, gate):
            def forward(x):
                logits = gate(x)
                # Match MLX Qwen2MoE's full softmax before top-k selection.
                weights[layer_id] = mx.softmax(logits, axis=-1, precise=True)
                return logits
            return forward

        def observe(layer_id, switch):
            def forward(hidden_states, expert_ids):
                selected[layer_id] = expert_ids
                if return_weights:
                    weights[layer_id] = mx.take_along_axis(weights[layer_id], expert_ids, axis=-1)
                return switch(hidden_states, expert_ids)
            return forward

        try:
            for layer_id, (block, switch) in enumerate(zip(blocks, switches)):
                if return_weights:
                    block.gate = observe_gate(layer_id, gates[layer_id])
                block.switch_mlp = observe(layer_id, switch)
            logits = self(inputs, cache=cache)
        finally:
            for block, switch, gate in zip(blocks, switches, gates):
                if return_weights:
                    block.gate = gate
                block.switch_mlp = switch

        ids = mx.stack(selected, axis=2)
        if return_weights:
            return logits, ids, mx.stack(weights, axis=2)
        return logits, ids




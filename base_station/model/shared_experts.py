from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen2_moe import MLP
from safetensors import safe_open

EXPERT_DIR = Path(__file__).resolve().parents[1] / "model_params" / "expert_prams"


class SharedExperts:
    """it keeps all the shared experts in the ram during inference i think"""

    def __init__(self, args, num_layers, quantization):
        self.experts = {}
        prefix = "shared_expert."
        for layer in range(num_layers):
            checkpoint = EXPERT_DIR / f"layer_{layer}_experts.safetensors"
            with safe_open(checkpoint, framework="numpy") as source:
                weights = {
                    name.removeprefix(prefix): mx.array(source.get_tensor(name))
                    for name in source.keys()
                    if name.startswith(prefix)
                }

            shared = MLP(args.hidden_size, args.shared_expert_intermediate_size)
            nn.quantize(
                shared,
                **quantization,
                class_predicate=lambda path, module: path + ".scales" in weights,
            )
            shared.load_weights(list(weights.items()), strict=True)
            self.experts[layer] = shared

    def output(self, hidden_states, layer, gate_logits):
        return mx.sigmoid(gate_logits) * self.experts[layer](hidden_states)

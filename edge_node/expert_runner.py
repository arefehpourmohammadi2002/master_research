from pathlib import Path

import mlx.core as mx
import mlx.nn as nn


EXPERT_DIR = Path(__file__).resolve().parents[1] / "model_params" / "expert_prams"
QUANTIZATION_BITS = 4
QUANTIZATION_GROUP_SIZE = 64


class Expert:
    def __init__(self, layer_id, expert_id, saved_weights=None):

        self.layer_id = layer_id
        self.expert_id = expert_id

        if saved_weights is None:
            checkpoint = EXPERT_DIR / f"layer_{layer_id}_experts.safetensors"
            saved_weights = mx.load(str(checkpoint))

        num_experts = saved_weights["switch_mlp.gate_proj.weight"].shape[0]
        if not 0 <= expert_id < num_experts:
            raise ValueError(
                f"Layer {layer_id} has expert IDs 0 through {num_experts - 1}, "
                f"but received {expert_id}"
            )

        self.weights = {
            name: tensor[expert_id]
            for name, tensor in saved_weights.items()
            if name.startswith("switch_mlp.")
        }

    def use_expert(self, input):
        """Apply this expert to hidden states along their last dimension."""
        gate = self.project(input, "gate_proj")
        up = self.project(input, "up_proj")
        return self.project(nn.silu(gate) * up, "down_proj")

    def project(self, hidden_states, projection):
        prefix = f"switch_mlp.{projection}."
        return mx.quantized_matmul(
            hidden_states,
            self.weights[prefix + "weight"],
            self.weights[prefix + "scales"],
            self.weights[prefix + "biases"],
            transpose=True,
            group_size=QUANTIZATION_GROUP_SIZE,
            bits=QUANTIZATION_BITS,
        )


class Edge_Nodes:
    def __init__(self, this_node_experts):
        self.experts = {}
        for layer_id, expert_ids in this_node_experts.items():
            self.add_layer(layer_id, expert_ids)

    def add_layer(self, layer_id, expert_ids, saved_weights=None):
        if saved_weights is None:
            checkpoint = EXPERT_DIR / f"layer_{layer_id}_experts.safetensors"
            saved_weights = mx.load(str(checkpoint))
        for expert_id in expert_ids:
            self.experts[(layer_id, expert_id)] = Expert(layer_id, expert_id, saved_weights)

    def run_routed_experts(self, layer_id, token_rows, expert_ids):
        """Run one expert per input row, preserving the routing order."""
        slots = {expert_id: slot for slot, expert_id in enumerate(dict.fromkeys(expert_ids))}
        experts = [self.experts[(layer_id, expert_id)] for expert_id in slots]
        if len(experts) == 1:
            return experts[0].use_expert(token_rows)

        indices = mx.array([slots[expert_id] for expert_id in expert_ids], dtype=mx.uint32)
        row_indices = mx.arange(len(expert_ids), dtype=mx.uint32)
        x = token_rows[:, None, :]
        gate = self._project_batch(x, experts, "gate_proj", indices, row_indices)
        up = self._project_batch(x, experts, "up_proj", indices, row_indices)
        result = self._project_batch(
            nn.silu(gate) * up, experts, "down_proj", indices, row_indices
        )
        return result.squeeze(axis=-2)

    def run_experts(self, use_this_experts, inputs_by_layer):
        outputs = {}
        for layer_id, expert_ids in use_this_experts.items():
            keys = [(layer_id, expert_id) for expert_id in dict.fromkeys(expert_ids)]
            if not keys:
                continue

            hidden_states = inputs_by_layer[layer_id]
            experts = [self.experts[key] for key in keys]
            if len(experts) == 1:
                outputs[keys[0]] = experts[0].use_expert(hidden_states)
                continue

            # Share the same token rows across the expert batch.
            x = hidden_states.reshape(-1, hidden_states.shape[-1])
            expert_indices = mx.arange(len(experts), dtype=mx.uint32)
            gate = self._project_batch(x, experts, "gate_proj", expert_indices)
            up = self._project_batch(x, experts, "up_proj", expert_indices)
            result = self._project_batch(
                nn.silu(gate) * up, experts, "down_proj", expert_indices,
                lhs_indices=expert_indices,
            )
            result = result.reshape(len(experts), *hidden_states.shape)
            outputs.update((key, result[index]) for index, key in enumerate(keys))
        return outputs

    @staticmethod
    def _project_batch(x, experts, projection, rhs_indices, lhs_indices=None):
        prefix = f"switch_mlp.{projection}."
        weight, scales, biases = (
            mx.stack([expert.weights[prefix + name] for expert in experts])
            for name in ("weight", "scales", "biases")
        )
        return mx.gather_qmm(
            x, weight, scales, biases,
            lhs_indices=lhs_indices,
            rhs_indices=rhs_indices,
            group_size=QUANTIZATION_GROUP_SIZE,
            bits=QUANTIZATION_BITS,
        )

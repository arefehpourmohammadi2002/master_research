import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen2_moe import MLP

from edge_node.expert_runner import EXPERT_DIR, Edge_Nodes


class AssignerDispatcher:
    """Assign routed experts to local edge nodes and combine their outputs."""

    def __init__(self, args, num_layers, quantization, num_edge_nodes=1):
        if num_edge_nodes < 1:
            raise ValueError("num_edge_nodes must be at least 1")
        self.top_k = args.num_experts_per_tok
        self.nodes = [Edge_Nodes({}) for _ in range(num_edge_nodes)]
        self.deployment = {}
        self.shared_experts = {}

        for layer in range(num_layers):
            checkpoint = EXPERT_DIR / f"layer_{layer}_experts.safetensors"
            prefix = "shared_expert."
            weights = mx.load(str(checkpoint))
            for node_id, node in enumerate(self.nodes):
                expert_ids = range(node_id, args.num_experts, num_edge_nodes)
                if expert_ids:
                    node.add_layer(layer, expert_ids, weights)
                for expert_id in expert_ids:
                    self.deployment[(layer, expert_id)] = node_id

            shared = MLP(args.hidden_size, args.shared_expert_intermediate_size)
            nn.quantize(
                shared,
                **quantization,
                class_predicate=lambda path, module: prefix + path + ".scales" in weights,
            )
            shared.load_weights(
                [(name.removeprefix(prefix), tensor) for name, tensor in weights.items()
                 if name.startswith(prefix)],
                strict=True,
            )
            self.shared_experts[layer] = shared

    def expert_output(self, hidden_states, layer, router_logits, shared_gate_logits):
        """Return the combined routed and gated shared expert output."""
        routed = self.token_dispatcher(hidden_states, layer, router_logits)
        shared = self.shared_experts[layer](hidden_states)
        return routed + mx.sigmoid(shared_gate_logits) * shared

    def token_dispatcher(self, hidden_state, layer, gate_output):
        """Compute the probability-weighted routed output for each token."""
        probabilities = mx.softmax(gate_output, axis=-1, precise=True)
        k = self.top_k
        indices = mx.argpartition(-probabilities, kth=k - 1, axis=-1)[..., :k]
        scores = mx.take_along_axis(probabilities, indices, axis=-1).reshape(-1)
        rows = hidden_state.reshape(-1, hidden_state.shape[-1])
        routes_by_node = {}

        for route, expert_id in enumerate(indices.reshape(-1).tolist()):
            node_id = self.deployment[(layer, expert_id)]
            positions, expert_ids = routes_by_node.setdefault(node_id, ([], []))
            positions.append(route)
            expert_ids.append(expert_id)

        combined = mx.zeros_like(rows)
        for node_id, (positions, expert_ids) in routes_by_node.items():
            route_indices = mx.array(positions, dtype=mx.uint32)
            token_indices = route_indices // k
            output = self.nodes[node_id].run_routed_experts(
                layer, rows[token_indices], expert_ids
            )
            combined = combined.at[token_indices].add(output * scores[route_indices, None])
        return combined.reshape(hidden_state.shape)

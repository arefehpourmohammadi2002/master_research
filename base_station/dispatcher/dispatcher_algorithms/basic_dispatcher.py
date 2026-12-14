import mlx.core as mx

from base_station.base_station_client import run_worker_batches


class BasicDispatcher:
    """Group selected expert routes by worker and combine their outputs."""

    def __init__(self, top_k):
        self.top_k = top_k

    def dispatch(self, hidden_state, layer, gate_output, available):
        """Keep selected worker routes at their original router probabilities."""
        probabilities = mx.softmax(gate_output, axis=-1, precise=True)
        k = self.top_k
        indices = mx.argpartition(-probabilities, kth=k - 1, axis=-1)[..., :k]
        routes_by_worker = {}
        for route, expert_id in enumerate(indices.reshape(-1).tolist()):
            worker = available.get(expert_id)
            if worker is not None:
                positions, expert_ids = routes_by_worker.setdefault(worker, ([], []))
                positions.append(route)
                expert_ids.append(expert_id)
        if not routes_by_worker:
            return mx.zeros_like(hidden_state)

        scores = mx.take_along_axis(probabilities, indices, axis=-1).reshape(-1)
        rows = hidden_state.reshape(-1, hidden_state.shape[-1])
        combined = mx.zeros_like(rows)
        batches = []
        route_indices_by_worker = []
        for worker, (positions, expert_ids) in routes_by_worker.items():
            route_indices = mx.array(positions, dtype=mx.uint32)
            token_indices = route_indices // k
            batches.append((worker, rows[token_indices], expert_ids))
            route_indices_by_worker.append((route_indices, token_indices))
        outputs = run_worker_batches(layer, batches)
        for (route_indices, token_indices), output in zip(route_indices_by_worker, outputs):
            combined = combined.at[token_indices].add(output * scores[route_indices, None])
        return combined.reshape(hidden_state.shape)

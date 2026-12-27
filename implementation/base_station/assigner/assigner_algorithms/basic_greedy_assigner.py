import csv
from pathlib import Path


FREQUENCIES = (Path(__file__).resolve().parents[4] / "observation"
               / "openassistant_expert_frequencies_layer_plots.csv")


class BasicGreedyAssigner:
    """Assign experts to registered workers."""

    # Three Qwen projections, one multiply and add per weight.
    PARAMETERS = 3 * 2048 * 1408
    FLOPS_PER_CALL = 2 * PARAMETERS
    # Simulation assumptions per incoming model token, adjustable after profiling.
    CPU_FLOPS_PER_CORE = 40_000_000
    GPU_FLOPS = 60_000_000
    WEIGHT_RAM_FRACTION = 0.8

    def __init__(self, num_layers, num_experts):
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.devices = {}
        self.next_node_id = 1
        self.assignments = {}
        self.next_expert_index = 0
        self.deployed_count = 0
        self._load_rankings()

    def _load_rankings(self):
        counts = {}
        fractions = {}
        with FREQUENCIES.open(newline="", encoding="utf-8") as source:
            for row in csv.DictReader(source):
                layer, expert = int(row["layer"]), int(row["expert_id"])
                if 0 <= layer < self.num_layers and 0 <= expert < self.num_experts:
                    if (layer, expert) in counts:
                        raise ValueError(f"Duplicate frequency for layer {layer}, expert {expert}")
                    counts[layer, expert] = int(row["count"])
                    fractions[layer, expert] = float(row["fraction_of_tokens"])

        if len(counts) != self.num_layers * self.num_experts:
            raise ValueError(
                f"Expected {self.num_layers} layers × {self.num_experts} experts "
                f"({self.num_layers * self.num_experts} frequencies), "
                f"found {len(counts)} matching entries in {FREQUENCIES}"
            )

        # Rank experts within each layer, breaking ties by expert ID.
        by_layer = [[] for _ in range(self.num_layers)]
        for pair in counts:
            by_layer[pair[0]].append(pair)
        for experts in by_layer:
            experts.sort(key=lambda pair: (-counts[pair], pair[1]))

        # Each group takes the next most-used expert from every layer.
        ranked = []
        for group in zip(*by_layer):
            ranked.extend(sorted(group, key=lambda pair: (-counts[pair], pair[0])))
        self.layer_ids = [layer for layer, _ in ranked]
        self.expert_ids = [expert for _, expert in ranked]
        self.rank_by_expert = {pair: rank for rank, pair in enumerate(ranked)}
        self.fraction_by_expert = {pair: fractions[pair] for pair in ranked}
        self.count_by_expert = {pair: counts[pair] for pair in ranked}
        self.usage_counts = list(self.count_by_expert.values())

    def new_node(self, device):
        """Register a worker or refresh its details while keeping its ID."""
        previous = self.devices.get(device.url)
        if previous is None:
            device.id = self.next_node_id
            self.next_node_id += 1
        else:
            device.id = previous.id
        self.devices[device.url] = device
        if previous is None:
            return self.assigne(device)

    def delete_node(self, url):
        self.devices.pop(url, None)
        self.assignments.pop(url, None)
        self._update_progress()

    def assigne(self, device):
        """Plan the next ranked experts within RAM and expected FLOPs per token."""
        if device.url in self.assignments:
            return list(self.assignments[device.url])

        # Packed 4-bit weights plus a scale and bias per group of 64.
        # Vulkan uploads both metadata arrays as float32, MLX uses float16.
        metadata_bytes = 8 if device.gpu else 4
        expert_bytes = self.PARAMETERS // 2 + self.PARAMETERS // 64 * metadata_bytes
        available_bytes = int(device.ram * 1024**2 * self.WEIGHT_RAM_FRACTION)

        # The worker runs either Vulkan or CPU projections, never both.
        budget = self.GPU_FLOPS if device.gpu else device.cpu * self.CPU_FLOPS_PER_CORE
        limit = getattr(device, "max_estimated_flops", None)
        if limit is not None:
            budget = min(budget, limit)

        taken = {pair for pairs in self.assignments.values() for pair in pairs}
        assigned = []
        # Fill one contiguous run, starting at the first free rank.
        for rank in range(self.next_expert_index, len(self.layer_ids)):
            pair = self.layer_ids[rank], self.expert_ids[rank]
            if pair in taken:
                break
            cost = self.fraction_by_expert[pair] * self.FLOPS_PER_CALL
            if expert_bytes > available_bytes or cost > budget:
                break
            assigned.append(pair)
            available_bytes -= expert_bytes
            budget -= cost

        self.assignments[device.url] = assigned
        self._update_progress()
        return list(assigned)

    def _update_progress(self):
        taken = {pair for pairs in self.assignments.values() for pair in pairs}
        self.deployed_count = len(taken)
        self.next_expert_index = next(
            (rank for pair, rank in self.rank_by_expert.items() if pair not in taken),
            len(self.rank_by_expert),
        )

    @property
    def last_deployed_expert(self):
        return max(
            (pair for pairs in self.assignments.values() for pair in pairs),
            key=self.rank_by_expert.get, default=None,
        )

    def get_devices(self):
        return list(self.devices.values())


if __name__ == "__main__":
    gr = BasicGreedyAssigner(24, 60)
    print(gr.fraction_by_expert)

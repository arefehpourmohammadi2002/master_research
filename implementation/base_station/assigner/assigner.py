from .assigner_algorithms.basic_greedy_assigner import BasicGreedyAssigner


ASSIGNER_ALGORITHMS = {
    "basic_greedy": BasicGreedyAssigner,
    "greedy": BasicGreedyAssigner,
    "basic": BasicGreedyAssigner,
}


class ExpertAssigner:
    def __init__(self, num_layers, num_experts, *, assigner_name: str):
        assigner_type = ASSIGNER_ALGORITHMS.get(assigner_name)
        if assigner_type is None:
            choices = ", ".join(sorted(ASSIGNER_ALGORITHMS))
            raise ValueError(f"Unknown assigner algorithm {assigner_name!r}. Choose from {choices}.")
        self.assigner = assigner_type(num_layers, num_experts)

    def new_node(self, device):
        return self.assigner.new_node(device)

    def delete_node(self, url):
        self.assigner.delete_node(url)

    def assigne(self, device):
        return self.assigner.assigne(device)

    @property
    def next_expert_index(self):
        return self.assigner.next_expert_index

    @property
    def deployed_count(self):
        return self.assigner.deployed_count

    @property
    def last_deployed_expert(self):
        return self.assigner.last_deployed_expert


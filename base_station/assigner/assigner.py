from .assigner_algorithms.basic_assigner import BasicAssigner


ASSIGNER_ALGORITHMS = {"basic": BasicAssigner}


class ExpertAssigner:
    def __init__(self, num_layers, num_experts, *, assigner_name: str):
        assigner_type = ASSIGNER_ALGORITHMS.get(assigner_name)
        if assigner_type is None:
            choices = ", ".join(sorted(ASSIGNER_ALGORITHMS))
            raise ValueError(f"Unknown assigner algorithm {assigner_name!r}. Choose from {choices}.")
        self.assigner = assigner_type(num_layers, num_experts)

    def new_node(self, device):
        """Register an announcement and let the algorithm set its device ID."""
        self.assigner.new_node(device)

    def delete_node(self, url):
        self.assigner.delete_node(url)


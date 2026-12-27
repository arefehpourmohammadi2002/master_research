from .dispatcher_algorithms.basic_dispatcher import BasicDispatcher

DISPATCHER_ALGORITHMS = {"basic": BasicDispatcher}


class ExpertDispatcher:
    def __init__(self, args, *, dispatcher_name: str = "basic"):
        dispatcher_type = DISPATCHER_ALGORITHMS.get(dispatcher_name)
        if dispatcher_type is None:
            choices = ", ".join(sorted(DISPATCHER_ALGORITHMS))
            raise ValueError(f"Unknown dispatcher algorithm {dispatcher_name!r}. Choose from {choices}.")

        self.dispatcher = dispatcher_type(args.num_experts_per_tok)
        self.workers_by_layer = {}

    def update_workers(self, workers_by_layer):
        self.workers_by_layer = workers_by_layer

    def routed_output(self, hidden_states, layer, router_logits):
        available = self.workers_by_layer.get(layer)
        if not available:
            return None
        return self.dispatcher.dispatch(hidden_states, layer, router_logits, available)

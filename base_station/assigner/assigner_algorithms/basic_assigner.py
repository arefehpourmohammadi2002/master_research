class BasicAssigner:
    """Map deployed layer and expert IDs to worker clients."""

    def __init__(self, num_layers, num_experts):
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.devices = {}
        self.next_node_id = 1

    def new_node(self, device):
        previous = self.devices.get(device.url)
        if previous is None:
            device.id = self.next_node_id
            self.next_node_id += 1
        else:
            device.id = previous.id
        self.devices[device.url] = device

    def delete_node(self, url):
        self.devices.pop(url, None)

    def get_devices(self):
        return list(self.devices.values())

    def assign(self, edge_url=None, *, edge_map=None):
        """Build a complete replacement for the current worker lookup."""
        if not edge_url and not edge_map:
            return {}
        from base_station.base_station_client import RemoteEdgeNode

        if edge_url:
            worker = RemoteEdgeNode(edge_url)
            all_experts = dict.fromkeys(range(self.num_experts), worker)
            return dict.fromkeys(range(self.num_layers), all_experts)

        workers_by_layer = {}
        for url, layers in (edge_map or {}).items():
            worker = RemoteEdgeNode(url)
            if not isinstance(layers, dict):
                raise ValueError(f"Expected layer assignments for {url}")
            for layer_id, expert_ids in layers.items():
                layer = int(layer_id)
                if not 0 <= layer < self.num_layers or not isinstance(expert_ids, list):
                    raise ValueError(f"Invalid layer assignment for {url}: {layer_id}")
                workers = workers_by_layer.setdefault(layer, {})
                for expert_id in expert_ids:
                    if type(expert_id) is not int or not 0 <= expert_id < self.num_experts:
                        raise ValueError(f"Invalid expert ID for layer {layer}: {expert_id!r}")
                    if expert_id in workers:
                        raise ValueError(f"Layer {layer} expert {expert_id} is assigned more than once")
                    workers[expert_id] = worker
        return workers_by_layer

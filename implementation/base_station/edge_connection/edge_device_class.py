class EdgeDeviceClass:
    def __init__(self, cpu: float, ram: int, bandwidth: float, gpu: str | None, id: int | None, url: str,
                 max_estimated_flops: int | None = None):
        self.cpu = cpu
        self.ram = ram
        self.bandwidth = bandwidth
        self.gpu = gpu
        self.id = id
        self.url = url
        self.max_estimated_flops = max_estimated_flops

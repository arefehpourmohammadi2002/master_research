class EdgeDeviceClass:
    def __init__(self, cpu: float, ram: int, bandwidth: float, gpu: str | None, id: int | None, url: str):
        self.cpu = cpu
        self.ram = ram
        self.bandwidth = bandwidth
        self.gpu = gpu
        self.id = id
        self.url = url

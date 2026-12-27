"""Listen for edge-device registrations and departures."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from urllib.parse import urlsplit

from ..assigner.assigner import ExpertAssigner
from .edge_device_class import EdgeDeviceClass


class RegistryHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/nodes":
            self._reply(404, {"error": "Expected /nodes"})
            return

        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8192:
                raise ValueError("Invalid announcement size")
            message = self.rfile.read(size).decode("utf-8").strip()
            command, _, target = message.partition(" ")
            if command == "delete":
                url = target.strip()
            else:
                data = json.loads(message)
                if not isinstance(data, dict):
                    raise ValueError("Expected a JSON object")
                url = data.get("url")

            if not isinstance(url, str):
                raise ValueError("A worker URL is required")
            address = urlsplit(url)
            if address.scheme != "http" or not address.hostname or not address.port:
                raise ValueError("Expected an HTTP worker URL with a port")

            if command == "delete":
                self.server.assigner.delete_node(url)
                self._reply(200, {"status": "deleted"})
                return

            cpu = data.get("cpu", data.get("cpus"))
            ram = data.get("ram", data.get("memory_mib"))
            gpu = data.get("gpu", data.get("adapter"))
            bandwidth = data.get("bandwidth", data.get("bandwidth_mbps"))
            max_flops = data.get("max_estimated_flops")
            if max_flops is not None and (type(max_flops) is not int or max_flops < 0):
                raise ValueError("max_estimated_flops must be a nonnegative integer")
            if type(cpu) not in (int, float) or not math.isfinite(cpu) or cpu <= 0:
                raise ValueError("CPU must be a finite positive number")
            if type(ram) is not int or ram <= 0:
                raise ValueError("RAM must be a positive integer in MiB")
            if type(bandwidth) not in (int, float) or not math.isfinite(bandwidth) or bandwidth < 0:
                raise ValueError("Bandwidth must be a finite nonnegative number in Mbps")
            if gpu is not None and not isinstance(gpu, str):
                raise ValueError("GPU must be an adapter name or null")
        except (ValueError, OverflowError) as exc:
            self._reply(400, {"error": str(exc)})
            return

        device = EdgeDeviceClass(cpu, ram, bandwidth, gpu, id=None, url=url,
                                 max_estimated_flops=max_flops)
        self.server.assigner.new_node(device)
        self._reply(200, {"status": "registered", "node_id": device.id})

    def _reply(self, status, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def create_registry(bind, port, *, assigner_name, num_layers=24, num_experts=60):
    assigner = ExpertAssigner(num_layers, num_experts, assigner_name=assigner_name)
    server = HTTPServer((bind, port), RegistryHandler)
    server.assigner = assigner
    return server


def get_devices(registry) -> list[EdgeDeviceClass]:
    """Return a fresh list from the registry's assigner."""
    return registry.assigner.assigner.get_devices()


def registry_server_runner(registry):
    host, port = registry.server_address
    print(f"Edge registry listening on http://{host}:{port}/nodes", flush=True)
    registry.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--assigner-algorithm", required=True)
    args = parser.parse_args()
    try:
        with create_registry(args.bind, args.port, assigner_name=args.assigner_algorithm) as registry:
            registry_server_runner(registry)
    except KeyboardInterrupt:
        pass

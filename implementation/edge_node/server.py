import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os

if __package__:
    from .release_weights import ReleaseDownloadError, ReleaseWeights
else:
    from release_weights import ReleaseDownloadError, ReleaseWeights


def create_runner():
    """Create the expert runner selected by EDGE_DEVICE."""
    backend = os.environ.get("EDGE_DEVICE", "mlx")
    if backend == "vulkan":
        if __package__:
            from .vulkan_runner import VulkanEdgeNode
        else:
            from vulkan_runner import VulkanEdgeNode

        return VulkanEdgeNode()

    if backend in ("mlx", "cpu"):
        import mlx.core as mx

        if __package__:
            from .mlx_runner import Edge_Nodes
        else:
            from mlx_runner import Edge_Nodes

        if backend == "cpu":
            mx.set_default_device(mx.cpu)
            mx.disable_compile()
        return Edge_Nodes({})

    raise ValueError("EDGE_DEVICE must be vulkan, mlx, or cpu")


class WorkerHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0:
                raise ValueError("Expected a request body")
            message = self.rfile.read(size).decode("utf-8").strip()
            command, _, payload = message.partition(" ")
            if command not in ("deploy", "run", "use"):
                raise ValueError("Expected deploy or run")
            data = json.loads(payload)
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")

            if command == "deploy":
                assignments = {int(layer): experts for layer, experts in data.items()}
                self.server.runner.deploy(assignments, checkpoint_source=self.server.checkpoint_source)
                result = {"deployed_experts": len(self.server.runner.experts)}
            else:
                result = self.run_experts(data)
        except ReleaseDownloadError as exc:
            self.reply(502, {"error": str(exc)})
            return
        except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
            self.reply(400, {"error": str(exc)})
            return
        self.reply(200, result)

    def run_experts(self, data):
        expert_ids = data["expert_ids"]
        hidden_states = data["hidden_states"]
        if (
            not isinstance(expert_ids, list) or not expert_ids
            or not isinstance(hidden_states, list) or len(hidden_states) != len(expert_ids)
        ):
            raise ValueError("Provide one hidden-state row per expert ID")

        if self.server.backend == "vulkan":
            import numpy as np

            rows = np.asarray(hidden_states, dtype=np.float16)
        else:
            import mlx.core as mx

            rows = mx.array(hidden_states, dtype=mx.float16)
        if rows.ndim != 2:
            raise ValueError("Expected a two-dimensional hidden-state array")
        outputs = self.server.runner.run_routed_experts(data["layer_id"], rows, expert_ids)
        return {"outputs": outputs.tolist()}

    def reply(self, status, result):
        body = json.dumps(result, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--release", default=os.environ.get("EDGE_RELEASE", "weights-chat-v1"))
    args = parser.parse_args()

    runner = create_runner()
    checkpoint_source = None
    if os.environ.get("EDGE_LOCAL_CHECKPOINTS") != "1":
        checkpoint_source = ReleaseWeights(args.release, os.environ.get("EDGE_GITHUB_TOKEN")).checkpoint

    with HTTPServer((args.bind, args.port), WorkerHandler) as server:
        server.runner = runner
        server.backend = os.environ.get("EDGE_DEVICE", "mlx")
        server.checkpoint_source = checkpoint_source
        print(f"Listening on http://{args.bind}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

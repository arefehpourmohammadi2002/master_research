"""Sample edge workers and launch them as Docker containers."""

import argparse
import json
from pathlib import Path
import random
import socket
import subprocess
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4


def start_worker(config, name, profile, gpu_device, bandwidth, max_flops):
    ip = config["publish_ip"]
    with socket.socket() as probe:
        probe.bind((ip, 0))
        port = probe.getsockname()[1]

    url = f"http://{ip}:{port}/"
    memory = f"{profile['memory_mib']}m"
    command = [
        "docker", "run", "--detach", "--name", name,
        "--cpus", str(profile["cpus"]),
        "--memory", memory, "--memory-swap", memory,
        "--publish", f"{ip}:{port}:8000",
        "--env", f"EDGE_DEVICE={'vulkan' if gpu_device else 'cpu'}",
        "--env", f"EDGE_BANDWIDTH_MBPS={bandwidth}",
        "--env", f"EDGE_MAX_FLOPS={max_flops}",
        "--env", f"EDGE_RELEASE={config['release']}",
    ]
    if gpu_device:
        command.extend(["--device", f"{gpu_device}:{gpu_device}:rw"])
    if checkpoint_dir := config.get("checkpoint_dir"):
        source = Path(checkpoint_dir).resolve()
        if not source.is_dir():
            raise ValueError(f"Checkpoint directory not found: {source}")
        command.extend([
            "--mount", f"type=bind,source={source},target=/app/model_params/expert_prams,readonly",
            "--env", "EDGE_LOCAL_CHECKPOINTS=1",
        ])
    subprocess.run([*command, config["image"]], check=True)
    return url


def notify_registry(registry_url, message, content_type):
    if not registry_url:
        return
    request = Request(
        registry_url, data=message.encode("utf-8"), headers={"Content-Type": content_type}
    )
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=3):
            pass
    except OSError as exc:
        print(f"Registry notification failed for {message}: {exc}", file=sys.stderr, flush=True)


def remove_worker(name, url, registry_url):
    subprocess.run(["docker", "rm", "-f", name], check=True)
    notify_registry(registry_url, f"delete {url}", "text/plain")


def run(config):
    rng = random.Random(config["seed"])
    profiles = config["profiles"]
    weights = [profile["weight"] for profile in profiles]
    gpu_choices = config["gpu_device_choices"]
    registry_url = config.get("registry_url")
    for device in gpu_choices:
        if device is not None and not Path(device).is_char_device():
            raise ValueError(f"GPU render device not found: {device}")

    active = {}
    next_arrival = time.monotonic()
    end = next_arrival + config["duration_seconds"]
    try:
        while (now := time.monotonic()) < end:
            for name, (url, expires) in list(active.items()):
                if now >= expires:
                    remove_worker(name, url, registry_url)
                    del active[name]

            if now >= next_arrival:
                next_arrival = now + rng.uniform(*config["arrival_seconds"])
                available = config["max_nodes"] - len(active)
                count = rng.randint(1, available) if available > 0 else 0
                for _ in range(count):
                    if time.monotonic() >= end:
                        break
                    profile = rng.choices(profiles, weights=weights, k=1)[0]
                    gpu = rng.choice(gpu_choices)
                    bandwidth = rng.choice(config["bandwidth_mbps_choices"])
                    max_flops = rng.choice(config["max_estimated_flops_choices"])
                    lifetime = rng.uniform(*config["lifetime_seconds"])
                    name = f"edge-{uuid4().hex[:12]}"
                    url = start_worker(config, name, profile, gpu, bandwidth, max_flops)
                    active[name] = (url, time.monotonic() + lifetime)
                    details = {
                        "node_id": name, "url": url,
                        "cpus": profile["cpus"], "memory_mib": profile["memory_mib"],
                        "gpu_device": gpu, "bandwidth_mbps": bandwidth,
                        "gpu": gpu, "backend": "vulkan" if gpu else "cpu",
                        "max_estimated_flops": max_flops,
                        "lifetime_seconds": round(lifetime, 2),
                    }
                    notify_registry(registry_url, json.dumps(details), "application/json")
                    print(json.dumps({"event": "starting", "node": name, **details}), flush=True)
            time.sleep(0.25)
    finally:
        for name, (url, _) in active.items():
            try:
                remove_worker(name, url, registry_url)
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"Could not remove {name}: {exc}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", type=Path,
                        default=Path(__file__).with_name("experiment.json"))
    args = parser.parse_args()
    run(json.loads(args.config.read_text(encoding="utf-8")))

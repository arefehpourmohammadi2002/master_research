import argparse
from threading import Thread

from base_station.edge_connection.edge_registry import create_registry, registry_server_runner
from base_station.runner import add_model_arguments, run_prompt_loop


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry-bind", default="127.0.0.1")
    parser.add_argument("--registry-port", type=int, default=8765)
    parser.add_argument("--assigner-algorithm", required=True)
    add_model_arguments(parser)
    args = parser.parse_args()

    try:
        with create_registry(
            args.registry_bind, args.registry_port, assigner_name=args.assigner_algorithm
        ) as registry:
            thread = Thread(target=registry_server_runner, args=(registry,), name="edge-registry")
            thread.start()
            try:
                run_prompt_loop(args)
            finally:
                registry.shutdown()
                thread.join()
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

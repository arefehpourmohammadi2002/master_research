"""Export shared, routed, and non-expert weights from the Chat checkpoint."""

if __package__:
    from ..model.chat_checkpoint import CHECKPOINT_DIR, MODEL_ID
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from implementation.base_station.model.chat_checkpoint import CHECKPOINT_DIR, MODEL_ID


def main():
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import load

    model, _ = load(MODEL_ID)
    expert_dir = CHECKPOINT_DIR / "expert_prams"
    expert_dir.mkdir(parents=True, exist_ok=True)

    for layer_id, layer in enumerate(model.model.layers):
        moe = layer.mlp
        weights = dict(tree_flatten({
            "switch_mlp": moe.switch_mlp.parameters(),
            "shared_expert": moe.shared_expert.parameters(),
        }))
        mx.save_safetensors(str(expert_dir / f"layer_{layer_id}_experts.safetensors"), weights)

    weights = {
        name: tensor
        for name, tensor in tree_flatten(model.parameters())
        if not {"switch_mlp", "shared_expert"}.intersection(name.split("."))
    }
    mx.save_safetensors(str(CHECKPOINT_DIR / "non_expert_parameters.safetensors"), weights)
    print(f"Exported Chat checkpoints to {CHECKPOINT_DIR}")


if __name__ == "__main__":
    main()

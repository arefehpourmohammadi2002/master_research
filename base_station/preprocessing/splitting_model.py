
import mlx.core as mx
from mlx_lm import load
from mlx.utils import tree_flatten
from pathlib import Path

base_station_dir = Path(__file__).resolve().parents[1]
main_folder = base_station_dir / "model_params"
folder = main_folder / "expert_prams"
print("About to create:", folder.resolve())
folder.mkdir(parents=True, exist_ok=True)
print("Exists after mkdir:", folder.exists())

model_name = "mlx-community/Qwen1.5-MoE-A2.7B-4bit"
model, tokenizer = load(model_name)

model_num_layers = 24

with (base_station_dir.parent / "model_info.txt").open("w", encoding="utf-8") as f:
    print(model, file=f)

### seprating expert parameters 
def expert_pram():
    layer_id = 0
    while layer_id < model_num_layers:
        moe = model.model.layers[layer_id].mlp
        expert_parameters = dict(tree_flatten({
        "switch_mlp": moe.switch_mlp.parameters(),       
        "shared_expert": moe.shared_expert.parameters(), 
        }))
        mx.save_safetensors(str(folder / f"layer_{layer_id}_experts.safetensors"), expert_parameters)
        layer_id += 1

### seprating non-expert parameters 
def non_expert_para():
    non_expert_parameters = {}
    for name, tensor in tree_flatten(model.parameters()):
        path = name.split(".")

        if "switch_mlp" in path or "shared_expert" in path:
            continue

        non_expert_parameters[name] = tensor

    output_file = f"{main_folder}/non_expert_parameters.safetensors"
    mx.save_safetensors(output_file, non_expert_parameters)

expert_pram()
non_expert_para()

"""Measure expert selection on chat, math, or code training prompts."""

import argparse
import csv
from itertools import islice
from pathlib import Path
import sys
from textwrap import wrap


REPLY_REPORT_LIMIT = 100
INITIAL_GENERATION_CAP = 200
GENERATION_CAP_INCREMENT = 200
CAP_HITS_BEFORE_INCREASE = 3
DATASETS = {
    "chat": ("OpenAssistant/oasst1", None, "text"),
    "math": ("openai/gsm8k", "main", "question"),
    "code": ("google-research-datasets/mbpp", "full", "text"),
}


def training_prompts(rows, task, field):
    for row in rows:
        if task == "chat" and (
            row["role"] != "prompter" or row["parent_id"] is not None
            or row["lang"] != "en" or row["deleted"]
        ):
            continue
        if row[field].strip():
            yield row[field]


def save_layer_plots(fractions, output_path, dataset_id):
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    expert_ids = range(fractions.shape[1])
    maximum = min(1.0, max(0.05, float(fractions.max()) * 1.08))
    with PdfPages(output_path, metadata={"Title": f"{dataset_id} expert selection rates"}) as pdf:
        for layer_id, rates in enumerate(fractions):
            figure = Figure(figsize=(12, 5), layout="constrained")
            axes = figure.subplots()
            axes.bar(expert_ids, rates, color="#277c8e", width=0.78, zorder=3)
            axes.set_title(f"{dataset_id} · Layer {layer_id}", loc="left", pad=14)
            axes.set(xlabel="Expert ID", ylabel="Percentage of prompt and reply tokens", ylim=(0, maximum))
            axes.set_xticks(expert_ids)
            axes.tick_params(axis="x", labelsize=7, length=0)
            axes.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            axes.yaxis.set_minor_locator(MultipleLocator(0.05))
            axes.grid(axis="y", color="#d9e1e5", linewidth=0.7)
            axes.spines[["top", "right"]].set_visible(False)
            pdf.savefig(figure)


def add_reply_pages(pdf, dataset_id, prompt_number, prompt, reply):
    from matplotlib.figure import Figure

    text = f"PROMPT\n\n{prompt}\n\nMODEL REPLY\n\n{reply or '(No reply text)'}"
    lines = [
        line
        for paragraph in text.expandtabs(4).splitlines()
        for line in (wrap(paragraph, width=90, drop_whitespace=False) or [""])
    ]
    lines_per_page = 48
    for start in range(0, len(lines), lines_per_page):
        figure = Figure(figsize=(8.5, 11))
        title = f"{dataset_id} · Prompt {prompt_number}"
        if start:
            title += f" · Continued ({start // lines_per_page + 1})"
        figure.text(0.07, 0.94, title, fontsize=15, weight="bold", va="top")
        figure.text(
            0.07, 0.89, "\n".join(lines[start:start + lines_per_page]),
            family="monospace", fontsize=9, va="top", linespacing=1.25, parse_math=False,
        )
        pdf.savefig(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=DATASETS, help="Training dataset to evaluate")
    parser.add_argument("--limit", type=int, help="Maximum number of eligible prompts to process")
    parser.add_argument("--output", type=Path, help="Layer plots PDF path, with the reply PDF and CSV beside it")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    from datasets import load_dataset
    from matplotlib.backends.backend_pdf import PdfPages
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    import numpy as np

    from .model import Model

    dataset_id, subset, field = DATASETS[args.task]
    default_name = "openassistant" if args.task == "chat" else dataset_id.split("/")[-1]
    output = args.output or Path(__file__).with_name(f"{default_name}_expert_frequencies_layer_plots.pdf")
    csv_path = output.with_suffix(".csv")
    if output == csv_path:
        parser.error("--output must be a PDF path")
    rows = load_dataset(dataset_id, subset, split="train")
    model, tokenizer = Model.from_pretrained()
    stop_tokens = tokenizer.eos_token_ids
    if not stop_tokens:
        raise ValueError("The tokenizer must define an end-of-turn token.")
    num_layers = model.args.num_hidden_layers
    num_experts = model.args.num_experts
    counts = np.zeros((num_layers, num_experts), dtype=np.int64)
    weight_sums = np.zeros_like(counts, dtype=np.float64)
    layer_offsets = np.arange(num_layers, dtype=np.int64)[None, :, None] * num_experts
    prompt_count = 0
    token_count = 0
    generation_cap = INITIAL_GENERATION_CAP
    cap_hits = 0
    reply_path = output.with_name(f"{output.stem.removesuffix('_layer_plots')}_prompts_and_replies.pdf")
    with PdfPages(reply_path, metadata={"Title": f"{dataset_id} prompts and model replies"}) as pdf:
        for prompt in islice(training_prompts(rows, args.task, field), args.limit):
            prompt_count += 1
            record_reply = prompt_count <= REPLY_REPORT_LIMIT
            reply_tokens = []
            generated_count = 0
            tokens = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True, add_generation_prompt=True,
            )
            cache = make_prompt_cache(model)
            while True:
                logits, expert_ids, weights = model.forward_with_experts(
                    mx.array([tokens]), cache=cache, return_weights=True
                )
                next_token = int(mx.argmax(logits[0, -1]).item())
                selected = np.asarray(expert_ids[0].tolist(), dtype=np.int64)
                bins = (selected + layer_offsets).ravel()
                counts += np.bincount(bins, minlength=counts.size).reshape(counts.shape)
                scores = np.asarray(weights[0].tolist(), dtype=np.float64)
                weight_sums += np.bincount(
                    bins, weights=scores.ravel(), minlength=counts.size
                ).reshape(counts.shape)
                token_count += len(tokens)
                if next_token in stop_tokens:
                    break
                if generated_count == generation_cap:
                    break
                if record_reply:
                    reply_tokens.append(next_token)
                generated_count += 1
                tokens = [next_token]

            hit_cap = next_token not in stop_tokens
            if record_reply:
                reply = tokenizer.decode(reply_tokens, skip_special_tokens=True)
                if hit_cap:
                    reply += f"\n\n[Generation stopped at the {generation_cap}-token cap.]"
                add_reply_pages(pdf, dataset_id, prompt_count, prompt, reply)
            stop_reason = f"{generation_cap}-token cap" if hit_cap else "end of turn"
            print(
                f"Completed prompts: {prompt_count} | Reply tokens: {generated_count} | "
                f"Stopped at: {stop_reason} | Total tokens: {token_count}",
                file=sys.stderr, flush=True,
            )
            if hit_cap:
                cap_hits += 1
                if cap_hits == CAP_HITS_BEFORE_INCREASE:
                    generation_cap += GENERATION_CAP_INCREMENT
                    cap_hits = 0
                    print(f"Generation cap increased to {generation_cap} tokens", file=sys.stderr, flush=True)

    if not token_count:
        raise SystemExit("No eligible training prompts found.")

    fractions = counts / token_count
    # Unselected experts contribute zero for that token.
    importance = weight_sums / token_count
    with csv_path.open("w", encoding="utf-8", newline="") as report:
        writer = csv.writer(report)
        writer.writerow(["layer", "expert_id", "count", "fraction_of_tokens", "selection_share",
                         "router_weighted_importance"])
        for layer_id, layer_counts in enumerate(counts):
            selections = layer_counts.sum()
            for expert_id, count in enumerate(layer_counts):
                writer.writerow([layer_id, expert_id, count, fractions[layer_id, expert_id], count / selections,
                                 importance[layer_id, expert_id]])

    save_layer_plots(fractions, output, dataset_id)
    print(f"Wrote {output} from {prompt_count} prompts and {token_count} tokens.")
    print(f"Wrote {reply_path} with {min(prompt_count, REPLY_REPORT_LIMIT)} prompt–reply pairs.")
    print(f"Wrote {csv_path}.")


if __name__ == "__main__":
    main()

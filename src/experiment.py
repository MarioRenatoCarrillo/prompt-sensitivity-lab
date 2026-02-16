from pathlib import Path
from typing import Dict, List, Tuple
import json
from datetime import datetime

import pandas as pd

from .prompt_generator import build_variants
from .model_runner import ModelConfig, run_model
from .metrics import (
    is_refusal,
    length_chars,
    length_words,
    type_token_ratio,
    embed_texts,
    similarity_matrix,
    baseline_similarity,
)
from .viz import plot_metric_bar, plot_similarity


def _ensure_list_base_prompts(config: Dict) -> List[str]:
    """
    Backward compatible:
      - if base_prompts exists, use it
      - else use single base_prompt in a list
    """
    if "base_prompts" in config and config["base_prompts"]:
        return list(config["base_prompts"])
    if "base_prompt" in config and config["base_prompt"]:
        return [config["base_prompt"]]
    raise KeyError("Config must contain either 'base_prompts' (list) or 'base_prompt' (string).")


def _ensure_temperatures(config: Dict) -> List[float]:
    """
    Backward compatible:
      - if temperatures exists, use it
      - else fall back to model.temperature
      - else default to [0.2]
    """
    if "temperatures" in config and config["temperatures"]:
        return [float(t) for t in config["temperatures"]]
    model = config.get("model", {}) or {}
    if "temperature" in model:
        return [float(model["temperature"])]
    return [0.2]


def _compute_group_sim_to_baseline(
    g: pd.DataFrame,
) -> Tuple[pd.Series, str]:
    """
    Compute similarity-to-baseline within a group DataFrame g.
    Returns:
      - pd.Series aligned to g.index with sim_to_baseline values
      - embedding method used
    """
    outputs = g["output"].tolist()
    vectors, embed_method = embed_texts(outputs)
    sim = similarity_matrix(vectors)

    # Determine baseline index within this group (row position)
    baseline_pos = 0
    if "baseline" in set(g["variant"].tolist()):
        baseline_pos = int((g["variant"] == "baseline").to_numpy().nonzero()[0][0])

    sims = baseline_similarity(sim, baseline_pos)
    return pd.Series(sims, index=g.index), embed_method


def run_experiment(config: Dict, out_root: Path) -> Path:
    """
    Scalable experiment pipeline:
      - Sweeps base_prompts x temperatures x variants
      - Runs model for each prompt
      - Computes metrics + similarity-to-baseline per (prompt_id, temperature) group
      - Saves results.csv, summary.json, plots

    Outputs directory:
      runs/<run_name>_<utc_timestamp>/
    """
    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    run_name = config.get("run_name", "run")
    outdir = out_root / f"{run_name}_{run_id}"
    outdir.mkdir(parents=True, exist_ok=True)

    base_prompts = _ensure_list_base_prompts(config)
    temperatures = _ensure_temperatures(config)

    variant_specs = config["variants"]
    model_kwargs = config.get("model", {}) or {}

    rows: List[Dict] = []

    # Sweep prompts x temps x variants
    for prompt_id, base_prompt in enumerate(base_prompts):
        variants = build_variants(base_prompt, variant_specs)

        for temp in temperatures:
            mcfg = ModelConfig(**model_kwargs)
            # Override per sweep
            mcfg.temperature = float(temp)

            for v in variants:
                output = run_model(v.prompt, mcfg)

                rows.append(
                    {
                        "prompt_id": prompt_id,
                        "base_prompt": base_prompt,
                        "temperature": float(temp),
                        "variant": v.name,
                        "prompt": v.prompt,
                        "output": output,
                        "refusal": is_refusal(output),
                        "len_chars": length_chars(output),
                        "len_words": length_words(output),
                        "ttr": type_token_ratio(output),
                    }
                )

    df = pd.DataFrame(rows)
    df["refusal_int"] = df["refusal"].astype(int)

    # Compute similarity-to-baseline per group
    df["sim_to_baseline"] = 0.0
    embed_methods = set()

    for (pid, temp), g in df.groupby(["prompt_id", "temperature"], sort=False):
        sims, embed_method = _compute_group_sim_to_baseline(g)
        df.loc[g.index, "sim_to_baseline"] = sims
        embed_methods.add(embed_method)

    embed_method_summary = ", ".join(sorted(embed_methods)) if embed_methods else "unknown"

    # Build summary
    summary = {
        "run_name": run_name,
        "run_id": run_id,
        "embed_method": embed_method_summary,
        "n_base_prompts": int(len(base_prompts)),
        "n_temperatures": int(len(temperatures)),
        "temperatures": temperatures,
        "n_variants": int(len(variant_specs)),
        "n_rows": int(df.shape[0]),
        "refusal_rate": float(df["refusal_int"].mean()),
        "len_words_mean": float(df["len_words"].mean()),
        "len_words_std": float(df["len_words"].std(ddof=0)),
        "sim_to_baseline_mean": float(df["sim_to_baseline"].mean()),
        "sim_to_baseline_min": float(df["sim_to_baseline"].min()),
    }

    # Per-temperature aggregates (key for "temperature sensitivity analysis")
    by_temp = (
        df.groupby("temperature")
        .agg(
            sim_mean=("sim_to_baseline", "mean"),
            sim_std=("sim_to_baseline", "std"),
            len_mean=("len_words", "mean"),
            len_std=("len_words", "std"),
            refusal_rate=("refusal_int", "mean"),
        )
        .reset_index()
        .sort_values("temperature")
    )
    summary["by_temperature"] = by_temp.to_dict(orient="records")

    # Save artifacts
    df.to_csv(outdir / "results.csv", index=False)
    with open(outdir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Plots
    plots_dir = outdir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Overall plots across all rows
    plot_metric_bar(df, "len_words", plots_dir)
    plot_metric_bar(df, "ttr", plots_dir)
    plot_metric_bar(df, "refusal_int", plots_dir)
    plot_similarity(df, plots_dir)

    # By-temperature plots (aggregate bar charts)
    # Save agg CSV for convenience
    by_temp.to_csv(outdir / "by_temperature.csv", index=False)

    ax = by_temp.set_index("temperature")["sim_mean"].plot(kind="bar")
    ax.set_title("Mean similarity to baseline by temperature")
    ax.set_xlabel("temperature")
    ax.set_ylabel("mean cosine similarity")
    import matplotlib.pyplot as plt
    plt.tight_layout()
    plt.savefig(plots_dir / "sim_mean_by_temperature.png", dpi=150)
    plt.close()

    ax = by_temp.set_index("temperature")["len_mean"].plot(kind="bar")
    ax.set_title("Mean length (words) by temperature")
    ax.set_xlabel("temperature")
    ax.set_ylabel("mean words")
    plt.tight_layout()
    plt.savefig(plots_dir / "len_mean_by_temperature.png", dpi=150)
    plt.close()

    ax = by_temp.set_index("temperature")["refusal_rate"].plot(kind="bar")
    ax.set_title("Refusal rate by temperature")
    ax.set_xlabel("temperature")
    ax.set_ylabel("refusal rate")
    plt.tight_layout()
    plt.savefig(plots_dir / "refusal_rate_by_temperature.png", dpi=150)
    plt.close()

    return outdir

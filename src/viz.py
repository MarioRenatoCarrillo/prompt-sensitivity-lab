from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_metric_bar(df: pd.DataFrame, metric: str, outdir: Path) -> None:
    """
    Bar chart per variant for a single metric.
    """
    outdir.mkdir(parents=True, exist_ok=True)

    ax = df.set_index("variant")[metric].plot(kind="bar")
    ax.set_title(metric)
    ax.set_xlabel("variant")
    ax.set_ylabel(metric)

    plt.tight_layout()
    plt.savefig(outdir / f"{metric}.png", dpi=150)
    plt.close()


def plot_similarity(df: pd.DataFrame, outdir: Path) -> None:
    """
    Bar chart of similarity to baseline output for each variant.
    """
    outdir.mkdir(parents=True, exist_ok=True)

    ax = df.set_index("variant")["sim_to_baseline"].plot(kind="bar")
    ax.set_title("Similarity to baseline output")
    ax.set_xlabel("variant")
    ax.set_ylabel("cosine similarity")

    plt.tight_layout()
    plt.savefig(outdir / "sim_to_baseline.png", dpi=150)
    plt.close()

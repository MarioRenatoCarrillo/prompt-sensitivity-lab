import json
from pathlib import Path

from src.experiment import run_experiment


def main():
    config_path = Path("configs/example_config.json")
    out_root = Path("runs")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    outdir = run_experiment(config, out_root)
    print(f"✅ Run complete. Results saved to: {outdir}")
    print("   - results.csv")
    print("   - summary.json")
    print("   - plots/")


if __name__ == "__main__":
    main()

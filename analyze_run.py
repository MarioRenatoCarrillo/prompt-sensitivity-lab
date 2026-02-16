import sys
import pandas as pd

def main(run_dir: str):
    df = pd.read_csv(f"{run_dir}/results.csv")

    if "refusal_int" not in df.columns and "refusal" in df.columns:
        df["refusal_int"] = df["refusal"].astype(int)

    baseline = df[df["variant"] == "baseline"].iloc[0] if "baseline" in df["variant"].values else df.iloc[0]
    b_len = float(baseline["len_words"])
    b_ttr = float(baseline["ttr"])

    df["delta_len_words"] = df["len_words"] - b_len
    df["delta_ttr"] = df["ttr"] - b_ttr

    report = df[[
        "variant",
        "sim_to_baseline",
        "delta_len_words",
        "delta_ttr",
        "refusal_int"
    ]].sort_values(["refusal_int", "sim_to_baseline"], ascending=[False, True])

    print("\n=== Prompt Sensitivity Report (ranked) ===")
    print(report.to_string(index=False))

    most_drift = df.sort_values("sim_to_baseline").iloc[0]
    most_len = df.reindex(df["delta_len_words"].abs().sort_values(ascending=False).index).iloc[0]

    print("\n=== Highlights ===")
    print(f"Most semantic drift: {most_drift['variant']} (sim_to_baseline={most_drift['sim_to_baseline']:.3f})")
    print(f"Biggest length change: {most_len['variant']} (delta_len_words={most_len['delta_len_words']:+.1f})")
    print(f"Refusal variants: {df[df['refusal_int']==1]['variant'].tolist()}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python analyze_run.py runs/<run_folder>")
        sys.exit(1)
    main(sys.argv[1])

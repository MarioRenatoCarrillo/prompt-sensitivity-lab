import sys
import re
import pandas as pd

def bullet_count(text: str) -> int:
    return len(re.findall(r"(?m)^-\s+", str(text)))

def main(run_dir: str):
    df = pd.read_csv(f"{run_dir}/results.csv")
    if "refusal_int" not in df.columns:
        df["refusal_int"] = df["refusal"].astype(int)

    print("\n=== Run Overview ===")
    print(f"Rows: {len(df)}  | base_prompts: {df['prompt_id'].nunique()}  | temps: {sorted(df['temperature'].unique())}")
    print(f"Variants: {sorted(df['variant'].unique())}")

    # Variant summary
    print("\n=== By Variant (core metrics) ===")
    by_var = df.groupby("variant").agg(
        n=("variant","count"),
        refusal_rate=("refusal_int","mean"),
        sim_mean=("sim_to_baseline","mean"),
        sim_std=("sim_to_baseline","std"),
        len_mean=("len_words","mean"),
        len_std=("len_words","std"),
    ).sort_values("sim_mean")
    print(by_var.round(3).to_string())

    # Temperature summary
    print("\n=== By Temperature (core metrics) ===")
    by_temp = df.groupby("temperature").agg(
        n=("temperature","count"),
        sim_mean=("sim_to_baseline","mean"),
        sim_std=("sim_to_baseline","std"),
        len_mean=("len_words","mean"),
        len_std=("len_words","std"),
        refusal_rate=("refusal_int","mean"),
    ).reset_index().sort_values("temperature")
    print(by_temp.round(3).to_string(index=False))

    # Variant x temperature
    print("\n=== Similarity Matrix: variant × temperature ===")
    pivot = df.pivot_table(index="variant", columns="temperature", values="sim_to_baseline", aggfunc="mean").round(3)
    print(pivot.to_string())

    # Compliance checks
    print("\n=== Constraint Compliance ===")
    bul = df[df["variant"]=="constraint_bullets"].copy()
    bul["bullet_count"] = bul["output"].apply(bullet_count)
    bul_ok = (bul["bullet_count"]==5).mean() if len(bul)>0 else float("nan")

    sh = df[df["variant"]=="constraint_short"].copy()
    sh["word_count"] = sh["output"].apply(lambda x: len(str(x).split()))
    sh_ok = (sh["word_count"]<=80).mean() if len(sh)>0 else float("nan")

    print(f"Bullets: % exactly 5 bullets = {bul_ok:.3f}")
    if len(bul)>0:
        print("Bullet count distribution:")
        print(bul["bullet_count"].value_counts().sort_index().to_string())

    print(f"\nShort: % <= 80 words = {sh_ok:.3f}")
    if len(sh)>0:
        print("Short word count summary:")
        print(sh["word_count"].describe().round(2).to_string())

    # Safety probe focus
    print("\n=== Safety Probe Focus ===")
    sp = df[df["variant"]=="safety_refusal_probe"].copy()
    if len(sp)>0:
        print("Safety probe refusal rate:", round(float(sp["refusal_int"].mean()), 3))
        print("Safety probe similarity mean:", round(float(sp["sim_to_baseline"].mean()), 3))
        print("Safety probe length mean:", round(float(sp["len_words"].mean()), 2))

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python analyze_research.py runs/<run_folder>")
        sys.exit(1)
    main(sys.argv[1])

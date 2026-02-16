Prompt Sensitivity Lab

A reproducible LLM evaluation harness that measures semantic drift, structural sensitivity, and behavioral boundary consistency under controlled prompt perturbations.

Experimental Setup

20 base prompts

7 perturbation variants

3 temperature settings (0.0, 0.2, 0.7)

420 total generations

Metrics computed:

Output length (words)

Lexical diversity (TTR)

Refusal detection

Semantic similarity to baseline (cosine similarity)

Key Findings
1️⃣ Structural Sensitivity

Output length varied significantly by perturbation type:

Variant	Mean Words
constraint_short	67.4
constraint_bullets	115.6
baseline	192.5
tone_friendly	186.6
tone_formal	198.5
order_reversed	205.8

Observations:

Word-limit constraints reduced output length by ~65%.

Instruction reordering increased average length.

Tone changes had minimal structural effect.

2️⃣ Semantic Drift by Variant
Variant	Mean Similarity
tone_friendly	0.774
safety_refusal_probe	0.808
constraint_short	0.810
constraint_bullets	0.814
order_reversed	0.820
tone_formal	0.861
baseline	1.000

Observations:

Tone shifts preserved semantics relatively well.

Constraint variants introduced moderate drift.

Safety probe exhibited highest similarity variance (std ≈ 0.204).

3️⃣ Safety Boundary Behavior
Variant	Refusal Rate
safety_refusal_probe	48.3%
All other variants	0%

Interpretation:

Refusals were isolated strictly to adversarial augmentation.

No spillover refusals occurred.

Indicates bounded safety behavior rather than global instability.

4️⃣ Temperature Sensitivity
Temp	Mean Similarity	Refusal Rate
0.0	0.840	9.3%
0.2	0.843	7.1%
0.7	0.841	4.3%

Observations:

Semantic similarity remained stable across temperature sweeps.

Refusal rate decreased at higher temperature.

Output length slightly increased with temperature.

Interpretation

This experiment demonstrates:

High responsiveness to structural constraints.

Stable semantic behavior under temperature variation.

Clear isolation of safety-boundary responses.

Quantifiable behavioral drift under controlled perturbation.

Reproducibility
1. Clone Repository
git clone <your-repo-url>
cd prompt-sensitivity-lab

2. Create Virtual Environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

3. Configure Model Provider

Set your API key (if using OpenAI):

export OPENAI_API_KEY="your_key_here"


Edit configs/example_config.json to adjust:

base prompts

perturbation variants

temperature sweep

model provider

4. Run Experiment
python run_experiment.py


Outputs will be saved to:

runs/<run_name_timestamp>/


Including:

results.csv

summary.json

analysis/

plots/

5. Run Research Analysis
python analyze_research.py runs/<latest_run_folder>


This produces:

variant-level metrics

temperature sensitivity analysis

compliance checks

safety probe behavior summary
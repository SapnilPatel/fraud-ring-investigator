# Fraud-Ring Investigator

Finds money-laundering **rings** (groups of accounts acting together) in 5 million bank transfers
**without using any labels**, then has an LLM agent write the case report an analyst would file.
A supervised XGBoost classifier is trained on the labels as a comparison.

The data is **synthetic**: IBM's "Transactions for Anti Money Laundering" dataset (`HI-Small`), made by
IBM's AMLworld generator. It is not real bank data.

## Results

All numbers below are produced by this code and stored in [`results/metrics.json`](results/metrics.json) and
[`results/agent_eval.json`](results/agent_eval.json) (Claude) and
[`results/agent_eval_ollama.json`](results/agent_eval_ollama.json) (local model). They are measured on the held-out **test window**
(Sep 7 onward, 1,829,424 transfers, 367,781 accounts, 3,200 of them laundering = 0.87%).

| | Unsupervised ring detector (no labels) | XGBoost (trained on labels) |
|---|---|---|
| Accounts flagged | 1,479 | 25,993 (score ≥ 0.5) |
| Precision (flagged accounts that are laundering) | **82.2%** | 7.6% |
| Recall (laundering accounts found) | 38.0% | **61.8%** |
| PR-AUC | 0.359 | 0.324 |
| Precision when XGBoost flags the same number (1,479) | 82.2% | 55.0% |

| Ring-level result | |
|---|---|
| True laundering rings in the test window | 150 |
| Detected (more than half of the ring's accounts flagged) | **63 (42%)** |
| Laundering accounts the ring detector catches that XGBoost misses | **276** (705 at the same review budget) |
| Laundering accounts XGBoost catches that the ring detector misses | 1,038 (303 at the same review budget) |
| Top 100 flagged rings that are real (at least half the accounts laundering) | 95% |
| All 250 flagged rings that are real | 85.6% |

**What this shows.** The two approaches catch different things. XGBoost has higher recall but needs
labels and floods an analyst with 26,000 accounts at 8% precision. The ring detector needs no labels and
hands over a short list that is mostly real, including 276 laundering accounts XGBoost scored as safe.
It misses more than half of the rings, and which ones it misses is predictable (see
[What it misses](#what-it-misses)).

Detection by pattern type (test window): gather-scatter 15/20, fan-out 12/19, scatter-gather 12/19,
cycle 9/18, stack 7/18, random 6/17, fan-in 2/17, bipartite 0/22.

### LLM investigator

The agent was run on the top 50 flagged rings and its pattern label compared with the generator's true
pattern type (49 of the 50 match a labeled laundering attempt).

| | Pattern named correctly |
|---|---|
| Claude (`claude-opus-5-5`) | 24 of 49 (49.0%) |
| Local model through Ollama (`llama3.2` 3B, 4-bit) | 7 of 49 (14.3%) |
| Fixed rules on the ring's shape ([`rule_based_pattern`](src/graph.py)) | 25 of 49 (51.0%) |

With both models all 50 reports were valid: every one read the ring's transfers through a tool call and
cited only real transfer ids. Claude names the pattern about as often as seven lines of fixed rules (24
against 25), so on the label alone the LLM adds nothing; what it adds is the written report. The small
local model is far worse, and its reports sometimes describe transfers that are not in the data.

Nothing gets past about 50%. The likely reason is that the detector often recovers only part of a ring
(the currency-hopping part), and the part can have a different shape from the whole. Claude labeled 31
of the 49 rings fan-out; 7 of those match true fan-in rings and 4 match gather-scatter rings. The agent
labels the transfers it is shown, while the truth label describes the whole ring.

![Demo app](docs/app.png)

## How it works

```mermaid
flowchart LR
    A[5M raw transfers<br/>CSV] --> B[PySpark<br/>per-account features<br/>+ account-pair edges]
    B --> C[Transfer graph<br/>one-off transfers<br/>linked by currency hops]
    C --> D[HDBSCAN over rings<br/>rarity + material amounts<br/>= risk score]
    D --> E[Top 250 rings]
    E --> F[LLM investigator agent<br/>tool calls into the data<br/>JSON case report]
    B --> G[XGBoost baseline<br/>trained on labels]
    G --> H[evaluate.py<br/>metrics.json]
    E --> H
    F --> I[Streamlit demo]
```

1. **Spark features** ([`src/features.py`](src/features.py)). PySpark reads all 5,078,345 transfers and
   builds 23 features for each of 515,080 accounts (counts, amounts, fan-out, fan-in, burstiness,
   round-amount share, currency and payment-format mix, time active) plus one row per sender→receiver
   pair. Amounts are in 15 currencies, so exchange rates are derived from the dataset's own
   cross-currency transfers. Runs in 139 seconds on a 10-core laptop.
2. **Candidate rings** ([`src/graph.py`](src/graph.py)). Two ideas, neither uses a label:
   - *One-off transfers.* Most account pairs transact repeatedly (rent, payroll). A pair with exactly
     one transfer in the whole dataset has no ongoing relationship.
   - *Currency hops.* A normal account works in one currency. When one account's one-off transfers are
     in different currencies, those transfers are linked. Connected groups of linked transfers are the
     candidate rings (oversized groups are split with Louvain community detection).
3. **Risk score** ([`src/rings.py`](src/rings.py)). Each candidate ring is described by eight numbers
   (size, currencies, typical amount, speed, shape). HDBSCAN clusters the rings; everyday activity piles
   into a few big clusters, so a ring in a small cluster or in no cluster is rare.
   `score = (share of transfers ≥ $1,000 + rarity) / 2`. The top 250 are flagged.
4. **Baseline** ([`src/baseline.py`](src/baseline.py)). XGBoost on the same per-account features,
   trained on Sep 1–6 and scored on Sep 7 onward. Features in each window come only from that window.
5. **Evaluation** ([`src/evaluate.py`](src/evaluate.py)). The only file where the rings meet the labels.
6. **Investigator agent** ([`src/investigator.py`](src/investigator.py)). For each flagged ring the LLM
   calls tools to pull the ring's overview, transfers and account profiles, names the laundering
   pattern, cites specific transfers as evidence, and files a JSON case report (summary, evidence, risk
   level, recommended action). Reports that cite a transfer that is not in the ring are rejected and
   sent back. Works with Claude or with a local model through Ollama.
7. **Demo** ([`src/app.py`](src/app.py)). Streamlit: ranked rings → pick one → graph + case report.

## How the detector was developed (and the version that failed)

"No labels" needs a precise statement. The detector never reads a label when it runs. But its design
was chosen by a person looking at results, so this is how that was kept honest:

- **Version 1 failed.** The first design (first commit in this repo's history) grouped accounts by
  connected one-off transfers and scored them on shape, per-account HDBSCAN outlier score, speed and
  size. On the test window it detected 6% of true rings and its flagged accounts were 2% laundering.
- **Diagnosis and redesign used the train window only** (Sep 1–6). Findings there: accounts in rings
  are not behavioural outliers one at a time, so per-account clustering did not help; one-off transfers
  alone are 99% innocent; an account whose one-off transfers switch currency is the strong signal; and
  clustering *rings* instead of accounts separates real rings into their own small clusters.
- **The test window was then scored once** with the frozen design. Those are the numbers above.

The same ring metrics on the train window are in `metrics.json` under `development_window_train`
(33 of 124 rings detected, 55.7% account precision). They are lower than the test window, so there is no sign
that the design only works on the window it was tuned on. Because version 1 was scored on the test window before the
redesign, the test window was seen twice in total, not once.

## What it misses

- **Single-currency rings.** A ring that never switches currency is never a candidate. Only 44% of true
  rings in the test window are covered by any candidate ring, which caps detection; 42% are flagged.
  Bipartite (0/22) and fan-in (2/17) rings are almost all missed.
- **Synthetic data.** Laundering here follows the generator's eight scripted patterns. Real laundering
  adapts. The currency-hop signal is plausible in real life, but its strength in this data may partly
  be a property of the generator.
- **A thin tail.** The last days of the dataset (Sep 11–18) hold about 1,100 transfers and most are
  laundering, which makes them easy. 175 of the 250 flagged rings finish before Sep 11; 80% of those
  are real, against 85.6% overall.
- **Single machine.** Spark runs in local mode on a laptop. The code uses only DataFrame operations
  that would run unchanged on a cluster, but that has not been tested.
- **Fixed score.** The score is a plain average of two parts with a fixed $1,000 threshold. It is easy
  to explain and easy to evade once known.

## Run it

Needs Python 3.12 and Java 8, 11 or 17 (for Spark).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Data: two files from https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
#   HI-Small_Trans.csv and HI-Small_Patterns.txt  ->  data/raw/

python -m src.features            # Step 1: Spark features          (~2.5 min)
python -m src.rings train         # Step 2: rings, development window
python -m src.rings test          # Step 2: rings, test window
python -m src.baseline            # Step 3: XGBoost
python -m src.evaluate            # Step 4: results/metrics.json
python -m src.investigator build  # Step 5: case files for the flagged rings
python -m src.investigator run 50 # Step 5: agent on the top 50 rings + its accuracy
streamlit run src/app.py          # Step 6: demo

pytest                            # 27 tests
```

The investigator uses Claude when `ANTHROPIC_API_KEY` is set in `.env` (copy `.env.example`), or when
you are signed in with `ant auth login` and set `INVESTIGATOR_BACKEND=claude`. Otherwise it uses a local
Ollama model. The demo app needs only the JSON files in `results/`, which are committed.

## Layout

```
src/features.py      PySpark: raw transfers -> account features, account-pair edges
src/graph.py         transfer graph, one-off transfers, currency-hop linking, shapes
src/rings.py         ring vectors, HDBSCAN rarity, risk score, ranking
src/baseline.py      XGBoost per-account classifier with a time-based split
src/evaluate.py      metrics for both approaches -> results/metrics.json
src/investigator.py  LLM agent with tools -> JSON case reports, and its evaluation
src/app.py           Streamlit demo
tests/               features, ring detection, metric math, agent tools and report checks
results/             metrics, case files and case reports
```

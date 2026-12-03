# SoS-RAG: Search-or-Stop RAG (CS598 final project)

Code for **Table 1** and **Table 2** of the final report. SoS-RAG = *Evidence-Guided Search* (EGS: resolve one
sub-question per hop, stop with `FINAL: null` when a hop has no support) + *Answer Reporting Control* (ARC: report
a budget-limited answer only if P(null) < τ = 0.03, then fix the answer form). Frozen Qwen3-4B-Instruct-2507,
greedy decoding, course retriever (`BAAI/bge-small-en-v1.5`, k = 5); only prompts and model calls change.

## Reproduce the tables (no GPU)

```bash
pip install -r requirements.txt     # numpy is enough for this step
./reproduce.sh                      # -> results/table1.md, results/table2.md
```

This scores the stored outputs in `results/` with the unmodified course `evaluate.py` and prints Table 1 (with
5,000-resample paired bootstrap CIs) and Table 2 plus the numbers quoted in the text (answered counts, per-task
scores, Figure 2 decision paths, τ sensitivity, AUROC of P(null)). Expected headline: SoS-RAG test Combined F1
**0.712** vs baseline 0.514, binary monitor 0.517, graded monitor 0.587 (full set 0.704).

## Regenerate the model outputs (GPU, ~16 GB)

```bash
python dataset/download_data.py && python dataset/prepare_data.py     # raw/ -> data/ (already included in data/)
python run.py --out-dir results/runs/sos_rag                          # official run, 1,750 generations
python evaluate.py --runs "results/runs/sos_rag/*.jsonl" --report /tmp/report.json   # official Use/Ignore/Combined
python analysis/trials.py --part dev                                  # Table 2 trials, dev  (add --shard i/n to split over GPUs)
python analysis/trials.py --part test                                 # Table 2 trials, test
```

`run.py` and `evaluate.py` are the course harness, unchanged; `model/llm.py` is the SoS-RAG implementation.
Greedy decoding is deterministic only up to fp16 batching effects: a re-run can flip a few individual answers
(see note below), so the tables are defined on the stored outputs.

## Layout

| Path | Content |
|---|---|
| `model/llm.py` | SoS-RAG: prompt, EGS hop search, ARC report criterion, answer-form + span rules |
| `model/answer_type.py` | yes/no and "A or B" detection, snapping, log-prob re-scoring |
| `model/rag.py` | course dense retriever |
| `analysis/table1.py`, `table2.py` | produce the two tables |
| `analysis/trials.py` | offline step-by-step trials behind Table 2 |
| `analysis/make_split.py`, `split.json` | fixed 504 dev / 496 test split (stratified by dataset × task type × answerability) |
| `analysis/common.py` | scoring via `evaluate.py`, paired bootstrap |
| `results/runs/<system>/` | official-run outputs: `sos_rag`, `baseline`, `binary_monitor`, `graded_monitor` |
| `results/trials/` | Table 2 trial outputs (`cot*` = dev, `cot_test*` = test; `_fin` = truncated traces completed, `_type` = answer-form check) |
| `data/` | `questions.jsonl`, `corpus.jsonl` (1,000 questions × 2 context conditions) |

## Comparison systems (Table 1)

Their outputs are stored under `results/runs/`; their code is not part of this repository.
* **Baseline** – course baseline prompt.
* **Binary monitor** – the midterm GRR system (commit `dfb1391` of this repository): a single-sentence support check on each candidate.
* **Graded monitor** – accepts a candidate if its pre-answer confidence is high or a hop-by-hop check supports it.

## Protocol

All prompts and thresholds (τ, answer-form rules, span rule) were chosen on the dev split; the test split is used only
for reporting. Table 1 uses end-to-end official runs; Table 2 uses offline trials on the same retrieved contexts,
so its scores describe the effect of each step under those conditions.

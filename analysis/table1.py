"""Table 1: main results (official evaluator scores, test split + full set), with paired
bootstrap CIs (5,000 resamples over questions) for SoS-RAG minus each comparison system.
Also prints the supporting numbers quoted in the Results text and Figure 2.

    python analysis/table1.py        -> results/table1.md
"""
import json
from collections import Counter

from common import ROOT, SPLIT, bootstrap, headline, load_run, scores_of, task, QS, is_abstention

SYSTEMS = [("SoS-RAG", "sos_rag"), ("Baseline", "baseline"),
           ("Binary monitor", "binary_monitor"), ("Graded monitor", "graded_monitor")]
R = {k: load_run(d) for k, d in SYSTEMS}
S = {k: scores_of(v) for k, v in R.items()}
lines = ["**Table 1.** Main results (official evaluator). Test split: 372 answerable + 496 unanswerable contexts. "
         "Each Δ row is SoS-RAG minus the system immediately above, paired bootstrap 95% CI.", "",
         "| System | Use | Ignore | Combined | Full-set Combined |", "|---|---|---|---|---|"]
for name, _ in SYSTEMS:
    u, i, c = headline(S[name], "test")
    lines.append(f"| {name} | {u:.3f} | {i:.3f} | {c:.3f} | {headline(S[name])[2]:.3f} |")
    if name != "SoS-RAG":
        b = bootstrap(S["SoS-RAG"], S[name], "test")
        d = lambda k: f"{b[k][0]:+.3f} [{b[k][1]:+.3f}, {b[k][2]:+.3f}]"
        lines.append(f"| ∆ vs {name} (95% CI) | {d('use')} | {d('ignore')} | {d('combined')} | — |")

lines += ["", "**Supporting numbers (test split unless noted)**", "",
          "| System | answered / 372 | mean F1 on answered |", "|---|---|---|"]
for name, _ in SYSTEMS:
    recs = [r for q, r in R[name]["gold_plus_noise"].items() if SPLIT[q] == "test"]
    ans = [r for r in recs if not is_abstention(r["prediction"])]
    f = sum(S[name]["gold_plus_noise"][r["qid"]] for r in ans) / len(ans)
    lines.append(f"| {name} | {len(ans)} | {f:.3f} |")

lines += ["", "Test Combined F1 per task type:", "", "| Task | " + " | ".join(n for n, _ in SYSTEMS) + " |",
          "|---|" + "---|" * len(SYSTEMS)]
for t in sorted({task(q) for q in QS}):
    row = []
    for name, _ in SYSTEMS:
        u = [v for q, v in S[name]["gold_plus_noise"].items() if SPLIT[q] == "test" and task(q) == t]
        i = [v for q, v in S[name]["no_gold"].items() if SPLIT[q] == "test" and task(q) == t]
        U, I = sum(u) / len(u), sum(i) / len(i)
        row.append(f"{2 * U * I / (U + I):.3f}")
    lines.append(f"| {t} (n_use={len(u)}) | " + " | ".join(row) + " |")

lines += ["", "Decision paths of SoS-RAG, full set (Figure 2): FINAL = search ended on its own; "
          "forced = 512-token budget expired and ARC applied the report criterion.", ""]
for c in ("gold_plus_noise", "no_gold"):
    cnt = Counter()
    for r in R["SoS-RAG"][c].values():
        o = json.loads(r["raw"])
        cnt[("forced" if o["_forced"] else "FINAL") + (" → null" if is_abstention(r["prediction"]) else " → answer")] += 1
    lines.append(f"- {c}: " + ", ".join(f"{k}: {v}" for k, v in sorted(cnt.items())))

out = "\n".join(lines) + "\n"
(ROOT / "results/table1.md").write_text(out)
print(out)

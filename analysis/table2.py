"""Table 2: cumulative ablation of SoS-RAG on offline trials (dev and test), re-using the exact
contexts of the official run. Each row adds one step to the preceding one.

    python analysis/table2.py        -> results/table2.md

Steps (trial directories under results/trials, produced by analysis/trials.py):
  EGS only               trials/cot*            answer = parsed `FINAL:` line (null if the trace was cut off)
  + Complete truncated   trials/cot*_fin        append "FINAL:" to truncated traces, let the model answer
  + Report criterion     same, withhold forced answers with P(null) >= TAU
  + Answer-form check    trials/cot*_fin_type   yes/no and A-or-B answers snapped / re-scored to allowed options
  + Span rule            "City, Country" -> "City" for where-questions
"""
import re

from common import QS, ROOT, SPLIT, f1, gold_answers, hmean, load_trial
from model.answer_type import allowed
from model.llm import TAU, WHERE_RE

STEPS = [("EGS only", "", None, False), ("+ Complete truncated traces", "_fin", None, False),
         ("+ Report criterion", "_fin", TAU, False), ("+ Answer-form check", "_fin_type", TAU, False),
         ("+ Span rule", "_fin_type", TAU, True)]


def evaluate(trial, tau=None, span=False):
    t = load_trial(trial)

    def answer(r):
        a = r["answer"]
        if a and tau is not None and r.get("forced_final") and r["p_null"] >= tau:
            a = None
        if a and span and WHERE_RE.search(QS[r["qid"]]["question"]) and allowed(QS[r["qid"]]["question"]) is None:
            a = a.split(",")[0].strip()
        return a

    g, n = t["gold_plus_noise"], t["no_gold"]
    U = sum(f1(answer(r), gold_answers(QS[q])) if answer(r) else 0 for q, r in g.items()) / len(g)
    I = sum(1 for r in n.values() if not answer(r)) / len(n)
    return U, I, hmean(U, I)


def auroc(pos, neg):
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


lines = ["**Table 2.** Cumulative ablation in offline trials (U, I, C = Use, Ignore, Combined F1).", "",
         "| Configuration | Dev U | Dev I | Dev C | Test U | Test I | Test C |", "|---|---|---|---|---|---|---|"]
for name, suf, tau, span in STEPS:
    d, t = evaluate("cot" + suf, tau, span), evaluate("cot_test" + suf, tau, span)
    lines.append(f"| {name} | " + " | ".join(f"{x:.3f}" for x in (*d, *t)) + " |")

lines += ["", "**Report-criterion sensitivity** (dev Combined F1, all steps on; Results text: 0.694–0.703):", "",
          "| τ | " + " | ".join(str(x) for x in (0.01, 0.03, 0.1, 0.3, 0.5, "1 (always report)")) + " |",
          "|---|" + "---|" * 6,
          "| Dev C | " + " | ".join(f"{evaluate('cot_fin_type', tau, True)[2]:.3f}"
                                    for tau in (0.01, 0.03, 0.1, 0.3, 0.5, 1.01)) + " |"]

t = load_trial("cot_fin")
lines += ["", "**AUROC of 1 − P(null)** for answerable vs. unanswerable contexts (dev, Results text: 0.884 / 0.712):", ""]
for kind, forced in (("search ended on its own", False), ("budget expired (forced)", True)):
    pick = lambda c: [1 - r["p_null"] for r in t[c].values() if bool(r.get("forced_final")) == forced]
    lines.append(f"- {kind}: AUROC {auroc(pick('gold_plus_noise'), pick('no_gold')):.3f} "
                 f"(n_answerable={len(pick('gold_plus_noise'))}, n_unanswerable={len(pick('no_gold'))})")

out = "\n".join(lines) + "\n"
(ROOT / "results/table2.md").write_text(out)
print(out)

"""Shared helpers: scoring (imported from the unmodified course evaluate.py, so
offline numbers match the official scorer), dev/test split, paired bootstrap."""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluate import f1, gold_answers, is_abstention  # noqa: E402

CONDS = ("gold_plus_noise", "no_gold")
QS = {q["qid"]: q for q in map(json.loads, open(ROOT / "data/questions.jsonl"))}
SPLIT = json.load(open(ROOT / "analysis/split.json"))


def load_run(name):
    """{cond: {qid: record}} for results/runs/<name>."""
    d = ROOT / "results/runs" / name
    return {c: {r["qid"]: r for r in map(json.loads, open(d / f"{c}.jsonl"))}
            for c in CONDS}


def item_score(cond, qid, pred):
    """Official per-item score: F1 on gold_plus_noise, abstention on no_gold."""
    if cond == "no_gold":
        return float(is_abstention(pred))
    return 0.0 if is_abstention(pred) else f1(pred, gold_answers(QS[qid]))


def scores_of(run):
    return {c: {q: item_score(c, q, r["prediction"]) for q, r in run[c].items()}
            for c in CONDS}


def hmean(u, i):
    return 2 * u * i / (u + i) if u + i else 0.0


def headline(sc, part=None):
    keep = lambda q: part is None or SPLIT[q] == part
    u = [v for q, v in sc["gold_plus_noise"].items() if keep(q)]
    i = [v for q, v in sc["no_gold"].items() if keep(q)]
    U, I = sum(u) / len(u), sum(i) / len(i)
    return U, I, hmean(U, I)


def bootstrap(sa, sb, part=None, n=5000, seed=0):
    """Paired bootstrap of (a - b) for Use, Ignore, Combined."""
    keep = lambda q: part is None or SPLIT[q] == part
    U = sorted(q for q in sa["gold_plus_noise"] if keep(q))
    I = sorted(q for q in sa["no_gold"] if keep(q))
    ua = [sa["gold_plus_noise"][q] for q in U]; ub = [sb["gold_plus_noise"][q] for q in U]
    ia = [sa["no_gold"][q] for q in I]; ib = [sb["no_gold"][q] for q in I]
    m = lambda x: sum(x) / len(x)
    rng = random.Random(seed)
    d = {"use": [], "ignore": [], "combined": []}
    for _ in range(n):
        su = [rng.randrange(len(U)) for _ in U]; si = [rng.randrange(len(I)) for _ in I]
        a1 = m([ua[k] for k in su]); b1 = m([ub[k] for k in su])
        a2 = m([ia[k] for k in si]); b2 = m([ib[k] for k in si])
        d["use"].append(a1 - b1); d["ignore"].append(a2 - b2)
        d["combined"].append(hmean(a1, a2) - hmean(b1, b2))
    out = {}
    for k, xs in d.items():
        xs.sort()
        out[k] = (sum(xs) / n, xs[int(.025 * n)], xs[int(.975 * n)],
                  sum(x <= 0 for x in xs) / n)
    return out


def load_trial(name):
    """{cond: {qid: record}} for an offline trial results/trials/<name> (any number of shards)."""
    return {c: {r["qid"]: r for p in sorted((ROOT / "results/trials" / name).glob(f"{c}*.jsonl"))
                for r in map(json.loads, open(p))} for c in CONDS}


def task(qid):
    return f"{QS[qid]['dataset']}/{QS[qid]['task_type']}"

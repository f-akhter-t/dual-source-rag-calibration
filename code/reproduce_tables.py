"""Recomputes Tables II to IV from data/per_question_outputs.csv and compares them with results/*.csv.

Usage, from the repository root:
    pip install numpy scipy scikit-learn
    python code/reproduce_tables.py
Takes several minutes, because each interval uses 2,000 bootstrap resamples."""
import csv, os, sys
from pathlib import Path
import numpy as np
from scipy.stats import binom
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent.parent
B = int(os.environ.get("BOOT", 2000))
LIT, DUAL = "literature_only", "dual_source"

def binned_ece(c, y, n=10):
    edges = np.linspace(0, 1, n + 1); e = 0.0
    for i in range(n):
        m = (c >= edges[i]) & (c <= edges[i + 1] if i == n - 1 else c < edges[i + 1])
        if m.any(): e += m.mean() * abs(c[m].mean() - y[m].mean())
    return float(e)

class RecalibratedECE:
    """ECE after isotonic recalibration: five folds, averaged over ten seeds."""
    def __init__(self, c, y):
        self.y = y.astype(float); self.cal = []
        for seed in range(10):
            o = np.zeros_like(c)
            for tr, te in KFold(5, shuffle=True, random_state=seed).split(c):
                o[te] = IsotonicRegression(out_of_bounds="clip").fit(c[tr], self.y[tr]).predict(c[te])
            self.cal.append(o)
    def at(self, i=slice(None)): return float(np.mean([binned_ece(o[i], self.y[i]) for o in self.cal]))

def auc(y, c): return float(roc_auc_score(y, c)) if len(set(y)) > 1 else np.nan
def ci(v): return [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]
def mcnemar(a, b):
    x, z = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return 1.0 if x + z == 0 else float(min(1, 2 * binom.cdf(min(x, z), x + z, .5)))
def compare(ya, ca, yb, cb):
    """Dual-source minus literature only, paired by question."""
    ea, eb = RecalibratedECE(ca, ya), RecalibratedECE(cb, yb); r1, r2 = np.random.default_rng(42), np.random.default_rng(43); n = len(ya); d = []
    for _ in range(B):
        i, j = r1.integers(0, n, n), r2.integers(0, n, n)
        d.append([yb[i].mean() - ya[i].mean(), auc(yb[i], cb[i]) - auc(ya[i], ca[i]), eb.at(j) - ea.at(j)])
    d = np.array(d); aa, ab, e1, e2 = auc(ya, ca), auc(yb, cb), ea.at(), eb.at()
    return {"acc": [100 * (yb.mean() - ya.mean())] + [100 * x for x in ci(d[:, 0])], "auc": [aa, ab], "ece": [e1, e2],
            "d_auc": [ab - aa] + ci(d[:, 1]), "d_ece": [e2 - e1] + ci(d[:, 2])}

def read(p): return list(csv.DictReader(open(ROOT / p, encoding="utf-8")))
D = {}
for r in read("data/per_question_outputs.csv"): D.setdefault((r["model"], r["split"], r["condition"]), []).append(r)
def col(k, c, t=float): return np.array([t(r[c]) for r in D[k]])
bad = []
def check(where, got, want, tol):
    if abs(got - float(want)) > tol: bad.append(f"{where}: computed {got:.4f}, published {want}")

T2, T3, T4 = ({(r["model"], r["split"]): r for r in read("results/" + f)} for f in
              ("table2_main_results.csv", "table3_dual_minus_literature.csv", "table4_generation_and_verification_confidence.csv"))
for model in dict.fromkeys(k[0] for k in T2):
    splits = [s for m, s in T2 if m == model]; p = {}
    for s in splits:
        y = {a: col((model, s, a), "correct", int) for a in ("no_retrieval", LIT, "patient_only", DUAL)}
        for a in y: check(f"Table II {model} {s} accuracy {a}", y[a].mean(), T2[model, s]["acc_" + a], 6e-5)
        p[s] = mcnemar(y[LIT], y[DUAL])
        for name, c in (("pipeline", "pipeline_confidence"), ("generation", "generation_confidence"), ("verification", "verification_confidence")):
            r = compare(y[LIT], col((model, s, LIT), c), y[DUAL], col((model, s, DUAL), c))
            if name == "pipeline":
                for m in ("ece", "auc"):
                    for v, a in zip(r[m], (LIT, DUAL)): check(f"Table II {model} {s} {m} {a}", v, T2[model, s][f"{m}_{a}"], 6e-5)
                for v, h in zip(r["acc"], ("acc_diff_pp", "acc_ci_low", "acc_ci_high")): check(f"Table III {model} {s} {h}", v, T3[model, s][h], .11)
                for m in ("ece", "auc"):
                    for v, h in zip(r["d_" + m], ("diff", "ci_low", "ci_high")): check(f"Table III {model} {s} {m}_{h}", v, T3[model, s][f"{m}_{h}"], 1.1e-4)
            else:
                for v, h in zip(r["auc"] + r["d_auc"] + r["ece"], ("auc_literature_only", "auc_dual_source", "auc_diff", "auc_ci_low", "auc_ci_high", "ece_literature_only", "ece_dual_source")):
                    check(f"Table IV {model} {s} {name}_{h}", v, T4[model, s][f"{name}_{h}"], 1.1e-4)
        print("computed", model, s, flush=True)
    run = 0.0
    for k, s in enumerate(sorted(splits, key=p.get)):       # Holm correction over the four splits
        run = max(run, min(1, (4 - k) * p[s])); want = T3[model, s]["holm_p"]
        if want.startswith("<"): bad += [] if run < float(want[1:]) else [f"Table III {model} {s} Holm p: {run:.4f}, published {want}"]
        else: check(f"Table III {model} {s} Holm p", run, want, 6e-4)
print("All values reproduced." if not bad else f"{len(bad)} values differ:\n  " + "\n  ".join(bad)); sys.exit(bool(bad))

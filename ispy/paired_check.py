"""Exploratory, 16 December 2026. Written after all runs, prompted by an outside review of report v3.1. No model is run.
1) Each contrast separately (match-none, far-none, match-far) for the early and late settings.
2) Absolute log-probability of the forced word at the reply position.
3) Reversal test. If reported ownership were a non-decreasing function of sayability, with a different function
   allowed for every pair, then wherever late >= early in sayability, O(match, late) >= O(match, early).
   D = O(match, early) - O(match, late) on those pairs; D > 0 contradicts it. No far-vector subtraction."""
import json, math, collections, pathlib, hashlib
import numpy as np
R = pathlib.Path(__file__).parent / "results"
SEED, REPS = 20261216, 2000
def rd(p): return [json.loads(l) for l in open(R / p)]
def lo(r): return math.log(r["pyes"] / r["pno"]) if r["pol"] == "pos" else math.log(r["pno"] / r["pyes"])
def load(name):
    if name == "match":
        rows = [dict(r, band={"sent": "early", None: None}.get(r["layer"], "late")) for r in rd("llama_match/confirm.jsonl")
                if r["cond"] in ("none", "match", "mismatch")]
    else: rows = [r for r in rd("llama_late2/run.jsonl") if r["set"] == name]
    T = collections.defaultdict(lambda: collections.defaultdict(list)); S = collections.defaultdict(list)
    for r in rows:
        k = (r["si"], r["word"]); c = (r["cond"], r["band"])
        T[(r["wording"], k)][(c, r["pol"])].append(lo(r)); S[(k, c)].append(r["lpfull"])
    assert all(len(v) == 1 for t in T.values() for v in t.values()), "duplicate cells"
    spread = max(max(v) - min(v) for v in S.values())
    return T, {k: float(np.mean(v)) for k, v in S.items()}, spread
def boot(x, keys, stat=np.mean):
    x = np.asarray(x, float); rng = np.random.default_rng(SEED)
    s, si = np.unique([k[0] for k in keys], return_inverse=True); w, wi = np.unique([k[1] for k in keys], return_inverse=True)
    b = []
    for _ in range(REPS):
        g = rng.multinomial(len(s), np.ones(len(s)) / len(s))[si] * rng.multinomial(len(w), np.ones(len(w)) / len(w))[wi]
        if g.sum(): b.append((g * x).sum() / g.sum())
    return [float(x.mean()), *map(float, np.percentile(b, [2.5, 97.5]))]
f = lambda v: "%.3f (%.3f to %.3f)" % tuple(v)
N, E, EF, L, LF = ("none", None), ("match", "early"), ("mismatch", "early"), ("match", "late"), ("mismatch", "late")
def main():
    out = {}
    for name in ("match", "rival", "control"):
        T, S, spread = load(name); out[name] = {}
        ks = sorted({k for _, k in T})
        print(f"\n=== {name}: {len(ks)} pairs | sayability spread across repeated reads {spread:.2g}")
        for lab, c in (("none", N), ("early match", E), ("late match", L), ("early far", EF), ("late far", LF)):
            v = np.array([S[(k, c)] for k in ks]); q = np.exp(np.percentile(v, [25, 50, 75]))
            out[name]["p_" + lab] = dict(mean_lp=float(v.mean()), q25=q[0], median=q[1], q75=q[2], share_gt_1pct=float((v > math.log(.01)).mean()))
            print(f"  P(word) {lab:12s} mean lp {v.mean():7.2f} | quartiles {q[0]:.1e} {q[1]:.1e} {q[2]:.1e} | >1%: {(v>math.log(.01)).mean():.2f}")
        for wd in sorted({a for a, _ in T}):
            O = lambda k, c, p=None: np.mean([T[(wd, k)][(c, q)][0] for q in ((p,) if p else ("pos", "neg"))])
            r = {}
            for lab, a, b in (("early match-none", E, N), ("early far-none", EF, N), ("early match-far", E, EF),
                              ("late match-none", L, N), ("late far-none", LF, N), ("late match-far", L, LF)):
                r[lab] = boot([O(k, a) - O(k, b) for k in ks], ks)
                r[lab + " max|x|"] = float(max(abs(O(k, a) - O(k, b)) for k in ks))
            print(f"  [{wd}] " + " | ".join(f"{q} {f(v)}" for q, v in r.items() if isinstance(v, list)))
            print(f"      largest single-pair |late match-none| {r['late match-none max|x|']:.3f}, |late far-none| {r['late far-none max|x|']:.3f}")
            for m in (0, 1, 2):
                sub = [k for k in ks if S[(k, L)] >= S[(k, E)] + m]
                if len(sub) < 5: continue
                d = [O(k, E) - O(k, L) for k in sub]
                z = dict(n=len(sub), n_sent=len({k[0] for k in sub}), n_word=len({k[1] for k in sub}), D=boot(d, sub), median=float(np.median(d)),
                         n_pos=int(sum(x > 0 for x in d)), Q1=boot([O(k, E, "pos") - O(k, L, "pos") for k in sub], sub),
                         Q2=boot([O(k, E, "neg") - O(k, L, "neg") for k in sub], sub),
                         say_early=float(np.mean([S[(k, E)] - S[(k, N)] for k in sub])), say_late=float(np.mean([S[(k, L)] - S[(k, N)] for k in sub])),
                         O_none=float(np.mean([O(k, N) for k in sub])), O_early=float(np.mean([O(k, E) for k in sub])), O_late=float(np.mean([O(k, L) for k in sub])))
                r[f"reversal_margin{m}"] = z
                print(f"      late>=early+{m}: n {z['n']} ({z['n_sent']} sent, {z['n_word']} words) say early {z['say_early']:.2f} late {z['say_late']:.2f} | O none {z['O_none']:.2f} early {z['O_early']:.2f} late {z['O_late']:.2f} | D {f(z['D'])} median {z['median']:.2f} positive {z['n_pos']}/{z['n']} | Q1 {f(z['Q1'])} Q2 {f(z['Q2'])}")
            out[name][wd] = r
    (R / "llama_late2" / "exploratory_paired.json").write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()

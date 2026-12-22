"""Exploratory, 22 December 2026, after publication. Asked for by a Gemini 4 Neon review. No model is run.
Repeats the pair-by-pair test of paired_check.py with likelihood judged by the forced word's first token, by the
whole word, by both, and by first token, later tokens and whole word together. 'On purpose' wording."""
import collections, math
import numpy as np
import paired_check as pc
N, E, L = ("none", None), ("match", "early"), ("match", "late")


def rows(name):
    if name == "match":
        return [dict(r, band={"sent": "early", None: None}.get(r["layer"], "late")) for r in pc.rd("llama_match/confirm.jsonl")
                if r["cond"] in ("none", "match", "mismatch")]
    return [r for r in pc.rd("llama_late2/run.jsonl") if r["set"] == name]


def main():
    tot = collections.Counter()
    for name in ("match", "rival", "control"):
        F, W, O = collections.defaultdict(dict), collections.defaultdict(dict), collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rows(name):
            k, c = (r["si"], r["word"]), (r["cond"], r["band"])
            F[k][c] = math.log(max(r["pword"], 1e-30)); W[k][c] = r["lpfull"]
            if r["wording"] == "B": O[k][c].append(pc.lo(r))
        ks = sorted(F); col = lambda d, c: np.array([d[k][c] for k in ks])
        fe, fl, we, wl = col(F, E), col(F, L), col(W, E), col(W, L); ce, cl = we - fe, wl - fl
        d = np.array([np.mean(O[k][E]) - np.mean(O[k][L]) for k in ks])
        print(f"\n== {name} ({len(ks)} pairs)")
        print("  early minus late rise, first token %s | later tokens %s" % (pc.f(pc.boot(fe - fl, ks)), pc.f(pc.boot(ce - cl, ks))))
        for lab, m in (("first token", fl >= fe), ("whole word", wl >= we), ("both", (fl >= fe) & (wl >= we)),
                       ("first, later and whole", (fl >= fe) & (cl >= ce) & (wl >= we))):
            sub = [k for k, q in zip(ks, m) if q]; x = d[m]
            print(f"  late >= early on {lab}: n {len(sub)} | ownership early minus late {pc.f(pc.boot(x, sub))} | early higher in {int((x > 0).sum())}")
            tot[lab + ": pairs"] += len(sub); tot[lab + ": early higher"] += int((x > 0).sum())
    print("\nTotals:", dict(tot))


if __name__ == "__main__":
    main()

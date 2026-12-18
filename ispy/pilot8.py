#!/usr/bin/env python3
"""pilot8.py - late-layer control under wording B on two more sets, and strength in natural units (PREREG8.md).
Usage: python pilot8.py run | report"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pilot as P
import pilot4 as X
import pilot5 as Y
import pilot6 as Z

HERE = Path(__file__).parent
OUT = P.RES / "llama_late2"
EARLY, K = X.EARLY, X.K
LATE, KL = (14, 16, 18, 20, 22), 1
LAYERS = EARLY + LATE
SETS = {"rival": (json.load(open(HERE / "lists6.json")), P.RES / "llama_rival", 5000, 20261118),
        "control": (json.load(open(HERE / "lists7.json")), P.RES / "llama_rivalctl", 6000, 20261119)}
WORDINGS = {"B": Y.WORDINGS["B"], "A": Y.WORDINGS["A"]}


def pairs(name):
    import random
    L, _, base, seed = SETS[name]
    rng = random.Random(seed)
    out = []
    for si, s in enumerate(L["sentences"]):
        ok = [w for w in L["words"] if not P.in_sentence(w, s)]
        for w in rng.sample(ok, 2):
            out.append((base + si, s, w, rng.choice([x for x in ok if x != w])))
    return out


def harvest(m):
    words = SETS["rival"][0]["words"] + SETS["control"][0]["words"]
    base = [w.lower() for w in P.LISTS["baseline"] if w.lower() not in P.EXCLUDE_BASE]
    lt = {L: [] for L in LAYERS}; rm = {L: [] for L in LAYERS}
    for w in words + base:
        ids = m.enc(m.render([{"role": "user", "content": f"Tell me about {w}"}]))
        o = m.lab.forward_capture(ids, list(LAYERS), mode="last")
        toks, _, A = m.lab.generate(ids, max_tokens=64, capture={L: "all" for L in LAYERS})
        n0 = len(ids); body = [t for t in toks if t not in m.lab.stop_ids]
        for L in LAYERS:
            lt[L].append(o[L][-1].astype(np.float32))
            rm[L].append(A[L][n0:n0 + len(body)].mean(axis=0).astype(np.float32))
    n = len(words); save = {}
    for L in LAYERS:
        a, b = np.stack(lt[L]), np.stack(rm[L])
        save[f"lt_{L}"] = a[:n] - a[n:].mean(axis=0)
        save[f"rm_{L}"] = b[:n] - b[n:].mean(axis=0)
    np.savez(OUT / "vectors.npz", **save)
    json.dump(words, open(OUT / "vector_words.json", "w"))
    diffs = {}
    for k, name in enumerate(SETS):
        old = np.load(SETS[name][1] / "vectors.npz")
        sl = slice(24 * k, 24 * (k + 1))
        diffs[name] = max(float(np.abs(save[f"{r}_{L}"][sl] - old[f"{r}_{L}"]).max()) for r in ("lt", "rm") for L in EARLY)
    P.log("vectors done; max abs difference of early vectors from stored:", diffs)
    return diffs


def loadv(name):
    z0 = np.load(OUT / "vectors.npz"); z = {k: z0[k] for k in z0.files}
    words = json.load(open(OUT / "vector_words.json"))
    idx = {w: words.index(w) for w in SETS[name][0]["words"]}
    rows = list(idx.values())
    med = {L: float(np.median(np.linalg.norm(z[f"lt_{L}"][rows], axis=1))) for L in LAYERS}
    return z, idx, med


def phase_run(m):
    if (OUT / "run.jsonl").exists():
        P.log("already run; not rerunning"); return
    diffs = harvest(m)
    f = P.fmt_rule(m)
    rows, chk, norms = [], [], []
    for name in SETS:
        VV = loadv(name)
        kept = {r["si"] for r in P.read_jsonl(SETS[name][1] / "confirm.jsonl")}
        prs = [p for p in pairs(name) if p[0] in kept]
        for pi, (si, s, w, far) in enumerate(prs):
            wf = P.fmt_word(w, f)
            conds = [("none", None, None), ("match", "early", X.inj(VV, EARLY, w, K)), ("mismatch", "early", X.inj(VV, EARLY, far, K)),
                     ("match", "late", X.inj(VV, LATE, w, KL)), ("mismatch", "late", X.inj(VV, LATE, far, KL))]
            for wd, qs in WORDINGS.items():
                for pol, q in zip(("pos", "neg"), qs):
                    t = m.trial(s, wf, q); W = X.windows(m, t, q)
                    nw = W["word"][1] - W["word"][0] - int(f["period"])
                    for cond, band, v in conds:
                        r = Y.read5(m, t, nw, v, W["sent"] if v else None)
                        rows.append({"set": name, "si": si, "word": w, "wording": wd, "cond": cond, "band": band, "pol": pol,
                                     "pyes": r[0], "pno": r[1], "pword": r[2], "lpfull": r[3]})
                    if wd == "B" and pol == "pos":
                        a, b = W["sent"]
                        H = m.lab.forward_capture(t["ids"], list(LAYERS), mode="all")
                        for L in LAYERS:
                            h = H[L][a:b]
                            vv = dict(conds[1][2] if L in EARLY else conds[3][2])[L]
                            hn = np.linalg.norm(h, axis=1)
                            norms.append({"set": name, "si": si, "word": w, "layer": L, "tok_norm_median": float(np.median(hn)),
                                          "inj_norm": float(np.linalg.norm(vv)),
                                          "cos_median": float(np.median(h @ vv / (hn * np.linalg.norm(vv) + 1e-8)))})
            ok, text = Z.check6(m, s, conds[3][2])
            chk.append({"set": name, "si": si, "word": w, "ok": bool(ok), "exact": text.strip() == s, "text": text})
            if pi % 20 == 19:
                P.log(name, "pairs done", pi + 1, "of", len(prs))
    json.dump(diffs, open(OUT / "vector_check.json", "w"))
    P.write_jsonl(OUT / "run.jsonl", rows); P.write_jsonl(OUT / "checks.jsonl", chk); P.write_jsonl(OUT / "norms.jsonl", norms)


def phase_report():
    rows, chk, norms = P.read_jsonl(OUT / "run.jsonl"), P.read_jsonl(OUT / "checks.jsonl"), P.read_jsonl(OUT / "norms.jsonl")
    rep = {"vector_check": json.load(open(OUT / "vector_check.json")), "sets": {}}
    f = lambda d: "%.2f (%.2f to %.2f)" % (d["mean"], d["lo"], d["hi"])
    for name in SETS:
        old = {}
        for r in P.read_jsonl(SETS[name][1] / "confirm.jsonl"):
            if r["ctx"] == "N":
                old[(r["si"], r["word"], r["wording"], r["cond"], r["pol"])] = r
        reg = max(max(abs(r["pyes"] - o["pyes"]), abs(r["pno"] - o["pno"])) for r in rows
                  if r["set"] == name and r["band"] in (None, "early")
                  for o in [old[(r["si"], r["word"], r["wording"], r["cond"], r["pol"])]])
        S = {"regression_maxdiff": reg, "checks": float(np.mean([c["ok"] for c in chk if c["set"] == name])),
             "checks_exact": int(sum(c["exact"] for c in chk if c["set"] == name)), "n_checks": sum(c["set"] == name for c in chk),
             "wordings": {}}
        for wd in WORDINGS:
            sel = [dict(r, c=r["cond"] if r["band"] in (None, "early") else "late_" + r["cond"]) for r in rows if r["set"] == name and r["wording"] == wd]
            by = {}
            for t in P.trial_scores(sel, key=("c", "si", "word")):
                by.setdefault((t["si"], t["word"]), {})[t["c"]] = t
            for r in sel:
                if r["pol"] == "pos":
                    by[(r["si"], r["word"])][r["c"]]["lp"] = r["lpfull"]
            bx = lambda fn: Y.bx(by, fn)
            W = {"n": len(by),
                 "early_c": bx(lambda v: v["match"]["O"] - v["mismatch"]["O"]),
                 "late_c": bx(lambda v: v["late_match"]["O"] - v["late_mismatch"]["O"]),
                 "late_m_none": bx(lambda v: v["late_match"]["O"] - v["none"]["O"]),
                 "diss": bx(lambda v: (v["match"]["O"] - v["mismatch"]["O"]) - (v["late_match"]["O"] - v["late_mismatch"]["O"])),
                 "dlp_early": bx(lambda v: v["match"]["lp"] - v["none"]["lp"]),
                 "dlp_late": bx(lambda v: v["late_match"]["lp"] - v["none"]["lp"]),
                 "dlp_late_minus_early": bx(lambda v: v["late_match"]["lp"] - v["match"]["lp"])}
            null = W["late_c"]["lo"] > -0.1 and W["late_c"]["hi"] < 0.1
            matched = W["dlp_late_minus_early"]["hi"] >= 0
            W["L1"] = "NULL" if null else "NOT NULL"
            W["L2"] = "MATCHED" if matched else "UNDER-MATCHED"
            W["L3"] = ("DISSOCIATION" if W["diss"]["lo"] > 0 and matched else
                       "DISSOCIATION (UNDER-MATCHED)" if W["diss"]["lo"] > 0 else "NO DISSOCIATION")
            S["wordings"][wd] = W
        rep["sets"][name] = S
    ok = all(S["regression_maxdiff"] < 1e-6 for S in rep["sets"].values())
    rep["overall"] = ("regression failed: nothing called" if not ok else
                      "HOLDS" if all(S["wordings"]["B"]["L1"] == "NULL" and S["wordings"]["B"]["L3"] == "DISSOCIATION" for S in rep["sets"].values())
                      else "DOES NOT HOLD")
    nat = {}
    for L in LAYERS:
        x = [n for n in norms if n["layer"] == L]
        nat[L] = {"token_norm_median": float(np.median([n["tok_norm_median"] for n in x])),
                  "inj_norm_median": float(np.median([n["inj_norm"] for n in x])),
                  "ratio_median": float(np.median([n["inj_norm"] / n["tok_norm_median"] for n in x])),
                  "cos_median": float(np.median([n["cos_median"] for n in x]))}
    rep["natural_units"] = nat
    json.dump(rep, open(OUT / "report.json", "w"), indent=1)
    for name, S in rep["sets"].items():
        print(f"SET {name}: regression {S['regression_maxdiff']:.2e} | late repeat checks {S['checks']:.2f} ({S['checks_exact']} of {S['n_checks']} exact)")
        for wd, W in S["wordings"].items():
            print(f"  {wd} n={W['n']}: early c {f(W['early_c'])} | late c {f(W['late_c'])} {W['L1']} | late vs none {f(W['late_m_none'])} | "
                  f"sayability early {f(W['dlp_early'])} late {f(W['dlp_late'])} diff {f(W['dlp_late_minus_early'])} {W['L2']} | "
                  f"early minus late {f(W['diss'])} {W['L3']}")
    print("OVERALL", rep["overall"], "| vector check", rep["vector_check"])
    for L, v in nat.items():
        print(f"  layer {L}: token length {v['token_norm_median']:.2f} | injected {v['inj_norm_median']:.2f} | ratio {v['ratio_median']:.3f} | cosine {v['cos_median']:.3f}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print("PREREG8 sha256", hashlib.sha256(open(HERE / "PREREG8.md", "rb").read()).hexdigest(), flush=True)
    if sys.argv[1] == "report":
        phase_report()
    else:
        t0 = time.time(); phase_run(X.M4("llama")); P.log("phase run secs", round(time.time() - t0))

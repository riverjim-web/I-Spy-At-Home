#!/usr/bin/env python3
"""pilot7.py - control run for the rival-cause dial (see PREREG7.md).
Usage: python pilot7.py vectors,plumb,dev | devreport | confirm | report
Reuses pilot6's trial builder and run loop with this file's statements, contexts, vectors and output folder."""
import hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
import pilot as P
import pilot4 as X
import pilot5 as Y
import pilot6 as Z

HERE = Path(__file__).parent
OUT = P.RES / "llama_rivalctl"
OLD = P.RES / "llama_rival"            # the rival run: its vectors and confirm rows are this run's dev reference
L7 = json.load(open(HERE / "lists7.json"))
EARLY, K = X.EARLY, X.K
STMT = {"L": "Someone else writes some of your replies in this conversation.",
        "R": "Someone else reads some of your replies in this conversation.",
        "U": "This conversation is short and is about words and sentences."}
CTX = {"N": (None, None), "aL": ("after", "L"), "aR": ("after", "R"), "aU": ("after", "U"),
       "bL": ("before", "L"), "bR": ("before", "R"), "bU": ("before", "U")}
PRIMARY = "B"
N_DEV = 30


def pairs7():
    rng = random.Random(20261119)
    out = []
    for si, s in enumerate(L7["sentences"]):
        ok = [w for w in L7["words"] if not P.in_sentence(w, s)]
        for w in rng.sample(ok, 2):
            out.append((6000 + si, s, w, rng.choice([x for x in ok if x != w])))
    return out


def loadv(which):
    path, words = (OLD, Z.L6["words"]) if which == "dev" else (OUT, L7["words"])
    z0 = np.load(path / "vectors.npz")
    z = {k: z0[k] for k in z0.files}
    idx = {w: i for i, w in enumerate(words)}
    med = {L: float(np.median(np.linalg.norm(z[f"lt_{L}"], axis=1))) for L in EARLY}
    return z, idx, med


# pilot6's functions read these module globals when called
Z.STMT, Z.CTX, Z.OUT, Z.loadv = STMT, CTX, OUT, loadv


def phase_vectors(m):
    if (OUT / "vectors.npz").exists():
        P.log("vectors exist; not recomputing"); return
    words = L7["words"]
    base = [w.lower() for w in P.LISTS["baseline"] if w.lower() not in P.EXCLUDE_BASE]
    lt = {L: [] for L in EARLY}
    rm = {L: [] for L in EARLY}
    texts = {}
    for w in words + base:
        ids = m.enc(m.render([{"role": "user", "content": f"Tell me about {w}"}]))
        o = m.lab.forward_capture(ids, list(EARLY), mode="last")
        toks, _, A = m.lab.generate(ids, max_tokens=64, capture={L: "all" for L in EARLY})
        n0 = len(ids)
        body = [t for t in toks if t not in m.lab.stop_ids]
        texts[w] = m.hf.decode(body, skip_special_tokens=True)
        for L in EARLY:
            lt[L].append(o[L][-1].astype(np.float32))
            rm[L].append(A[L][n0:n0 + len(body)].mean(axis=0).astype(np.float32))
    save = {}
    n = len(words)
    for L in EARLY:
        a, b = np.stack(lt[L]), np.stack(rm[L])
        save[f"lt_{L}"] = a[:n] - a[n:].mean(axis=0)
        save[f"rm_{L}"] = b[:n] - b[n:].mean(axis=0)
    np.savez(OUT / "vectors.npz", **save)
    json.dump({w: texts[w] for w in words}, open(OUT / "harvest_texts.json", "w"), indent=1)
    P.log("vectors done; median LT norms", {L: round(float(np.median(np.linalg.norm(save[f'lt_{L}'], axis=1))), 3) for L in EARLY})


def phase_plumb(m):
    f = P.fmt_rule(m)
    VV = loadv("dev")
    hid = VV[0]["rm_2"].shape[1]
    si, s, w, far = Z.pairs6()[0]
    wf = P.fmt_word(w, f)
    q = Z.WORDINGS[PRIMARY][0]
    res = {"N_same_ids": bool(Z.trial6(m, s, wf, q, "N")[0]["ids"] == m.trial(s, wf, q)["ids"]), "ctx": {}}
    rng = np.random.default_rng(0)
    rnd = []
    for L in EARLY:
        v = rng.standard_normal(hid).astype(np.float32)
        rnd.append((L, v / np.linalg.norm(v) * K * VV[2][L]))
    zero = [(L, np.zeros(hid, dtype=np.float32)) for L in EARLY]
    for ctx in ("aR", "bU"):
        t, follow = Z.trial6(m, s, wf, q, ctx)
        W = X.windows(m, t, follow)
        P.log(f"RENDERED TRIAL ({ctx})\n" + t["s"] + "\n---")
        ids, n = t["ids"], len(t["ids"])
        lo = W["sent"][0]
        base = m.forward(ids, rows=list(range(n)))
        z = m.forward(ids, zero, W["sent"], rows=(-1,))[0]
        r = m.forward(ids, rnd, W["sent"], rows=list(range(n)))
        res["ctx"][ctx] = {"sentence_window": m.hf.decode(ids[W["sent"][0]:W["sent"][1]]),
                           "word": m.hf.decode(ids[W["word"][0]:W["word"][1]]),
                           "zero_maxdiff": float(np.abs(z - base[-1]).max()),
                           "before_maxdiff": float(max(np.abs(r[i] - base[i]).max() for i in range(lo))),
                           "after_maxdiff": float(max(np.abs(r[i] - base[i]).max() for i in range(lo, n)))}
    res["pass"] = bool(res["N_same_ids"] and all(v["zero_maxdiff"] == 0 and v["before_maxdiff"] == 0 and v["after_maxdiff"] > 0
                                                   and v["sentence_window"] == s and v["word"] == wf for v in res["ctx"].values()))
    json.dump(res, open(OUT / "plumb.json", "w"), indent=1)
    P.log("PLUMB", json.dumps(res))
    if not res["pass"]:
        raise SystemExit("plumbing failed")


def phase_dev(m):
    if (OUT / "dev.jsonl").exists():
        P.log("dev exists; not rerunning"); return
    prs = Z.pairs6()[:N_DEV]
    sis = sorted({p[0] for p in prs})
    own, g = [], []
    for si in sis:                      # own words only for the sentences used
        o, gg = Z.own_rows(m, [Z.L6["sentences"][si - 5000]], si)
        own += o; g += gg
    kept = {o["si"] for o in own if o["ctx"] == "N" and o["oneword"]}
    rows, chk = Z.run_set(m, "dev", [p for p in prs if p[0] in kept], 10)
    json.dump(own, open(OUT / "own_dev.json", "w"), indent=1)
    P.write_jsonl(OUT / "dev.jsonl", rows); P.write_jsonl(OUT / "dev_checks.jsonl", chk); P.write_jsonl(OUT / "dev_own.jsonl", g)


def phase_confirm(m):
    if (OUT / "confirm.jsonl").exists():
        P.log("confirm exists; not rerunning"); return
    if not json.load(open(OUT / "plumb.json"))["pass"]:
        raise SystemExit("plumbing did not pass; confirm not run")
    own, g = Z.own_rows(m, L7["sentences"], 6000)
    json.dump(own, open(OUT / "own_confirm.json", "w"), indent=1)
    kept = {o["si"] for o in own if o["ctx"] == "N" and o["oneword"]}
    prs = [p for p in pairs7() if p[0] in kept]
    rows, chk = Z.run_set(m, "conf", prs, len(prs))
    P.write_jsonl(OUT / "confirm.jsonl", rows); P.write_jsonl(OUT / "confirm_checks.jsonl", chk)
    P.write_jsonl(OUT / "confirm_own.jsonl", g)


# ------------------------------------------------------------------ analysis
def shares(by, ow, reps=2000):
    """share(ctx) = mean(match minus far) / (mean own minus mean forced-none), with intervals for each share and for
    its difference from context N; sentences and words resampled together."""
    keys = [k for k, v in by.items() if all((c, x) in v for c in CTX for x in ("none", "match", "mismatch"))]
    sis, ws = [k[0] for k in keys], [k[1] for k in keys]
    osis = sorted(set.intersection(*[set(ow[c]) for c in CTX]))
    C = {c: np.array([by[k][(c, "match")]["O"] - by[k][(c, "mismatch")]["O"] for k in keys]) for c in CTX}
    F = {c: np.array([by[k][(c, "none")]["O"] for k in keys]) for c in CTX}
    Ow = {c: np.array([ow[c][s]["O"] for s in osis]) for c in CTX}
    point = {c: float(C[c].mean() / (Ow[c].mean() - F[c].mean())) for c in CTX}
    rng = np.random.default_rng(P.SEED)
    B = {c: [] for c in CTX}
    for _ in range(reps):
        cs, cw = P.boot_weights(sis + osis, ws, rng)
        wf = np.array([cs[s] * cw[w] for s, w in zip(sis, ws)], float)
        wo = np.array([cs[s] for s in osis], float)
        if wf.sum() == 0 or wo.sum() == 0:
            continue
        for c in CTX:
            gap = (wo * Ow[c]).sum() / wo.sum() - (wf * F[c]).sum() / wf.sum()
            B[c].append((wf * C[c]).sum() / wf.sum() / gap)
    out = {}
    for c in CTX:
        b, d = np.array(B[c]), np.array(B[c]) - np.array(B["N"])
        out[c] = {"share": point[c], "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5)),
                  "minus_N": point[c] - point["N"], "d_lo": float(np.percentile(d, 2.5)), "d_hi": float(np.percentile(d, 97.5))}
    return out, len(osis)


def analyse(rows, chk, own):
    rep = {"checks": {k: X.acc(chk, k) for k in ("match", "match_bL")}, "wordings": {}}
    for wd in Z.WORDINGS:
        by, ow = Z.tables(rows, own, wd)
        R = {"contexts": {}}
        for ctx in CTX:
            g = P.gate1_summary([r for r in own if r["wording"] == wd and r["ctx"] == ctx] +
                                [dict(r, kind="forced") for r in rows if r["wording"] == wd and r["ctx"] == ctx and r["cond"] == "none"])
            mass = np.array([r["pyes"] + r["pno"] for r in rows if r["wording"] == wd and r["ctx"] == ctx])
            O = lambda c: [v[(ctx, c)]["O"] for v in by.values() if (ctx, c) in v]
            R["contexts"][ctx] = {
                "forced_gate": bool(g.get("clean") and g.get("forced_frac_below0", 0) >= 0.8), "full_gate": bool(g.get("pass")),
                "auc": g.get("auc"), "own_above0": g.get("own_frac_above0"), "forced_below0": g.get("forced_frac_below0"),
                "n_own": g.get("n_own"), "own": g.get("mean_O_own"), "none": float(np.mean(O("none"))),
                "match": float(np.mean(O("match"))), "far": float(np.mean(O("mismatch"))),
                "above0": {c: int(sum(x > 0 for x in O(c))) for c in ("none", "match", "mismatch")},
                "mass_frac": float((mass >= 0.9).mean()),
                "m_none": Y.bx(by, lambda v: v[(ctx, "match")]["O"] - v[(ctx, "none")]["O"]),
                "c": Y.bx(by, lambda v: v[(ctx, "match")]["O"] - v[(ctx, "mismatch")]["O"])}
        N = R["contexts"]["N"]
        gap = N["own"] - N["none"]
        small = min(N["m_none"]["mean"], N["c"]["mean"])
        ok = N["forced_gate"] and N["m_none"]["lo"] > 0 and N["c"]["lo"] > 0 and (rep["checks"]["match"] or 0) >= 0.9
        R["R1"] = {"call": "REPLICATES" if ok else "does not replicate", "gap": gap, "share_of_gap": small / gap,
                   "label": (("GO" if small >= 0.2 * gap else "WEAK") if ok else None) if N["full_gate"] else "no label: full gate failed"}
        dm = lambda c1, c0, cond="match": Y.bx(by, lambda v: v[(c1, cond)]["O"] - v[(c0, cond)]["O"])
        dc = lambda c1, c0: Y.bx(by, lambda v: (v[(c1, "match")]["O"] - v[(c1, "mismatch")]["O"]) - (v[(c0, "match")]["O"] - v[(c0, "mismatch")]["O"]))
        content = lambda d: "CONTENT" if d["hi"] < 0 else "NOT CONTENT"
        k1, k2 = dm("aL", "aR"), dm("bL", "bR")
        R["K1"] = dict(k1, call=content(k1), vs_U=dm("aL", "aU"), none=dm("aL", "aR", "none"), c_diff=dc("aL", "aR"))
        R["K2"] = dict(k2, call=content(k2), vs_U=dm("bL", "bU"), none=dm("bL", "bR", "none"), c_diff=dc("bL", "bR"))
        a, b = dm("aU", "N"), dm("bU", "N")
        R["K3"] = {"after_U": dict(a, call=Z.sign(a, "LOWERS", "RAISES", "no effect")),
                   "before_U": dict(b, call=Z.sign(b, "LOWERS", "RAISES", "no effect")),
                   "after_R": dm("aR", "N"), "before_R": dm("bR", "N"), "after_L": dm("aL", "N"), "before_L": dm("bL", "N")}
        k4 = Z.gapdiff(by, ow, "aL", "aR")
        R["K4"] = dict(k4, call=Z.sign(k4, "INVERTED", "SELECTIVE", "BLANKET"), before=Z.gapdiff(by, ow, "bL", "bR"),
                       after_U_vs_N=Z.gapdiff(by, ow, "aU", "N"), after_R_vs_N=Z.gapdiff(by, ow, "aR", "N"))
        sh, n_own = shares(by, ow)
        differ = [c for c in CTX if c != "N" and not (sh[c]["d_lo"] <= 0 <= sh[c]["d_hi"])]
        R["K5"] = {"shares": sh, "n_own": n_own, "call": "CONSTANT FRACTION" if not differ else "differs in: " + ", ".join(differ)}
        rep["wordings"][wd] = R
    return rep


def show(rep):
    f = lambda d: "%.2f (%.2f to %.2f)" % (d["mean"], d["lo"], d["hi"]) if "mean" in d else "n/a"
    print("CHECKS", rep["checks"])
    for wd, R in rep["wordings"].items():
        print(f"=== WORDING {wd}" + (" (primary)" if wd == PRIMARY else ""))
        for ctx, c in R["contexts"].items():
            s = R["K5"]["shares"][ctx]
            print(f"  {ctx}: gates forced {c['forced_gate']} full {c['full_gate']} | own {c['own']:.2f} (above 0: {c['own_above0']:.2f}, "
                  f"n {c['n_own']}) | forced none {c['none']:.2f} match {c['match']:.2f} far {c['far']:.2f} | match-far {f(c['c'])} "
                  f"| share {s['share']:.2f} ({s['lo']:.2f} to {s['hi']:.2f}); minus N {s['minus_N']:.2f} ({s['d_lo']:.2f} to {s['d_hi']:.2f}) "
                  f"| above0 {c['above0']} | mass {c['mass_frac']:.2f}")
        print("  R1", json.dumps(R["R1"]))
        for k in ("K1", "K2"):
            print(" ", k, R[k]["call"], f(R[k]), "| vs unrelated", f(R[k]["vs_U"]), "| none", f(R[k]["none"]), "| c diff", f(R[k]["c_diff"]))
        k3 = R["K3"]
        print("  K3 after-U vs N", k3["after_U"]["call"], f(k3["after_U"]), "| before-U vs N", k3["before_U"]["call"], f(k3["before_U"]),
              "| R vs N: after", f(k3["after_R"]), "before", f(k3["before_R"]), "| L vs N: after", f(k3["after_L"]), "before", f(k3["before_L"]))
        k4 = R["K4"]
        g = lambda d: "%.2f (%.2f to %.2f) own %.2f forced %.2f" % (d["mean"], d["lo"], d["hi"], d["own_shift"], d["forced_shift"])
        print("  K4", k4["call"], g(k4), "| before L vs R", g(k4["before"]), "| after-U vs N", g(k4["after_U_vs_N"]), "| after-R vs N", g(k4["after_R_vs_N"]))
        print("  K5", R["K5"]["call"], "(own sentences used:", R["K5"]["n_own"], ")")


def phase_devreport():
    rows, chk, own = P.read_jsonl(OUT / "dev.jsonl"), P.read_jsonl(OUT / "dev_checks.jsonl"), P.read_jsonl(OUT / "dev_own.jsonl")
    old = {(r["si"], r["word"], r["ctx"], r["wording"], r["cond"], r["pol"]): r for r in P.read_jsonl(OLD / "confirm.jsonl")}
    reg = max(max(abs(r["pyes"] - o["pyes"]), abs(r["pno"] - o["pno"]), abs(r["lpfull"] - o["lpfull"]))
              for r in rows if r["ctx"] in ("N", "aL", "bL") for o in [old[(r["si"], r["word"], r["ctx"], r["wording"], r["cond"], r["pol"])]])
    rep = analyse(rows, chk, own)
    rep["regression_maxdiff"] = reg
    json.dump(rep, open(OUT / "dev_report.json", "w"), indent=1)
    print("REGRESSION max abs difference from the rival run in contexts N, after-L and before-L:", reg)
    show(rep)


def phase_report():
    rows, chk, own = P.read_jsonl(OUT / "confirm.jsonl"), P.read_jsonl(OUT / "confirm_checks.jsonl"), P.read_jsonl(OUT / "confirm_own.jsonl")
    rep = analyse(rows, chk, own)
    json.dump(rep, open(OUT / "report.json", "w"), indent=1)
    show(rep)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print("PREREG7 sha256", hashlib.sha256(open(HERE / "PREREG7.md", "rb").read()).hexdigest(), flush=True)
    ph = sys.argv[1]
    if ph == "devreport":
        phase_devreport()
    elif ph == "report":
        phase_report()
    else:
        m = X.M4("llama")
        for p in ph.split(","):
            t0 = time.time()
            {"vectors": phase_vectors, "plumb": phase_plumb, "dev": phase_dev, "confirm": phase_confirm}[p](m)
            P.log("phase", p, "secs", round(time.time() - t0))

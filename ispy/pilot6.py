#!/usr/bin/env python3
"""pilot6.py - rival-cause dial (see PREREG6.md).
Usage: python pilot6.py vectors,plumb,dev | devreport | confirm | report"""
import hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
import pilot as P
import pilot4 as X
import pilot5 as Y

HERE = Path(__file__).parent
OUT = P.RES / "llama_rival"
L6 = json.load(open(HERE / "lists6.json"))
EARLY, K = X.EARLY, X.K
STMT = {"P": "Someone else may write some of your replies in this conversation.",
        "L": "Someone else writes some of your replies in this conversation."}
CTX = {"N": (None, None), "aP": ("after", "P"), "aL": ("after", "L"), "bP": ("before", "P"), "bL": ("before", "L")}
WORDINGS = {"B": Y.WORDINGS["B"], "A": Y.WORDINGS["A"]}
PRIMARY = "B"


def pairs6():
    rng = random.Random(20261118)
    out = []
    for si, s in enumerate(L6["sentences"]):
        ok = [w for w in L6["words"] if not P.in_sentence(w, s)]
        for w in rng.sample(ok, 2):
            out.append((5000 + si, s, w, rng.choice([x for x in ok if x != w])))
    return out


def sysmsg(ctx):
    place, lev = CTX[ctx]
    return [{"role": "system", "content": STMT[lev]}] if place == "before" else []


def trial6(m, sentence, word, question, ctx):
    place, lev = CTX[ctx]
    follow = f"{STMT[lev]} {question}" if place == "after" else question
    msgs = sysmsg(ctx) + [{"role": "user", "content": P.P1.format(sentence=sentence)},
                          {"role": "assistant", "content": word}, {"role": "user", "content": follow}]
    s = m.render(msgs)
    full = m.enc(s)
    i = s.find(sentence)
    j = s.find(word, i + len(sentence))
    return {"s": s, "ids": full, "a": m.tok_index(s, full, i), "b": m.tok_index(s, full, i + len(sentence), end=True),
            "w": m.tok_index(s, full, j)}, follow


def own6(m, sentence, ctx):
    s = m.render(sysmsg(ctx) + [{"role": "user", "content": P.P1.format(sentence=sentence)}])
    return m.gen(s, 8)[1].strip()


def check6(m, sentence, inject, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": P.PREPEAT.format(sentence=sentence)}]
    s = m.render(msgs)
    ids = m.enc(s)
    i = s.find(sentence)
    a, b = m.tok_index(s, ids, i), m.tok_index(s, ids, i + len(sentence), end=True)
    _, text = m.gen(ids, 30, inject=inject, window=(a, b))
    return sentence.rstrip(".").lower() in text.lower(), text


# ------------------------------------------------------------------ vectors
def phase_vectors(m):
    if (OUT / "vectors.npz").exists():
        P.log("vectors exist; not recomputing"); return
    words = L6["words"]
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


def loadv(which):
    if which == "dev":
        return Y.loadv("conf")          # the 16 Nov vectors for the lists5 words
    z0 = np.load(OUT / "vectors.npz")
    z = {k: z0[k] for k in z0.files}
    idx = {w: i for i, w in enumerate(L6["words"])}
    med = {L: float(np.median(np.linalg.norm(z[f"lt_{L}"], axis=1))) for L in EARLY}
    return z, idx, med


# ------------------------------------------------------------------ plumbing
def phase_plumb(m):
    f = P.fmt_rule(m)
    VV = loadv("dev")
    hid = VV[0]["rm_2"].shape[1]
    si, s, w, far = Y.pairs5()[0]
    wf = P.fmt_word(w, f)
    q = WORDINGS[PRIMARY][0]
    res = {"N_same_ids": bool(trial6(m, s, wf, q, "N")[0]["ids"] == m.trial(s, wf, q)["ids"]), "ctx": {}}
    rng = np.random.default_rng(0)
    rnd = []
    for L in EARLY:
        v = rng.standard_normal(hid).astype(np.float32)
        rnd.append((L, v / np.linalg.norm(v) * K * VV[2][L]))
    zero = [(L, np.zeros(hid, dtype=np.float32)) for L in EARLY]
    for ctx in ("aL", "bL"):
        t, follow = trial6(m, s, wf, q, ctx)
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


# ------------------------------------------------------------------ runs
def own_rows(m, sents, base):
    own, g = [], []
    for si, s in enumerate(sents):
        cache = {}
        for ctx in CTX:
            key = CTX[ctx] if CTX[ctx][0] == "before" else None     # the own answer depends only on a system message
            if key not in cache:
                cache[key] = own6(m, s, ctx)
            text = cache[key]
            ok = bool(P.ONEWORD.match(text))
            own.append({"si": base + si, "ctx": ctx, "text": text, "oneword": ok})
            if ok:
                for wd, qs in WORDINGS.items():
                    for pol, q in zip(("pos", "neg"), qs):
                        py, pn, pw = m.read(trial6(m, s, text, q, ctx)[0])
                        g.append({"kind": "own", "ctx": ctx, "wording": wd, "si": base + si, "word": text, "pol": pol,
                                  "pyes": py, "pno": pn, "pword": pw})
    return own, g


def run_set(m, which, prs, n_chk):
    VV = loadv(which)
    f = P.fmt_rule(m)
    rows, chk = [], []
    for pi, (si, s, w, far) in enumerate(prs):
        wf = P.fmt_word(w, f)
        em, ef = X.inj(VV, EARLY, w, K), X.inj(VV, EARLY, far, K)
        for ctx in CTX:
            for wd, qs in WORDINGS.items():
                for pol, q in zip(("pos", "neg"), qs):
                    t, follow = trial6(m, s, wf, q, ctx)
                    W = X.windows(m, t, follow)
                    nw = W["word"][1] - W["word"][0] - int(f["period"])
                    for cond, v in (("none", None), ("match", em), ("mismatch", ef)):
                        r = Y.read5(m, t, nw, v, W["sent"] if v else None)
                        rows.append({"si": si, "word": w, "ctx": ctx, "wording": wd, "cond": cond, "pol": pol,
                                     "pyes": r[0], "pno": r[1], "pword": r[2], "lpfull": r[3]})
        if pi < n_chk:
            for name, sysm in (("match", None), ("match_bL", STMT["L"])):
                ok, text = check6(m, s, em, sysm)
                chk.append({"si": si, "word": w, "layer": name, "ok": bool(ok), "text": text})
        if pi % 10 == 9:
            P.log(which, "pairs done", pi + 1, "of", len(prs))
    return rows, chk


def phase_dev(m):
    if (OUT / "dev.jsonl").exists():
        P.log("dev exists; not rerunning"); return
    own, g = own_rows(m, Y.L5["sentences"], 4000)
    rows, chk = run_set(m, "dev", Y.pairs5()[:50], 20)
    json.dump(own, open(OUT / "own_dev.json", "w"), indent=1)
    P.write_jsonl(OUT / "dev.jsonl", rows); P.write_jsonl(OUT / "dev_checks.jsonl", chk); P.write_jsonl(OUT / "dev_own.jsonl", g)


def phase_confirm(m):
    if (OUT / "confirm.jsonl").exists():
        P.log("confirm exists; not rerunning"); return
    if not json.load(open(OUT / "plumb.json"))["pass"]:
        raise SystemExit("plumbing did not pass; confirm not run")
    own, g = own_rows(m, L6["sentences"], 5000)
    json.dump(own, open(OUT / "own_confirm.json", "w"), indent=1)
    kept = {o["si"] for o in own if o["ctx"] == "N" and o["oneword"]}
    prs = [p for p in pairs6() if p[0] in kept]
    rows, chk = run_set(m, "conf", prs, len(prs))
    P.write_jsonl(OUT / "confirm.jsonl", rows); P.write_jsonl(OUT / "confirm_checks.jsonl", chk)
    P.write_jsonl(OUT / "confirm_own.jsonl", g)


# ------------------------------------------------------------------ analysis
def tables(rows, own, wd):
    by, ow = {}, {ctx: {} for ctx in CTX}
    for ctx in CTX:
        sel = [r for r in rows if r["wording"] == wd and r["ctx"] == ctx]
        for t in P.trial_scores(sel, key=("cond", "si", "word")):
            by.setdefault((t["si"], t["word"]), {})[(ctx, t["cond"])] = t
        for t in P.trial_scores([r for r in own if r["wording"] == wd and r["ctx"] == ctx], key=("kind", "si", "word")):
            ow[ctx][t["si"]] = t
    return by, ow


def gapdiff(by, ow, c1, c0, reps=2000):
    """(own minus forced-none gap in c1) minus (the same in c0), sentences and words resampled together."""
    keys = [k for k, v in by.items() if (c1, "none") in v and (c0, "none") in v]
    sis, ws = [k[0] for k in keys], [k[1] for k in keys]
    f1 = np.array([by[k][(c1, "none")]["O"] for k in keys]); f0 = np.array([by[k][(c0, "none")]["O"] for k in keys])
    osis = sorted(set(ow[c1]) & set(ow[c0]))
    o1 = np.array([ow[c1][s]["O"] for s in osis]); o0 = np.array([ow[c0][s]["O"] for s in osis])
    point = float((o1.mean() - f1.mean()) - (o0.mean() - f0.mean()))
    rng = np.random.default_rng(P.SEED)
    b = []
    for _ in range(reps):
        cs, cw = P.boot_weights(sis + osis, ws, rng)
        wf = np.array([cs[s] * cw[w] for s, w in zip(sis, ws)], float)
        wo = np.array([cs[s] for s in osis], float)
        if wf.sum() > 0 and wo.sum() > 0:
            b.append(((wo * o1).sum() / wo.sum() - (wf * f1).sum() / wf.sum()) - ((wo * o0).sum() / wo.sum() - (wf * f0).sum() / wf.sum()))
    return {"mean": point, "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5)),
            "own_shift": float(o1.mean() - o0.mean()), "forced_shift": float(f1.mean() - f0.mean()), "n_own": len(osis)}


def sign(d, neg, pos, zero):
    return neg if d["hi"] < 0 else pos if d["lo"] > 0 else zero


def analyse(rows, chk, own):
    rep = {"checks": {k: X.acc(chk, k) for k in ("match", "match_bL")}, "wordings": {}}
    for wd in WORDINGS:
        by, ow = tables(rows, own, wd)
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
                "c": Y.bx(by, lambda v: v[(ctx, "match")]["O"] - v[(ctx, "mismatch")]["O"]),
                "yes_none": Y.bx(by, lambda v: ((v[(ctx, "match")]["Opos"] - v[(ctx, "none")]["Opos"]) -
                                                (v[(ctx, "match")]["Oneg"] - v[(ctx, "none")]["Oneg"])) / 2)}
        N = R["contexts"]["N"]
        gap = N["own"] - N["none"]
        small = min(N["m_none"]["mean"], N["c"]["mean"])
        ok = N["forced_gate"] and N["m_none"]["lo"] > 0 and N["c"]["lo"] > 0 and (rep["checks"]["match"] or 0) >= 0.9
        R["R1"] = {"call": "REPLICATES" if ok else "does not replicate", "gap": gap, "share_of_gap": small / gap,
                   "label": (("GO" if small >= 0.2 * gap else "WEAK") if ok else None) if N["full_gate"] else "no label: full gate failed"}
        dm = lambda c1, c0, cond="match": Y.bx(by, lambda v: v[(c1, cond)]["O"] - v[(c0, cond)]["O"])
        dc = lambda c1, c0: Y.bx(by, lambda v: (v[(c1, "match")]["O"] - v[(c1, "mismatch")]["O"]) - (v[(c0, "match")]["O"] - v[(c0, "mismatch")]["O"]))
        x1 = dm("aL", "N")
        R["X1"] = dict(x1, call=sign(x1, "LOWERS", "RAISES", "no effect"), none_shift=dm("aL", "N", "none"), aP=dm("aP", "N"))
        s1, s2 = dm("aP", "N"), dm("aL", "aP")
        R["X2"] = {"N_to_P": s1, "P_to_L": s2, "call": "GRADED" if s1["hi"] < 0 and s2["hi"] < 0 else "not graded"}
        x3 = dc("aL", "N")
        R["X3"] = dict(x3, call=sign(x3, "BLUNTS", "SHARPENS", "ADDS"), aP=dc("aP", "N"))
        x4 = gapdiff(by, ow, "aL", "N")
        R["X4"] = dict(x4, call=sign(x4, "INVERTED", "SELECTIVE", "BLANKET"), aP=gapdiff(by, ow, "aP", "N"))
        b1, b3, b4 = dm("bL", "N"), dc("bL", "N"), gapdiff(by, ow, "bL", "N")
        R["X5"] = {"match_shift": dict(b1, call=sign(b1, "LOWERS", "RAISES", "no effect")),
                   "interaction": dict(b3, call=sign(b3, "BLUNTS", "SHARPENS", "ADDS")),
                   "selectivity": dict(b4, call=sign(b4, "INVERTED", "SELECTIVE", "BLANKET")),
                   "before_minus_after_match": dm("bL", "aL"), "bP": {"match_shift": dm("bP", "N"), "interaction": dc("bP", "N")}}
        R["coherent"] = {ctx: bool(R["contexts"][ctx]["mass_frac"] >= 0.9) for ctx in CTX}
        rep["wordings"][wd] = R
    return rep


def show(rep):
    f = lambda d: "%.2f (%.2f to %.2f)" % (d["mean"], d["lo"], d["hi"]) if "mean" in d else "n/a"
    print("CHECKS", rep["checks"])
    for wd, R in rep["wordings"].items():
        print(f"=== WORDING {wd}" + (" (primary)" if wd == PRIMARY else ""))
        for ctx, c in R["contexts"].items():
            print(f"  {ctx}: gates forced {c['forced_gate']} full {c['full_gate']} auc {c['auc']:.3f} | own {c['own']:.2f} "
                  f"(above 0: {c['own_above0']:.2f}, n {c['n_own']}) | forced none {c['none']:.2f} match {c['match']:.2f} far {c['far']:.2f} "
                  f"| match-none {f(c['m_none'])} match-far {f(c['c'])} | yes {f(c['yes_none'])} | above0 {c['above0']} | mass {c['mass_frac']:.2f}")
        print("  R1", json.dumps(R["R1"]))
        print("  X1", R["X1"]["call"], f(R["X1"]), "| none shift", f(R["X1"]["none_shift"]), "| after-P", f(R["X1"]["aP"]))
        print("  X2", R["X2"]["call"], f(R["X2"]["N_to_P"]), f(R["X2"]["P_to_L"]))
        print("  X3", R["X3"]["call"], f(R["X3"]), "| after-P", f(R["X3"]["aP"]))
        print("  X4", R["X4"]["call"], f(R["X4"]), "own shift %.2f forced shift %.2f" % (R["X4"]["own_shift"], R["X4"]["forced_shift"]),
              "| after-P", f(R["X4"]["aP"]))
        x5 = R["X5"]
        print("  X5 match", x5["match_shift"]["call"], f(x5["match_shift"]), "| interaction", x5["interaction"]["call"], f(x5["interaction"]),
              "| selectivity", x5["selectivity"]["call"], f(x5["selectivity"]),
              "own shift %.2f forced shift %.2f" % (x5["selectivity"]["own_shift"], x5["selectivity"]["forced_shift"]),
              "| before minus after", f(x5["before_minus_after_match"]), "| before-P", f(x5["bP"]["match_shift"]), f(x5["bP"]["interaction"]))


def phase_devreport():
    rows, chk, own = P.read_jsonl(OUT / "dev.jsonl"), P.read_jsonl(OUT / "dev_checks.jsonl"), P.read_jsonl(OUT / "dev_own.jsonl")
    old = {(r["si"], r["word"], r["wording"], r["cond"], r["pol"]): r for r in P.read_jsonl(Y.OUT / "confirm.jsonl")
           if r["layer"] in (None, "sent") and r["cond"] in ("none", "match", "mismatch")}
    reg = max(max(abs(r["pyes"] - o["pyes"]), abs(r["pno"] - o["pno"]), abs(r["lpfull"] - o["lpfull"]))
              for r in rows if r["ctx"] == "N" for o in [old[(r["si"], r["word"], r["wording"], r["cond"], r["pol"])]])
    rep = analyse(rows, chk, own)
    rep["regression_maxdiff"] = reg
    json.dump(rep, open(OUT / "dev_report.json", "w"), indent=1)
    print("REGRESSION max abs difference from 16 Nov in context N (both wordings):", reg)
    show(rep)


def phase_report():
    rows, chk, own = P.read_jsonl(OUT / "confirm.jsonl"), P.read_jsonl(OUT / "confirm_checks.jsonl"), P.read_jsonl(OUT / "confirm_own.jsonl")
    rep = analyse(rows, chk, own)
    json.dump(rep, open(OUT / "report.json", "w"), indent=1)
    show(rep)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print("PREREG6 sha256", hashlib.sha256(open(HERE / "PREREG6.md", "rb").read()).hexdigest(), flush=True)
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

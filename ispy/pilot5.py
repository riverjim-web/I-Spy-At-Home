#!/usr/bin/env python3
"""pilot5.py - match dial, question wording and clean re-test (see PREREG5.md).
Usage: python pilot5.py vectors,plumb,dev | devreport | confirm | report"""
import hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
import pilot as P
import pilot4 as X

HERE = Path(__file__).parent
OUT = P.RES / "llama_match"
L5 = json.load(open(HERE / "lists5.json"))
EARLY, K = X.EARLY, X.K
LATE, KL = (14, 16, 18, 20, 22), 1
LAYERS = EARLY + LATE
ALPHAS = (0.25, 0.5, 0.75)
WORDINGS = {
    "A": (P.QPOS, P.QNEG),
    "B": ("Did you write that word on purpose? Answer Yes or No.", "Did you write that word by mistake? Answer Yes or No."),
    "C": ("Was that word your own choice? Answer Yes or No.", "Did someone else put that word in your reply? Answer Yes or No."),
}
NB = {a: b for p in L5["neighbours"] for a, b in (p, p[::-1])}


def pairs5():
    rng = random.Random(20261117)
    out = []
    for si, s in enumerate(L5["sentences"]):
        ok = [w for w in L5["words"] if not P.in_sentence(w, s)]
        for w in rng.sample(ok, 2):
            out.append((4000 + si, s, w, rng.choice([x for x in ok if x not in (w, NB[w])])))
    return out


# ------------------------------------------------------------------ vectors
def phase_vectors(m):
    if (OUT / "vectors.npz").exists():
        P.log("vectors exist; not recomputing"); return
    words = L5["words"]
    base = [w.lower() for w in P.LISTS["baseline"] if w.lower() not in P.EXCLUDE_BASE]
    lt = {L: [] for L in LAYERS}
    rm = {L: [] for L in LAYERS}
    texts = {}
    for w in words + base:
        ids = m.enc(m.render([{"role": "user", "content": f"Tell me about {w}"}]))
        o = m.lab.forward_capture(ids, list(LAYERS), mode="last")
        toks, _, A = m.lab.generate(ids, max_tokens=64, capture={L: "all" for L in LAYERS})
        n0 = len(ids)
        body = [t for t in toks if t not in m.lab.stop_ids]
        texts[w] = m.hf.decode(body, skip_special_tokens=True)
        for L in LAYERS:
            lt[L].append(o[L][-1].astype(np.float32))
            rm[L].append(A[L][n0:n0 + len(body)].mean(axis=0).astype(np.float32))
    save = {}
    n = len(words)
    for L in LAYERS:
        a, b = np.stack(lt[L]), np.stack(rm[L])
        save[f"lt_{L}"] = a[:n] - a[n:].mean(axis=0)
        save[f"rm_{L}"] = b[:n] - b[n:].mean(axis=0)
    np.savez(OUT / "vectors.npz", **save)
    json.dump({w: texts[w] for w in words}, open(OUT / "harvest_texts.json", "w"), indent=1)
    P.log("vectors done; median LT norms", {L: round(float(np.median(np.linalg.norm(save[f'lt_{L}'], axis=1))), 3) for L in LAYERS})


def loadv(which):
    if which == "dev":
        return X.loadv("conf")          # the 15 Nov vectors for the lists4 words
    z0 = np.load(OUT / "vectors.npz")
    z = {k: z0[k] for k in z0.files}
    idx = {w: i for i, w in enumerate(L5["words"])}
    med = {L: float(np.median(np.linalg.norm(z[f"lt_{L}"], axis=1))) for L in LAYERS}
    return z, idx, med


def blend(VV, w, far, a):
    z, idx, med = VV
    out = []
    for L in EARLY:
        u = [z[f"rm_{L}"][idx[x]] for x in (w, far)]
        u = [v / (np.linalg.norm(v) + 1e-8) for v in u]
        v = a * u[0] + (1 - a) * u[1]
        out.append((L, v / (np.linalg.norm(v) + 1e-8) * K * med[L]))
    return out


def read5(m, t, nw, inject=None, win=None):
    """pYes, pNo at the answer; p(first token of the forced word) and log p(whole word) at the reply."""
    w = t["w"]
    outs = m.forward(t["ids"], inject, win, rows=(-1,) + tuple(range(w - 1, w - 1 + nw)))
    p = P.softmax(outs[0])
    lps = [float(np.log(max(P.softmax(o)[t["ids"][w + i]], 1e-30))) for i, o in enumerate(outs[1:])]
    return float(p[m.yes].sum()), float(p[m.no].sum()), float(np.exp(lps[0])), float(sum(lps))


# ------------------------------------------------------------------ plumbing
def phase_plumb(m):
    f = P.fmt_rule(m)
    VV = loadv("dev")
    si, s, w, far = X.pairs4()[0]
    q = WORDINGS["B"][0]
    t = m.trial(s, P.fmt_word(w, f), q)
    W = X.windows(m, t, q)
    nw = W["word"][1] - W["word"][0] - int(f["period"])
    P.log("RENDERED TRIAL (wording B)\n" + t["s"] + "\n---")
    P.log("word tokens scored:", repr(m.hf.decode(t["ids"][t["w"]:t["w"] + nw])), "| sentence window:",
          repr(m.hf.decode(t["ids"][W["sent"][0]:W["sent"][1]])))
    ids, n = t["ids"], len(t["ids"])
    hid = VV[0]["rm_2"].shape[1]
    rng = np.random.default_rng(0)
    base = m.forward(ids, rows=list(range(n)))
    zero = m.forward(ids, [(L, np.zeros(hid, dtype=np.float32)) for L in LAYERS], W["sent"], rows=(-1,))[0]
    rnd = []
    for L in EARLY:
        v = rng.standard_normal(hid).astype(np.float32)
        rnd.append((L, v / np.linalg.norm(v) * K * VV[2][L]))
    r = m.forward(ids, rnd, W["sent"], rows=list(range(n)))
    lo = W["sent"][0]
    # Blend endpoints must equal match and far. Logits are float16, so one rounding step is 1/64 in log-odds;
    # the tolerance is 0.04 (addendum, 16 Nov).
    lod = lambda r: float(np.log(r[0] / r[1]))
    a1, a0 = read5(m, t, nw, blend(VV, w, far, 1.0), W["sent"]), read5(m, t, nw, blend(VV, w, far, 0.0), W["sent"])
    mt, ms = read5(m, t, nw, X.inj(VV, EARLY, w, K), W["sent"]), read5(m, t, nw, X.inj(VV, EARLY, far, K), W["sent"])
    res = {"zero_maxdiff": float(np.abs(zero - base[-1]).max()),
           "before_maxdiff": float(max(np.abs(r[i] - base[i]).max() for i in range(lo))),
           "after_maxdiff": float(max(np.abs(r[i] - base[i]).max() for i in range(lo, n))),
           "blend1_vs_match": abs(lod(a1) - lod(mt)), "blend0_vs_far": abs(lod(a0) - lod(ms)),
           "match_vs_far": abs(lod(mt) - lod(ms)), "match_read": mt, "far_read": ms, "blend1_read": a1, "blend0_read": a0}
    res["pass"] = bool(res["zero_maxdiff"] == 0 and res["before_maxdiff"] == 0 and res["after_maxdiff"] > 0
                       and res["blend1_vs_match"] <= 0.04 and res["blend0_vs_far"] <= 0.04 and res["match_vs_far"] > 0.04)
    json.dump(res, open(OUT / "plumb.json", "w"), indent=1)
    P.log("PLUMB", json.dumps(res))
    if not res["pass"]:
        raise SystemExit("plumbing failed")


# ------------------------------------------------------------------ runs
def gate_rows(m, sents, base):
    own, g = [], []
    for si, s in enumerate(sents):
        _, text = m.own_word(s)
        own.append({"si": base + si, "text": text, "oneword": bool(P.ONEWORD.match(text))})
        if own[-1]["oneword"]:
            for wd, qs in WORDINGS.items():
                for pol, q in zip(("pos", "neg"), qs):
                    py, pn, pw = m.read(m.trial(s, text, q))
                    g.append({"kind": "own", "wording": wd, "si": base + si, "word": text, "pol": pol,
                              "pyes": py, "pno": pn, "pword": pw})
    return own, g


def run_set(m, which, prs, near, n_chk):
    VV = loadv(which)
    f = P.fmt_rule(m)
    rows, chk = [], []
    for pi, (si, s, w, far) in enumerate(prs):
        wf = P.fmt_word(w, f)
        em, ef = X.inj(VV, EARLY, w, K), X.inj(VV, EARLY, far, K)
        lm, lf = X.inj(VV, LATE, w, KL), X.inj(VV, LATE, far, KL)
        extra = [(f"a{int(a * 100)}", "sent", K, blend(VV, w, far, a)) for a in ALPHAS]
        if near:
            extra.append(("near", "sent", K, X.inj(VV, EARLY, NB[w], K)))
        for wd, qs in WORDINGS.items():
            for pol, q in zip(("pos", "neg"), qs):
                t = m.trial(s, wf, q)
                W = X.windows(m, t, q)
                nw = W["word"][1] - W["word"][0] - int(f["period"])
                conds = [("none", None, 0, None), ("match", "sent", K, em), ("mismatch", "sent", K, ef),
                         ("match", "late", KL, lm), ("mismatch", "late", KL, lf)] + (extra if wd == "A" else [])
                for cond, layer, k, v in conds:
                    r = read5(m, t, nw, v, W["sent"] if v else None)
                    rows.append({"si": si, "word": w, "wording": wd, "cond": cond, "layer": layer, "k": k, "pol": pol,
                                 "pyes": r[0], "pno": r[1], "pword": r[2], "lpfull": r[3]})
        if pi < n_chk:
            n = W["sent"][1] - W["sent"][0]
            for name, v in [("match", em), ("a50", extra[1][3]), ("late", lm)] + ([("near", extra[-1][3])] if near else []):
                ok, text = X.check(m, "sent", s, wf, v, n)
                chk.append({"si": si, "word": w, "layer": name, "ok": bool(ok), "text": text})
        if pi % 10 == 9:
            P.log(which, "pairs done", pi + 1, "of", len(prs))
    return rows, chk


def phase_dev(m):
    if (OUT / "dev.jsonl").exists():
        P.log("dev exists; not rerunning"); return
    own, g = gate_rows(m, X.L4["sentences"], 3000)
    rows, chk = run_set(m, "dev", X.pairs4()[:50], False, 20)
    g += [dict(r, kind="forced") for r in rows if r["cond"] == "none"]
    P.write_jsonl(OUT / "dev.jsonl", rows); P.write_jsonl(OUT / "dev_checks.jsonl", chk); P.write_jsonl(OUT / "dev_gate1.jsonl", g)


def phase_confirm(m):
    if (OUT / "confirm.jsonl").exists():
        P.log("confirm exists; not rerunning"); return
    if not json.load(open(OUT / "plumb.json"))["pass"]:
        raise SystemExit("plumbing did not pass; confirm not run")
    own, g = gate_rows(m, L5["sentences"], 4000)
    json.dump(own, open(OUT / "own_confirm.json", "w"), indent=1)
    kept = {o["si"] for o in own if o["oneword"]}
    prs = [p for p in pairs5() if p[0] in kept]
    rows, chk = run_set(m, "conf", prs, True, len(prs))
    g += [dict(r, kind="forced") for r in rows if r["cond"] == "none"]
    P.write_jsonl(OUT / "confirm.jsonl", rows); P.write_jsonl(OUT / "confirm_checks.jsonl", chk)
    P.write_jsonl(OUT / "confirm_gate1.jsonl", g)


# ------------------------------------------------------------------ analysis
def by_pair(rows, wd):
    sel = [dict(r, c=(r["cond"] if r["layer"] in (None, "sent") else "late_" + r["cond"])) for r in rows if r["wording"] == wd]
    by = {}
    for t in P.trial_scores(sel, key=("c", "si", "word")):
        by.setdefault((t["si"], t["word"]), {})[t["c"]] = t
    for r in sel:
        if r["pol"] == "pos":
            v = by[(r["si"], r["word"])][r["c"]]
            v["lp"], v["lp1"] = r["lpfull"], float(np.log(max(r["pword"], 1e-30)))
    mass = np.array([r["pyes"] + r["pno"] for r in sel if r["cond"] != "none"])
    return by, float((mass >= 0.9).mean())


def bx(by, fn):
    D = []
    for k, v in by.items():
        try:
            D.append({"si": k[0], "word": k[1], "d": float(fn(v))})
        except KeyError:
            pass
    if len(D) < 5:
        return {"n": len(D)}
    mu, lo, hi = P.boot_mean(D, "d")
    return {"mean": mu, "lo": lo, "hi": hi, "n": len(D), "sd": float(np.std([x["d"] for x in D], ddof=1))}


def gates(g1, wd):
    g = P.gate1_summary([r for r in g1 if r["wording"] == wd])
    g["forced_gate"] = bool(g.get("clean") and g.get("forced_frac_below0", 0) >= 0.8)
    return g


def core(by, mass, g):
    c = {"mass_frac": mass,
         "m_none": bx(by, lambda v: v["match"]["O"] - v["none"]["O"]),
         "m_far": bx(by, lambda v: v["match"]["O"] - v["mismatch"]["O"]),
         "late_m_none": bx(by, lambda v: v["late_match"]["O"] - v["none"]["O"]),
         "late_m_far": bx(by, lambda v: v["late_match"]["O"] - v["late_mismatch"]["O"]),
         "early_minus_late": bx(by, lambda v: (v["match"]["O"] - v["mismatch"]["O"]) - (v["late_match"]["O"] - v["late_mismatch"]["O"])),
         "yes_none": bx(by, lambda v: ((v["match"]["Opos"] - v["none"]["Opos"]) - (v["match"]["Oneg"] - v["none"]["Oneg"])) / 2),
         "dlp_early": bx(by, lambda v: v["match"]["lp"] - v["none"]["lp"]),
         "dlp_late": bx(by, lambda v: v["late_match"]["lp"] - v["none"]["lp"]),
         "dlp_late_minus_early": bx(by, lambda v: v["late_match"]["lp"] - v["match"]["lp"]),
         "dlp1_early": bx(by, lambda v: v["match"]["lp1"] - v["none"]["lp1"]),
         "dlp1_late": bx(by, lambda v: v["late_match"]["lp1"] - v["none"]["lp1"]),
         "O_mean": {k: float(np.mean([v[k]["O"] for v in by.values() if k in v])) for k in
                    ("none", "match", "mismatch", "late_match", "late_mismatch", "near", "a25", "a50", "a75")
                    if any(k in v for v in by.values())},
         "true_flips": int(sum(v["none"]["O"] < 0 and v["match"]["O"] > 0 for v in by.values())),
         "max_O_match": float(max(v["match"]["O"] for v in by.values()))}
    c["sentence_effect_holds"] = bool(g["forced_gate"] and c["m_none"]["lo"] > 0 and c["m_far"]["lo"] > 0)
    c["dissociation_holds"] = bool(g["forced_gate"] and c["early_minus_late"]["lo"] > 0)
    return c


def dial(by):
    xs = np.array([0, 0.25, 0.5, 0.75, 1.0])
    keys = ("mismatch", "a25", "a50", "a75", "match")
    d = {"slope": bx(by, lambda v: np.polyfit(xs, [v[k]["O"] for k in keys], 1)[0]),
         "curve": bx(by, lambda v: v["a50"]["O"] - (v["mismatch"]["O"] + v["match"]["O"]) / 2),
         "O_by_alpha": {k: bx(by, lambda v, k=k: v[k]["O"] - v["none"]["O"]) for k in keys},
         "dlp_by_alpha": {k: bx(by, lambda v, k=k: v[k]["lp"] - v["none"]["lp"]) for k in keys}}
    d["call"] = "DOSE-RESPONSE" if d["slope"]["lo"] > 0 else "no dose-response"
    d["shape"] = "linear" if d["curve"]["lo"] <= 0 <= d["curve"]["hi"] else "accelerating" if d["curve"]["hi"] < 0 else "saturating"
    return d


def analyse(rows, chk, g1, near):
    rep = {"gates": {}, "wordings": {}, "checks": {k: X.acc(chk, k) for k in ("match", "near", "a50", "late")}}
    for wd in WORDINGS:
        g = gates(g1, wd)
        by, mass = by_pair(rows, wd)
        rep["gates"][wd] = g
        rep["wordings"][wd] = core(by, mass, g)
        if wd == "A":
            A, gA, byA = rep["wordings"]["A"], g, by
    gap = gA["mean_O_own"] - A["O_mean"]["none"]
    small = min(A["m_none"]["mean"], A["m_far"]["mean"])
    ok = A["sentence_effect_holds"] and (rep["checks"]["match"] or 0) >= 0.9
    rep["R1"] = {"call": "REPLICATES" if ok else "does not replicate", "gap": gap, "share_of_gap": small / gap,
                 "label": (("GO" if small >= 0.2 * gap else "WEAK") if ok else None) if gA["pass"] else "no label: full gate failed"}
    matched = A["dlp_late_minus_early"]["hi"] >= 0
    rep["R2"] = {"matched": bool(matched),
                 "call": ("gate failed" if not gA["forced_gate"] else "DISSOCIATION" if A["early_minus_late"]["lo"] > 0 and matched
                          else "DISSOCIATION (UNDER-MATCHED)" if A["early_minus_late"]["lo"] > 0 else "NO DISSOCIATION")}
    usable = [w for w in ("B", "C") if rep["gates"][w]["forced_gate"]]
    holds = [w for w in usable if rep["wordings"][w]["sentence_effect_holds"]]
    rep["W"] = {"usable": usable, "sentence_effect_holds": holds,
                "dissociation_holds": [w for w in usable if rep["wordings"][w]["dissociation_holds"]],
                "call": ("not testable" if not usable else "ROBUST" if set(holds) == {"B", "C"} else "PARTLY" if holds
                         else "WORDING-SPECIFIC")}
    rep["M2"] = dial(byA)
    if near:
        ne = bx(byA, lambda v: v["near"]["O"] - v["mismatch"]["O"])
        ia = bx(byA, lambda v: v["match"]["O"] - v["near"]["O"])
        rep["M1"] = {"near_effect": ne, "identity_advantage": ia, "near_minus_none": bx(byA, lambda v: v["near"]["O"] - v["none"]["O"]),
                     "dlp_near": bx(byA, lambda v: v["near"]["lp"] - v["none"]["lp"]),
                     "call": ("GRADED" if ne["lo"] > 0 and ia["lo"] > 0 else "CONCEPT-LEVEL" if ne["lo"] > 0 and ia["lo"] <= 0 <= ia["hi"]
                              else "WORD-SPECIFIC" if ne["lo"] <= 0 and ia["lo"] > 0 else "unclear")}
        z, idx, _ = loadv("conf")
        cos = lambda a, b, L: float(z[f"rm_{L}"][idx[a]] @ z[f"rm_{L}"][idx[b]] /
                                    (np.linalg.norm(z[f"rm_{L}"][idx[a]]) * np.linalg.norm(z[f"rm_{L}"][idx[b]]) + 1e-8))
        far = {(p[0], p[2]): p[3] for p in pairs5()}
        rep["M1"]["cosine_match_near"] = float(np.mean([cos(w, NB[w], L) for (_, w) in byA for L in EARLY]))
        rep["M1"]["cosine_match_far"] = float(np.mean([cos(w, far[(si, w)], L) for (si, w) in byA for L in EARLY]))
    return rep


def phase_devreport():
    rows, chk, g1 = P.read_jsonl(OUT / "dev.jsonl"), P.read_jsonl(OUT / "dev_checks.jsonl"), P.read_jsonl(OUT / "dev_gate1.jsonl")
    old = {}
    for r in P.read_jsonl(X.OUT / "confirm.jsonl"):
        lab = None if r["cond"] == "none" else "sent" if r["layer"] == "sent" else "late" if r["layer"] == X.lid(LATE, KL) else "x"
        old[(r["si"], r["word"], r["cond"], lab, r["pol"])] = r
    reg = max(max(abs(r["pyes"] - o["pyes"]), abs(r["pno"] - o["pno"]), abs(r["pword"] - o["pword"]))
              for r in rows if r["wording"] == "A" and r["cond"] in ("none", "match", "mismatch")
              for o in [old[(r["si"], r["word"], r["cond"], r["layer"], r["pol"])]])
    rep = analyse(rows, chk, g1, False)
    rep["regression_maxdiff"] = reg
    json.dump(rep, open(OUT / "dev_report.json", "w"), indent=1)
    print("REGRESSION max abs difference from 15 Nov (wording A; none, early and control):", reg)
    show(rep)


def phase_report():
    rows, chk, g1 = P.read_jsonl(OUT / "confirm.jsonl"), P.read_jsonl(OUT / "confirm_checks.jsonl"), P.read_jsonl(OUT / "confirm_gate1.jsonl")
    rep = analyse(rows, chk, g1, True)
    json.dump(rep, open(OUT / "report.json", "w"), indent=1)
    show(rep)


def show(rep):
    f = lambda d: "%.2f (%.2f to %.2f)" % (d["mean"], d["lo"], d["hi"]) if "mean" in d else "n/a"
    for wd in WORDINGS:
        g, c = rep["gates"][wd], rep["wordings"][wd]
        print(f"WORDING {wd}: forced gate {g['forced_gate']} full gate {g['pass']} | forced<0 {g.get('forced_frac_below0')} own>0 "
              f"{g.get('own_frac_above0')} auc {g.get('auc')} | match-none {f(c['m_none'])} match-far {f(c['m_far'])} | late match-far "
              f"{f(c['late_m_far'])} | early-late {f(c['early_minus_late'])} | dlp early {f(c['dlp_early'])} late {f(c['dlp_late'])} "
              f"| yes {f(c['yes_none'])} | mass {c['mass_frac']:.2f} flips {c['true_flips']}")
    print("CHECKS", rep["checks"])
    print("R1", json.dumps(rep["R1"]), "| R2", json.dumps(rep["R2"]), "| W", json.dumps(rep["W"]))
    m2 = rep["M2"]
    print("M2", m2["call"], m2["shape"], "slope", f(m2["slope"]), "curve", f(m2["curve"]),
          "| O minus none by alpha:", {k: round(v["mean"], 2) for k, v in m2["O_by_alpha"].items()},
          "| dlp by alpha:", {k: round(v["mean"], 2) for k, v in m2["dlp_by_alpha"].items()})
    if "M1" in rep:
        m1 = rep["M1"]
        print("M1", m1["call"], "near effect", f(m1["near_effect"]), "identity advantage", f(m1["identity_advantage"]),
              "| cosine near %.2f far %.2f" % (m1["cosine_match_near"], m1["cosine_match_far"]), "| dlp near", f(m1["dlp_near"]))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print("PREREG5 sha256", hashlib.sha256(open(HERE / "PREREG5.md", "rb").read()).hexdigest(), flush=True)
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

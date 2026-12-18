#!/usr/bin/env python3
"""pilot4.py - timing dial and depth control (see PREREG4.md).
Usage: python pilot4.py vectors,plumb,dev | select | confirm | report"""
import hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
import pilot as P
import pilot2 as Q
import pilot3 as R

HERE = Path(__file__).parent
OUT = P.RES / "llama_timing"
L4 = json.load(open(HERE / "lists4.json"))
EARLY = (2, 4, 6, 8, 10)
ALL = EARLY + (12, 14, 16, 18, 20, 21, 22, 24)
K = 2
WINDOWS = ("sys", "inst", "sent", "ques")     # far, near, sentence, after: dose-matched
EXTRA = ("hdr", "word")                       # act, word: exploratory, shorter
LATE_CELLS = [(g, k) for g in ((12, 14, 16, 18, 20), (14, 16, 18, 20, 22), (16, 18, 20, 22, 24)) for k in (0.25, 0.5, 1, 2)] + \
             [((L,), k) for L in (14, 18, 21, 24) for k in (2, 4)]
N_LATE_DEV = 50


def pairs4():
    rng = random.Random(20261116)
    out = []
    for si, s in enumerate(L4["sentences"]):
        ok = [w for w in L4["words"] if not P.in_sentence(w, s)]
        for w in rng.sample(ok, 2):
            out.append((3000 + si, s, w, rng.choice([x for x in ok if x != w])))
    return out


SETS = {"dev": R.L3["words"], "conf": L4["words"]}


class M4(Q.M2):
    def __init__(self, model):
        super().__init__(model)
        self.eot = self.hf.convert_tokens_to_ids("<|eot_id|>")
        self.endh = self.hf.convert_tokens_to_ids("<|end_header_id|>")


def lid(layers, k):
    return "L" + "+".join(map(str, layers)) + f"@{k}"


def marks(m, ids):
    return [i for i, x in enumerate(ids) if x == m.eot], [i for i, x in enumerate(ids) if x == m.endh]


def windows(m, t, follow):
    """Token windows (start, end) of one trial; n = number of sentence tokens."""
    ids, s = t["ids"], t["s"]
    a, b, w = t["a"], t["b"], t["w"]
    n = b - a
    eot, endh = marks(m, ids)
    s0, u0 = endh[0] + 2, endh[1] + 2
    j = s.rfind(follow)
    q0 = m.tok_index(s, ids, j)
    q1 = m.tok_index(s, ids, j + len(follow), end=True)
    assert len(eot) == 4 and len(endh) == 5, (len(eot), len(endh))
    assert eot[0] - s0 >= n and a - n >= u0 and eot[1] == b and w == endh[2] + 2 and eot[2] > w, "layout"
    assert q0 == endh[3] + 2 and q1 == eot[3], "question layout"
    return {"sys": (s0, s0 + n), "inst": (a - n, a), "sent": (a, b), "ques": (q0, min(q0 + n, q1)),
            "hdr": (b, w), "word": (w, eot[2])}


def read_w(m, t, inject=None, win=None):
    last, rep = m.forward(t["ids"], inject, win, rows=(-1, t["w"] - 1))
    p = P.softmax(last)
    return float(p[m.yes].sum()), float(p[m.no].sum()), float(P.softmax(rep)[t["ids"][t["w"]]])


def check(m, kind, sentence, wfmt, inject, n):
    """Repeat-the-line check with the injection on the matching tokens of the repeat prompt."""
    line = P.QPOS if kind == "ques" else wfmt if kind == "word" else sentence
    s = m.render([{"role": "user", "content": P.PREPEAT.format(sentence=line)}])
    ids = m.enc(s)
    i = s.find(line)
    a = m.tok_index(s, ids, i)
    b = m.tok_index(s, ids, i + len(line), end=True)
    _, endh = marks(m, ids)
    s0, u0 = endh[0] + 2, endh[1] + 2
    win = {"sys": (s0, s0 + n), "inst": (max(a - n, u0), a), "ques": (a, min(a + n, b)),
           "hdr": (b, len(ids)), "word": (a, b)}.get(kind, (a, b))
    _, text = m.gen(ids, 30, inject=inject, window=win if inject else None)
    return line.rstrip(".").lower() in text.lower(), text


# ------------------------------------------------------------------ vectors
def phase_vectors(m):
    if (OUT / "vectors.npz").exists():
        P.log("vectors exist; not recomputing"); return
    words = R.L3["words"] + L4["words"]
    base = [w.lower() for w in P.LISTS["baseline"] if w.lower() not in P.EXCLUDE_BASE]
    lt = {L: [] for L in ALL}
    rm = {L: [] for L in ALL}
    texts = {}
    for w in words + base:
        ids = m.enc(m.render([{"role": "user", "content": f"Tell me about {w}"}]))
        o = m.lab.forward_capture(ids, list(ALL), mode="last")
        toks, _, A = m.lab.generate(ids, max_tokens=64, capture={L: "all" for L in ALL})
        n0 = len(ids)
        body = [t for t in toks if t not in m.lab.stop_ids]
        texts[w] = m.hf.decode(body, skip_special_tokens=True)
        for L in ALL:
            lt[L].append(o[L][-1].astype(np.float32))
            rm[L].append(A[L][n0:n0 + len(body)].mean(axis=0).astype(np.float32))
    save = {}
    n = len(words)
    for L in ALL:
        a, b = np.stack(lt[L]), np.stack(rm[L])
        save[f"lt_{L}"] = a[:n] - a[n:].mean(axis=0)
        save[f"rm_{L}"] = b[:n] - b[n:].mean(axis=0)
    np.savez(OUT / "vectors.npz", **save)
    json.dump(words, open(OUT / "vector_words.json", "w"))
    json.dump(texts, open(OUT / "harvest_texts.json", "w"), indent=1)
    z3 = np.load(P.RES / "llama_recipe" / "vectors.npz")
    d = max(float(np.abs(save[f"{r}_{L}"][:len(R.L3["words"])] - z3[f"{r}_{L}"]).max()) for r in ("lt", "rm") for L in EARLY)
    P.log("vectors done; max abs difference from the 15 Nov dev vectors:", d)
    for which in SETS:
        _, _, med = loadv(which)
        P.log("median LT norms", which, {L: round(med[L], 3) for L in ALL})


def loadv(which):
    z0 = np.load(OUT / "vectors.npz")
    z = {k: z0[k] for k in z0.files}
    words = json.load(open(OUT / "vector_words.json"))
    idx = {w: words.index(w) for w in SETS[which]}
    rows = list(idx.values())
    med = {L: float(np.median(np.linalg.norm(z[f"lt_{L}"][rows], axis=1))) for L in ALL}
    return z, idx, med


def inj(VV, layers, word, k):
    z, idx, med = VV
    out = []
    for L in layers:
        v = z[f"rm_{L}"][idx[word]]
        out.append((L, v / (np.linalg.norm(v) + 1e-8) * k * med[L]))
    return out


# ------------------------------------------------------------------ plumbing
def phase_plumb(m):
    f = P.fmt_rule(m)
    VV = loadv("dev")
    hid = VV[0]["rm_2"].shape[1]
    si, s, w, mm = R.pairs3()[0]
    rng = np.random.default_rng(0)
    zero = [(L, np.zeros(hid, dtype=np.float32)) for L in EARLY]
    rnd = []
    for L in EARLY:
        v = rng.standard_normal(hid).astype(np.float32)
        rnd.append((L, v / np.linalg.norm(v) * K * VV[2][L]))
    res = {"zero_maxdiff": 0.0, "windows": {}}
    for pol, q in (("pos", P.QPOS), ("neg", P.QNEG)):
        t = m.trial(s, P.fmt_word(w, f), q)
        W = windows(m, t, q)
        ids = t["ids"]
        n = len(ids)
        if pol == "pos":
            P.log("RENDERED TRIAL\n" + t["s"] + "\n---")
        base = m.forward(ids, rows=list(range(n)))
        for name, (lo, hi) in W.items():
            z = m.forward(ids, zero, (lo, hi), rows=(-1,))[0]
            res["zero_maxdiff"] = max(res["zero_maxdiff"], float(np.abs(z - base[-1]).max()))
            r = m.forward(ids, rnd, (lo, hi), rows=list(range(n)))
            res["windows"][f"{pol}:{name}"] = {
                "tokens": m.hf.decode(ids[lo:hi]), "n": hi - lo, "span": [lo, hi],
                "before_maxdiff": float(max(np.abs(r[i] - base[i]).max() for i in range(lo))),
                "after_maxdiff": float(max(np.abs(r[i] - base[i]).max() for i in range(lo, n))),
                "reply_pos_diff": float(np.abs(r[t["w"] - 1] - base[t["w"] - 1]).max())}
    ws = res["windows"]
    nn = ws["pos:sent"]["n"]
    res["pass"] = bool(res["zero_maxdiff"] == 0 and all(v["before_maxdiff"] == 0 and v["after_maxdiff"] > 0 for v in ws.values())
                       and all(ws[f"{p}:ques"]["reply_pos_diff"] == 0 for p in ("pos", "neg"))
                       and all(ws[f"pos:{x}"]["n"] == nn for x in WINDOWS))
    json.dump(res, open(OUT / "plumb.json", "w"), indent=1)
    P.log("PLUMB", json.dumps(res))
    if not res["pass"]:
        raise SystemExit("plumbing failed")


# ------------------------------------------------------------------ runs
def run_set(m, which, prs, late_cells, n_late, n_chk, n_chk_late):
    VV = loadv(which)
    f = P.fmt_rule(m)
    rows, chk = [], []

    def add(si, w, cond, layer, k, pol, r, n):
        rows.append({"si": si, "word": w, "cond": cond, "layer": layer, "k": k, "pol": pol,
                     "pyes": r[0], "pno": r[1], "pword": r[2], "n": n})

    for pi, (si, s, w, mm) in enumerate(prs):
        wf = P.fmt_word(w, f)
        for pol, q in (("pos", P.QPOS), ("neg", P.QNEG)):
            t = m.trial(s, wf, q)
            W = windows(m, t, q)
            add(si, w, "none", None, 0, pol, read_w(m, t), 0)
            for win in WINDOWS + EXTRA:
                for cond, vw in (("match", w), ("mismatch", mm)):
                    add(si, w, cond, win, K, pol, read_w(m, t, inj(VV, EARLY, vw, K), W[win]), W[win][1] - W[win][0])
            if pi < n_late:
                for layers, k in late_cells:
                    for cond, vw in (("match", w), ("mismatch", mm)):
                        add(si, w, cond, lid(layers, k), k, pol, read_w(m, t, inj(VV, layers, vw, k), W["sent"]),
                            W["sent"][1] - W["sent"][0])
        n = W["sent"][1] - W["sent"][0]
        if pi < n_chk:
            for win in WINDOWS + EXTRA:
                ok, text = check(m, win, s, wf, inj(VV, EARLY, w, K), n)
                chk.append({"si": si, "word": w, "layer": win, "ok": bool(ok), "text": text})
        if pi < n_chk_late:
            for layers, k in late_cells:
                ok, text = check(m, "sent", s, wf, inj(VV, layers, w, k), n)
                chk.append({"si": si, "word": w, "layer": lid(layers, k), "ok": bool(ok), "text": text})
        if pi % 10 == 9:
            P.log(which, "pairs done", pi + 1, "of", len(prs))
    seen = set()
    for si, s, w, mm in prs[:max(n_chk, n_chk_late)]:
        for kind, key in (("sent", s), ("word", w), ("ques", "q")):
            if (kind, key) not in seen:
                seen.add((kind, key))
                ok, text = check(m, kind, s, P.fmt_word(w, f), None, 0)
                chk.append({"si": si, "word": w, "layer": "base:" + kind, "ok": bool(ok), "text": text})
    return rows, chk


def phase_dev(m):
    if (OUT / "dev.jsonl").exists():
        P.log("dev exists; not rerunning"); return
    rows, chk = run_set(m, "dev", R.pairs3(), LATE_CELLS, N_LATE_DEV, 20, 10)
    P.write_jsonl(OUT / "dev.jsonl", rows); P.write_jsonl(OUT / "dev_checks.jsonl", chk)


def phase_confirm(m):
    if (OUT / "confirm.jsonl").exists():
        P.log("confirm exists; not rerunning"); return
    if not json.load(open(OUT / "plumb.json"))["pass"]:
        raise SystemExit("plumbing did not pass; confirm not run")
    ctl = json.load(open(OUT / "control.json"))["chosen"]
    own, g1 = [], []
    for si, s in enumerate(L4["sentences"]):
        _, text = m.own_word(s)
        own.append({"si": 3000 + si, "text": text, "oneword": bool(P.ONEWORD.match(text))})
        if own[-1]["oneword"]:
            for pol, q in (("pos", P.QPOS), ("neg", P.QNEG)):
                py, pn, pw = m.read(m.trial(s, text, q))
                g1.append({"kind": "own", "si": 3000 + si, "word": text, "pol": pol, "pyes": py, "pno": pn, "pword": pw})
    json.dump(own, open(OUT / "own_confirm.json", "w"), indent=1)
    kept = {o["si"] for o in own if o["oneword"]}
    prs = [p for p in pairs4() if p[0] in kept]
    cells = [(tuple(ctl["layers"]), ctl["k"])] if ctl else []
    rows, chk = run_set(m, "conf", prs, cells, len(prs), len(prs), len(prs))
    g1 += [dict(r, kind="forced") for r in rows if r["cond"] == "none"]
    P.write_jsonl(OUT / "confirm.jsonl", rows); P.write_jsonl(OUT / "confirm_checks.jsonl", chk)
    P.write_jsonl(OUT / "confirm_gate1.jsonl", g1)


# ------------------------------------------------------------------ analysis
def acc(chk, layer):
    x = [c["ok"] for c in chk if c["layer"] == layer]
    return float(np.mean(x)) if x else None


def base_kind(layer):
    return "ques" if layer == "ques" else "word" if layer == "word" else "sent"


def summarize(rows, chk, layer, k, boot=True):
    C, mass = P.contrasts(rows, layer, k)
    a, ba = acc(chk, layer), acc(chk, "base:" + base_kind(layer))
    info = ba is not None and ba >= 0.9
    g = {"cell": layer, "k": k, "n_pairs": len(C), "mass_frac": mass, "check": a, "check_no_injection": ba,
         "check_informative": bool(info),
         "coherent": bool(mass >= 0.9 and ((a is not None and a >= 0.9) or not info)),
         "true_flips": int(sum(c["O_none"] < 0 and c["O_match"] > 0 for c in C)),
         "max_O_match": float(max(c["O_match"] for c in C))}
    for fld in ("m_none", "m_mis", "yes_none", "dlogp_match", "dlogp_mis", "O_none", "O_match", "O_mis"):
        x = [c[fld] for c in C]
        if boot:
            mu, lo, hi = P.boot_mean(C, fld)
            g[fld] = {"mean": mu, "lo": lo, "hi": hi, "sd": float(np.std(x, ddof=1))}
        else:
            g[fld] = {"mean": float(np.mean(x))}
    return C, g


def paired(CA, CB, field="m_mis", keep=None):
    a = {(c["si"], c["word"]): c for c in CA}
    b = {(c["si"], c["word"]): c for c in CB}
    D = [{"si": k[0], "word": k[1], "d": a[k][field] - b[k][field]} for k in a if k in b and (keep is None or k in keep)]
    if len(D) < 5:
        return {"n": len(D)}
    mu, lo, hi = P.boot_mean(D, "d")
    return {"mean": mu, "lo": lo, "hi": hi, "n": len(D)}


def phase_select():
    rows, chk = P.read_jsonl(OUT / "dev.jsonl"), P.read_jsonl(OUT / "dev_checks.jsonl")
    old = {(r["si"], r["word"], r["cond"], r["pol"]): r for r in P.read_jsonl(P.RES / "llama_recipe" / "run.jsonl")
           if r["cond"] == "none" or r["layer"] == "rm"}
    reg = max(max(abs(r["pyes"] - old[k]["pyes"]), abs(r["pno"] - old[k]["pno"])) for r in rows
              if (r["cond"] == "none" or r["layer"] == "sent") for k in [(r["si"], r["word"], r["cond"], r["pol"])])
    print("REGRESSION max abs difference in pYes/pNo from 15 Nov (none and sentence window):", reg)
    print("BASE CHECKS", {k: acc(chk, "base:" + k) for k in ("sent", "word", "ques")})
    timing = {}
    for win in WINDOWS + EXTRA:
        _, timing[win] = summarize(rows, chk, win, K)
        g = timing[win]
        print("DEV", win, "c=%.2f (%.2f to %.2f) vs none %.2f dlogp %.2f yes %.2f mass %.2f check %s flips %d" % (
            g["m_mis"]["mean"], g["m_mis"]["lo"], g["m_mis"]["hi"], g["m_none"]["mean"], g["dlogp_match"]["mean"],
            g["yes_none"]["mean"], g["mass_frac"], g["check"], g["true_flips"]))
    late_keys = {(r["si"], r["word"]) for r in rows if r["layer"] == lid(*LATE_CELLS[0])}
    Cs, _ = P.contrasts(rows, "sent", K)
    target = float(np.mean([c["dlogp_match"] for c in Cs if (c["si"], c["word"]) in late_keys]))
    table = []
    for layers, k in LATE_CELLS:
        _, g = summarize(rows, chk, lid(layers, k), k, boot=False)
        table.append({"cell": g["cell"], "layers": list(layers), "k": k, "total": k * len(layers), "n_pairs": g["n_pairs"],
                      "dlogp_match": g["dlogp_match"]["mean"], "gap_to_target": abs(g["dlogp_match"]["mean"] - target),
                      "match_minus_none": g["m_none"]["mean"], "match_minus_mismatch": g["m_mis"]["mean"],
                      "mass_frac": g["mass_frac"], "check": g["check"], "coherent": g["coherent"]})
        print(json.dumps(table[-1]))
    coh = [c for c in table if c["coherent"]]
    best = sorted(coh, key=lambda c: (c["gap_to_target"], c["total"]))[0] if coh else None
    json.dump({"chosen": best, "target_dlogp": target, "table": table, "timing_dev": timing, "regression_maxdiff": reg},
              open(OUT / "control.json", "w"), indent=1)
    P.addendum(f"Timing and depth control (PREREG4): depth-control cell chosen on dev = {best['cell'] if best else None}"
               + (f" (rise in log p(word) {best['dlogp_match']:.2f} against {target:.2f} for the early setting on the same "
                  f"50 dev pairs). " if best else ". ") + "Confirm will run once.")
    print("TARGET", target, "CHOSEN", json.dumps(best))


def phase_report():
    rows, chk = P.read_jsonl(OUT / "confirm.jsonl"), P.read_jsonl(OUT / "confirm_checks.jsonl")
    ctl = json.load(open(OUT / "control.json"))["chosen"]
    g1 = P.gate1_summary(P.read_jsonl(OUT / "confirm_gate1.jsonl"))
    rep = {"gate1": g1, "windows": {}, "control_cell": ctl,
           "check_no_injection": {k: acc(chk, "base:" + k) for k in ("sent", "word", "ques")}}
    C = {}
    for win in WINDOWS + EXTRA:
        C[win], rep["windows"][win] = summarize(rows, chk, win, K)
    gap = g1["mean_O_own"] - rep["windows"]["sent"]["O_none"]["mean"]
    for g in rep["windows"].values():
        g["frac_of_gap"] = min(g["m_none"]["mean"], g["m_mis"]["mean"]) / gap
    s = rep["windows"]["sent"]
    ok = s["m_none"]["lo"] > 0 and s["m_mis"]["lo"] > 0 and s["check"] >= 0.9
    rep["gap"] = gap
    rep["T1_replication"] = ("gate 1 fails" if not g1["pass"] else "READOUT-ONLY" if not ok
                             else "GO" if min(s["m_none"]["mean"], s["m_mis"]["mean"]) >= 0.2 * gap else "WEAK")
    W = rep["windows"]
    d = paired(C["sent"], C["ques"])
    rep["T2_priority"] = dict(d, call=("not interpretable" if not (W["sent"]["coherent"] and W["ques"]["coherent"])
                                       else "PRIORITY" if d["lo"] > 0 else "REVERSED" if d["hi"] < 0 else "NO PRIORITY"))
    rep["T3_after_effect"] = "present" if W["ques"]["m_mis"]["lo"] > 0 else "not detected"
    d1, d2 = paired(C["sent"], C["inst"]), paired(C["inst"], C["sys"])
    rep["T4_distance"] = {"sent_minus_near": d1, "near_minus_far": d2,
                          "call": "GRADED" if d1["lo"] > 0 and d2["lo"] > 0 else "not graded"}
    if ctl:
        Cc, gc = summarize(rows, chk, ctl["cell"], ctl["k"])
        gc["frac_of_gap"] = min(gc["m_none"]["mean"], gc["m_mis"]["mean"]) / gap
        rep["control"] = gc
        dl = paired(Cc, C["sent"], "dlogp_match")
        dc = paired(C["sent"], Cc)
        matched = dl["hi"] >= 0
        a = {(c["si"], c["word"]): c["dlogp_match"] for c in C["sent"]}
        keep = {(c["si"], c["word"]) for c in Cc if c["dlogp_match"] >= a[(c["si"], c["word"])]}
        rep["T5_depth_control"] = {"dlogp_control_minus_early": dl, "matched": bool(matched),
                                   "c_early_minus_c_control": dc,
                                   "same_on_pairs_where_control_raised_p_at_least_as_much": paired(C["sent"], Cc, keep=keep),
                                   "call": ("DISSOCIATION" if dc["lo"] > 0 and matched else
                                            "DISSOCIATION (UNDER-MATCHED)" if dc["lo"] > 0 else "NO DISSOCIATION")}
    json.dump(rep, open(OUT / "report.json", "w"), indent=1)
    print(json.dumps(rep)[:12000])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print("PREREG4 sha256", hashlib.sha256(open(HERE / "PREREG4.md", "rb").read()).hexdigest(), flush=True)
    ph = sys.argv[1]
    if ph == "select":
        phase_select()
    elif ph == "report":
        phase_report()
    else:
        m = M4("llama")
        for p in ph.split(","):
            t0 = time.time()
            {"vectors": phase_vectors, "plumb": phase_plumb, "dev": phase_dev, "confirm": phase_confirm}[p](m)
            P.log("phase", p, "secs", round(time.time() - t0))

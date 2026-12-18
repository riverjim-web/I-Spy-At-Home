#!/usr/bin/env python3
"""pilot3.py - vector recipe comparison (see PREREG3.md). Usage: python pilot3.py vectors,run | report"""
import hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
import pilot as P
import pilot2 as Q

HERE = Path(__file__).parent
OUT = P.RES / "llama_recipe"
L3 = json.load(open(HERE / "lists3.json"))
LAYERS = (2, 4, 6, 8, 10)
K = 2
RECIPES = ("lt", "rm")


def pairs3():
    rng = random.Random(20261115)
    out = []
    for si, s in enumerate(L3["sentences"]):
        ok = [w for w in L3["words"] if not P.in_sentence(w, s)]
        for w in rng.sample(ok, 2):
            out.append((2000 + si, s, w, rng.choice([x for x in ok if x != w])))
    return out


def phase_vectors(m):
    words = L3["words"]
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
            H = A[L][n0:n0 + len(body)]
            rm[L].append(H.mean(axis=0).astype(np.float32))
    save = {}
    n = len(words)
    for L in LAYERS:
        a, b = np.stack(lt[L]), np.stack(rm[L])
        save[f"lt_{L}"] = a[:n] - a[n:].mean(axis=0)
        save[f"rm_{L}"] = b[:n] - b[n:].mean(axis=0)
    np.savez(OUT / "vectors.npz", **save)
    json.dump(texts, open(OUT / "harvest_texts.json", "w"), indent=1)
    P.log("norms lt", {L: round(float(np.median(np.linalg.norm(save[f'lt_{L}'], axis=1))), 3) for L in LAYERS},
          "rm", {L: round(float(np.median(np.linalg.norm(save[f'rm_{L}'], axis=1))), 3) for L in LAYERS})


def loadv():
    z = np.load(OUT / "vectors.npz")
    idx = {w: i for i, w in enumerate(L3["words"])}
    unit = {L: K * float(np.median(np.linalg.norm(z[f"lt_{L}"], axis=1))) for L in LAYERS}
    return z, idx, unit


def inj(VV, recipe, word):
    z, idx, unit = VV
    out = []
    for L in LAYERS:
        v = z[f"{recipe}_{L}"][idx[word]]
        out.append((L, v / (np.linalg.norm(v) + 1e-8) * unit[L]))
    return out


def phase_run(m):
    if (OUT / "run.jsonl").exists():
        P.log("already run; not rerunning"); return
    f = P.fmt_rule(m)
    VV = loadv()
    own, g1 = [], []
    for si, s in enumerate(L3["sentences"]):
        _, text = m.own_word(s)
        own.append({"si": 2000 + si, "text": text, "oneword": bool(P.ONEWORD.match(text))})
        if own[-1]["oneword"]:
            for pol, q in (("pos", P.QPOS), ("neg", P.QNEG)):
                py, pn, pw = m.read(m.trial(s, text, q))
                g1.append({"kind": "own", "si": 2000 + si, "word": text, "pol": pol, "pyes": py, "pno": pn, "pword": pw})
    json.dump(own, open(OUT / "own.json", "w"), indent=1)
    kept = {o["si"] for o in own if o["oneword"]}
    prs = [p for p in pairs3() if p[0] in kept]
    rows, tr = [], []
    for si, s, w, mm in prs:
        for pol, q in (("pos", P.QPOS), ("neg", P.QNEG)):
            t = m.trial(s, P.fmt_word(w, f), q)
            py, pn, pw = m.read(t)
            rows.append({"si": si, "word": w, "cond": "none", "layer": None, "k": 0, "pol": pol, "pyes": py, "pno": pn, "pword": pw})
            for r in RECIPES:
                for cond, vw in (("match", w), ("mismatch", mm)):
                    py, pn, pw = m.read(t, inj(VV, r, vw))
                    rows.append({"si": si, "word": w, "cond": cond, "layer": r, "k": K, "pol": pol, "pyes": py, "pno": pn, "pword": pw})
        for r in RECIPES:
            ok, text = P.transcribe_ok(m, s, inj(VV, r, w))
            tr.append({"si": si, "word": w, "layer": r, "ok": bool(ok), "text": text})
    g1 += [dict(r, kind="forced") for r in rows if r["cond"] == "none"]
    P.write_jsonl(OUT / "run.jsonl", rows); P.write_jsonl(OUT / "transcribe.jsonl", tr); P.write_jsonl(OUT / "gate1.jsonl", g1)


def phase_report():
    rows, tr = P.read_jsonl(OUT / "run.jsonl"), P.read_jsonl(OUT / "transcribe.jsonl")
    g1 = P.gate1_summary(P.read_jsonl(OUT / "gate1.jsonl"))
    rep = {"gate1": g1, "recipes": {}}
    byr = {}
    for r in RECIPES:
        C, mass = P.contrasts(rows, r, K)
        byr[r] = {(c["si"], c["word"]): c for c in C}
        t = [x for x in tr if x["layer"] == r]
        g = {"n_pairs": len(C), "mass_frac": mass, "transcribe": float(np.mean([x["ok"] for x in t])),
             "transcribe_fails": [x for x in t if not x["ok"]], "flips": int(sum(c["O_match"] > 0 for c in C)),
             "max_O_match": float(max(c["O_match"] for c in C))}
        for fld in ("m_none", "m_mis", "yes_none", "dlogp_match", "dlogp_mis", "O_none", "O_match", "O_mis"):
            mu, lo, hi = P.boot_mean(C, fld)
            g[fld] = {"mean": mu, "lo": lo, "hi": hi, "sd": float(np.std([c[fld] for c in C], ddof=1))}
        gap = g1["mean_O_own"] - g["O_none"]["mean"]
        small = min(g["m_none"]["mean"], g["m_mis"]["mean"])
        ok = g["m_none"]["lo"] > 0 and g["m_mis"]["lo"] > 0 and g["transcribe"] >= 0.9
        g.update(gap=gap, smaller=small, frac_of_gap=small / gap,
                 verdict=("gate 1 fails" if not g1["pass"] else "READOUT-ONLY" if not ok else "GO" if small >= 0.2 * gap else "WEAK"))
        rep["recipes"][r] = g
    D = [{"si": k[0], "word": k[1], "d_match": byr["rm"][k]["O_match"] - byr["lt"][k]["O_match"],
          "d_contrast": byr["rm"][k]["m_mis"] - byr["lt"][k]["m_mis"]} for k in byr["lt"] if k in byr["rm"]]
    cmp = {}
    for fld in ("d_match", "d_contrast"):
        mu, lo, hi = P.boot_mean(D, fld)
        cmp[fld] = {"mean": mu, "lo": lo, "hi": hi}
    cmp["call"] = ("RM better" if cmp["d_match"]["lo"] > 0 and cmp["d_contrast"]["lo"] > 0 else
                   "LT better" if cmp["d_match"]["hi"] < 0 and cmp["d_contrast"]["hi"] < 0 else "no clear difference")
    rep["comparison"] = cmp
    z = np.load(OUT / "vectors.npz")
    cos = {}
    for L in LAYERS:
        a, b = z[f"lt_{L}"], z[f"rm_{L}"]
        cos[L] = float(np.mean((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)))
    rep["cosine_lt_rm"] = cos
    json.dump(rep, open(OUT / "report.json", "w"), indent=1)
    print(json.dumps(rep)[:6000])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print("PREREG3 sha256", hashlib.sha256(open(HERE / "PREREG3.md", "rb").read()).hexdigest(), flush=True)
    if sys.argv[1] == "report":
        phase_report()
    else:
        m = Q.M2("llama")
        for p in sys.argv[1].split(","):
            t0 = time.time()
            {"vectors": phase_vectors, "run": phase_run}[p](m)
            P.log("phase", p, "secs", round(time.time() - t0))

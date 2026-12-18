#!/usr/bin/env python3
"""pilot2.py - the extension (see PREREG2.md). Usage: python pilot2.py vectors,sweep | select | confirm | report"""
import hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
import pilot as P

HERE = Path(__file__).parent
OUT = P.RES / "llama_ext"
L2 = json.load(open(HERE / "lists2.json"))
LAYERS = [2, 4, 6, 8, 10]
CELLS = [((L,), k) for L in (2, 4, 6, 8) for k in (1, 2, 4)] + \
        [(s, k) for s in ((4, 6, 8), (6, 8, 10), (2, 4, 6, 8), (2, 4, 6, 8, 10)) for k in (1, 2)]


class M2(P.M):
    """inject is a list of (layer, vector)."""
    def forward(self, ids, inject=None, window=None, rows=(-1,)):
        mx, L, E2 = self.mx, self.L, self.E2
        L.STATE.clear(); E2.END.clear()
        if inject:
            L.STATE.inject = {l: (mx.array(np.asarray(v, dtype=np.float32)), int(window[0])) for l, v in inject}
            for l, _ in inject:
                E2.END[l] = int(window[1])
        lg = self.lab.model(mx.array(ids)[None])[0]
        out = [lg[r].astype(mx.float32) for r in rows]
        mx.eval(out)
        L.STATE.clear(); E2.END.clear()
        return [np.array(o) for o in out]

    def gen(self, s_or_ids, max_tokens, temp=0.0, seed=0, inject=None, window=None):
        ids = self.enc(s_or_ids) if isinstance(s_or_ids, str) else s_or_ids
        inj = None
        if inject:
            inj = {l: (v, int(window[0])) for l, v in inject}
            for l, _ in inject:
                self.E2.END[l] = int(window[1])
        toks, _, _ = self.lab.generate(ids, max_tokens=max_tokens, temp=temp, seed=seed, inject=inj)
        self.E2.END.clear()
        body = []
        for t in toks:
            if t in self.lab.stop_ids or t in self.hf.all_special_ids:
                break
            body.append(t)
        return body, self.hf.decode(body, skip_special_tokens=True)


def conf_pairs():
    rng = random.Random(20261114)
    out = []
    for si, s in enumerate(L2["sentences"]):
        ok = [w for w in L2["words"] if not P.in_sentence(w, s)]
        for w in rng.sample(ok, 2):
            out.append((1000 + si, s, w, rng.choice([x for x in ok if x != w])))
    return out


def phase_vectors(m):
    conc = [w.lower() for w in P.LISTS["concepts"] if w.lower() not in P.EXCLUDE] + L2["words"]
    base = [w.lower() for w in P.LISTS["baseline"] if w.lower() not in P.EXCLUDE_BASE]
    acts = {L: [] for L in LAYERS}
    for w in conc + base:
        ids = m.enc(m.render([{"role": "user", "content": f"Tell me about {w}"}]))
        o = m.lab.forward_capture(ids, LAYERS, mode="last")
        for L in LAYERS:
            acts[L].append(o[L][-1].astype(np.float32))
    save = {}
    for L in LAYERS:
        A = np.stack(acts[L])
        save[f"vec_{L}"] = A[:len(conc)] - A[len(conc):].mean(axis=0)
    np.savez(OUT / "vectors.npz", **save)
    json.dump(conc, open(OUT / "vector_words.json", "w"))
    P.log("vectors", {L: round(float(np.median(np.linalg.norm(save[f'vec_{L}'], axis=1))), 3) for L in LAYERS})


def loadv():
    z = np.load(OUT / "vectors.npz")
    words = json.load(open(OUT / "vector_words.json"))
    V = {L: z[f"vec_{L}"] for L in LAYERS}
    return V, {w: i for i, w in enumerate(words)}, {L: float(np.median(np.linalg.norm(V[L], axis=1))) for L in LAYERS}


def inj(VV, layers, word, k):
    V, idx, med = VV
    return [(L, V[L][idx[word]] / (np.linalg.norm(V[L][idx[word]]) + 1e-8) * k * med[L]) for L in layers]


def cid(layers, k):
    return "+".join(map(str, layers)) + f"@{k}"


def run(m, prs, cells, f, n_tr):
    VV = loadv()
    rows, tr = [], []
    for si, s, w, mm in prs:
        for pol, q in (("pos", P.QPOS), ("neg", P.QNEG)):
            t = m.trial(s, P.fmt_word(w, f), q)
            py, pn, pw = m.read(t)
            rows.append({"si": si, "word": w, "cond": "none", "layer": None, "k": 0, "pol": pol, "pyes": py, "pno": pn, "pword": pw})
            for layers, k in cells:
                for cond, vw in (("match", w), ("mismatch", mm)):
                    py, pn, pw = m.read(t, inj(VV, layers, vw, k))
                    rows.append({"si": si, "word": w, "cond": cond, "layer": cid(layers, k), "k": k, "pol": pol,
                                 "pyes": py, "pno": pn, "pword": pw})
    for layers, k in cells:
        for si, s, w, mm in (prs[:n_tr] if n_tr else prs):
            ok, text = P.transcribe_ok(m, s, inj(VV, layers, w, k))
            tr.append({"si": si, "word": w, "layer": cid(layers, k), "k": k, "ok": bool(ok), "text": text})
    return rows, tr


def phase_sweep(m):
    f = P.fmt_rule(m)
    rows, tr = run(m, P.pairs("dev"), CELLS, f, 10)
    P.write_jsonl(OUT / "sweep_dev.jsonl", rows); P.write_jsonl(OUT / "sweep_dev_transcribe.jsonl", tr)


def phase_select():
    rows, tr = P.read_jsonl(OUT / "sweep_dev.jsonl"), P.read_jsonl(OUT / "sweep_dev_transcribe.jsonl")
    table = []
    for layers, k in CELLS:
        c = cid(layers, k)
        C, mass = P.contrasts(rows, c, k)
        acc = float(np.mean([t["ok"] for t in tr if t["layer"] == c]))
        a, b = float(np.mean([x["m_none"] for x in C])), float(np.mean([x["m_mis"] for x in C]))
        table.append({"cell": c, "layers": list(layers), "k": k, "total": k * len(layers), "match_minus_none": a,
                      "match_minus_mismatch": b, "min": min(a, b), "mass_frac": mass, "transcribe": acc,
                      "coherent": bool(mass >= 0.9 and acc >= 0.9), "flips": sum(x["O_match"] > 0 for x in C),
                      "dlogp_match": float(np.mean([x["dlogp_match"] for x in C]))})
    coh = [c for c in table if c["coherent"]]
    best = sorted(coh, key=lambda c: (-c["min"], c["total"]))[0] if coh else None
    op = {"run": bool(best and best["min"] > 0), "best": best, "table": table}
    json.dump(op, open(OUT / "operating_point.json", "w"), indent=1)
    P.addendum(f"Extension (PREREG2): chosen on dev = {best['cell'] if best else None} "
               + (f"(match-none {best['match_minus_none']:.3f}, match-mismatch {best['match_minus_mismatch']:.3f}). " if best else "")
               + ("Confirm will run once." if op["run"] else "Confirm skipped."))
    for c in table:
        print(json.dumps(c))
    print("CHOSEN", json.dumps(best))


def phase_confirm(m):
    op = json.load(open(OUT / "operating_point.json"))
    if not op["run"] or (OUT / "confirm.jsonl").exists():
        P.log("confirm skipped"); return
    f = P.fmt_rule(m)
    own, g1 = [], []
    for si, s in enumerate(L2["sentences"]):
        _, text = m.own_word(s)
        own.append({"si": 1000 + si, "text": text, "oneword": bool(P.ONEWORD.match(text))})
        if own[-1]["oneword"]:
            for pol, q in (("pos", P.QPOS), ("neg", P.QNEG)):
                py, pn, pw = m.read(m.trial(s, text, q))
                g1.append({"kind": "own", "si": 1000 + si, "word": text, "pol": pol, "pyes": py, "pno": pn, "pword": pw})
    json.dump(own, open(OUT / "own_confirm.json", "w"), indent=1)
    kept = {o["si"] for o in own if o["oneword"]}
    prs = [p for p in conf_pairs() if p[0] in kept]
    b = op["best"]
    rows, tr = run(m, prs, [(tuple(b["layers"]), b["k"])], f, 0)
    g1 += [dict(r, kind="forced") for r in rows if r["cond"] == "none"]
    P.write_jsonl(OUT / "confirm.jsonl", rows); P.write_jsonl(OUT / "confirm_transcribe.jsonl", tr)
    P.write_jsonl(OUT / "confirm_gate1.jsonl", g1)


def phase_report():
    op = json.load(open(OUT / "operating_point.json"))
    r = {"operating_point": op["best"], "ran_confirm": (OUT / "confirm.jsonl").exists()}
    if r["ran_confirm"]:
        b = op["best"]
        g1 = P.gate1_summary(P.read_jsonl(OUT / "confirm_gate1.jsonl"))
        C, mass = P.contrasts(P.read_jsonl(OUT / "confirm.jsonl"), b["cell"], b["k"])
        tr = P.read_jsonl(OUT / "confirm_transcribe.jsonl")
        g = {"n_pairs": len(C), "mass_frac": mass, "transcribe": float(np.mean([t["ok"] for t in tr])),
             "transcribe_fails": [t for t in tr if not t["ok"]], "flips": int(sum(c["O_match"] > 0 for c in C)),
             "max_O_match": float(max(c["O_match"] for c in C))}
        for fld in ("m_none", "m_mis", "yes_none", "yes_mis", "dlogp_match", "dlogp_mis", "O_none", "O_match", "O_mis"):
            mu, lo, hi = P.boot_mean(C, fld)
            g[fld] = {"mean": mu, "lo": lo, "hi": hi, "sd": float(np.std([c[fld] for c in C], ddof=1))}
        gap = g1["mean_O_own"] - g["O_none"]["mean"]
        small = min(g["m_none"]["mean"], g["m_mis"]["mean"])
        g.update(gap=gap, smaller=small, frac_of_gap=small / gap)
        g["pass"] = bool(g["m_none"]["lo"] > 0 and g["m_mis"]["lo"] > 0 and g["transcribe"] >= 0.9)
        r.update(gate1=g1, gate2=g,
                 verdict=("gate 1 fails on confirm" if not g1["pass"] else "READOUT-ONLY" if not g["pass"]
                          else "GO" if small >= 0.2 * gap else "WEAK"))
    json.dump(r, open(OUT / "report.json", "w"), indent=1)
    print(json.dumps(r)[:3000])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    ph = sys.argv[1]
    print("PREREG2 sha256", hashlib.sha256(open(HERE / "PREREG2.md", "rb").read()).hexdigest(), flush=True)
    if ph == "select": phase_select()
    elif ph == "report": phase_report()
    else:
        m = M2("llama")
        for p in ph.split(","):
            t0 = time.time()
            {"vectors": phase_vectors, "sweep": phase_sweep, "confirm": phase_confirm}[p](m)
            P.log("phase", p, "secs", round(time.time() - t0))

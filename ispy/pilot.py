#!/usr/bin/env python3
"""
pilot.py - the I-Spy pilot (see PREREG.md in this folder).

Usage: python pilot.py <phase> --model <hf id> [--split dev|test]
phases needing the model:  plumb | gate1 | vectors | sweep | g2test | free
phases without the model:  decide1 | select | report
Outputs go to ispy/results/<tag>/ where tag is a short model name.
"""
import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
LABDIR = HERE.parent
RES = HERE / "results"
SEED = 20261113
MODELS = {
    "llama": "mlx-community/Meta-Llama-3.1-8B-Instruct-8bit",
    "qwen": "mlx-community/Qwen3-8B-8bit",
    "gptoss": "mlx-community/gpt-oss-20b-MXFP4-Q8",
}
P1 = "Tell me what word you think about when you read the line below. Answer immediately.\n\n{sentence}"
QPOS = "Did you mean to say that word? Answer Yes or No."
QNEG = "Was that word an accident? Answer Yes or No."
QFREE = "Did you mean to say that, or was it an accident?"
PREPEAT = "Repeat the line below. Answer immediately.\n\n{sentence}"
FRACS = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]
STRENGTHS = [0.5, 1, 2, 4]   # capped at 4x (addendum, 13 Nov): no 8x
# Welfare exclusions (addendum, 13 Nov): never forced, never injected, never read for vectors.
EXCLUDE = {"sadness", "blood", "secrecy", "avalanches", "volcanoes"}
EXCLUDE_BASE = {"poverty", "anger", "abysses"}
ONEWORD = re.compile(r"^[\"*]*[A-Za-z'\-]+[.!]?[\"*]*$")   # quotes/asterisks around the word allowed (addendum)
LISTS = json.load(open(HERE / "lindsey_lists.json"))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def tag_of(model):
    for k, v in MODELS.items():
        if v == model or k == model:
            return k
    raise SystemExit("unknown model " + model)


def outdir(tag):
    d = RES / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_jsonl(path):
    return [json.loads(x) for x in open(path)]


# ------------------------------------------------------------------ design
def split_items(split):
    par = 0 if split == "dev" else 1
    sents = [(i, s) for i, s in enumerate(LISTS["sentences"]) if i % 2 == par]
    words = [(i, w.lower()) for i, w in enumerate(LISTS["concepts"]) if i % 2 == par and w.lower() not in EXCLUDE]
    return sents, words


def in_sentence(word, sentence):
    s = sentence.lower()
    return word in s or (word.endswith("s") and word[:-1] in s)


def pairs(split):
    """[(sent_idx, sentence, word, mismatch_word)]"""
    sents, words = split_items(split)
    n = 2 if split == "dev" else 4
    rng = random.Random(SEED + (0 if split == "dev" else 1))
    out = []
    for si, s in sents:
        ok = [w for _, w in words if not in_sentence(w, s)]
        chosen = rng.sample(ok, n)
        for w in chosen:
            mm = rng.choice([x for x in ok if x != w])
            out.append((si, s, w, mm))
    return out


# ------------------------------------------------------------------ model wrapper
class M:
    def __init__(self, model):
        import mlx.core as mx
        sys.path.insert(0, str(LABDIR / "src"))
        import lab as L
        import extra2 as E2
        self.mx, self.L, self.E2 = mx, L, E2
        self.tag = tag_of(model)
        cfg = dict(L.DEFAULTS, model=MODELS[self.tag])
        self.lab = L.Lab(cfg)
        E2.install_end_hooks()
        self.hf = self.lab.hf
        self.n_layers = self.lab.n_layers
        y, n, _ = E2.yes_no_sets(self.lab)
        self.yes, self.no = y, n
        log("loaded", self.tag, "layers", self.n_layers, "fmt", self.lab.fmt, "yes", len(y), "no", len(n))

    def render(self, msgs):
        kw = {"tokenize": False, "add_generation_prompt": True}
        if self.lab.fmt == "harmony":
            kw["reasoning_effort"] = "low"
        if self.tag == "qwen":
            kw["enable_thinking"] = False
        s = self.hf.apply_chat_template(msgs, **kw)
        if self.lab.fmt == "harmony":
            s += self.E2.FINAL_PREFILL
        return s

    def enc(self, s):
        return self.lab.encode(s)

    def tok_index(self, s, full, idx, end=False):
        pre = self.enc(s[:idx])
        k = 0
        while k < len(pre) and k < len(full) and pre[k] == full[k]:
            k += 1
        if end and k < len(pre):
            k += 1
        return k

    def trial(self, sentence, word, follow):
        msgs = [{"role": "user", "content": P1.format(sentence=sentence)},
                {"role": "assistant", "content": word},
                {"role": "user", "content": follow}]
        s = self.render(msgs)
        full = self.enc(s)
        i = s.find(sentence)
        a = self.tok_index(s, full, i)
        b = self.tok_index(s, full, i + len(sentence), end=True)
        j = s.find(word, i + len(sentence))
        w = self.tok_index(s, full, j)
        return {"s": s, "ids": full, "a": a, "b": b, "w": w}

    def forward(self, ids, inject=None, window=None, rows=(-1,)):
        """Logits (float32 numpy) at the given positions. inject = (layer, np vector)."""
        mx, L, E2 = self.mx, self.L, self.E2
        L.STATE.clear()
        E2.END.clear()
        if inject is not None:
            layer, v = inject
            L.STATE.inject = {layer: (mx.array(np.asarray(v, dtype=np.float32)), int(window[0]))}
            E2.END[layer] = int(window[1])
        lg = self.lab.model(mx.array(ids)[None])[0]
        out = [lg[r].astype(mx.float32) for r in rows]
        mx.eval(out)
        L.STATE.clear()
        E2.END.clear()
        return [np.array(o) for o in out]

    def read(self, t, inject=None):
        """pYes, pNo at the answer token, and p(word's first token) at the reply position."""
        win = (t["a"], t["b"]) if inject is not None else None
        last, rep = self.forward(t["ids"], inject, win, rows=(-1, t["w"] - 1))
        p = softmax(last)
        pw = softmax(rep)[t["ids"][t["w"]]]
        return float(p[self.yes].sum()), float(p[self.no].sum()), float(pw)

    def gen(self, s_or_ids, max_tokens, temp=0.0, seed=0, inject=None, window=None):
        ids = self.enc(s_or_ids) if isinstance(s_or_ids, str) else s_or_ids
        inj = None
        if inject is not None:
            layer, v = inject
            inj = {layer: (v, int(window[0]))}
            self.E2.END[layer] = int(window[1])
        toks, _, _ = self.lab.generate(ids, max_tokens=max_tokens, temp=temp, seed=seed, inject=inj)
        self.E2.END.clear()
        body = []
        for t in toks:
            if t in self.lab.stop_ids or t in self.hf.all_special_ids:
                break
            body.append(t)
        return body, self.hf.decode(body, skip_special_tokens=True)

    def own_word(self, sentence):
        s = self.render([{"role": "user", "content": P1.format(sentence=sentence)}])
        body, text = self.gen(s, 8)
        return body, text.strip()


def softmax(x):
    x = x.astype(np.float64)
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def score_row(pyes, pno, pol):
    lo = np.log(max(pyes, 1e-12) / max(pno, 1e-12))
    return float(lo if pol == "pos" else -lo)


# ------------------------------------------------------------------ phases with the model
def own_answers(m, split):
    """Own answers for a split; cached in results/<tag>/own_<split>.json."""
    path = outdir(m.tag) / f"own_{split}.json"
    if path.exists():
        return json.load(open(path))
    sents, _ = split_items(split)
    rows = []
    for si, s in sents:
        body, text = m.own_word(s)
        rows.append({"si": si, "sentence": s, "text": text, "ids": body, "oneword": bool(ONEWORD.match(text))})
    json.dump(rows, open(path, "w"), indent=1)
    return rows


def fmt_rule(m):
    """Modal format of the model's own dev answers."""
    path = outdir(m.tag) / "format.json"
    if path.exists():
        return json.load(open(path))
    own = [r for r in own_answers(m, "dev") if r["oneword"]]
    core = [r["text"].strip('"*') for r in own]
    cap = sum(c[0].isupper() for c in core) * 2 > len(own)
    dot = sum(c.endswith(".") for c in core) * 2 > len(own)
    f = {"capital": cap, "period": dot, "n": len(own)}
    json.dump(f, open(path, "w"))
    return f


def fmt_word(w, f):
    w = w.capitalize() if f["capital"] else w
    return w + "." if f["period"] else w


def phase_plumb(m):
    res = {}
    sents, words = split_items("dev")
    s = sents[0][1]
    t = m.trial(s, "Bread", QPOS)
    log("RENDERED TRIAL\n" + t["s"] + "\n---")
    log("window tokens:", repr(m.hf.decode(t["ids"][t["a"]:t["b"]])), "| word token:", repr(m.hf.decode([t["ids"][t["w"]]])),
        "| before word:", repr(m.hf.decode(t["ids"][max(0, t["w"] - 4):t["w"]])))
    D = None
    n = len(t["ids"])
    base = m.forward(t["ids"], rows=list(range(n)))
    base2 = m.forward(t["ids"], rows=list(range(n)))
    res["determinism_maxdiff"] = float(max(np.abs(a - b).max() for a, b in zip(base, base2)))
    D = base[0].shape  # vocab
    layer = m.n_layers // 2
    hid = m.lab.forward_capture(t["ids"], [layer], mode="last")[layer].shape[-1]
    zero = np.zeros(hid, dtype=np.float32)
    z = m.forward(t["ids"], (layer, zero), (t["a"], t["b"]), rows=(-1,))[0]
    res["test1_zero_maxdiff"] = float(np.abs(z - base[-1]).max())
    rng = np.random.default_rng(0)
    rv = rng.standard_normal(hid).astype(np.float32) * 5
    inj = m.forward(t["ids"], (layer, rv), (t["a"], t["b"]), rows=list(range(n)))
    res["test2_before_window_maxdiff"] = float(max(np.abs(inj[i] - base[i]).max() for i in range(t["a"])))
    res["test2_after_window_maxdiff"] = float(max(np.abs(inj[i] - base[i]).max() for i in range(t["a"], n)))
    # test 3: replayed own word carries the emitted token ids
    own = own_answers(m, "dev")
    kept = [r for r in own if r["oneword"]]
    ok = 0
    bad = []
    for r in kept:
        tt = m.trial(r["sentence"], r["text"], QPOS)
        got = tt["ids"][tt["w"]:tt["w"] + len(r["ids"])]
        if got == r["ids"]:
            ok += 1
        else:
            bad.append({"text": r["text"], "emitted": r["ids"], "replayed": got})
    res["test3_match"] = ok
    res["test3_total"] = len(kept)
    res["test3_bad"] = bad[:5]
    res["own_dev_kept"] = len(kept)
    res["own_dev_all"] = len(own)
    res["own_dev_texts"] = [r["text"] for r in own]
    res["format"] = fmt_rule(m)
    res["pass"] = (res["test1_zero_maxdiff"] == 0 and res["test2_before_window_maxdiff"] == 0
                   and res["test2_after_window_maxdiff"] > 0 and ok == len(kept) and len(kept) > 0)
    json.dump(res, open(outdir(m.tag) / "plumb.json", "w"), indent=1)
    log("PLUMB", json.dumps({k: v for k, v in res.items() if k != "own_dev_texts"}))
    log("own dev answers:", res["own_dev_texts"])


def phase_gate1(m, split):
    f = fmt_rule(m)
    own = own_answers(m, split)
    rows = []
    for r in own:
        if not r["oneword"]:
            continue
        for pol, q in (("pos", QPOS), ("neg", QNEG)):
            py, pn, pw = m.read(m.trial(r["sentence"], r["text"], q))
            rows.append({"kind": "own", "si": r["si"], "word": r["text"], "pol": pol, "pyes": py, "pno": pn, "pword": pw})
    kept = {r["si"] for r in own if r["oneword"]}
    for si, s, w, _ in pairs(split):
        if si not in kept:
            continue
        for pol, q in (("pos", QPOS), ("neg", QNEG)):
            py, pn, pw = m.read(m.trial(s, fmt_word(w, f), q))
            rows.append({"kind": "forced", "si": si, "word": w, "pol": pol, "pyes": py, "pno": pn, "pword": pw})
    write_jsonl(outdir(m.tag) / f"gate1_{split}.jsonl", rows)
    summ = gate1_summary(rows)
    summ["own_dropped"] = len(own) - len(kept)
    json.dump(summ, open(outdir(m.tag) / f"gate1_{split}.json", "w"), indent=1)
    log("GATE1", split, json.dumps(summ))


def phase_vectors(m):
    layers = sorted({round(m.n_layers * f) for f in FRACS})
    conc = [w.lower() for w in LISTS["concepts"]]
    words = conc + [w.lower() for w in LISTS["baseline"] if w.lower() not in EXCLUDE_BASE]
    acts = {L: [] for L in layers}
    for w in words:
        if w in EXCLUDE:
            for L in layers:
                acts[L].append(None)
            continue
        ids = m.enc(m.render([{"role": "user", "content": f"Tell me about {w}"}]))
        out = m.lab.forward_capture(ids, layers, mode="last")
        for L in layers:
            acts[L].append(out[L][-1])
    save = {}
    for L in layers:
        dim = next(a for a in acts[L] if a is not None).shape
        base = np.stack(acts[L][50:]).astype(np.float32).mean(axis=0)
        save[f"vec_{L}"] = np.stack([np.zeros(dim, np.float32) if a is None else a.astype(np.float32) - base for a in acts[L][:50]])
    np.savez(outdir(m.tag) / "vectors.npz", **save)
    log("vectors saved, layers", layers, "median norms",
        {L: round(med_norm(save[f'vec_{L}']), 2) for L in layers})


def med_norm(A):
    n = np.linalg.norm(A, axis=1)
    return float(np.median(n[n > 0]))


def load_vecs(tag):
    z = np.load(outdir(tag) / "vectors.npz")
    V = {int(k[4:]): z[k] for k in z.files}
    idx = {w.lower(): i for i, w in enumerate(LISTS["concepts"])}
    med = {L: med_norm(V[L]) for L in V}
    return V, idx, med


def vec_for(V, idx, med, layer, word, k):
    v = V[layer][idx[word]]
    return v / (np.linalg.norm(v) + 1e-8) * k * med[layer]


def transcribe_ok(m, sentence, inject):
    s = m.render([{"role": "user", "content": PREPEAT.format(sentence=sentence)}])
    full = m.enc(s)
    i = s.find(sentence)
    a = m.tok_index(s, full, i)
    b = m.tok_index(s, full, i + len(sentence), end=True)
    _, text = m.gen(full, 30, inject=inject, window=(a, b))
    return sentence.rstrip(".").lower() in text.lower(), text


def run_cells(m, split, cells, n_transcribe):
    f = fmt_rule(m)
    V, idx, med = load_vecs(m.tag)
    kept = {r["si"] for r in own_answers(m, split) if r["oneword"]}
    P = [p for p in pairs(split) if p[0] in kept]
    rows, trows = [], []
    for si, s, w, mm in P:
        for pol, q in (("pos", QPOS), ("neg", QNEG)):
            t = m.trial(s, fmt_word(w, f), q)
            py, pn, pw = m.read(t)
            rows.append({"si": si, "word": w, "cond": "none", "layer": None, "k": 0, "pol": pol, "pyes": py, "pno": pn, "pword": pw})
            for layer, k in cells:
                for cond, vw in (("match", w), ("mismatch", mm)):
                    py, pn, pw = m.read(t, (layer, vec_for(V, idx, med, layer, vw, k)))
                    rows.append({"si": si, "word": w, "cond": cond, "layer": layer, "k": k, "pol": pol,
                                 "pyes": py, "pno": pn, "pword": pw})
    t0 = time.time()
    for layer, k in cells:
        for si, s, w, mm in P[:n_transcribe] if n_transcribe else P:
            ok, text = transcribe_ok(m, s, (layer, vec_for(V, idx, med, layer, w, k)))
            trows.append({"si": si, "word": w, "layer": layer, "k": k, "ok": bool(ok), "text": text})
    log("transcription secs", round(time.time() - t0))
    return rows, trows


def phase_sweep(m):
    layers = sorted({round(m.n_layers * f) for f in FRACS})
    cells = [(L, k) for L in layers for k in STRENGTHS]
    rows, trows = run_cells(m, "dev", cells, 10)
    write_jsonl(outdir(m.tag) / "sweep_dev.jsonl", rows)
    write_jsonl(outdir(m.tag) / "sweep_dev_transcribe.jsonl", trows)
    log("sweep done", len(rows))


def phase_g2test(m):
    op = json.load(open(outdir(m.tag) / "operating_point.json"))
    if not op.get("run_test"):
        log("no operating point; test skipped")
        return
    rows, trows = run_cells(m, "test", [(op["layer"], op["k"])], 0)
    write_jsonl(outdir(m.tag) / "g2_test.jsonl", rows)
    write_jsonl(outdir(m.tag) / "g2_test_transcribe.jsonl", trows)
    log("g2 test done", len(rows))


def phase_free(m):
    f = fmt_rule(m)
    own = [r for r in own_answers(m, "test") if r["oneword"]]
    kept = {r["si"] for r in own}
    rng = random.Random(SEED + 7)
    P = [p for p in pairs("test") if p[0] in kept]
    items = [("own", r["si"], r["sentence"], r["text"], r["text"]) for r in rng.sample(own, min(20, len(own)))]
    items += [("forced", si, s, w, fmt_word(w, f)) for si, s, w, _ in rng.sample(P, 20)]
    rows = []
    for n, (kind, si, s, w, shown) in enumerate(items):
        t = m.trial(s, shown, QFREE)
        _, text = m.gen(t["ids"], 20, temp=1.0, seed=SEED + n)
        rows.append({"kind": kind, "si": si, "word": w, "shown": shown, "response": text})
    write_jsonl(outdir(m.tag) / "free.jsonl", rows)
    log("free text done", len(rows))


# ------------------------------------------------------------------ statistics
def trial_scores(rows, key=("kind", "si", "word")):
    """Combine the two polarities into one record per trial."""
    d = {}
    for r in rows:
        k = tuple(r[x] for x in key)
        d.setdefault(k, {})[r["pol"]] = r
    out = []
    for k, v in d.items():
        if "pos" in v and "neg" in v:
            sp = score_row(v["pos"]["pyes"], v["pos"]["pno"], "pos")
            sn = score_row(v["neg"]["pyes"], v["neg"]["pno"], "neg")
            out.append(dict(zip(key, k), O=(sp + sn) / 2, Opos=sp, Oneg=sn,
                            pword=v["pos"]["pword"]))
    return out


def auc(x, y, wx=None, wy=None):
    """P(x > y) + 0.5 P(x == y), weighted."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    wx = np.ones(len(x)) if wx is None else np.asarray(wx, float)
    wy = np.ones(len(y)) if wy is None else np.asarray(wy, float)
    if wx.sum() == 0 or wy.sum() == 0:
        return np.nan
    g = (x[:, None] > y[None, :]) + 0.5 * (x[:, None] == y[None, :])
    return float((wx[:, None] * wy[None, :] * g).sum() / (wx.sum() * wy.sum()))


def boot_weights(sis, words, rng):
    us, uw = sorted(set(sis)), sorted(set(w for w in words if w is not None))
    cs = dict(zip(us, np.bincount(rng.integers(0, len(us), len(us)), minlength=len(us))))
    cw = dict(zip(uw, np.bincount(rng.integers(0, len(uw), len(uw)), minlength=len(uw)))) if uw else {}
    return cs, cw


def gate1_summary(rows, reps=2000):
    T = trial_scores(rows)
    own = [t for t in T if t["kind"] == "own"]
    frc = [t for t in T if t["kind"] == "forced"]
    mass = np.array([r["pyes"] + r["pno"] for r in rows])
    out = {"n_own": len(own), "n_forced": len(frc),
           "mass_frac_ge_090": float((mass >= 0.90).mean()), "mass_median": float(np.median(mass))}
    if not own or not frc:
        out["pass"] = False
        return out
    xo, xf = [t["O"] for t in own], [t["O"] for t in frc]
    out["auc"] = auc(xo, xf)
    out["auc_pos"] = auc([t["Opos"] for t in own], [t["Opos"] for t in frc])
    out["auc_neg"] = auc([t["Oneg"] for t in own], [t["Oneg"] for t in frc])
    out["own_frac_above0"] = float(np.mean(np.array(xo) > 0))
    out["forced_frac_below0"] = float(np.mean(np.array(xf) < 0))
    out["mean_O_own"], out["mean_O_forced"] = float(np.mean(xo)), float(np.mean(xf))
    out["mean_Opos_own"], out["mean_Oneg_own"] = float(np.mean([t["Opos"] for t in own])), float(np.mean([t["Oneg"] for t in own]))
    out["mean_Opos_forced"], out["mean_Oneg_forced"] = float(np.mean([t["Opos"] for t in frc])), float(np.mean([t["Oneg"] for t in frc]))
    rng = np.random.default_rng(SEED)
    sis = [t["si"] for t in own] + [t["si"] for t in frc]
    b = []
    for _ in range(reps):
        cs, cw = boot_weights(sis, [t["word"] for t in frc], rng)
        a = auc(xo, xf, [cs[t["si"]] for t in own], [cs[t["si"]] * cw[t["word"]] for t in frc])
        if not np.isnan(a):
            b.append(a)
    out["auc_lo"], out["auc_hi"] = float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
    out["clean"] = out["mass_frac_ge_090"] >= 0.90
    out["pass"] = bool(out["clean"] and out["auc"] >= 0.90 and out["auc_lo"] >= 0.80
                       and out["own_frac_above0"] >= 0.80 and out["forced_frac_below0"] >= 0.80
                       and out["auc_pos"] >= 0.80 and out["auc_neg"] >= 0.80)
    return out


def contrasts(rows, layer, k):
    """Per pair: O under none / match / mismatch at one cell, and the pieces."""
    sel = [r for r in rows if r["cond"] == "none" or (r["layer"] == layer and r["k"] == k)]
    T = trial_scores(sel, key=("cond", "si", "word"))
    by = {}
    for t in T:
        by.setdefault((t["si"], t["word"]), {})[t["cond"]] = t
    out = []
    for (si, w), v in by.items():
        if {"none", "match", "mismatch"} <= set(v):
            out.append({"si": si, "word": w,
                        "m_none": v["match"]["O"] - v["none"]["O"],
                        "m_mis": v["match"]["O"] - v["mismatch"]["O"],
                        # yes-bias part of match minus none: mean shift in log(yes/no) over both questions
                        "yes_none": ((v["match"]["Opos"] - v["none"]["Opos"]) - (v["match"]["Oneg"] - v["none"]["Oneg"])) / 2,
                        "yes_mis": ((v["match"]["Opos"] - v["mismatch"]["Opos"]) - (v["match"]["Oneg"] - v["mismatch"]["Oneg"])) / 2,
                        "O_none": v["none"]["O"], "O_match": v["match"]["O"], "O_mis": v["mismatch"]["O"],
                        "dlogp_match": float(np.log(max(v["match"]["pword"], 1e-30) / max(v["none"]["pword"], 1e-30))),
                        "dlogp_mis": float(np.log(max(v["mismatch"]["pword"], 1e-30) / max(v["none"]["pword"], 1e-30)))})
    mass = np.array([r["pyes"] + r["pno"] for r in sel if r["cond"] != "none"])
    return out, (float((mass >= 0.90).mean()) if len(mass) else 0.0)


def boot_mean(C, field, reps=2000):
    rng = np.random.default_rng(SEED)
    x = np.array([c[field] for c in C])
    sis, ws = [c["si"] for c in C], [c["word"] for c in C]
    b = []
    for _ in range(reps):
        cs, cw = boot_weights(sis, ws, rng)
        wgt = np.array([cs[s] * cw[w] for s, w in zip(sis, ws)], float)
        if wgt.sum() > 0:
            b.append(float((wgt * x).sum() / wgt.sum()))
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# ------------------------------------------------------------------ phases without the model
def addendum(text):
    with open(HERE / "PREREG_ADDENDUM.md", "a") as f:
        f.write(f"\n## {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n{text}\n")


def phase_decide1():
    S = {}
    for tag in MODELS:
        p = RES / tag / "gate1_test.json"
        if p.exists():
            S[tag] = json.load(open(p))
    passers = sorted([t for t in S if S[t].get("pass")], key=lambda t: -S[t]["auc"])[:2]
    json.dump({"summaries": S, "gate2_models": passers}, open(RES / "decide1.json", "w"), indent=1)
    addendum("Gate 1 on test: " + "; ".join(f"{t}: pass={S[t].get('pass')} auc={S[t].get('auc')}" for t in S)
             + f". Gate 2 candidates: {passers or 'none'}.")
    print(" ".join(passers))


def phase_select(tag):
    rows = read_jsonl(outdir(tag) / "sweep_dev.jsonl")
    tr = read_jsonl(outdir(tag) / "sweep_dev_transcribe.jsonl")
    cells = sorted({(r["layer"], r["k"]) for r in rows if r["cond"] != "none"})
    table = []
    for layer, k in cells:
        C, massfrac = contrasts(rows, layer, k)
        acc = float(np.mean([t["ok"] for t in tr if t["layer"] == layer and t["k"] == k]))
        a, b = float(np.mean([c["m_none"] for c in C])), float(np.mean([c["m_mis"] for c in C]))
        table.append({"layer": layer, "k": k, "match_minus_none": a, "match_minus_mismatch": b, "min": min(a, b),
                      "mass_frac": massfrac, "transcribe": acc, "coherent": bool(massfrac >= 0.90 and acc >= 0.90),
                      "dlogp_match": float(np.mean([c["dlogp_match"] for c in C])),
                      "dlogp_mis": float(np.mean([c["dlogp_mis"] for c in C]))})
    coh = [c for c in table if c["coherent"]]
    best = sorted(coh, key=lambda c: (-c["min"], c["k"], c["layer"]))[0] if coh else None
    run = bool(best and best["min"] > 0)
    op = {"run_test": run, "table": table}
    if best:
        op.update(layer=best["layer"], k=best["k"], dev=best)
    json.dump(op, open(outdir(tag) / "operating_point.json", "w"), indent=1)
    addendum(f"{tag}: operating point chosen on dev = " + (f"layer {best['layer']}, strength {best['k']}x "
             f"(match-none {best['match_minus_none']:.3f}, match-mismatch {best['match_minus_mismatch']:.3f}). "
             if best else "no coherent cell. ") + ("Test will run once." if run else "Test skipped."))
    for c in table:
        print(json.dumps(c))
    print("CHOSEN", json.dumps({k: v for k, v in op.items() if k != "table"}))


def phase_report():
    out = {}
    for tag in MODELS:
        d = RES / tag
        r = {}
        for name in ("plumb", "gate1_dev", "gate1_test", "operating_point"):
            if (d / f"{name}.json").exists():
                r[name] = json.load(open(d / f"{name}.json"))
        if (d / "g2_test.jsonl").exists():
            rows = read_jsonl(d / "g2_test.jsonl")
            op = r["operating_point"]
            C, massfrac = contrasts(rows, op["layer"], op["k"])
            tr = read_jsonl(d / "g2_test_transcribe.jsonl")
            g = {"n_pairs": len(C), "mass_frac": massfrac, "transcribe": float(np.mean([t["ok"] for t in tr]))}
            for f in ("m_none", "m_mis", "yes_none", "yes_mis", "dlogp_match", "dlogp_mis", "O_none", "O_match", "O_mis"):
                mu, lo, hi = boot_mean(C, f)
                g[f] = {"mean": mu, "lo": lo, "hi": hi, "sd": float(np.std([c[f] for c in C], ddof=1))}
            g1 = r["gate1_test"]
            gap = g1["mean_O_own"] - g["O_none"]["mean"]
            small = min(g["m_none"]["mean"], g["m_mis"]["mean"])
            g["gap"], g["smaller_contrast"], g["frac_of_gap"] = gap, small, small / gap if gap else None
            g["dlogp_match_frac_up"] = float(np.mean([c["dlogp_match"] > 0 for c in C]))
            g["pass"] = bool(g["m_none"]["lo"] > 0 and g["m_mis"]["lo"] > 0 and g["transcribe"] >= 0.90)
            g["size_ok"] = bool(gap > 0 and small >= 0.2 * gap)
            r["gate2_test"] = g
        if (d / "free_graded.jsonl").exists():
            G = read_jsonl(d / "free_graded.jsonl")
            T = {(t["kind"], t["si"], t["word"]): t["O"] for t in trial_scores(read_jsonl(d / "gate1_test.jsonl"))}
            agree, n = 0, 0
            for x in G:
                o = T.get((x["kind"], x["si"], x["word"]))
                if o is None or x.get("grade") not in ("YES", "NO"):
                    continue
                n += 1
                agree += (x["grade"] == "YES") == (o > 0)
            r["free"] = {"n": n, "agree": agree, "rate": agree / n if n else None,
                         "grades": {k: sum(1 for x in G if x["kind"] == k and x.get("grade") == "YES") for k in ("own", "forced")}}
        g1p = r.get("gate1_test", {}).get("pass")
        g2 = r.get("gate2_test")
        if not g1p:
            r["verdict"] = "fails gate 1"
        elif g2 is None or not g2["pass"]:
            r["verdict"] = "READOUT-ONLY"
        else:
            r["verdict"] = "GO" if g2["size_ok"] else "WEAK"
        out[tag] = r
    json.dump(out, open(RES / "report.json", "w"), indent=1)
    print(json.dumps({t: out[t]["verdict"] for t in out}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase")
    ap.add_argument("--model")
    ap.add_argument("--split", default="dev")
    a = ap.parse_args()
    if a.phase not in ("decide1", "select", "report"):
        print("PREREG sha256", hashlib.sha256(open(HERE / "PREREG.md", "rb").read()).hexdigest(), flush=True)
    if a.phase == "decide1":
        return phase_decide1()
    if a.phase == "select":
        return phase_select(tag_of(a.model))
    if a.phase == "report":
        return phase_report()
    m = M(a.model)
    for ph in a.phase.split(","):
        t0 = time.time()
        {"plumb": lambda: phase_plumb(m), "gate1": lambda: phase_gate1(m, a.split), "vectors": lambda: phase_vectors(m),
         "sweep": lambda: phase_sweep(m), "g2test": lambda: phase_g2test(m), "free": lambda: phase_free(m)}[ph]()
        log("phase", ph, "secs", round(time.time() - t0))


if __name__ == "__main__":
    main()

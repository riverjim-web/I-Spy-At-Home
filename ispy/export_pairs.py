"""Write results/llama_late2/export/pairs.csv: one row per sentence-word pair, per run and question wording.
No model is run; it reads the stored trial rows. Columns: ids, the sentence, log probability of the forced word and
ownership score under each condition, and the two questions separately (q1 = first question, q2 = second)."""
import csv, json, pathlib
import numpy as np
import paired_check as pc
H = pathlib.Path(__file__).parent
N, E, EF, L, LF = ("none", None), ("match", "early"), ("mismatch", "early"), ("match", "late"), ("mismatch", "late")
LAB = {"A": "mean_accident", "B": "on_purpose", "C": "authorship"}
SRC = {"match": ("lists5.json", 4000), "rival": ("lists6.json", 5000), "control": ("lists7.json", 6000)}
COLS = ("run wording sentence word logp_early logp_late score_early score_late logp_none logp_early_far logp_late_far "
        "score_none score_early_far score_late_far").split()
COLS += [f"{q}_{c}" for c in ("none", "early", "late", "early_far", "late_far") for q in ("q1", "q2")] + ["sentence_text"]


def main():
    out = H / "results/llama_late2/export/pairs.csv"; out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(COLS); n = 0
        for run, (lst, base) in SRC.items():
            sents = json.load(open(H / lst))["sentences"]
            T, S, _ = pc.load(run); ks = sorted({k for _, k in T})
            for wd in sorted({a for a, _ in T}):
                O = lambda k, c: float(np.mean([T[(wd, k)][(c, q)][0] for q in ("pos", "neg")]))
                for k in ks:
                    nums = [S[k, E], S[k, L], O(k, E), O(k, L), S[k, N], S[k, EF], S[k, LF], O(k, N), O(k, EF), O(k, LF)]
                    nums += [T[(wd, k)][(c, q)][0] for c in (N, E, L, EF, LF) for q in ("pos", "neg")]
                    w.writerow([run, LAB[wd], *k] + [repr(x) for x in nums] + [sents[k[0] - base]]); n += 1
    print("wrote", out, n, "rows")


if __name__ == "__main__":
    main()

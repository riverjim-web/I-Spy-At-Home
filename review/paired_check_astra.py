"""Exploratory paired diagnostic for I-Spy. Standard library, Python 3.9+.
Run python3 paired_check.py --demo, or python3 paired_check.py pairs.csv
Export one row per unique sentence-word pair, per set and question wording.
Use unrounded joint log probabilities of the SAME forced word under matching
early and late injections (not their far controls), plus ownership scores
under those same conditions. See review.md for assumptions and limitations.
"""
import argparse
import csv
from collections import Counter, defaultdict
from math import exp, isfinite
from random import Random
from statistics import mean

HEADER = "run wording sentence word logp_early logp_late score_early score_late".split()


def read_rows(source):
    reader = csv.DictReader(source)
    if set(HEADER) - set(reader.fieldnames or ()):
        raise ValueError("Expected columns " + ",".join(HEADER))
    seen = set()
    groups = defaultdict(list)
    for row in reader:
        ids = tuple((row[k] or "").strip() for k in HEADER[:4])
        if not all(ids) or ids in seen:
            raise ValueError(f"Missing or repeated identifier on CSV line {reader.line_num}")
        seen.add(ids)
        a, b, c, d = (float(row[k]) for k in HEADER[4:])
        if not all(map(isfinite, (a, b, c, d))) or max(a, b) > 0:
            raise ValueError(f"Check numbers on CSV line {reader.line_num}")
        groups[ids[:2]].append((ids[2], ids[3], b-a, c-d))
    if not groups:
        raise ValueError("No pairs")
    return groups


def quantile(values, p):
    x = (len(values)-1)*p
    k = int(x)
    return values[k] + (x-k)*(values[min(k+1, len(values)-1)]-values[k])


def analyze(rows, nboot=5000, seed=16122026):
    # Bootstrap the entire original crossed design. Replicates are weighted
    # by sentence multiplicity times forced-word multiplicity.
    sids = sorted({s for s, _, _, _ in rows})
    wids = sorted({w for _, w, _, _ in rows})
    print(f"{len(rows)} pairs, {len(sids)} sentences, {len(wids)} forced words")
    rng = Random(seed)
    groups = [('all', rows), ('late >= early', [r for r in rows if r[2] >= 0]),
              ('late >= early + 0.5 nat', [r for r in rows if r[2] >= .5])]
    draws = [[] for _ in groups]
    for _ in range(nboot):
        sw = Counter(rng.choices(sids, k=len(sids)))
        ww = Counter(rng.choices(wids, k=len(wids)))
        for out, (_, subset) in zip(draws, groups):
            total, weight = 0., 0
            for s, w, _, gap in subset:
                wt = sw[s]*ww[w]
                total += wt*gap
                weight += wt
            if weight:
                out.append(total/weight)
    for out, (name, subset) in zip(draws, groups):
        if not subset:
            print(f"  {name}: no pairs")
            continue
        gaps = [r[3] for r in subset]
        out.sort()
        print(f"  {name}: n={len(gaps)}, mean score early - late={mean(gaps):+.5f}, "
              f"positive={sum(x>0 for x in gaps)}, zero={gaps.count(0)}, "
              f"negative={sum(x<0 for x in gaps)}")
        if out:
            print(f"    descriptive 95% percentile interval "
                  f"[{quantile(out,.025):+.5f}, {quantile(out,.975):+.5f}], "
                  f"{len(out)}/{nboot} nonempty draws")


def demo():
    import io
    print("Arithmetic from rounded v3.1 summaries")
    for early, late in [(8.75, 8.97), (11.10, 9.74), (13.04, 10.98), (5.94, 5.53)]:
        print(f"  {early:.2f} vs {late:.2f}: exp(mean gain) "
              f"{exp(early):,.1f} vs {exp(late):,.1f}, ratio {exp(early-late):.2f}")
    print("  Final row uses first token only.")
    print("  Shares of gap, percent:", [round(100*a/b, 1)
          for a, b in [(.73,2.50),(.87,2.45),(1.52,4.97),(.70,2.32),(.69,1.55)]])
    print("SYNTHETIC example only, unrelated to the actual outcomes")
    data = ",".join(HEADER) + "\n" + """toy,q,s1,w1,-4,-3,0,-1
toy,q,s1,w2,-2,-4,-1,0
toy,q,s2,w1,-2,-2,1,1
toy,q,s2,w2,-3,-1,2,1
"""
    rows = read_rows(io.StringIO(data))[('toy','q')]
    assert [r[3] for r in rows if r[2] >= 0] == [1., 0., 1.]
    analyze(rows, nboot=500)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group(required=True)
    opts.add_argument("--demo", action="store_true")
    opts.add_argument("csv_path", nargs="?")
    args = parser.parse_args()
    if args.demo:
        demo()
    else:
        with open(args.csv_path, encoding="utf-8-sig", newline="") as f:
            for key, records in read_rows(f).items():
                print(*key)
                analyze(records)

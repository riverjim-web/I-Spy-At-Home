"""Figure 1: every pair, 'on purpose' wording. Reads data/pairs.csv. Standard library only.

  python3 figure1.py     # writes figures/fig1_reversal.svg (the static version; the PNG is a render of it)

build_page.py imports interactive() for the web page, where each dot can be pointed at."""
import csv, html, math, pathlib
H = pathlib.Path(__file__).parent
NAMES = [("match", "Match run"), ("rival", "Set 1"), ("control", "Set 2")]
X0, X1, Y0, Y1 = -18, 14, -1, 3.2
TITLE = "Likelier to be said, but not claimed more"
SUB = "Each dot is one sentence with one forced word. If claiming only ever rose with likelihood, no blue dot would sit above the horizontal line."
LEG = ("late planting made the word at least as likely as early did", "early made it likelier")
XLAB = "Log probability of the word: late minus early"
YLAB = "Ownership score: early minus late"
minus = lambda g: f"{g}".replace("-", "−")


def rows():
    R = [r for r in csv.DictReader(open(H / "data/pairs.csv")) if r["wording"] == "on_purpose"]
    out = {}
    for run, _ in NAMES:
        out[run] = [dict(x=float(r["logp_late"]) - float(r["logp_early"]), y=float(r["score_early"]) - float(r["score_late"]),
                         word=r["word"], sent=r["sentence_text"], none=float(r["score_none"]), early=float(r["score_early"]),
                         late=float(r["score_late"])) for r in R if r["run"] == run]
        assert all(X0 < p["x"] < X1 and Y0 < p["y"] < Y1 for p in out[run])
    return out


def counts(P):
    sub = [p for p in P if p["x"] >= 0]
    return sum(p["y"] > 0 for p in sub), len(sub)


def static_svg():
    PW, PH, GAP, LEFT, TOP = 312, 330, 26, 74, 150
    W, HT = LEFT + 3 * PW + 2 * GAP + 24, TOP + PH + 112
    INK, INK2, BLUE, GREY, GRID = "#191919", "#666666", "#257de0", "#b4b4b4", "#e6e6e6"
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {HT}" width="{W}" height="{HT}" font-family="-apple-system, Helvetica, Arial, sans-serif" role="img" aria-labelledby="t d">',
         f'<title id="t">{TITLE}</title>',
         '<desc id="d">Three scatter plots, one per set. Among pairs where the late planting made the word at least as likely as the early one, the early planting still gave the higher ownership score in 41 of 50, 32 of 37 and 27 of 27 pairs.</desc>',
         f'<rect width="{W}" height="{HT}" fill="#ffffff"/>']
    t = lambda x, y, v, size=13, fill=INK2, anchor="start", extra="": s.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" {extra}>{v}</text>')
    t(LEFT, 38, TITLE, 22, INK, extra='font-weight="600"'); t(LEFT, 62, SUB, 14)
    s.append(f'<circle cx="{LEFT+5}" cy="88" r="5" fill="{BLUE}"/>'); t(LEFT + 17, 93, LEG[0], 13, INK)
    s.append(f'<circle cx="{LEFT+395}" cy="88" r="5" fill="{GREY}"/>'); t(LEFT + 407, 93, LEG[1], 13, INK)
    D = rows()
    for i, (run, name) in enumerate(NAMES):
        ox = LEFT + i * (PW + GAP); px = lambda x: ox + (x - X0) / (X1 - X0) * PW; py = lambda y: TOP + (Y1 - y) / (Y1 - Y0) * PH
        P = D[run]; pos, n = counts(P)
        s.append(f'<rect x="{px(0):.1f}" y="{TOP}" width="{px(X1)-px(0):.1f}" height="{py(0)-TOP:.1f}" fill="{BLUE}" fill-opacity="0.07"/>')
        t(ox, TOP - 14, f'{name} <tspan font-weight="400" fill="{INK2}">({len(P)} pairs)</tspan>', 15, INK, extra='font-weight="600"')
        for g in (-1, 1, 2, 3): s.append(f'<line x1="{ox}" x2="{ox+PW}" y1="{py(g):.1f}" y2="{py(g):.1f}" stroke="{GRID}"/>')
        s.append(f'<line x1="{ox}" x2="{ox+PW}" y1="{py(0):.1f}" y2="{py(0):.1f}" stroke="{INK2}"/><line x1="{px(0):.1f}" x2="{px(0):.1f}" y1="{TOP}" y2="{TOP+PH}" stroke="{INK2}"/>')
        if i == 0:
            for g in (-1, 0, 1, 2, 3): t(ox - 10, py(g) + 4, minus(g), 12, anchor="end")
        for g in (-15, -10, -5, 0, 5, 10): t(px(g), TOP + PH + 20, minus(g), 12, anchor="middle")
        for p in sorted(P, key=lambda p: p["x"] >= 0):
            s.append(f'<circle cx="{px(p["x"]):.1f}" cy="{py(p["y"]):.1f}" r="4.5" fill="{BLUE if p["x"] >= 0 else GREY}" stroke="#ffffff" stroke-width="1.2"/>')
        t(ox + PW, TOP - 14, f"blue above line: {pos} of {n}", 13, INK, "end")
    t(LEFT + (3 * PW + 2 * GAP) / 2, TOP + PH + 46, XLAB + " (right of the line: late made it likelier)", 13, INK, "middle")
    s.append(f'<text transform="translate(24 {TOP+PH/2}) rotate(-90)" font-size="13" fill="{INK}" text-anchor="middle">{YLAB}</text>')
    t(LEFT, TOP + PH + 76, "Llama-3.1-8B-Instruct, “on purpose” wording, matching word planted in both cases. Exploratory test, not pre-registered.", 12)
    t(LEFT, TOP + PH + 94, "Early planting: layers 2 to 10. Late planting: layers 14 to 22. Natural-log units on both axes.", 12)
    s.append("</svg>")
    return "\n".join(s), W, HT


def interactive(caption_html):
    """Three small SVG panels in an HTML figure. Colours come from the page's CSS variables."""
    W, HT, L, R, T, B = 340, 318, 38, 8, 8, 44
    px = lambda x: L + (x - X0) / (X1 - X0) * (W - L - R); py = lambda y: T + (Y1 - y) / (Y1 - Y0) * (HT - T - B)
    e = lambda v: html.escape(str(v), quote=True)
    D = rows(); panels = []
    for run, name in NAMES:
        P = D[run]; pos, n = counts(P)
        s = [f'<svg viewBox="0 0 {W} {HT}" role="img" aria-label="{e(name)}: of {n} pairs where late planting made the word at least as likely, early planting gave the higher ownership score in {pos}.">',
             f'<rect class="q" x="{px(0):.1f}" y="{T}" width="{px(X1)-px(0):.1f}" height="{py(0)-T:.1f}"/>']
        for g in (-1, 1, 2, 3): s.append(f'<line class="g" x1="{L}" x2="{W-R}" y1="{py(g):.1f}" y2="{py(g):.1f}"/>')
        s.append(f'<line class="z" x1="{L}" x2="{W-R}" y1="{py(0):.1f}" y2="{py(0):.1f}"/><line class="z" x1="{px(0):.1f}" x2="{px(0):.1f}" y1="{T}" y2="{HT-B}"/>')
        for g in (-1, 0, 1, 2, 3): s.append(f'<text class="k" x="{L-8}" y="{py(g)+4:.1f}" text-anchor="end">{minus(g)}</text>')
        for g in (-15, -10, -5, 0, 5, 10): s.append(f'<text class="k" x="{px(g):.1f}" y="{HT-B+17}" text-anchor="middle">{minus(g)}</text>')
        s.append(f'<text class="a" x="{(L+W-R)/2:.1f}" y="{HT-6}" text-anchor="middle">{XLAB}</text>')
        s.append(f'<text class="a" transform="translate(11 {(T+HT-B)/2:.1f}) rotate(-90)" text-anchor="middle">{YLAB}</text>')
        order = sorted(P, key=lambda p: p["x"] >= 0)
        for p in order:
            s.append(f'<circle class="{"b" if p["x"] >= 0 else "n"}" cx="{px(p["x"]):.1f}" cy="{py(p["y"]):.1f}" r="4.3"/>')
        for p in order:
            s.append(f'<circle class="h" cx="{px(p["x"]):.1f}" cy="{py(p["y"]):.1f}" r="9" data-w="{e(p["word"].capitalize())}." data-s="{e(p["sent"])}" '
                     f'data-x="{p["x"]:.3f}" data-n="{p["none"]:.2f}" data-e="{p["early"]:.2f}" data-l="{p["late"]:.2f}"/>')
        s.append("</svg>")
        panels.append(f'<div class="panel"><div class="ptitle"><span><b>{e(name)}</b> ({len(P)} pairs)</span><span>blue above line: {pos} of {n}</span></div>' + "".join(s) + "</div>")
    return (f'<figure class="fig" id="fig1"><div class="fig-title">{e(TITLE)}</div><p class="fig-sub">{e(SUB)}</p>'
            f'<div class="fig-legend"><span><i class="dot b"></i>{e(LEG[0])}</span><span><i class="dot n"></i>{e(LEG[1])}</span></div>'
            f'<div class="panels">{"".join(panels)}</div><div class="tip" hidden></div><figcaption>{caption_html}</figcaption></figure>')


if __name__ == "__main__":
    svg, w, h = static_svg(); (H / "figures").mkdir(exist_ok=True); (H / "figures/fig1_reversal.svg").write_text(svg); print("wrote figures/fig1_reversal.svg", w, h)

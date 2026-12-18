"""Build index.html (the web version of this essay) from README.md.

  python build_page.py    # needs markdown-it-py

The page carries the same text as README.md. Figure 1 is drawn from data/pairs.csv as live SVG, so each dot can be
pointed at; README.md shows the static render instead. Tables stay real tables. The page is one self-contained file.
"""
import html
import re
from pathlib import Path

from markdown_it import MarkdownIt

import figure1

HERE = Path(__file__).resolve().parent
REPO = "riverjim-web/I-Spy-At-Home"
TITLE = "I-Spy at Home"
SUBTITLE = "Does making a word more likely make a language model more willing to claim it?"
PAGE_TITLE = "I-Spy at Home: is the prefill introspection effect just likelihood? Concept injection in Llama-3.1-8B"
DESCRIPTION = ("An open-model test of the prefill experiment in Lindsey's 'Emergent Introspective Awareness' (2025). "
               "Injecting a word's concept vector into early layers of Llama-3.1-8B makes the model more willing to say "
               "it wrote a prefilled word on purpose. Injecting it into later layers also makes the word thousands of "
               "times likelier, yet barely changes the answer. Pre-registered, with code and data.")
KEYWORDS = ("prefill, concept injection, activation steering, LLM introspection, self-attribution, self-report, "
            "Lindsey 2025, Emergent Introspective Awareness, Llama-3.1-8B, likelihood control, pre-registered, "
            "apparent mental causation")
DATE = "2026-12-18"
EYEBROW = "Pre-registered study · Llama-3.1-8B on a Mac mini · 18 December 2026"

md = (HERE / "README.md").read_text()
body = MarkdownIt("commonmark").enable("table").render(md)
body = body.replace("<table>", '<div class="tbl"><table>').replace("</table>", "</table></div>")

# Figure 1: swap the static image and its caption paragraph for the live figure.
m = re.search(r'<p><img src="figures/fig1_reversal\.png"[^>]*></p>\s*<p><em>(Figure 1\..*?)</em></p>', body, re.S)
assert m, "figure 1 not found in README.md"
cap = m.group(1).replace("On the web page, point at a dot to see its sentence and word.", "Point at a dot, or tap it, to see its sentence and word.")
assert cap != m.group(1)
body = body[:m.start()] + figure1.interactive(cap) + body[m.end():]


def slug(mm):
    level, inner = mm.group(1), mm.group(2)
    text = re.sub(r"<[^>]+>", "", inner)
    s = re.sub(r"[^a-z0-9]+", "-", html.unescape(text).lower()).strip("-")
    return f'<h{level} id="{s}">{inner}</h{level}>'


body = re.sub(r"<h([1-4])>(.*?)</h\1>", slug, body)

css = """:root{--bg:#f6f7f5;--surface:#fff;--fg:#1c2321;--muted:#5a6662;--rule:#d9dedb;--accent:#1f6f78;--quote:#eef3f2;
--blue:#257de0;--grey:#aab1ae;
--sans:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;--mono:"IBM Plex Mono",ui-monospace,Menlo,monospace}
@media (prefers-color-scheme:dark){:root{--bg:#141917;--surface:#1b2220;--fg:#e3e8e5;--muted:#9aa7a2;--rule:#2e3835;--accent:#6cc3cc;--quote:#1d2826;--blue:#338ced;--grey:#66716d;color-scheme:dark}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.65 var(--sans)}
main{max-width:46rem;margin:0 auto;padding:40px max(16px,env(safe-area-inset-right,0px)) 64px max(16px,env(safe-area-inset-left,0px))}
.eyebrow{font:500 12px/1.5 var(--mono);letter-spacing:.06em;text-transform:uppercase;color:var(--accent);margin-bottom:8px}
.alt{font-size:.88rem;color:var(--muted);margin:0 0 24px}
h1{font-size:1.9rem;line-height:1.2;font-weight:600;text-wrap:balance;margin:0 0 16px}
h2{font-size:1.3rem;font-weight:600;margin:40px 0 10px;padding-top:14px;border-top:1px solid var(--rule)}
hr+h2{border-top:0;padding-top:0;margin-top:0}
h3{font-size:1.1rem;font-weight:600;margin:28px 0 8px}h4{font-size:1rem;font-weight:600;margin:22px 0 6px}
p,li{max-width:70ch}ul,ol{padding-left:1.3rem}li{margin:5px 0}hr{border:0;border-top:1px solid var(--rule);margin:28px 0}
a{color:var(--accent);overflow-wrap:anywhere}
.tbl{overflow-x:auto;margin:12px 0}table{border-collapse:collapse;font-size:.88rem;min-width:480px}
th,td{border-bottom:1px solid var(--rule);padding:6px 8px;text-align:left;vertical-align:top}th{font-weight:600;color:var(--muted)}
code{font:.86em var(--mono);background:var(--surface);border:1px solid var(--rule);border-radius:3px;padding:0 4px;overflow-wrap:anywhere}
pre{overflow-x:auto;background:var(--surface);border:1px solid var(--rule);border-radius:6px;padding:12px 14px;font-size:.84rem;line-height:1.5}
pre code{border:0;padding:0;background:none;font-size:1em;overflow-wrap:normal}
blockquote{margin:12px 0;padding:8px 14px;background:var(--quote);border-left:3px solid var(--accent);border-radius:0 6px 6px 0}
strong{font-weight:600}
.fig{position:relative;margin:30px 0}
.fig-title{font-size:1.15rem;font-weight:600}.fig-sub{margin:4px 0 10px;color:var(--muted);font-size:.92rem;max-width:none}
.fig-legend{display:flex;flex-wrap:wrap;gap:6px 22px;font-size:.86rem;margin-bottom:14px}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:7px}.dot.b{background:var(--blue)}.dot.n{background:var(--grey)}
.panels{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:22px 20px}
.ptitle{display:flex;flex-wrap:wrap;justify-content:space-between;gap:2px 10px;font-size:.86rem;margin-bottom:4px}.ptitle span:last-child{color:var(--muted)}
.fig svg{display:block;width:100%;height:auto;overflow:visible;touch-action:pan-y}
.fig .q{fill:var(--blue);fill-opacity:.08}.fig .g{stroke:var(--rule)}.fig .z{stroke:var(--muted)}
.fig text{font-family:var(--sans)}.fig .k{font-size:11.5px;fill:var(--muted)}.fig .a{font-size:11.5px;fill:var(--fg)}
.fig .b{fill:var(--blue);stroke:var(--bg);stroke-width:1.2}.fig .n{fill:var(--grey);stroke:var(--bg);stroke-width:1.2}
.fig .h{fill:transparent;cursor:pointer}.fig .h.on{stroke:var(--fg);stroke-width:1.6}
.tip{position:absolute;z-index:2;width:min(300px,calc(100% - 8px));background:var(--surface);color:var(--fg);border:1px solid var(--rule);border-radius:8px;
padding:9px 11px;font-size:.82rem;line-height:1.45;box-shadow:0 4px 18px rgba(0,0,0,.14);pointer-events:none}
.tip b{font-weight:600}.tip .s{color:var(--muted);margin:1px 0 6px}.tip .r{display:flex;justify-content:space-between;gap:12px}.tip .r span:last-child{font-variant-numeric:tabular-nums}
figcaption{font-size:.88rem;color:var(--muted);margin-top:12px;max-width:70ch}
@media (min-width:1080px){.fig{width:1000px;margin-left:calc(50% - 500px)}.fig figcaption{margin-left:calc((1000px - 46rem + 32px)/2)}}"""

js = """(function(){var f=document.getElementById('fig1');if(!f)return;var tip=f.querySelector('.tip'),cur=null;
function esc(s){return String(s).replace(/[&<>]/g,function(c){return{'&':'&amp;','<':'&lt;','>':'&gt;'}[c]})}
function times(x){var v=Math.exp(Math.abs(x));return v>=100?Math.round(v).toLocaleString('en')+' times':v>=10?v.toFixed(0)+' times':v.toFixed(1)+' times'}
function num(v){return String(v).replace('-','\\u2212')}
function show(h){if(cur)cur.classList.remove('on');cur=h;h.classList.add('on');var d=h.dataset,x=parseFloat(d.x);
var lk=Math.abs(x)<0.05?'about equally likely either way':(x>0?'late planting made it '+times(x)+' likelier than early did':'early planting made it '+times(x)+' likelier than late did');
tip.innerHTML='<b>'+esc(d.w)+'</b><div class="s">'+esc(d.s)+'</div><div>The word: '+lk+'.</div>'+
'<div class="r"><span>Ownership, nothing planted</span><span>'+num(d.n)+'</span></div><div class="r"><span>Ownership, early planting</span><span>'+num(d.e)+'</span></div>'+
'<div class="r"><span>Ownership, late planting</span><span>'+num(d.l)+'</span></div>';
tip.hidden=false;var fr=f.getBoundingClientRect(),r=h.getBoundingClientRect(),tw=tip.offsetWidth,th=tip.offsetHeight;
var left=r.left-fr.left+r.width/2-tw/2;left=Math.max(4,Math.min(left,fr.width-tw-4));var top=r.top-fr.top-th-8;if(top<0)top=r.bottom-fr.top+8;
tip.style.left=left+'px';tip.style.top=top+'px'}
function hide(){if(cur)cur.classList.remove('on');cur=null;tip.hidden=true}
f.addEventListener('pointerover',function(e){if(e.target.classList&&e.target.classList.contains('h'))show(e.target)});
f.addEventListener('pointerout',function(e){if(e.pointerType==='mouse'&&e.target===cur)hide()});
document.addEventListener('pointerdown',function(e){if(e.target.classList&&e.target.classList.contains('h'))show(e.target);else hide()});})();"""

e = html.escape
links = ['Plain-markdown version: <a href="README.md">README.md</a>']
meta = ""
if REPO:
    url = f"https://{REPO.split('/')[0]}.github.io/{REPO.split('/')[1]}/"
    links.append(f'Code, pre-registrations and results: <a href="https://github.com/{REPO}">github.com/{REPO}</a>')
    meta = f'<meta property="og:url" content="{url}">\n<link rel="canonical" href="{url}">\n'
page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(PAGE_TITLE)}</title>
<meta name="description" content="{e(DESCRIPTION)}">
<meta name="author" content="RiverJim">
<meta name="keywords" content="{e(KEYWORDS)}">
<meta name="citation_title" content="{e(TITLE)}: {e(SUBTITLE)}">
<meta name="citation_author" content="RiverJim">
<meta name="citation_publication_date" content="{DATE.replace("-", "/")}">
<meta property="og:type" content="article">
<meta property="og:title" content="{e(TITLE)}: {e(SUBTITLE)}">
<meta property="og:description" content="{e(DESCRIPTION)}">
<meta property="article:published_time" content="{DATE}">
{meta}<link rel="alternate" type="text/markdown" href="README.md" title="This essay as plain markdown">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>{css}</style>
</head>
<body>
<main>
<div class="eyebrow">{e(EYEBROW)}</div>
<p class="alt">{" · ".join(links)}</p>
{body}</main>
<script>{js}</script>
</body>
</html>
"""
(HERE / "index.html").write_text(page)
print("wrote index.html:", len(page), "bytes")

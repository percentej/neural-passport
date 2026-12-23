"""Figures for the preprint, drawn as plain SVG from the result files (no plotting library needed).
    python paper/make_figures.py   -> paper/fig_main.svg, paper/fig_dose.svg"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, "results", *p)
COL = {"untouched": "#9aa5b1", "transfer": "#d4a017", "wrong-skill": "#c0504d", "random": "#5b7fb5", "copy": "#7f7f7f", "grown": "#2e9e6e"}


def mean_arm(files, name, alpha=1):
    vals = []
    for f in files:
        r = json.load(open(f))
        if name == "untouched": vals.append(np.mean(r["untouched"]["test"])); continue
        ks = [k for k in r["arms"] if k.startswith("random organ #")] if name == "random" else [k for k in r["arms"] if k == name]
        if not ks: return None
        vals.append(np.mean([np.mean(next(c for c in r["arms"][k]["curve"] if c["alpha"] == alpha)["test"]) for k in ks]))
    return float(np.mean(vals))


def groups():
    G = []
    def add(label, d, seeds, names):
        fs = [R(d, f"receiver_seed{s}.json") for s in seeds]
        if all(os.path.exists(f) for f in fs):
            G.append((label, {k: mean_arm(fs, n) for k, n in names.items()}))
    base = {"untouched": "untouched", "transfer": "transfer", "wrong-skill": "wrong-skill organ", "random": "random"}
    add("Cross family, mid layer\n(exp 2, s0-2)", "exp2", [0, 1, 2], {**base, "copy": "no translation (padded copy)", "grown": "receiver-grown organ, 64 own labels"})
    add("Same family, mid layer\n(exp 3, s0-2)", "exp3_smollm17", [0, 1, 2], {**base, "copy": "no translation (truncated copy)", "grown": "receiver-grown organ, 64 own labels"})
    add("Same family, mid layer\n(H1, s3-5)", "exp3_smollm17_repl", [3, 4, 5], {**base, "copy": "no translation (truncated copy)", "grown": "receiver-grown organ, 64 own labels"})
    v = {**base, "copy": "no translation (truncated/padded copy)", "grown": "reference: receiver-grown organ, 64 own labels"}
    add("Same family, last layer\n(H3, s3-5)", "vocab_smollm17", [3, 4, 5], v)
    add("Cross family, last layer\n(H4, s3-5)", "vocab_qwen", [3, 4, 5], v)
    add("Same family, last layer\n(H6, s6-11)", "vocab_smollm17_h6", [6, 7, 8, 9, 10, 11], v)
    add("Cross family, last layer\n(H7, s6-11)", "vocab_qwen_h7", [6, 7, 8, 9, 10, 11], v)
    return G


def fig_main():
    G = groups(); keys = ["untouched", "transfer", "wrong-skill", "random", "copy", "grown"]
    W, H, ml, mb, mt = max(120 + 180 * len(G), 800), 380, 60, 70, 40; ph = H - mb - mt; bw = 18
    y = lambda v: mt + ph * (1 - v)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Helvetica, Arial" font-size="11">',
         f'<rect width="{W}" height="{H}" fill="white"/>']
    for t in [0, 0.25, 0.5, 0.75, 1]:
        s.append(f'<line x1="{ml}" x2="{W-10}" y1="{y(t)}" y2="{y(t)}" stroke="#e5e5e5"/><text x="{ml-6}" y="{y(t)+4}" text-anchor="end">{t:.2f}</text>')
    s.append(f'<line x1="{ml}" x2="{W-10}" y1="{y(0.25)}" y2="{y(0.25)}" stroke="#555" stroke-dasharray="4 3"/><text x="{W-12}" y="{y(0.25)-4}" text-anchor="end" fill="#555">chance</text>')
    s.append(f'<text x="16" y="{mt+ph/2}" transform="rotate(-90 16 {mt+ph/2})" text-anchor="middle">test accuracy (208 words)</text>')
    for gi, (lab, vals) in enumerate(G):
        x0 = ml + 30 + gi * 180
        for ki, k in enumerate(keys):
            v = vals.get(k)
            if v is None: continue
            x = x0 + ki * (bw + 2)
            s.append(f'<rect x="{x}" y="{y(v)}" width="{bw}" height="{y(0)-y(v)}" fill="{COL[k]}"><title>{k}: {v:.3f}</title></rect>')
        for li, line in enumerate(lab.split("\n")):
            s.append(f'<text x="{x0+60}" y="{H-mb+18+13*li}" text-anchor="middle">{line}</text>')
    for ki, k in enumerate(keys):
        lbl = {"copy": "no translation", "grown": "receiver grows own (64 labels)"}.get(k, k if k != "random" else "random (5)")
        s.append(f'<rect x="{ml+10+ki*120}" y="10" width="10" height="10" fill="{COL[k]}"/><text x="{ml+24+ki*120}" y="19">{lbl}</text>')
    s.append("</svg>"); open(os.path.join(ROOT, "paper", "fig_main.svg"), "w").write("\n".join(s))


def fig_dose():
    panels = [("Cross family (exp 2)", "exp2", [0, 1, 2]), ("Same family (exp 3 + H1, s0-5)", None, None)]
    curves = []
    for title, d, seeds in panels:
        fs = [R("exp2", f"receiver_seed{s}.json") for s in [0, 1, 2]] if d else \
             [R("exp3_smollm17", f"receiver_seed{s}.json") for s in [0, 1, 2]] + [R("exp3_smollm17_repl", f"receiver_seed{s}.json") for s in [3, 4, 5]]
        fs = [f for f in fs if os.path.exists(f)]
        if not fs: continue
        al = [0.25, 0.5, 1, 2, 4]
        curves.append((title, {n: [mean_arm(fs, n, a) for a in al] for n in ["transfer", "wrong-skill organ", "random"]}, al, len(fs)))
    W, H = 360 * len(curves) + 40, 300
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Helvetica, Arial" font-size="11">', f'<rect width="{W}" height="{H}" fill="white"/>']
    cmap = {"transfer": COL["transfer"], "wrong-skill organ": COL["wrong-skill"], "random": COL["random"]}
    for pi, (title, cv, al, n) in enumerate(curves):
        ox, oy, pw, ph = 50 + pi * 360, 40, 290, 210
        X = lambda i: ox + pw * i / (len(al) - 1); Y = lambda v: oy + ph * (1 - v / 0.6)
        s.append(f'<text x="{ox+pw/2}" y="20" text-anchor="middle" font-weight="bold">{title} ({n} seeds)</text>')
        for t in [0, 0.2, 0.4, 0.6]:
            s.append(f'<line x1="{ox}" x2="{ox+pw}" y1="{Y(t)}" y2="{Y(t)}" stroke="#e5e5e5"/><text x="{ox-6}" y="{Y(t)+4}" text-anchor="end">{t:.1f}</text>')
        for i, a in enumerate(al):
            s.append(f'<text x="{X(i)}" y="{oy+ph+16}" text-anchor="middle">α={a}</text>')
        for name, ys in cv.items():
            pts = " ".join(f"{X(i)},{Y(v)}" for i, v in enumerate(ys))
            s.append(f'<polyline points="{pts}" fill="none" stroke="{cmap[name]}" stroke-width="2"/>')
            s += [f'<circle cx="{X(i)}" cy="{Y(v)}" r="3" fill="{cmap[name]}"><title>{name} α={al[i]}: {v:.3f}</title></circle>' for i, v in enumerate(ys)]
    for i, (name, c) in enumerate(cmap.items()):
        s.append(f'<rect x="{60+i*150}" y="{H-22}" width="10" height="10" fill="{c}"/><text x="{74+i*150}" y="{H-13}">{name if name != "random" else "random organs (mean of 5)"}</text>')
    s.append("</svg>"); open(os.path.join(ROOT, "paper", "fig_dose.svg"), "w").write("\n".join(s))


if __name__ == "__main__":
    fig_main(); fig_dose(); print("figures written")

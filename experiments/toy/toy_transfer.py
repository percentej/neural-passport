"""Toy re-implementation of the skill-vector transfer experiment (Step 2).

The original toy code is not on this machine, so this is a RE-IMPLEMENTATION from the
written description. Numbers will not match the old ones exactly; they are reported as-is.

Setup (choices not fixed by the description are marked CHOICE):
- 48 shared functions f_k(x) = c_k . phi(x), x in [-1,1]^2, phi = 8 random Fourier
  features (CHOICE: family is an 8-dim linear space, so a skill is learnable from a vector).
- Donor: MLP [x; s(16)] -> 128 tanh -> 128 tanh -> 1. Receiver: [x; s(10)] -> 64 ReLU -> 64 ReLU -> 1.
  (CHOICE: two hidden layers of the stated width.) Weights and skill vectors trained jointly.
- NEW skills: 8 extra functions per seed, never seen by the receiver. The donor learns each one
  by fitting only a new 16-d skill vector (weights frozen) on 256 true samples.

Experiments (3 seeds; report per-seed and median):
  E1 training-free transfer of a NEW skill: linear translator fitted on the 48 shared skill
     vectors (donor 16-d -> receiver 10-d); controls: nothing added (s=0), wrong skill
     (another new skill's translated vector), donor's own R^2 on the skill.
  E2 held-out KNOWN skills: translators fitted on 40 anchors, tested on the other 8:
     linear, RBF kernel ridge, nothing added, receiver's own vector.
  E3 receiver skill vector trained (receiver weights frozen) on 500 donor answers vs 500 true answers.
  E4 sweep of the number of donor answers N in {5,10,25,50,100,250,500}, same fit as E3,
     with true-answer and nothing-added references; "answers needed" for R^2 thresholds.
R^2 = 1 - SSE/SST on 2000 fresh test inputs, averaged over the 8 new (or held-out) skills.
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(2)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "toy")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

XDIM, F, NSHARED, NNEW = 2, 8, 48, 8
NS = [5, 10, 25, 50, 100, 250, 500]
SEEDS = [0, 1, 2]


class Family:
    def __init__(self, g):
        self.Om = torch.randn(F, XDIM, generator=g) * 2.0
        self.b = torch.rand(F, generator=g) * 2 * np.pi
    def phi(self, x): return np.sqrt(2.0 / F) * torch.cos(x @ self.Om.T + self.b)
    def f(self, c, x): return self.phi(x) @ c          # c: (F,)


class Net(nn.Module):
    def __init__(self, sdim, h, act, nskill):
        super().__init__()
        self.S = nn.Parameter(torch.randn(nskill, sdim) * 0.3)
        self.mlp = nn.Sequential(nn.Linear(XDIM + sdim, h), act(), nn.Linear(h, h), act(), nn.Linear(h, 1))
    def fwd(self, x, s):                                   # x (n,2), s (sdim,) or (n,sdim)
        if s.dim() == 1: s = s.expand(x.shape[0], -1)
        return self.mlp(torch.cat([x, s], 1)).squeeze(1)


def r2(pred, y): return float(1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())
def xs(n, g): return torch.rand(n, XDIM, generator=g) * 2 - 1


def train_net(net, fam, C, g, steps=8000, per=64):
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    K = C.shape[0]
    for t in range(steps):
        x = xs(K * per, g); k = torch.arange(K).repeat_interleave(per)
        y = (fam.phi(x) * C[k]).sum(1)
        pred = net.mlp(torch.cat([x, net.S[k]], 1)).squeeze(1)
        loss = ((pred - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return float(loss)


def fit_vector(net, x, y, sdim, steps=800, lr=3e-2):
    """Fit only a new skill vector; network weights frozen."""
    for p in net.parameters(): p.requires_grad_(False)
    s = torch.zeros(sdim, requires_grad=True)
    opt = torch.optim.Adam([s], lr=lr)
    for _ in range(steps):
        loss = ((net.fwd(x, s) - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return s.detach()


def lin_translator(Sd, Sr, lam=1e-3):
    X = np.hstack([Sd, np.ones((len(Sd), 1))])
    W = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Sr)
    return lambda v: np.append(v, 1.0) @ W


def rbf_translator(Sd, Sr, lam=1e-3):
    D = ((Sd[:, None] - Sd[None]) ** 2).sum(-1); ls2 = np.median(D[D > 0])
    K = np.exp(-D / ls2); mu = Sr.mean(0)
    A = np.linalg.solve(K + lam * np.eye(len(K)), Sr - mu)
    return lambda v: np.exp(-((Sd - v) ** 2).sum(-1) / ls2) @ A + mu


def run_seed(seed):
    g = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    fam = Family(g)
    C = torch.randn(NSHARED, F, generator=g)
    Cnew = torch.randn(NNEW, F, generator=g)
    donor = Net(16, 128, nn.Tanh, NSHARED); recv = Net(10, 64, nn.ReLU, NSHARED)
    ld = train_net(donor, fam, C, g); lr_ = train_net(recv, fam, C, g)
    xt = xs(2000, g)
    with torch.no_grad():
        tr_d = np.mean([r2(donor.fwd(xt, donor.S[k]), fam.f(C[k], xt)) for k in range(NSHARED)])
        tr_r = np.mean([r2(recv.fwd(xt, recv.S[k]), fam.f(C[k], xt)) for k in range(NSHARED)])
    log(f"seed {seed}: trained. shared-skill R2 donor {tr_d:.3f} receiver {tr_r:.3f} (final loss {ld:.4f}/{lr_:.4f})")
    Sd = donor.S.detach().numpy(); Sr = recv.S.detach().numpy()
    res = {"seed": seed, "shared_r2_donor": tr_d, "shared_r2_receiver": tr_r}

    # donor learns each new skill from 256 true samples
    sd_new = []
    for j in range(NNEW):
        x = xs(256, g); sd_new.append(fit_vector(donor, x, fam.f(Cnew[j], x), 16))
    ev = lambda net, s, j: r2(net.fwd(xt, torch.as_tensor(s, dtype=torch.float32)), fam.f(Cnew[j], xt))
    with torch.no_grad():
        res["E1_donor_own_new"] = np.mean([ev(donor, sd_new[j], j) for j in range(NNEW)])
        T = lin_translator(Sd, Sr)
        res["E1_linear_translator_new"] = np.mean([ev(recv, T(sd_new[j].numpy()), j) for j in range(NNEW)])
        res["E1_nothing_added"] = np.mean([ev(recv, np.zeros(10), j) for j in range(NNEW)])
        res["E1_wrong_skill"] = np.mean([ev(recv, T(sd_new[(j + 1) % NNEW].numpy()), j) for j in range(NNEW)])

    # E2 held-out known skills: 40 anchors / 8 held out
    perm = torch.randperm(NSHARED, generator=g).numpy(); A, H = perm[:40], perm[40:]
    Tl, Tr = lin_translator(Sd[A], Sr[A]), rbf_translator(Sd[A], Sr[A])
    evk = lambda s, k: r2(recv.fwd(xt, torch.as_tensor(s, dtype=torch.float32)), fam.f(C[k], xt))
    with torch.no_grad():
        res["E2_linear_translator_heldout"] = np.mean([evk(Tl(Sd[k]), k) for k in H])
        res["E2_rbf_translator_heldout"] = np.mean([evk(Tr(Sd[k]), k) for k in H])
        res["E2_nothing_added"] = np.mean([evk(np.zeros(10), k) for k in H])
        res["E2_receiver_own_vector"] = np.mean([evk(Sr[k], k) for k in H])

    # E3/E4: receiver vector fitted on N donor answers vs N true answers
    sweep = {"donor": {}, "true": {}}
    xpool = xs(max(NS), g)                                # nested subsets: first N of one pool
    for N in NS:
        for src in ("donor", "true"):
            vals = []
            for j in range(NNEW):
                x = xpool[:N]
                with torch.no_grad():
                    y = donor.fwd(x, sd_new[j]) if src == "donor" else fam.f(Cnew[j], x)
                s = fit_vector(recv, x, y, 10)
                with torch.no_grad(): vals.append(ev(recv, s, j))
            sweep[src][N] = float(np.mean(vals))
        log(f"seed {seed}: N={N:4d}  donor-answers R2 {sweep['donor'][N]:.3f}  true-answers R2 {sweep['true'][N]:.3f}")
    res["E3_receiver_vec_on_500_donor_answers"] = sweep["donor"][500]
    res["E3_receiver_vec_on_500_true_answers"] = sweep["true"][500]
    res["E4_sweep"] = sweep
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in res.items()}


def answers_needed(Ns, vals, thr):
    """Smallest N (log-linear interpolation of the median curve) reaching thr, else None."""
    for i, (n, v) in enumerate(zip(Ns, vals)):
        if v >= thr:
            if i == 0: return float(n)
            n0, v0 = Ns[i - 1], vals[i - 1]
            t = (thr - v0) / (v - v0)
            return float(np.exp(np.log(n0) + t * (np.log(n) - np.log(n0))))
    return None


def plot(Ns, curves, path_png):
    """matplotlib if installed; otherwise a hand-written SVG converted with macOS qlmanage."""
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name, (med, lo, hi, col) in curves.items():
            ax.plot(Ns, med, "o-", color=col, label=name); ax.fill_between(Ns, lo, hi, color=col, alpha=0.15)
        ax.set_xscale("log"); ax.set_xlabel("number of answers used to fit receiver skill vector")
        ax.set_ylabel("R² on new skill (median, min–max over 3 seeds)"); ax.legend(); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(path_png, dpi=130); return "matplotlib"
    except ImportError:
        pass
    W, Hh, L, R, Tp, B = 720, 720, 70, 30, 40, 200
    lx = lambda n: L + (np.log(n) - np.log(Ns[0])) / (np.log(Ns[-1]) - np.log(Ns[0])) * (W - L - R)
    allv = [v for c in curves.values() for arr in c[:3] for v in arr]
    y0, y1 = 0.0, 1.0   # curves only; off-scale references are stated in the note below the axis
    ly = lambda v: Tp + (y1 - v) / (y1 - y0) * (Hh - Tp - B)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{Hh}" font-family="Helvetica" font-size="12">',
         f'<rect width="{W}" height="{Hh}" fill="white"/>']
    for v in np.arange(np.ceil(y0 * 4) / 4, y1 + 1e-9, 0.25):
        s.append(f'<line x1="{L}" x2="{W-R}" y1="{ly(v):.1f}" y2="{ly(v):.1f}" stroke="#ddd"/>'
                 f'<text x="{L-8}" y="{ly(v)+4:.1f}" text-anchor="end">{v:.2f}</text>')
    for n in Ns:
        s.append(f'<line x1="{lx(n):.1f}" x2="{lx(n):.1f}" y1="{Tp}" y2="{Hh-B}" stroke="#eee"/>'
                 f'<text x="{lx(n):.1f}" y="{Hh-B+18}" text-anchor="middle">{n}</text>')
    s.append(f'<line x1="{L}" x2="{W-R}" y1="{ly(0):.1f}" y2="{ly(0):.1f}" stroke="#888"/>')
    s.append(f'<text x="{(L+W-R)/2}" y="{Hh-B+40}" text-anchor="middle">number of answers used to fit receiver skill vector (log)</text>')
    s.append(f'<text transform="translate(18,{(Tp+Hh-B)/2}) rotate(-90)" text-anchor="middle">R² on new skill (median; band = min–max, 3 seeds)</text>')
    for i, (name, (med, lo, hi, col)) in enumerate(curves.items()):
        if name.startswith("nothing"): continue
        band = " ".join(f"{lx(n):.1f},{ly(v):.1f}" for n, v in zip(Ns, hi)) + " " + \
               " ".join(f"{lx(n):.1f},{ly(v):.1f}" for n, v in zip(Ns[::-1], lo[::-1]))
        s.append(f'<polygon points="{band}" fill="{col}" fill-opacity="0.15"/>')
        s.append(f'<polyline points="{" ".join(f"{lx(n):.1f},{ly(v):.1f}" for n, v in zip(Ns, med))}" fill="none" stroke="{col}" stroke-width="2"/>')
        s += [f'<circle cx="{lx(n):.1f}" cy="{ly(v):.1f}" r="3.5" fill="{col}"/>' for n, v in zip(Ns, med)]
        s.append(f'<rect x="{L}" y="{Hh-B+62+i*22}" width="14" height="4" fill="{col}"/>'
                 f'<text x="{L+22}" y="{Hh-B+68+i*22}">{name}</text>')
    for i, t in enumerate(NOTES):
        s.append(f'<text x="{L}" y="{Hh-B+125+i*18}" fill="#444">{t}</text>')
    s.append("</svg>")
    svg = path_png[:-4] + ".svg"
    open(svg, "w").write("\n".join(s))
    os.system(f'qlmanage -t -s {W} -o "{os.path.dirname(svg)}" "{svg}" >/dev/null 2>&1')
    ql = svg + ".png"
    if os.path.exists(ql): os.replace(ql, path_png); return "svg+qlmanage"
    return "svg only (PNG conversion failed)"


NOTES = []
if __name__ == "__main__":
    if "--plot-only" in sys.argv:          # rebuild tables/plot from saved results, no training
        allres = json.load(open(os.path.join(OUT, "toy_results.json")))
        for r in allres: r["E4_sweep"] = {k: {int(n): v for n, v in d.items()} for k, d in r["E4_sweep"].items()}
    else:
        allres = []
        for sd in SEEDS:
            allres.append(run_seed(sd)); log(f"seed {sd} done")
        json.dump(allres, open(os.path.join(OUT, "toy_results.json"), "w"), indent=1)

    keys = [k for k in allres[0] if k.startswith("E") and k != "E4_sweep"] + ["shared_r2_donor", "shared_r2_receiver"]
    lines = ["| quantity | seed 0 | seed 1 | seed 2 | median |", "|---|---|---|---|---|"]
    for k in keys:
        v = [r[k] for r in allres]
        lines.append(f"| {k} | " + " | ".join(f"{x:.3f}" for x in v) + f" | {np.median(v):.3f} |")
    lines += ["", "Answers sweep (R² on new skills, receiver skill vector fitted with frozen receiver weights):", "",
              "| N | donor answers (median) | donor min–max | true answers (median) | true min–max |", "|---|---|---|---|---|"]
    curves = {}
    for src, col, label in (("donor", "#0b7a75", "donor answers"), ("true", "#c2571a", "true answers")):
        M = np.array([[r["E4_sweep"][src][N] for N in NS] for r in allres])
        curves[label] = (np.median(M, 0), M.min(0), M.max(0), col)
    nothing = np.array([r["E1_nothing_added"] for r in allres])
    curves["nothing added (ref)"] = (np.full(len(NS), np.median(nothing)), np.full(len(NS), nothing.min()), np.full(len(NS), nothing.max()), "#888888")
    for i, N in enumerate(NS):
        d, t = curves["donor answers"], curves["true answers"]
        lines.append(f"| {N} | {d[0][i]:.3f} | {d[1][i]:.3f}–{d[2][i]:.3f} | {t[0][i]:.3f} | {t[1][i]:.3f}–{t[2][i]:.3f} |")
    lines += ["", "Answers needed (log-linear interpolation of the median curve; '>500' = not reached):", "",
              "| R² threshold | donor answers | true answers |", "|---|---|---|"]
    for thr in (0.5, 0.8, 0.9, 0.95):
        a = [answers_needed(NS, list(curves[l][0]), thr) for l in ("donor answers", "true answers")]
        lines.append(f"| {thr} | " + " | ".join(">500" if x is None else f"{x:.0f}" for x in a) + " |")
    NOTES += [f"Off-scale references (median over seeds): nothing added R² = {np.median(nothing):.2f};",
              f"training-free linear translator R² = {np.median([r['E1_linear_translator_new'] for r in allres]):.2f}; "
              f"wrong skill R² = {np.median([r['E1_wrong_skill'] for r in allres]):.2f}.",
              "Bands: min–max over 3 seeds. Each point: mean R² over 8 new skills per seed."]
    how = plot(NS, curves, os.path.join(OUT, "answers_sweep.png"))
    lines += ["", f"Plot: results/toy/answers_sweep.png (rendered via {how})"]
    open(os.path.join(OUT, "toy_table.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines)); log("done")

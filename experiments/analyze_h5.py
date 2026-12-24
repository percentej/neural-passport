"""H5 (PREREG.md): rule content after same-family transport, seed-level test on fresh seeds 6-11.
    python analyze_h5.py -> results/H5_RESULTS.md"""
import json, itertools, os, numpy as np, skill_test as ST
SEEDS = [6, 7, 8, 9, 10, 11]; D = "exp3_smollm17_h5"; cats = np.array([ci for _, ci in ST.TEST])
def load(s): return json.load(open(f"results/{D}/receiver_seed{s}.json"))
def a1(r, n):
    ks = [k for k in r["arms"] if k.startswith("random organ #")] if n == "random" else [n]
    return [next(c for c in r["arms"][k]["curve"] if c["alpha"] == 1) for k in ks]
def signflip(d):
    obs = d.mean(); return float(np.mean([np.mean(d * np.array(sg)) >= obs - 1e-12 for sg in itertools.product([1, -1], repeat=len(d))]))
cv = lambda p, rule: ST.correct_vec(np.array(p), ST.TEST, rule).astype(float)
have = [s for s in SEEDS if os.path.exists(f"results/{D}/receiver_seed{s}.json")]
L = ["# H5: rule content after same-family transport (pre-registered in PREREG.md)", "",
     f"Seeds with results: {have} of {SEEDS}. DiD = [acc(T,true) − acc(W,true)] + [acc(W,wrong) − acc(T,wrong)], α = 1.", "",
     "| seed | rule | T on true | W on true | W on wrong | T on wrong | DiD | untouched | random (mean 5) | copy | animals→C: T / W / random |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
dids, boots, acc = [], [], []; rng = np.random.RandomState(0)
for s in have:
    r = load(s); S = ST.seed_setup(s); pT = a1(r, "transfer")[0]["pred"]; pW = a1(r, "wrong-skill organ")[0]["pred"]
    x = (cv(pT, S["rule"]) - cv(pW, S["rule"])) + (cv(pW, S["wrong"]) - cv(pT, S["wrong"]))
    dids.append(x.mean()); boots.append(x[rng.randint(0, len(x), (2000, len(x)))].mean(1))
    share = lambda p: float(np.mean(np.array(p)[cats == 0] == 2))
    rnd = [np.mean(c["test"]) for c in a1(r, "random")]
    acc.append((np.mean(a1(r, "transfer")[0]["test"]), np.mean(r["untouched"]["test"]), np.mean(a1(r, "wrong-skill organ")[0]["test"]), np.mean(rnd), np.mean(a1(r, "no translation (truncated copy)")[0]["test"])))
    L.append(f"| {s} | {''.join('ABCD'[k] for k in S['rule'])} | {cv(pT,S['rule']).mean():.3f} | {cv(pW,S['rule']).mean():.3f} | {cv(pW,S['wrong']).mean():.3f} | {cv(pT,S['wrong']).mean():.3f} | "
             f"{x.mean():+.3f} | {acc[-1][1]:.3f} | {acc[-1][3]:.3f} | {acc[-1][4]:.3f} | {share(pT):.2f} / {share(pW):.2f} / {np.mean([share(c['pred']) for c in a1(r,'random')]):.2f} |")
if have:
    dd = np.array(dids); b = np.mean(boots, 0); p = signflip(dd); lo, hi = np.percentile(b, [2.5, 97.5])
    ok = len(have) == 6 and p < 0.05 and lo > 0
    L += ["", f"Mean DiD {dd.mean():+.3f}; positive in {int((dd>0).sum())}/{len(dd)} seeds; exact one-sided sign-flip p = {p:.4f}; word-bootstrap 95% CI [{lo:+.3f}, {hi:+.3f}]",
          f"→ **H5 {'PASSED' if ok else ('NOT MET' if len(have) == 6 else 'INCOMPLETE')}**", ""]
    A = np.array(acc); L.append(f"Descriptive (H1 four-control rule, seed means): transfer {A[:,0].mean():.3f}, untouched {A[:,1].mean():.3f}, wrong-skill {A[:,2].mean():.3f}, random {A[:,3].mean():.3f}, no translation {A[:,4].mean():.3f}")
    p35 = []
    for s in [3, 4, 5]:
        f = f"results/exp3_smollm17_repl/receiver_seed{s}.json"
        if os.path.exists(f):
            r = json.load(open(f)); S = ST.seed_setup(s); pT = a1(r, "transfer")[0]["pred"]; pW = a1(r, "wrong-skill organ")[0]["pred"]
            p35.append(((cv(pT, S["rule"]) - cv(pW, S["rule"])) + (cv(pW, S["wrong"]) - cv(pT, S["wrong"]))).mean())
    allv = np.array(p35 + list(dids))
    L.append(f"Descriptive, seeds 3-11 pooled ({len(allv)} seeds): mean DiD {allv.mean():+.3f}, positive in {int((allv>0).sum())}/{len(allv)}, sign-flip p = {signflip(allv):.4f}")
    json.dump({"pass": bool(ok), "p_signflip": p, "ci": [float(lo), float(hi)], "dids": [float(v) for v in dd]}, open("results/H5_verdict.json", "w"), indent=1)
open("results/H5_RESULTS.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))

"""Second hypothesis family (PREREG.md): H5 (mid-layer, same family, rule content), H6 (last-layer, same family),
H7 (last-layer, cross family), all on fresh seeds 6-11. Holm-Bonferroni over the three at 0.05.
    python analyze_family2.py -> results/FAMILY2_RESULTS.md, results/family2_verdicts.json"""
import json, itertools, os, numpy as np, skill_test as ST
SEEDS = [6, 7, 8, 9, 10, 11]; BOOT = 2000; cats = np.array([ci for _, ci in ST.TEST])
H = {"H5": ("exp3_smollm17_h5", "no translation (truncated copy)", "mid-layer organ (layer 14), same family; DiD only"),
     "H6": ("vocab_smollm17_h6", "no translation (truncated/padded copy)", "last-layer organ, same family"),
     "H7": ("vocab_qwen_h7", "no translation (truncated/padded copy)", "last-layer organ, cross family")}
def a1(r, n):
    ks = [k for k in r["arms"] if k.startswith("random organ #")] if n == "random" else [n]
    return [next(c for c in r["arms"][k]["curve"] if c["alpha"] == 1) for k in ks]
def signflip(d):
    obs = d.mean(); return float(np.mean([np.mean(d * np.array(sg)) >= obs - 1e-12 for sg in itertools.product([1, -1], repeat=len(d))]))
cv = lambda p, rule: ST.correct_vec(np.array(p), ST.TEST, rule).astype(float)
L = ["# Second hypothesis family: H5, H6, H7 (pre-registered in PREREG.md), fresh seeds 6-11", ""]; V = {}
rng = np.random.RandomState(0); boots = [rng.randint(0, len(ST.TEST), (BOOT, len(ST.TEST))) for _ in SEEDS]
B = lambda v: np.mean([np.asarray(v[i], float)[boots[i]].mean(1) for i in range(len(SEEDS))], 0)
for h, (d, copy, title) in H.items():
    fs = [f"results/{d}/receiver_seed{s}.json" for s in SEEDS]
    if not all(os.path.exists(f) for f in fs):
        L += [f"## {h}: {title}: MISSING ({sum(os.path.exists(f) for f in fs)}/6 seeds)", ""]; continue
    R = [json.load(open(f)) for f in fs]; S = [ST.seed_setup(s) for s in SEEDS]
    T = [np.array(a1(r, "transfer")[0]["test"], float) for r in R]; U = [np.array(r["untouched"]["test"], float) for r in R]
    W = [np.array(a1(r, "wrong-skill organ")[0]["test"], float) for r in R]
    Rn = [np.mean([np.array(c["test"], float) for c in a1(r, "random")], 0) for r in R]; Cp = [np.array(a1(r, copy)[0]["test"], float) for r in R]
    did = [(cv(a1(r, "transfer")[0]["pred"], s_["rule"]) - cv(a1(r, "wrong-skill organ")[0]["pred"], s_["rule"]))
           + (cv(a1(r, "wrong-skill organ")[0]["pred"], s_["wrong"]) - cv(a1(r, "transfer")[0]["pred"], s_["wrong"])) for r, s_ in zip(R, S)]
    dd = np.array([x.mean() for x in did]); p_did = signflip(dd); bd = B(did)
    tr = np.array([t.mean() - x.mean() for t, x in zip(T, Rn)]); p_tr = signflip(tr)
    cmp = {}
    for k, v in (("untouched", U), ("wrong-skill", W), ("random", Rn), ("no translation", Cp)):
        x = B(T) - B(v); cmp[k] = (float(x.mean()), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)), float((x <= 0).mean()))
    if h == "H5":
        ok = p_did < 0.05 and np.percentile(bd, 2.5) > 0; p = p_did
    else:
        ok = all(c[1] > 0 for c in cmp.values()) and p_tr < 0.05 and p_did < 0.05; p = max([c[3] for c in cmp.values()] + [p_tr, p_did])
    V[h] = {"pass_rule": bool(ok), "p": float(p), "dids": dd.tolist(), "p_did": p_did, "p_transfer_random_seeds": p_tr, "cmp": cmp}
    L += [f"## {h}: {title}", "", "| seed | rule | untouched | transfer | wrong-skill | random (5) | no translation | DiD |", "|---|---|---|---|---|---|---|---|"]
    for i, s in enumerate(SEEDS):
        L.append(f"| {s} | {''.join('ABCD'[k] for k in S[i]['rule'])} | {U[i].mean():.3f} | {T[i].mean():.3f} | {W[i].mean():.3f} | {Rn[i].mean():.3f} | {Cp[i].mean():.3f} | {dd[i]:+.3f} |")
    L.append(f"| mean | | {np.mean([u.mean() for u in U]):.3f} | {np.mean([t.mean() for t in T]):.3f} | {np.mean([w.mean() for w in W]):.3f} | {np.mean([x.mean() for x in Rn]):.3f} | {np.mean([x.mean() for x in Cp]):.3f} | {dd.mean():+.3f} |")
    L += ["", "transfer vs " + "; ".join(f"{k} {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]" for k, c in cmp.items()),
          f"seed-level: transfer > random in {int((tr>0).sum())}/6 (sign-flip p {p_tr:.4f}); DiD > 0 in {int((dd>0).sum())}/6 (sign-flip p {p_did:.4f}), DiD word-bootstrap CI [{np.percentile(bd,2.5):+.3f}, {np.percentile(bd,97.5):+.3f}]",
          f"→ own rule **{'PASSED' if ok else 'NOT MET'}**, hypothesis p = {p:.4f}", ""]
order = sorted(V, key=lambda h: V[h]["p"]); alive = True
L += ["## Holm-Bonferroni over H5-H7 (family-wise 0.05; missing = not rejected)", "", "| hypothesis | own rule | p | threshold | confirmed |", "|---|---|---|---|---|"]
for i, h in enumerate(order):
    thr = 0.05 / (3 - i); conf = alive and V[h]["pass_rule"] and V[h]["p"] <= thr; alive = alive and conf; V[h]["holm_confirmed"] = bool(conf)
    L.append(f"| {h} | {'PASSED' if V[h]['pass_rule'] else 'NOT MET'} | {V[h]['p']:.4f} | {thr:.4f} | {'**YES**' if conf else 'no'} |")
open("results/FAMILY2_RESULTS.md", "w").write("\n".join(L) + "\n"); json.dump(V, open("results/family2_verdicts.json", "w"), indent=1); print("\n".join(L))

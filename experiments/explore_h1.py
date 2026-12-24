"""EXPLORATORY (not pre-registered) checks of H1, written after seeing the H1 result:
(1) seed-level evidence: exact sign-flip test over seeds of the mean (transfer - control);
(2) answer pattern per category: does the transplanted organ move answers TOWARDS the rule, or just shift letter bias?"""
import json, itertools, numpy as np, skill_test as ST
cats = np.array([ci for _, ci in ST.TEST])
def load(d, s): return json.load(open(f"results/{d}/receiver_seed{s}.json"))
def a1(r, n):
    ks = [k for k in r["arms"] if k.startswith("random organ #")] if n == "random" else [n]
    return [next(c for c in r["arms"][k]["curve"] if c["alpha"] == 1) for k in ks]
def signflip(d):
    obs = d.mean(); n = len(d)
    vals = [np.mean(d * np.array(sg)) for sg in itertools.product([1, -1], repeat=n)]
    return float(np.mean([v >= obs - 1e-12 for v in vals]))
rows = []
for d, ss in (("exp3_smollm17", [0, 1, 2]), ("exp3_smollm17_repl", [3, 4, 5])):
    for s in ss:
        r = load(d, s); t = np.mean(a1(r, "transfer")[0]["test"]); rnd = np.mean([np.mean(c["test"]) for c in a1(r, "random")])
        u = np.mean(r["untouched"]["test"]); w = np.mean(a1(r, "wrong-skill organ")[0]["test"]); cp = np.mean(a1(r, "no translation (truncated copy)")[0]["test"])
        rows.append((s, t, u, w, rnd, cp)); print(f"seed {s}: transfer {t:.3f} untouched {u:.3f} wrong {w:.3f} random {rnd:.3f} copy {cp:.3f} | transfer-random {t-rnd:+.3f}")
R = np.array(rows)
for j, n in ((2, "untouched"), (3, "wrong-skill"), (4, "random"), (5, "no translation")):
    for lab, idx in (("seeds 3-5", slice(3, 6)), ("seeds 0-5", slice(0, 6))):
        dd = R[idx, 1] - R[idx, j]
        print(f"seed-level transfer - {n} ({lab}): mean {dd.mean():+.3f}, positive in {int((dd > 0).sum())}/{len(dd)} seeds, exact sign-flip p (one-sided) = {signflip(dd):.3f}")
print("\nAnswer pattern, seeds 3-5 (rows: animal / food / country / job; columns: predicted A B C D; * = the rule's letter)")
for s in [3, 4, 5]:
    r = load("exp3_smollm17_repl", s); S = ST.seed_setup(s)
    print(f"-- seed {s}: rule {''.join('ABCD'[x] for x in S['rule'])}, wrong rule {''.join('ABCD'[x] for x in S['wrong'])}")
    for n, p in (("untouched", r["untouched"]["pred"]), ("transfer", a1(r, "transfer")[0]["pred"]), ("wrong", a1(r, "wrong-skill organ")[0]["pred"])):
        p = np.array(p)
        cells = []
        for ci in range(4):
            cnt = [int(((cats == ci) & (p == k)).sum()) for k in range(4)]
            cells.append(" ".join(f"{c:2d}{'*' if k == S['rule'][ci] else ' '}" for k, c in enumerate(cnt)))
        print(f"   {n:9s} " + " | ".join(cells))

print("\n(3) Rule specificity (difference-in-differences; cancels any push the two trained organs share):")
print("    DiD = [acc(T,true) - acc(W,true)] + [acc(W,wrong) - acc(T,wrong)];  T = moved true organ, W = moved wrong organ")
rng = np.random.RandomState(0); dids = []; boots = []
for d, ss in (("exp3_smollm17_repl", [3, 4, 5]),):
    for s in ss:
        r = load(d, s); S = ST.seed_setup(s)
        pT = np.array(a1(r, "transfer")[0]["pred"]); pW = np.array(a1(r, "wrong-skill organ")[0]["pred"])
        cv = lambda p, rule: ST.correct_vec(p, ST.TEST, rule).astype(float)
        x = (cv(pT, S["rule"]) - cv(pW, S["rule"])) + (cv(pW, S["wrong"]) - cv(pT, S["wrong"]))
        dids.append(x.mean()); idx = rng.randint(0, len(x), (2000, len(x))); boots.append(x[idx].mean(1))
        print(f"    seed {s}: T on true {cv(pT,S['rule']).mean():.3f}, W on true {cv(pW,S['rule']).mean():.3f}, W on wrong {cv(pW,S['wrong']).mean():.3f}, T on wrong {cv(pT,S['wrong']).mean():.3f} -> DiD {x.mean():+.3f}")
b = np.mean(boots, 0); dd = np.array(dids)
print(f"    seeds 3-5: DiD {dd.mean():+.3f}, word-bootstrap 95% CI [{np.percentile(b,2.5):+.3f}, {np.percentile(b,97.5):+.3f}], positive in {(dd>0).sum()}/3 seeds, sign-flip p = {signflip(dd):.3f}")
print("\n(4) Share of ANIMAL test words answered 'C', per arm (seeds 3-5):")
for s in [3, 4, 5]:
    r = load("exp3_smollm17_repl", s)
    share = lambda p: float(np.mean(np.array(p)[cats == 0] == 2))
    rs = [share(c["pred"]) for c in a1(r, "random")]
    print(f"    seed {s}: untouched {share(r['untouched']['pred']):.2f}, transfer {share(a1(r,'transfer')[0]['pred']):.2f}, wrong {share(a1(r,'wrong-skill organ')[0]['pred']):.2f}, "
          f"copy {share(a1(r,'no translation (truncated copy)')[0]['pred']):.2f}, random organs {np.mean(rs):.2f} (max {max(rs):.2f}); rule letter for animals: {'ABCD'[ST.seed_setup(s)['rule'][0]]}")

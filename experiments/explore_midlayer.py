"""EXPLORATORY: all 12 same-family mid-layer seeds (exp3 s0-2, H1 s3-5, H5 s6-11) vs the 9 last-layer same-family
seeds (H3 s3-5, H6 s6-11) and 9 cross-family last-layer seeds (H4 s3-5, H7 s6-11): seed-level sign-flip tests."""
import json, itertools, numpy as np, skill_test as ST
def a1(r, n):
    ks = [k for k in r["arms"] if k.startswith("random organ #")] if n == "random" else [n]
    return [next(c for c in r["arms"][k]["curve"] if c["alpha"] == 1) for k in ks]
def signflip(d):
    obs = d.mean(); return float(np.mean([np.mean(d * np.array(sg)) >= obs - 1e-12 for sg in itertools.product([1, -1], repeat=len(d))]))
def diffs(sets):
    out = []
    for d, ss in sets:
        for s in ss:
            r = json.load(open(f"results/{d}/receiver_seed{s}.json"))
            out.append(np.mean(a1(r, "transfer")[0]["test"]) - np.mean([np.mean(c["test"]) for c in a1(r, "random")]))
    return np.array(out)
for name, sets in (("mid layer, same family (12 seeds)", [("exp3_smollm17", [0, 1, 2]), ("exp3_smollm17_repl", [3, 4, 5]), ("exp3_smollm17_h5", [6, 7, 8, 9, 10, 11])]),
                   ("last layer, same family (9 seeds)", [("vocab_smollm17", [3, 4, 5]), ("vocab_smollm17_h6", [6, 7, 8, 9, 10, 11])]),
                   ("last layer, cross family (9 seeds)", [("vocab_qwen", [3, 4, 5]), ("vocab_qwen_h7", [6, 7, 8, 9, 10, 11])])):
    d = diffs(sets)
    print(f"{name}: transfer - random per seed {np.round(d, 3).tolist()}; mean {d.mean():+.3f}, sd {d.std(ddof=1):.3f}, positive {int((d > 0).sum())}/{len(d)}, exact sign-flip p {signflip(d):.4f}")

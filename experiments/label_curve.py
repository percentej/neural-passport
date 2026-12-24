"""E5 (PREREG.md, descriptive): how many of its own labels does the receiver need to match the transplant?
    python label_curve.py        -> results/label_curve.json, results/label_curve.md
Receiver SmolLM2-360M float32 on MPS; organ recipe identical to the receiver-grown reference arms."""
import json, os
import numpy as np
import torch
import skill_test as ST
import family_test as FT
import vocab_test as VT

ROOT = ST.ROOT; SEEDS, NS = [3, 4, 5], [4, 8, 16, 32]
TW = [w for w, _ in ST.TEST]
OUTF = os.path.join(ROOT, "results", "label_curve.json")


def main():
    tok, m, labids = FT.load("smollm", torch.float32, "mps")
    C = json.load(open(os.path.join(ROOT, "results", "exp1", "corpus.json"))); ho = set(C["heldout_texts"])
    res = json.load(open(OUTF)) if os.path.exists(OUTF) else {}
    setups = []
    m1 = os.path.join(ROOT, "results", "exp3_smollm17_repl", "receiver_meta.json")
    if os.path.exists(m1):
        P = json.load(open(os.path.join(ROOT, "results", "exp3_smollm17_repl", "positions.json")))
        setups.append(("H1 layer", json.load(open(m1))["receiver_layer"], P["pos_r"], False, "exp3_smollm17_repl", "receiver-grown organ, 64 own labels"))
    m3 = os.path.join(ROOT, "results", "vocab_smollm17", "receiver_meta.json")
    if os.path.exists(m3):
        dm = json.load(open(os.path.join(ROOT, "results", "vocab_smollm17", "donor_meta.json")))
        setups.append(("H3 layer", json.load(open(m3))["receiver_layer"], dm["pos_r"], True, "vocab_smollm17", "reference: receiver-grown organ, 64 own labels"))
    for name, RL, pos_r, hook_states, d, ref64 in setups:
        is_ho = np.concatenate([[i in ho] * len(p) for i, p in enumerate(pos_r)])
        Y = VT.cap_positions(tok, m, C["texts"], pos_r, RL) if hook_states else FT.hs_states(tok, m, C["texts"], pos_r, [RL])[:, 0].astype(np.float32)
        neutral = Y[~is_ho]; org = FT.Organ(m, RL); res.setdefault(name, {"layer": RL})
        for seed in SEEDS:
            S = ST.seed_setup(seed); pool = [(w, S["rule"][ci]) for w, ci in S["pool"]]
            for N in NS:
                key = f"seed{seed}_N{N}"
                if key in res[name]: continue
                W, _, _ = FT.grow(tok, m, labids, pool[:N], RL, neutral, 700 + seed + N)
                acc = float(FT.acc_with(tok, m, labids, org, W, None, 1.0, TW, ST.TEST, S["rule"]).mean())
                res[name][key] = acc; print(f"{name} (layer {RL}) seed {seed} N={N}: test {acc:.3f}", flush=True)
                json.dump(res, open(OUTF, "w"), indent=1)
            rf = json.load(open(os.path.join(ROOT, "results", d, f"receiver_seed{seed}.json")))
            res[name][f"seed{seed}_N64"] = float(np.mean(next(c for c in rf["arms"][ref64]["curve"] if c["alpha"] == 1)["test"]))
            res[name][f"seed{seed}_transfer"] = float(np.mean(next(c for c in rf["arms"]["transfer"]["curve"] if c["alpha"] == 1)["test"]))
            res[name][f"seed{seed}_untouched"] = float(np.mean(rf["untouched"]["test"]))
        json.dump(res, open(OUTF, "w"), indent=1)
    L = ["# E5: label-equivalence (descriptive)", "", "Mean test accuracy over seeds 3-5 of an organ grown in the receiver from N of its own labels.", "",
         "| setup | untouched | transfer (α=1) | N=4 | N=8 | N=16 | N=32 | N=64 | N* |", "|---|---|---|---|---|---|---|---|---|"]
    for name in res:
        r = res[name]; mean = lambda k: np.mean([r[f"seed{s}_{k}"] for s in SEEDS])
        t = mean("transfer"); curve = {N: mean(f"N{N}") for N in NS + [64]}
        nstar = next((N for N in NS + [64] if curve[N] >= t), ">64")
        L.append(f"| {name} (layer {r['layer']}) | {mean('untouched'):.3f} | {t:.3f} | " + " | ".join(f"{curve[N]:.3f}" for N in NS + [64]) + f" | {nstar} |")
    open(os.path.join(ROOT, "results", "label_curve.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    torch.manual_seed(0); np.random.seed(0); main()

"""Experiment 2 (research/IDEAS.md, Recipe A): grow the skill as a removable add-on ("organ") in the donor,
then transport it into the receiver in closed form (no training in the receiver).

THE ORGAN: a rank-8 residual adapter at ONE donor layer: after that layer, the residual h gets h + h·M with
M = Aᵀ Bᵀ (896×896, rank 8). It is trained in the donor (all donor weights frozen) on the same 64 true-label
donor items Step 3 used, with the Step-3 prompt-tuning budget (200 steps, batch 16), plus a penalty that keeps
its output near zero on ordinary text, so that it is a specific part and not a general change.

TRANSPORT (THESEUS-style functional matching, closed form): a Procrustes map T(h_d) = s(h_d − μ_d)R + μ_r
between the donor layer and a receiver layer is fitted on ordinary text (results/exp1 corpus, 12,000 matched
positions; no Zorb content). The receiver organ is the function T ∘ organ ∘ T⁻¹:
   f_r(h) = (h − μ_r) Rᵀ M R  +  s μ_d M R          (a linear map plus a constant, installed after the layer)
Donor layer fixed in advance: 14 of 24. Receiver layer: the one where this map has the best held-out R²
(label-free).

ARMS (each receiver arm is evaluated at strength multipliers ALPHAS; output = α·f_r):
  transfer            true-skill organ, transported
  transfer, trimmed   same organ keeping only the 5% donor output channels it uses most on Zorb prompts (ACT idea)
  wrong-skill organ   organ grown on the deranged rule, same pipeline              (control)
  random organ        random rank-8 organ, Frobenius norm matched, 5 draws        (control)
  no translation      donor organ copied into the receiver by padding 896→960     (control)
  old translator      transported with Step-1-style 200-sentence ridge maps        (diagnostic)
  receiver-grown organ (160 labels / 64 labels): the same adapter trained directly in the receiver
                      = how good this organ type can be, and the "just train the receiver" cost baseline.

PRECONDITION: the true-skill donor organ must reach ≥ 0.60 test accuracy in the donor, else hard stop.
PRIMARY: α = 1 (pure transport, no tuning). SECONDARY (marked label-tuned): α with best transfer-pool accuracy.
SUCCESS (fixed in advance): at α = 1, "transfer" beats receiver untouched, wrong-skill organ, random organ
(mean of 5) and no-translation, each with a paired bootstrap 95% CI entirely above 0.

Phases: python recipe_a_test.py donor | receiver | report
"""
import json, os, sys, time
os.environ.setdefault("NP_DEVICE", "cpu")
import numpy as np
import torch
import torch.nn.functional as Fn
import skill_test as ST
import transplant_test as TT

ROOT = ST.ROOT
SMOKE = os.environ.get("NP_SMOKE") == "1"
OUT = os.path.join(ROOT, "results", "exp2_smoke" if SMOKE else "exp2"); os.makedirs(OUT, exist_ok=True)
EXP1 = os.path.join(ROOT, "results", "exp1")
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

SEEDS = [0, 1, 2]
DONOR_LAYER = 14
RANK, LR, NEUTRAL_PEN = 8, 1e-3, 1.0
STEPS = ST.PT_STEPS
ALPHAS = [0.25, 0.5, 1, 2, 4]
TRIM_FRAC = 0.05
DONOR_MIN_ACC = 0.60
N_RANDOM, BOOT = 5, 2000
if SMOKE: SEEDS, STEPS, ALPHAS, N_RANDOM, DONOR_MIN_ACC = [0], 3, [1], 2, 0.0


# ---------------------------------------------------------------- the organ
class Organ:
    """Residual add-on after decoder layer `layer`: h -> h + alpha * (h @ W + c)."""
    def __init__(self, m, layer):
        self.m, self.layer, self.W, self.c, self.alpha, self.h = m, layer, None, None, 1.0, None

    def _hook(self, mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        add = h @ self.W
        if self.c is not None: add = add + self.c
        h2 = h + self.alpha * add
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

    def on(self, W, c=None, alpha=1.0):
        self.off()
        self.W = torch.as_tensor(W, dtype=torch.float32) if not torch.is_tensor(W) else W
        self.c = None if c is None else (torch.as_tensor(c, dtype=torch.float32) if not torch.is_tensor(c) else c)
        self.alpha = alpha
        self.h = self.m.model.layers[self.layer].register_forward_hook(self._hook)

    def off(self):
        if self.h is not None: self.h.remove(); self.h = None


def grow(tok, m, labids, items, layer, neutral, seed):
    """Train a rank-RANK residual adapter at `layer` on (word, label_index) items; model frozen.
    neutral: (n, d) ordinary-text residual states at that layer (adapter output there is penalised)."""
    g = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    d = m.config.hidden_size
    A = (torch.randn(RANK, d) / d ** 0.5).requires_grad_(True)
    B = torch.zeros(d, RANK, requires_grad=True)
    opt = torch.optim.AdamW([A, B], lr=LR, weight_decay=0.0)
    for p in m.parameters(): p.requires_grad_(False)
    org = Organ(m, layer); Nt = torch.as_tensor(neutral, dtype=torch.float32)
    for t in range(STEPS):
        W = A.T @ B.T; org.on(W)
        bi = torch.randint(0, len(items), (ST.BATCH,), generator=g).tolist()
        loss = Fn.cross_entropy(ST.batch_logits(tok, m, "cpu", [items[i][0] for i in bi], None),
                                labids[[items[i][1] for i in bi]])
        ni = torch.randint(0, len(Nt), (64,), generator=g)
        pen = ((Nt[ni] @ W) ** 2).sum(1).mean() / (Nt[ni] ** 2).sum(1).mean()
        tot = loss + NEUTRAL_PEN * pen
        opt.zero_grad(); tot.backward(); opt.step()
    org.off()
    return (A.T @ B.T).detach().numpy(), float(loss.detach()), float(pen.detach())


def acc_with(tok, m, labids, org, W, c, alpha, words, items, rule):
    if W is None: org.off()
    else: org.on(W, c, alpha)
    cv = ST.correct_vec(ST.predict(tok, m, "cpu", labids, words), items, rule)
    org.off(); return cv


@torch.no_grad()
def last_states(tok, m, words, layer):
    return TT.word_states(tok, m, words, [layer])[:, 0]


# ---------------------------------------------------------------- phase: donor
def phase_donor():
    tok, m, dev, labids = ST.load("qwen")
    j = TT.DONOR_LAYERS.index(DONOR_LAYER)
    C = json.load(open(os.path.join(EXP1, "corpus.json")))
    ho = set(C["heldout_texts"]); counts = [len(p) for p in C["pos_donor"]]
    is_ho = np.concatenate([[i in ho] * c for i, c in enumerate(counts)])
    Xd = np.load(os.path.join(EXP1, "donor_corpus_states.npy"))[:, j].astype(np.float32)
    neutral = Xd[~is_ho]
    org = Organ(m, DONOR_LAYER); tw = [w for w, _ in ST.TEST]
    for seed in SEEDS:
        fp = os.path.join(OUT, f"donor_organ_seed{seed}.npz")
        if os.path.exists(fp): log(f"seed {seed} donor organs exist, skipping"); continue
        S = ST.seed_setup(seed); res = {}
        base = ST.correct_vec(ST.predict(tok, m, dev, labids, tw), ST.TEST, S["rule"])
        for skill, rule in (("true", S["rule"]), ("wrong", S["wrong"])):
            items = [(w, rule[ci]) for w, ci in S["donor_items"]]
            W, loss, pen = grow(tok, m, labids, items, DONOR_LAYER, neutral, 500 + seed + (0 if skill == "true" else 50))
            cv = acc_with(tok, m, labids, org, W, None, 1.0, tw, ST.TEST, rule)
            dmg = None
            res[f"{skill}_W"] = W
            log(f"seed {seed} donor {skill}-skill organ: test acc on its own rule {cv.mean():.3f} (donor untouched on true rule {base.mean():.3f}), "
                f"loss {loss:.3f}, ordinary-text output ratio {pen:.4f}, ‖M‖ {np.linalg.norm(W):.3f}")
            res[f"{skill}_donor_test_acc"] = float(cv.mean())
        # trim (ACT): donor output channels the true organ uses most on Zorb prompts of the transfer pool
        Hp = last_states(tok, m, [w for w, _ in S["pool"]], DONOR_LAYER)
        energy = ((Hp @ res["true_W"]) ** 2).sum(0)
        keep = np.argsort(-energy)[: int(TRIM_FRAC * len(energy))]
        Wt = np.zeros_like(res["true_W"]); Wt[:, keep] = res["true_W"][:, keep]
        res["trim_W"] = Wt
        res["trim_energy_kept"] = float(energy[keep].sum() / energy.sum())
        cvt = acc_with(tok, m, labids, org, Wt, None, 1.0, tw, ST.TEST, S["rule"])
        res["trim_donor_test_acc"] = float(cvt.mean())
        log(f"seed {seed} trimmed organ: {len(keep)} of {len(energy)} channels hold {res['trim_energy_kept']:.2f} of its output energy; donor test acc {cvt.mean():.3f}")
        res["donor_base_test_acc"] = float(base.mean())
        np.savez(fp, **res)
    ST.free(m)


# ---------------------------------------------------------------- phase: receiver
def phase_receiver():
    tok, m, dev, labids = ST.load("smollm")
    C = json.load(open(os.path.join(EXP1, "corpus.json")))
    ho = set(C["heldout_texts"]); counts = [len(p) for p in C["pos_recv"]]
    is_ho = np.concatenate([[i in ho] * c for i, c in enumerate(counts)])
    j = TT.DONOR_LAYERS.index(DONOR_LAYER)
    Xd = np.load(os.path.join(EXP1, "donor_corpus_states.npy"))[:, j].astype(np.float32)
    Yr = TT.text_states(tok, m, C["texts"], C["pos_recv"], TT.RECV_LAYERS).astype(np.float32)
    r2s = {}
    for i, l in enumerate(TT.RECV_LAYERS):
        P = TT.procrustes(Xd[~is_ho], Yr[~is_ho, i])
        r2s[l] = TT.r2((Xd[is_ho] - P["mx"]) @ P["R"] * P["s"] + P["my"], Yr[is_ho, i])
    RL = max(r2s, key=r2s.get); i = TT.RECV_LAYERS.index(RL)
    P = TT.procrustes(Xd[~is_ho], Yr[~is_ho, i]); neutral_r = Yr[~is_ho, i]
    # old translator: 200-sentence ridge maps both ways (Step 1 style)
    A_d = np.load(os.path.join(EXP1, "donor_anchor200_states.npy"))[:, j]
    A_r = TT.sentence_last_states(tok, m, TT.step1_anchor_sentences(), [RL])[:, 0]
    fwd, bwd = TT.ridge200(A_d, A_r), TT.ridge200(A_r, A_d)
    meta = {"receiver_layer": RL, "R2_by_receiver_layer": r2s,
            "R2_old_fwd": TT.r2((Xd[is_ho] - fwd["mx"]) @ fwd["W"] + fwd["my"], Yr[is_ho, i])}
    log(f"donor layer {DONOR_LAYER} -> receiver layer {RL}: held-out R2 {r2s[RL]:.3f} (old 200-sentence map {meta['R2_old_fwd']:.3f})")
    del Yr, Xd
    json.dump(meta, open(os.path.join(OUT, "receiver_meta.json"), "w"), indent=1, default=str)

    R, s, mx, my = P["R"], P["s"], P["mx"], P["my"]
    def theseus(M):                  # f_r(h) = (h - my) Rᵀ M R + s·mx M R
        L = R.T @ M @ R
        return L, s * mx @ M @ R - my @ L
    def old(M):                      # f_r(h) = (g(h)) M W_f, g = ridge r->d, output direction via ridge d->r (linear part)
        Gm = bwd["W"] @ M @ fwd["W"]
        return Gm, (bwd["my"] - bwd["mx"] @ bwd["W"]) @ M @ fwd["W"]
    def pad(M):
        Z = np.zeros((m.config.hidden_size,) * 2, np.float32); d = M.shape[0]; Z[:d, :d] = M; return Z, None

    org = Organ(m, RL); tw = [w for w, _ in ST.TEST]
    C_ho = [C["texts"][k] for k in sorted(ho)]
    base_nll = TT.neutral_nll(tok, m, C_ho)
    for seed in SEEDS:
        fpath = os.path.join(OUT, f"receiver_seed{seed}.json")
        if os.path.exists(fpath): log(f"seed {seed} done, skipping"); continue
        S = ST.seed_setup(seed); D = np.load(os.path.join(OUT, f"donor_organ_seed{seed}.npz"))
        if D["true_donor_test_acc"] < DONOR_MIN_ACC:
            raise SystemExit(f"HARD STOP: donor organ reached only {D['true_donor_test_acc']:.3f} < {DONOR_MIN_ACC}")
        pw = [w for w, _ in S["pool"]]
        arms = {"transfer": theseus(D["true_W"]), "transfer, trimmed (5% channels)": theseus(D["trim_W"]),
                "wrong-skill organ": theseus(D["wrong_W"]), "no translation (padded copy)": pad(D["true_W"]),
                "old translator (200-sentence ridge)": old(D["true_W"])}
        rs = np.random.RandomState(900 + seed); nrm = np.linalg.norm(D["true_W"])
        for k in range(N_RANDOM):
            Mr = rs.randn(D["true_W"].shape[0], RANK) @ rs.randn(RANK, D["true_W"].shape[0])
            arms[f"random organ #{k}"] = theseus(Mr / np.linalg.norm(Mr) * nrm)
        # receiver-grown organs (the same adapter trained in the receiver): quality ceiling and cost baseline
        true_pool = [(w, S["rule"][ci]) for w, ci in S["pool"]]
        for name, items in (("receiver-grown organ, 160 own labels", true_pool),
                            ("receiver-grown organ, 64 own labels", true_pool[:64])):
            W, _, _ = grow(tok, m, labids, items, RL, neutral_r, 700 + seed + len(items))
            arms[name] = (W, None)
        res = {"untouched": {"test": ST.correct_vec(ST.predict(tok, m, dev, labids, tw), ST.TEST, S["rule"]).tolist()}, "arms": {}}
        log(f"seed {seed}: untouched {np.mean(res['untouched']['test']):.3f}")
        for name, (W, c) in arms.items():
            curve = []
            for a in ALPHAS:
                org.on(W, c, a); dmg = TT.neutral_nll(tok, m, C_ho) - base_nll; org.off()
                val = acc_with(tok, m, labids, org, W, c, a, pw, S["pool"], S["rule"]).mean()
                te = acc_with(tok, m, labids, org, W, c, a, tw, ST.TEST, S["rule"])
                curve.append({"alpha": a, "damage": float(dmg), "val": float(val), "test": te.tolist()})
            sec = max(curve, key=lambda c_: (c_["val"], -abs(np.log(c_["alpha"]))))
            res["arms"][name] = {"curve": curve, "secondary_alpha": sec["alpha"]}
            p = next(c_ for c_ in curve if c_["alpha"] == 1)
            log(f"seed {seed} {name}: α=1 test {np.mean(p['test']):.3f} (damage {p['damage']:+.3f}); "
                f"label-tuned α={sec['alpha']} test {np.mean(sec['test']):.3f}")
        json.dump(res, open(fpath, "w"))
    ST.free(m)


# ---------------------------------------------------------------- phase: report
def phase_report():
    R = [json.load(open(os.path.join(OUT, f"receiver_seed{s}.json"))) for s in SEEDS]
    Dn = [np.load(os.path.join(OUT, f"donor_organ_seed{s}.npz")) for s in SEEDS]
    meta = json.load(open(os.path.join(OUT, "receiver_meta.json")))
    S3 = [dict(zip([str(n) for n in z["names"]], z["correct"])) for z in
          [np.load(os.path.join(ROOT, "results", "step3", f"receiver_seed{s}.npz")) for s in SEEDS]]
    nI = len(ST.TEST); rng = np.random.RandomState(0); boots = [rng.randint(0, nI, (BOOT, nI)) for _ in SEEDS]
    base = [np.array(r["untouched"]["test"], float) for r in R]
    ora = [S3[i]["oracle LoRA true labels @2048B"].astype(float) for i in range(len(SEEDS))]
    B = lambda v: np.mean([v[i][boots[i]].mean(1) for i in range(len(SEEDS))], 0)
    ci = lambda x: (np.percentile(x, 2.5), np.percentile(x, 97.5))
    at = lambda arm, a: np.array(next(c for c in arm["curve"] if c["alpha"] == a)["test"], float)

    def vecs(name, which):
        out = []
        for r in R:
            ks = [k for k in r["arms"] if k.startswith("random organ")] if name == "random organ (5 draws)" else [name]
            out.append(np.mean([at(r["arms"][k], 1 if which == "primary" else r["arms"][k]["secondary_alpha"]) for k in ks], 0))
        return out

    names = ["transfer", "transfer, trimmed (5% channels)", "wrong-skill organ", "random organ (5 draws)",
             "no translation (padded copy)", "old translator (200-sentence ridge)",
             "receiver-grown organ, 160 own labels", "receiver-grown organ, 64 own labels"]
    Bb, Bo = B(base), B(ora); mb = np.mean([b.mean() for b in base])
    L = ["# Experiment 2 (Recipe A) results (auto-generated by `python recipe_a_test.py report`)", "",
         f"Test: {nI} words, seeds {SEEDS}, chance 0.25. TE uses Step 3's oracle (LoRA, 160 true labels).", "",
         f"Organ at donor layer {DONOR_LAYER} → receiver layer {meta['receiver_layer']}; translator held-out R² "
         f"{meta['R2_by_receiver_layer'][str(meta['receiver_layer'])]:.3f} (old 200-sentence map {meta['R2_old_fwd']:.3f}).", "",
         "Donor organs (test accuracy inside the donor):", ""]
    for s, D in zip(SEEDS, Dn):
        L.append(f"- seed {s}: donor untouched {float(D['donor_base_test_acc']):.3f}; true-skill organ {float(D['true_donor_test_acc']):.3f}; "
                 f"wrong-skill organ {float(D['wrong_donor_test_acc']):.3f} (on its own rule); trimmed organ {float(D['trim_donor_test_acc']):.3f} "
                 f"(5% of channels, {float(D['trim_energy_kept']):.2f} of output energy)")
    for which, title in (("primary", "PRIMARY: α = 1 (pure transport, nothing tuned)"),
                         ("secondary", "SECONDARY (label-tuned: α chosen by transfer-pool accuracy)")):
        V = {n: vecs(n, which) for n in names}; Bv = {n: B(V[n]) for n in names}
        L += ["", f"## {title}", "", "| arm | seed 0 | seed 1 | seed 2 | mean | Δ vs untouched [95% CI] | TE |", "|---|---|---|---|---|---|---|",
              "| receiver untouched | " + " | ".join(f"{b.mean():.3f}" for b in base) + f" | {mb:.3f} | – | 0.00 |"]
        for n in names:
            acc = [v.mean() for v in V[n]]; d = Bv[n] - Bb; te = (Bv[n] - Bb) / (Bo - Bb)
            L.append(f"| {n} | " + " | ".join(f"{x:.3f}" for x in acc) + f" | {np.mean(acc):.3f} | {np.mean(acc)-mb:+.3f} "
                     f"[{ci(d)[0]:+.3f}, {ci(d)[1]:+.3f}] | {te.mean():+.2f} |")
        L += ["", "Transfer vs each control (paired difference, 95% CI):", ""]
        ctrls = ["wrong-skill organ", "random organ (5 draws)", "no translation (padded copy)"]
        for c in ctrls:
            d = Bv["transfer"] - Bv[c]; L.append(f"- vs {c}: {d.mean():+.3f} [{ci(d)[0]:+.3f}, {ci(d)[1]:+.3f}]")
        nte = (Bv["transfer"] - Bv["wrong-skill organ"]) / (Bo - Bb)
        L.append(f"- NTE: {nte.mean():+.2f} [{ci(nte)[0]:+.2f}, {ci(nte)[1]:+.2f}]")
        if which == "primary":
            ok = ci(Bv["transfer"] - Bb)[0] > 0 and all(ci(Bv["transfer"] - Bv[c])[0] > 0 for c in ctrls)
            L += ["", f"**Pre-registered success rule: {'PASSED' if ok else 'NOT MET'}**"]
    L += ["", "## Strength curves (mean over seeds; α: damage nats/token, test acc)", ""]
    for n in [x for x in names if not x.startswith("random")] + ["random organ #0"]:
        row = []
        for a in ALPHAS:
            dm = np.mean([next(c for c in r["arms"][n]["curve"] if c["alpha"] == a)["damage"] for r in R])
            ta = np.mean([np.mean(next(c for c in r["arms"][n]["curve"] if c["alpha"] == a)["test"]) for r in R])
            row.append(f"{a}: {dm:+.3f}, {ta:.2f}")
        L.append(f"- {n}: " + " | ".join(row))
    open(os.path.join(OUT, "exp2_table.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    import faulthandler, signal
    faulthandler.register(signal.SIGTERM, all_threads=True, chain=True)
    torch.manual_seed(0); np.random.seed(0)
    {"donor": phase_donor, "receiver": phase_receiver, "report": phase_report}[sys.argv[1]]()

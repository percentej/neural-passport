"""Experiment 3: does the Recipe A transplant work between models of the SAME family?
Compared against experiment 2 (cross-family: Qwen2.5-0.5B -> SmolLM2-360M), which failed.

DESIGN (fixed before running; identical to recipe_a_test.py except the donor):
  receiver   SmolLM2-360M-Instruct (./smollm), float32 - the SAME receiver as experiment 2, so only the donor's family changes
  donor      NP_DONOR (default ./smollm17 = SmolLM2-1.7B-Instruct, same family and same tokenizer as the receiver)
             loaded in NP_DONOR_DTYPE on NP_DONOR_DEVICE (run: bfloat16 on MPS; float32 1.7B = 6.8 GB exceeds the
             memory watchdog's 6 GB limit, and bfloat16 on CPU is ~10x too slow). Stability gate before the run:
             stability_check.py compares MPS-bf16 vs CPU-fp32 answers on the 208 test prompts;
             all organ maths in float32
  donor layer  the same relative depth as experiment 2 (14 of 24): round(14/24 * L)
  organ      rank-8 residual adapter, 64 donor items, 200 steps, ordinary-text penalty   (as exp2)
  translator Procrustes on the experiment-1 ordinary-text corpus, positions re-matched for this tokenizer pair;
             receiver layer = best held-out R² (label-free)                               (as exp2)
  arms       transfer, trimmed, wrong-skill organ, random organ x5, no translation (truncated/padded copy),
             receiver-grown organs (160 / 64 labels)                                      (as exp2; the old
             200-sentence-translator arm is dropped: it is a diagnostic, not part of the rule)
  PRECONDITION donor organ ≥ 0.60 test accuracy in the donor, else hard stop
  PRIMARY    α = 1. SUCCESS: transfer beats untouched, wrong-skill, random (mean of 5) and no-translation,
             each with a paired bootstrap 95% CI entirely above 0                         (the exp2 rule)

Phases: python family_test.py donor | receiver | report        (NP_DONOR, NP_DONOR_DTYPE, NP_SMOKE=1)
"""
import json, os, sys, time
os.environ.setdefault("NP_DEVICE", "cpu")
import numpy as np
import torch
import torch.nn.functional as Fn
from transformers import AutoModelForCausalLM, AutoTokenizer
import skill_test as ST
import transplant_test as TT
import recipe_a_test as RA

ROOT = ST.ROOT
DONOR = os.environ.get("NP_DONOR", "smollm17")
DTYPE = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float16": torch.float16}[os.environ.get("NP_DONOR_DTYPE", "bfloat16")]
SMOKE = os.environ.get("NP_SMOKE") == "1"
DDEV = os.environ.get("NP_DONOR_DEVICE", "cpu")
# receiver device: CPU in experiments 2-3; the replication (NP_TAG=_repl) runs it on MPS, see PREREG.md deviation log
# (stability gate: 208/208 identical answers vs CPU float32, max |Δ log-prob| 5e-5)   # donor phase only; the receiver always runs on CPU in float32 (as exp2)
TAG = os.environ.get("NP_TAG", "")
OUT = os.path.join(ROOT, "results", f"exp3_{DONOR}" + TAG + ("_smoke" if SMOKE else "")); os.makedirs(OUT, exist_ok=True)
EXP1 = os.path.join(ROOT, "results", "exp1")
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

SEEDS, RANK, LR, NEUTRAL_PEN, STEPS = [int(x) for x in os.environ.get("NP_SEEDS", "0,1,2").split(",")], RA.RANK, RA.LR, RA.NEUTRAL_PEN, ST.PT_STEPS
ALPHAS, TRIM_FRAC, DONOR_MIN_ACC, N_RANDOM, BOOT = RA.ALPHAS, RA.TRIM_FRAC, RA.DONOR_MIN_ACC, RA.N_RANDOM, 2000
LIGHT = os.environ.get("NP_LIGHT") == "1"     # H5: only α = 1, no receiver-grown organs
if LIGHT: ALPHAS = [1]
if SMOKE: SEEDS, STEPS, ALPHAS, N_RANDOM, DONOR_MIN_ACC = [0], 3, [1], 2, 0.0
TW = [w for w, _ in ST.TEST]


# ---------------------------------------------------------------- dtype-safe helpers
def load(path, dtype, dev="cpu"):
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, path)); tok.padding_side = "right"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(os.path.join(ROOT, path), dtype=dtype, low_cpu_mem_usage=True).eval().to(dev)
    lab = [tok.encode(l, add_special_tokens=False) for l in ST.LABELS]; assert all(len(x) == 1 for x in lab), lab
    return tok, m, torch.tensor([x[0] for x in lab])


class Organ(RA.Organ):
    """Same organ as experiment 2; maths in float32, result cast back to the model's dtype."""
    def _hook(self, mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if self.W.device != h.device: self.W = self.W.to(h.device); self.c = None if self.c is None else self.c.to(h.device)
        add = h.float() @ self.W
        if self.c is not None: add = add + self.c
        h2 = (h.float() + self.alpha * add).to(h.dtype)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2


@torch.no_grad()
def text_states(tok, m, texts, pos_lists, layer):
    out = []
    for t, pos in zip(texts, pos_lists):
        hs = m.model(input_ids=tok(t, return_tensors="pt", add_special_tokens=False).input_ids.to(m.device), output_hidden_states=True).hidden_states
        out.append(hs[layer + 1][0, pos].float().cpu().numpy().astype(np.float32))
    return np.concatenate(out)


@torch.no_grad()
def last_states(tok, m, words, layer, bs=32):
    out = []
    for i in range(0, len(words), bs):
        enc = tok([ST.PROMPT.format(w) for w in words[i:i + bs]], return_tensors="pt", padding=True).to(m.device)
        last = enc.attention_mask.sum(1) - 1
        hs = m.model(**enc, output_hidden_states=True).hidden_states
        out.append(hs[layer + 1][torch.arange(len(last), device=m.device), last].float().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def predict(tok, m, labids, words, bs=32):
    preds = []
    for i in range(0, len(words), bs):
        preds.append(ST.batch_logits(tok, m, m.device, words[i:i + bs])[:, labids.to(m.device)].float().argmax(1).cpu())
    return torch.cat(preds).numpy()


LAST_PRED = {}
def acc_with(tok, m, labids, org, W, c, a, words, items, rule):
    org.on(W, c, a); pr = predict(tok, m, labids, words); org.off(); LAST_PRED["p"] = pr
    return ST.correct_vec(pr, items, rule)


@torch.no_grad()
def hs_states(tok, m, texts, pos_lists, layers):
    """As transplant_test.text_states (hidden_states[l+1], fine for l < last layer), device-aware, float16 output."""
    out = []
    for t, pos in zip(texts, pos_lists):
        hs = m.model(input_ids=tok(t, return_tensors="pt", add_special_tokens=False).input_ids.to(m.device), output_hidden_states=True).hidden_states
        out.append(torch.stack([hs[l + 1][0, pos] for l in layers], 1).float().cpu().numpy().astype(np.float16))
    return np.concatenate(out)


@torch.no_grad()
def neutral_nll(tok, m, texts):
    """As transplant_test.neutral_nll, device-aware."""
    tot, n = 0.0, 0
    for t in texts:
        ids = tok(t, return_tensors="pt", add_special_tokens=False).input_ids.to(m.device)
        lg = m(input_ids=ids).logits[0, :-1].float()
        tot += float(Fn.cross_entropy(lg, ids[0, 1:], reduction="sum")); n += ids.shape[1] - 1
    return tot / n


def grow(tok, m, labids, items, layer, neutral, seed):
    """As recipe_a_test.grow, dtype-safe: rank-8 adapter in float32, model frozen."""
    g = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    d = m.config.hidden_size; dev = m.device
    A = (torch.randn(RANK, d) / d ** 0.5).to(dev).requires_grad_(True); B = torch.zeros(d, RANK, device=dev, requires_grad=True)
    opt = torch.optim.AdamW([A, B], lr=LR, weight_decay=0.0)
    for p in m.parameters(): p.requires_grad_(False)
    org = Organ(m, layer); Nt = torch.as_tensor(neutral, dtype=torch.float32).to(dev); lab_d = labids.to(dev)
    for t in range(STEPS):
        W = A.T @ B.T; org.on(W)
        bi = torch.randint(0, len(items), (ST.BATCH,), generator=g).tolist()
        loss = Fn.cross_entropy(ST.batch_logits(tok, m, dev, [items[i][0] for i in bi]).float(), lab_d[[items[i][1] for i in bi]])
        ni = torch.randint(0, len(Nt), (64,), generator=g).to(dev)
        pen = ((Nt[ni] @ W) ** 2).sum(1).mean() / (Nt[ni] ** 2).sum(1).mean()
        opt.zero_grad(); (loss + NEUTRAL_PEN * pen).backward(); opt.step()
        if t % 50 == 0: log(f"   grow step {t}: loss {float(loss.detach()):.3f}")
    org.off()
    return (A.T @ B.T).detach().cpu().numpy(), float(loss.detach()), float(pen.detach())


def corpus_split():
    C = json.load(open(os.path.join(EXP1, "corpus.json")))
    P = json.load(open(os.path.join(OUT, "positions.json")))
    ho = set(C["heldout_texts"]); is_ho = np.concatenate([[i in ho] * len(p) for i, p in enumerate(P["pos_d"])])
    return C, P, ho, is_ho


# ---------------------------------------------------------------- phase: donor
def phase_donor():
    tok, m, labids = load(DONOR, DTYPE, DDEV)
    tok_r = AutoTokenizer.from_pretrained(os.path.join(ROOT, "smollm"))
    L = m.config.num_hidden_layers; DL = round(14 / 24 * L)
    log(f"donor {DONOR}: {L} layers, hidden {m.config.hidden_size}, dtype {DTYPE}, device {DDEV}; organ layer {DL}")
    C = json.load(open(os.path.join(EXP1, "corpus.json")))
    rs = np.random.RandomState(99); P = [TT.matched_positions(t, tok, tok_r, rs) for t in C["texts"]]
    json.dump({"pos_d": [p[0] for p in P], "pos_r": [p[1] for p in P], "donor_layer": DL, "donor_layers": L,
               "donor_hidden": m.config.hidden_size}, open(os.path.join(OUT, "positions.json"), "w"))
    _, _, ho, is_ho = corpus_split()
    Xd = text_states(tok, m, C["texts"], [p[0] for p in P], DL)
    np.save(os.path.join(OUT, "donor_corpus_states.npy"), Xd.astype(np.float16))
    log(f"donor corpus states {Xd.shape}"); neutral = Xd[~is_ho]
    org = Organ(m, DL)
    for seed in SEEDS:
        fp = os.path.join(OUT, f"donor_organ_seed{seed}.npz")
        if os.path.exists(fp): log(f"seed {seed} donor organs exist, skipping"); continue
        S = ST.seed_setup(seed); res = {}
        base = ST.correct_vec(predict(tok, m, labids, TW), ST.TEST, S["rule"])
        for skill, rule in (("true", S["rule"]), ("wrong", S["wrong"])):
            items = [(w, rule[ci]) for w, ci in S["donor_items"]]
            W, loss, pen = grow(tok, m, labids, items, DL, neutral, 500 + seed + (0 if skill == "true" else 50))
            cv = acc_with(tok, m, labids, org, W, None, 1.0, TW, ST.TEST, rule)
            res[f"{skill}_W"] = W.astype(np.float32); res[f"{skill}_donor_test_acc"] = float(cv.mean())
            log(f"seed {seed} donor {skill}-skill organ: test acc {cv.mean():.3f} (donor untouched {base.mean():.3f}), loss {loss:.3f}, ordinary-text ratio {pen:.4f}")
        Hp = last_states(tok, m, [w for w, _ in S["pool"]], DL)
        energy = ((Hp @ res["true_W"]) ** 2).sum(0); keep = np.argsort(-energy)[: int(TRIM_FRAC * len(energy))]
        Wt = np.zeros_like(res["true_W"]); Wt[:, keep] = res["true_W"][:, keep]
        res.update(trim_W=Wt, trim_energy_kept=float(energy[keep].sum() / energy.sum()),
                   trim_donor_test_acc=float(acc_with(tok, m, labids, org, Wt, None, 1.0, TW, ST.TEST, S["rule"]).mean()),
                   donor_base_test_acc=float(base.mean()))
        log(f"seed {seed} trimmed organ: donor test acc {res['trim_donor_test_acc']:.3f}")
        np.savez(fp, **res)


# ---------------------------------------------------------------- phase: receiver (same as exp2's receiver phase)
def phase_receiver():
    DEV_R = os.environ.get("NP_DEVICE_R") or ("mps" if TAG == "_repl" else "cpu")
    tok, m, labids = load("smollm", torch.float32, DEV_R); log(f"receiver device {DEV_R}")
    C, P, ho, is_ho = corpus_split()
    Xd = np.load(os.path.join(OUT, "donor_corpus_states.npy")).astype(np.float32)
    Yall = hs_states(tok, m, C["texts"], P["pos_r"], TT.RECV_LAYERS)   # one pass, all layers, kept float16 (memory)
    best = None
    for i, l in enumerate(TT.RECV_LAYERS):
        Y = Yall[:, i].astype(np.float32)
        Pm = TT.procrustes(Xd[~is_ho], Y[~is_ho]); r2 = TT.r2((Xd[is_ho] - Pm["mx"]) @ Pm["R"] * Pm["s"] + Pm["my"], Y[is_ho])
        if best is None or r2 > best[1]: best = (l, r2, Pm, Y[~is_ho])
    RL, r2, Pm, neutral_r = best; del Yall
    meta = {"receiver_layer": RL, "R2": r2, "donor_layer": P["donor_layer"]}
    json.dump(meta, open(os.path.join(OUT, "receiver_meta.json"), "w"))
    log(f"donor layer {P['donor_layer']} -> receiver layer {RL}: held-out R2 {r2:.3f}")
    R, s, mx, my = Pm["R"], Pm["s"], Pm["mx"], Pm["my"]
    def theseus(M): L_ = R.T @ M @ R; return L_, s * mx @ M @ R - my @ L_
    def copy(M):
        Z = np.zeros((m.config.hidden_size,) * 2, np.float32); k = min(M.shape[0], Z.shape[0]); Z[:k, :k] = M[:k, :k]; return Z, None
    org = Organ(m, RL); C_ho = [C["texts"][k] for k in sorted(ho)]; base_nll = neutral_nll(tok, m, C_ho)
    for seed in SEEDS:
        fpath = os.path.join(OUT, f"receiver_seed{seed}.json")
        if os.path.exists(fpath): log(f"seed {seed} done, skipping"); continue
        S = ST.seed_setup(seed); D = np.load(os.path.join(OUT, f"donor_organ_seed{seed}.npz"))
        if D["true_donor_test_acc"] < DONOR_MIN_ACC: raise SystemExit(f"HARD STOP: donor organ {D['true_donor_test_acc']:.3f} < {DONOR_MIN_ACC}")
        pw = [w for w, _ in S["pool"]]
        arms = {"transfer": theseus(D["true_W"]), "transfer, trimmed (5% channels)": theseus(D["trim_W"]),
                "wrong-skill organ": theseus(D["wrong_W"]), "no translation (truncated copy)": copy(D["true_W"])}
        rs = np.random.RandomState(900 + seed); d = D["true_W"].shape[0]; nrm = np.linalg.norm(D["true_W"])
        for k in range(N_RANDOM):
            Mr = rs.randn(d, RANK) @ rs.randn(RANK, d); arms[f"random organ #{k}"] = theseus(Mr / np.linalg.norm(Mr) * nrm)
        true_pool = [(w, S["rule"][ci]) for w, ci in S["pool"]]
        for name, items in (() if LIGHT else (("receiver-grown organ, 160 own labels", true_pool), ("receiver-grown organ, 64 own labels", true_pool[:64]))):
            W, _, _ = grow(tok, m, labids, items, RL, neutral_r, 700 + seed + len(items)); arms[name] = (W, None)
        pu = predict(tok, m, labids, TW)
        res = {"untouched": {"test": ST.correct_vec(pu, ST.TEST, S["rule"]).tolist(), "pred": [int(x) for x in pu]}, "arms": {}}
        log(f"seed {seed}: untouched {np.mean(res['untouched']['test']):.3f}")
        for name, (W, c) in arms.items():
            curve = []
            for a in ALPHAS:
                org.on(W, c, a); dmg = neutral_nll(tok, m, C_ho) - base_nll; org.off()
                val = acc_with(tok, m, labids, org, W, c, a, pw, S["pool"], S["rule"]).mean()
                te = acc_with(tok, m, labids, org, W, c, a, TW, ST.TEST, S["rule"])
                curve.append({"alpha": a, "damage": float(dmg), "val": float(val), "test": te.tolist(), "pred": [int(x) for x in LAST_PRED["p"]]})
            sec = max(curve, key=lambda c_: (c_["val"], -abs(np.log(c_["alpha"]))))
            res["arms"][name] = {"curve": curve, "secondary_alpha": sec["alpha"]}
            p = next(c_ for c_ in curve if c_["alpha"] == 1)
            log(f"seed {seed} {name}: α=1 test {np.mean(p['test']):.3f} (damage {p['damage']:+.3f}); label-tuned α={sec['alpha']} test {np.mean(sec['test']):.3f}")
        json.dump(res, open(fpath, "w"))


# ---------------------------------------------------------------- phase: dose (H2 in PREREG.md)
def phase_dose():
    """Label-free strength α* = ρ_donor / ρ_receiver for every moved organ, then test accuracy at α*.
    ρ = mean over the 160 unlabelled pool-word prompts (last token) of ‖organ output‖ / ‖residual state‖."""
    P = json.load(open(os.path.join(OUT, "positions.json"))); DL = P["donor_layer"]
    pd_files = {s: os.path.join(OUT, f"dose_pool_d_seed{s}.npy") for s in SEEDS}
    if not all(os.path.exists(f) for f in pd_files.values()):
        tok, m, labids = load(DONOR, DTYPE, DDEV)
        for s in SEEDS:
            np.save(pd_files[s], last_states(tok, m, [w for w, _ in ST.seed_setup(s)["pool"]], DL))
        del m; import gc; gc.collect()
        if DDEV == "mps": torch.mps.empty_cache()
    DEV_R = os.environ.get("NP_DEVICE_R", "mps")
    tok, m, labids = load("smollm", torch.float32, DEV_R)
    C, P, ho, is_ho = corpus_split(); meta = json.load(open(os.path.join(OUT, "receiver_meta.json"))); RL = meta["receiver_layer"]
    Xd = np.load(os.path.join(OUT, "donor_corpus_states.npy")).astype(np.float32)
    Y = hs_states(tok, m, C["texts"], P["pos_r"], [RL])[:, 0].astype(np.float32)
    Pm = TT.procrustes(Xd[~is_ho], Y[~is_ho])
    r2 = TT.r2((Xd[is_ho] - Pm["mx"]) @ Pm["R"] * Pm["s"] + Pm["my"], Y[is_ho])
    log(f"rebuilt translator: layer {RL}, held-out R2 {r2:.4f} (receiver phase: {meta['R2']:.4f})")
    assert abs(r2 - meta["R2"]) < 1e-3, "translator does not reproduce the receiver phase"
    R, s_, mx, my = Pm["R"], Pm["s"], Pm["mx"], Pm["my"]
    def theseus(M): L_ = R.T @ M @ R; return L_, s_ * mx @ M @ R - my @ L_
    org = Organ(m, RL); C_ho = [C["texts"][k] for k in sorted(ho)]; base_nll = neutral_nll(tok, m, C_ho)
    for seed in SEEDS:
        fpath = os.path.join(OUT, f"dose_seed{seed}.json")
        if os.path.exists(fpath): log(f"dose seed {seed} done, skipping"); continue
        S = ST.seed_setup(seed); D = np.load(os.path.join(OUT, f"donor_organ_seed{seed}.npz")); Hd = np.load(pd_files[seed])
        Hr = last_states(tok, m, [w for w, _ in S["pool"]], RL)
        src = {"transfer": D["true_W"], "transfer, trimmed (5% channels)": D["trim_W"], "wrong-skill organ": D["wrong_W"]}
        rs = np.random.RandomState(900 + seed); d = D["true_W"].shape[0]; nrm = np.linalg.norm(D["true_W"])
        for k in range(N_RANDOM):
            Mr = rs.randn(d, RANK) @ rs.randn(RANK, d); src[f"random organ #{k}"] = Mr / np.linalg.norm(Mr) * nrm
        arms = {n: (*theseus(W), W) for n, W in src.items()}
        Z = np.zeros((m.config.hidden_size,) * 2, np.float32); kk = min(d, Z.shape[0]); Z[:kk, :kk] = D["true_W"][:kk, :kk]
        arms["no translation (truncated copy)"] = (Z, None, D["true_W"])
        res = {}
        for name, (W, c, Wd) in arms.items():
            rho_d = float((np.linalg.norm(Hd @ Wd, axis=1) / np.linalg.norm(Hd, axis=1)).mean())
            rho_r = float((np.linalg.norm(Hr @ W + (0 if c is None else c), axis=1) / np.linalg.norm(Hr, axis=1)).mean())
            a = rho_d / rho_r
            org.on(W, c, a); dmg = neutral_nll(tok, m, C_ho) - base_nll; org.off()
            te = acc_with(tok, m, labids, org, W, c, a, TW, ST.TEST, S["rule"])
            res[name] = {"alpha_star": a, "rho_donor": rho_d, "rho_receiver": rho_r, "damage": float(dmg),
                         "test": te.tolist(), "pred": [int(x) for x in LAST_PRED["p"]]}
            log(f"dose seed {seed} {name}: α*={a:.3g} test {te.mean():.3f} (damage {dmg:+.3f})")
        json.dump(res, open(fpath, "w"))


# ---------------------------------------------------------------- phase: report (side by side with experiment 2)
def phase_report():
    def load_run(d, seeds):
        return [json.load(open(os.path.join(d, f"receiver_seed{s}.json"))) for s in seeds]
    E3 = load_run(OUT, SEEDS)
    try: E2 = load_run(os.path.join(ROOT, "results", "exp2"), SEEDS)
    except FileNotFoundError: E2 = E3          # replication seeds have no experiment-2 counterpart; column repeats E3
    D3 = [np.load(os.path.join(OUT, f"donor_organ_seed{s}.npz")) for s in SEEDS]
    meta = json.load(open(os.path.join(OUT, "receiver_meta.json")))
    nI = len(TW); rng = np.random.RandomState(0); boots = [rng.randint(0, nI, (BOOT, nI)) for _ in SEEDS]
    B = lambda v: np.mean([v[i][boots[i]].mean(1) for i in range(len(SEEDS))], 0)
    ci = lambda x: f"[{np.percentile(x, 2.5):+.3f}, {np.percentile(x, 97.5):+.3f}]"
    def vec(R, name, which="primary"):
        out = []
        for r in R:
            ks = [k for k in r["arms"] if k.startswith("random organ #")] if name == "random organ (5 draws)" else [name]
            out.append(np.mean([np.array(next(c for c in r["arms"][k]["curve"] if c["alpha"] == (1 if which == "primary" else r["arms"][k]["secondary_alpha"]))["test"], float) for k in ks], 0))
        return out
    copy3, copy2 = "no translation (truncated copy)", "no translation (padded copy)"
    rows = [("receiver untouched", None, None), ("transfer", "transfer", "transfer"),
            ("transfer, trimmed (5% channels)", "transfer, trimmed (5% channels)", "transfer, trimmed (5% channels)"),
            ("wrong-skill organ", "wrong-skill organ", "wrong-skill organ"), ("random organ (5 draws)", "random organ (5 draws)", "random organ (5 draws)"),
            ("no translation (copy)", copy3, copy2), ("receiver-grown organ, 160 own labels",) * 3, ("receiver-grown organ, 64 own labels",) * 3]
    L = [f"# Experiment 3: same-family transplant ({DONOR} → SmolLM2-360M) vs experiment 2 (Qwen2.5-0.5B → SmolLM2-360M)", "",
         f"Auto-generated by `python family_test.py report`. Same receiver, same rule, 208 test words, seeds {SEEDS}, chance 0.25.", "",
         f"Same-family translator: donor layer {meta['donor_layer']} → receiver layer {meta['receiver_layer']}, held-out R² {meta['R2']:.3f} "
         f"(cross-family exp2: 0.519).", "", "Same-family donor organs (test accuracy inside the donor):", ""]
    for s, D in zip(SEEDS, D3):
        L.append(f"- seed {s}: donor untouched {float(D['donor_base_test_acc']):.3f}; true organ {float(D['true_donor_test_acc']):.3f}; "
                 f"wrong organ {float(D['wrong_donor_test_acc']):.3f} (own rule); trimmed {float(D['trim_donor_test_acc']):.3f}")
    for which in ("primary", "secondary"):
        L += ["", f"## {'PRIMARY: α = 1 (nothing tuned)' if which == 'primary' else 'SECONDARY (label-tuned α)'}", "",
              "| arm | SAME family: s0 | s1 | s2 | mean | CROSS family (exp2): mean |", "|---|---|---|---|---|---|"]
        for lab, k3, k2 in rows:
            v3 = [np.array(r["untouched"]["test"], float) for r in E3] if k3 is None else vec(E3, k3, which)
            v2 = [np.array(r["untouched"]["test"], float) for r in E2] if k2 is None else vec(E2, k2, which)
            L.append(f"| {lab} | " + " | ".join(f"{x.mean():.3f}" for x in v3) + f" | {np.mean([x.mean() for x in v3]):.3f} | {np.mean([x.mean() for x in v2]):.3f} |")
        for fam, R, cp in (("SAME family", E3, copy3), ("CROSS family (exp2)", E2, copy2)):
            t = B(vec(R, "transfer", which)); base = B([np.array(r["untouched"]["test"], float) for r in R])
            ds = {"untouched": t - base, "wrong-skill": t - B(vec(R, "wrong-skill organ", which)),
                  "random": t - B(vec(R, "random organ (5 draws)", which)), "no translation": t - B(vec(R, cp, which))}
            ok = all(np.percentile(d, 2.5) > 0 for d in ds.values())
            L.append(f"- {fam}: transfer vs " + "; ".join(f"{k} {d.mean():+.3f} {ci(d)}" for k, d in ds.items()) +
                     (f" → **success rule {'PASSED' if ok else 'NOT MET'}**" if which == "primary" else ""))
    open(os.path.join(OUT, "exp3_table.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    import faulthandler, signal
    faulthandler.register(signal.SIGTERM, all_threads=True, chain=True)
    torch.manual_seed(0); np.random.seed(0)
    {"donor": phase_donor, "receiver": phase_receiver, "report": phase_report, "dose": phase_dose}[sys.argv[1]]()

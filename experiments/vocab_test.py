"""H3 / H4 (PREREG.md): vocabulary-anchored transplant of the Zorb organ placed after the LAST decoder layer.

    NP_DONOR=smollm17 python vocab_test.py donor|receiver|report      (H3, same family)
    NP_DONOR=qwen     python vocab_test.py donor|receiver|report      (H4, cross family)
Env: NP_DONOR_DTYPE (bfloat16), NP_DEVICE_D (mps), NP_DEVICE_R (mps; receiver float32), NP_SEEDS (3,4,5), NP_SMOKE=1.

Read map  P = R_taskᵀ / s   (weighted Procrustes donor->receiver: 50% ordinary-text matched positions,
                             50% matched positions of Zorb prompts of the 224 non-test words; no labels)
Write map Q = k·Xᵀ, X = lstsq(E_r, E_d) over shared-vocabulary rows, E = W_U·diag(γ_final_norm),
          k = mean RMS(receiver final residual) / mean RMS(donor final residual) on those prompts (last token)
Moved organ: W_r = P W_d Q,  c = (μ_d − μ_r P) W_d Q.
States are captured with forward hooks on the decoder layer (pre-norm residual), NOT from output_hidden_states,
whose last entry is already normalised.
"""
import json, os, sys, time, glob
import numpy as np
import torch
import torch.nn.functional as Fn
from safetensors import safe_open
import skill_test as ST
import transplant_test as TT
import family_test as FT

ROOT = ST.ROOT
DONOR = os.environ.get("NP_DONOR", "smollm17")
DT = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float16": torch.float16}[os.environ.get("NP_DONOR_DTYPE", "bfloat16")]
DEV_D, DEV_R = os.environ.get("NP_DEVICE_D", "mps"), os.environ.get("NP_DEVICE_R", "mps")
SMOKE = os.environ.get("NP_SMOKE") == "1"
SEEDS = [int(x) for x in os.environ.get("NP_SEEDS", "3,4,5").split(",")]
TAG = os.environ.get("NP_TAG", "")
LIGHT = os.environ.get("NP_LIGHT") == "1"      # H6/H7: α = 1 only, no ablations, no receiver-grown reference
OUT = os.path.join(ROOT, "results", f"vocab_{DONOR}" + TAG + ("_smoke" if SMOKE else "")); os.makedirs(OUT, exist_ok=True)
EXP1 = os.path.join(ROOT, "results", "exp1")
ALPHAS, N_RANDOM, RANK, BOOT, MIN_ACC = [0.25, 0.5, 1, 2, 4], 5, 8, 2000, 0.60
if LIGHT: ALPHAS = [1]
if os.environ.get("NP_MIN_ACC"): MIN_ACC = float(os.environ["NP_MIN_ACC"])   # exploratory override only (H8 follow-up)
if SMOKE: SEEDS, ALPHAS, N_RANDOM, MIN_ACC = SEEDS[:1], [1], 1, 0.0
FT.STEPS = 3 if SMOKE else FT.STEPS
TW = [w for w, _ in ST.TEST]
REST_W = [w for ci in range(4) for w in ST.REST[ci]]
PROMPTS_REST = [ST.PROMPT.format(w) for w in REST_W]
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)


# ---------------------------------------------------------------- state capture by hook (pre-norm residual)
@torch.no_grad()
def cap_positions(tok, m, texts, pos_lists, layer):
    out, buf = [], {}
    hk = m.model.layers[layer].register_forward_hook(lambda mod, i, o: buf.__setitem__("h", (o[0] if isinstance(o, tuple) else o)))
    try:
        for t, pos in zip(texts, pos_lists):
            m.model(input_ids=tok(t, return_tensors="pt", add_special_tokens=False).input_ids.to(m.device))
            out.append(buf["h"][0, pos].float().cpu().numpy())
    finally: hk.remove()
    return np.concatenate(out).astype(np.float32)


@torch.no_grad()
def cap_last(tok, m, words, layer, bs=32):
    out, buf = [], {}
    hk = m.model.layers[layer].register_forward_hook(lambda mod, i, o: buf.__setitem__("h", (o[0] if isinstance(o, tuple) else o)))
    try:
        for i in range(0, len(words), bs):
            enc = tok([ST.PROMPT.format(w) for w in words[i:i + bs]], return_tensors="pt", padding=True).to(m.device)
            last = enc.attention_mask.sum(1) - 1
            m.model(**enc)
            out.append(buf["h"][torch.arange(len(last), device=m.device), last].float().cpu().numpy())
    finally: hk.remove()
    return np.concatenate(out).astype(np.float32)


@torch.no_grad()
def nll(tok, m, texts):
    tot, n = 0.0, 0
    for t in texts:
        ids = tok(t, return_tensors="pt", add_special_tokens=False).input_ids.to(m.device)
        lg = m(input_ids=ids).logits[0, :-1].float()
        tot += float(Fn.cross_entropy(lg, ids[0, 1:], reduction="sum")); n += ids.shape[1] - 1
    return tot / n


def head(name, rows):
    """E = W_U · diag(γ_final) for the given vocabulary rows (all three models tie W_U to the input embedding)."""
    f = glob.glob(os.path.join(ROOT, name, "*.safetensors"))[0]
    with safe_open(f, "pt") as g:
        W = g.get_tensor("model.embed_tokens.weight")[torch.as_tensor(rows)].float().numpy(); gam = g.get_tensor("model.norm.weight").float().numpy()
    return (W * gam[None, :]).astype(np.float32)


def shared_vocab(tok_d, tok_r):
    vd = tok_d.get_vocab(); vr = tok_r.get_vocab()
    special = set(tok_d.all_special_tokens) | set(tok_r.all_special_tokens)
    keys = sorted(k for k in vd.keys() & vr.keys() if k not in special and vd[k] < 10 ** 6 and vr[k] < 10 ** 6)
    return np.array([vd[k] for k in keys]), np.array([vr[k] for k in keys])


# ---------------------------------------------------------------- phase: donor
def phase_donor():
    tok, m, labids = FT.load(DONOR, DT, DEV_D)
    from transformers import AutoTokenizer
    tok_r = AutoTokenizer.from_pretrained(os.path.join(ROOT, "smollm"))
    L = m.config.num_hidden_layers
    C = json.load(open(os.path.join(EXP1, "corpus.json")))
    rs = np.random.RandomState(99); P = [TT.matched_positions(t, tok, tok_r, rs) for t in C["texts"]]
    rz = np.random.RandomState(3); PZ = [TT.matched_positions(p, tok, tok_r, rz) for p in PROMPTS_REST]
    ho = set(C["heldout_texts"]); is_ho = np.concatenate([[i in ho] * len(p[0]) for i, p in enumerate(P)])
    meta_p = os.path.join(OUT, "donor_meta.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    layers = [int(os.environ["NP_DLAYER"])] if os.environ.get("NP_DLAYER") else [L - 1, L - 2]   # NP_DLAYER: exploratory depth sweep
    for DL in ([meta["donor_layer"]] if "donor_layer" in meta else layers):     # pre-registered fallback order
        Xc = cap_positions(tok, m, C["texts"], [p[0] for p in P], DL); neutral = Xc[~is_ho]
        org = FT.Organ(m, DL); ok_all = True
        for seed in SEEDS:
            fp = os.path.join(OUT, f"donor_organ_seed{seed}.npz")
            if os.path.exists(fp): log(f"seed {seed} exists, skipping"); continue
            S = ST.seed_setup(seed); res = {}
            base = ST.correct_vec(FT.predict(tok, m, labids, TW), ST.TEST, S["rule"])
            for skill, rule in (("true", S["rule"]), ("wrong", S["wrong"])):
                items = [(w, rule[ci]) for w, ci in S["donor_items"]]
                W, loss, pen = FT.grow(tok, m, labids, items, DL, neutral, 500 + seed + (0 if skill == "true" else 50))
                cv = FT.acc_with(tok, m, labids, org, W, None, 1.0, TW, ST.TEST, rule)
                res[f"{skill}_W"] = W.astype(np.float32); res[f"{skill}_donor_test_acc"] = float(cv.mean())
                log(f"layer {DL} seed {seed} donor {skill} organ: test acc {cv.mean():.3f} (untouched {base.mean():.3f}), ordinary-text ratio {pen:.4f}")
                if skill == "true" and cv.mean() < MIN_ACC: ok_all = False; break
            if not ok_all: break
            res["pool_states"] = cap_last(tok, m, [w for w, _ in S["pool"]], DL)
            res["donor_base_test_acc"] = float(base.mean()); np.savez(fp, **res)
        if ok_all: break
        log(f"PRECONDITION FAILED at layer {DL}"); [os.remove(f) for f in glob.glob(os.path.join(OUT, "donor_organ_seed*.npz"))]
    else:
        json.dump({"untestable": True}, open(meta_p, "w")); raise SystemExit("H: untestable, precondition failed at both layers")
    Xz = cap_positions(tok, m, PROMPTS_REST, [p[0] for p in PZ], DL)
    final_last = cap_last(tok, m, REST_W, L - 1)
    np.save(os.path.join(OUT, "d_corpus.npy"), Xc.astype(np.float16)); np.save(os.path.join(OUT, "d_zorb.npy"), Xz)
    json.dump({"donor_layer": DL, "donor_layers": L, "rms_final": float(np.sqrt((final_last ** 2).mean(1)).mean()),
               "pos_d": [p[0] for p in P], "pos_r": [p[1] for p in P], "posz_d": [p[0] for p in PZ], "posz_r": [p[1] for p in PZ]},
              open(meta_p, "w"))
    log(f"donor done: layer {DL} of {L}")


# ---------------------------------------------------------------- phase: receiver
def maps(tok_d, tok_r, Xc, Yc, Xz, Yz, rms_d, rms_r):
    plain = TT.procrustes(Xc, Yc)
    w = np.concatenate([np.full(len(Xc), 0.5 / len(Xc)), np.full(len(Xz), 0.5 / len(Xz))])
    import diag_test as DG
    task = DG.wprocrustes(np.concatenate([Xc, Xz]), np.concatenate([Yc, Yz]), w)
    idd, idr = shared_vocab(tok_d, tok_r)
    Ed, Er = head(DONOR, idd), head("smollm", idr)                   # float32, shared rows only
    # least squares E_r X ≈ E_d via normal equations in float64 on small Gram matrices (memory-light)
    G = Er.T.astype(np.float64) @ Er; X = np.linalg.solve(G, Er.T.astype(np.float64) @ Ed)   # (d_r, d_d)
    fit = 1 - ((Er @ X.astype(np.float32) - Ed) ** 2).sum() / ((Ed - Ed.mean(0)) ** 2).sum()
    k = rms_r / rms_d
    Qv = (k * X.T).astype(np.float32)                                # (d_d, d_r)
    inv = lambda M: (M["R"].T / M["s"]).astype(np.float32)           # read: receiver -> donor
    fwd = lambda M: (M["R"] * M["s"]).astype(np.float32)             # Procrustes write: donor -> receiver
    return dict(plain=plain, task=task, Qv=Qv, P_task=inv(task), P_plain=inv(plain), Q_proc=fwd(task),
                info={"shared_vocab": int(len(idd)), "vocab_map_R2": float(fit), "k": float(k)})


def move(Wd, P, Q, mu_d, mu_r):
    M = Wd @ Q
    return (P @ M).astype(np.float32), ((mu_d - mu_r @ P) @ M).astype(np.float32)


def phase_receiver():
    tok, m, labids = FT.load("smollm", torch.float32, DEV_R)
    from transformers import AutoTokenizer
    tok_d = AutoTokenizer.from_pretrained(os.path.join(ROOT, DONOR))
    dm = json.load(open(os.path.join(OUT, "donor_meta.json")))
    L = m.config.num_hidden_layers; RL = L - 1 if dm["donor_layer"] == dm["donor_layers"] - 1 else L - 2
    if os.environ.get("NP_DLAYER"): RL = round((dm["donor_layer"] + 1) / dm["donor_layers"] * L) - 1   # same relative depth
    C = json.load(open(os.path.join(EXP1, "corpus.json"))); ho = set(C["heldout_texts"])
    is_ho = np.concatenate([[i in ho] * len(p) for i, p in enumerate(dm["pos_d"])])
    Yc = cap_positions(tok, m, C["texts"], dm["pos_r"], RL); Yz = cap_positions(tok, m, PROMPTS_REST, dm["posz_r"], RL)
    Xc = np.load(os.path.join(OUT, "d_corpus.npy")).astype(np.float32); Xz = np.load(os.path.join(OUT, "d_zorb.npy"))
    rms_r = float(np.sqrt((cap_last(tok, m, REST_W, L - 1) ** 2).mean(1)).mean())
    MP = maps(tok_d, tok, Xc[~is_ho], Yc[~is_ho], Xz, Yz, dm["rms_final"], rms_r)
    t, pl = MP["task"], MP["plain"]
    r2 = lambda M: TT.r2((Xc[is_ho] - M["mx"]) @ M["R"] * M["s"] + M["my"], Yc[is_ho])
    info = {**MP["info"], "receiver_layer": RL, "donor_layer": dm["donor_layer"], "R2_plain_heldout": r2(pl), "R2_task_heldout": r2(t)}
    json.dump(info, open(os.path.join(OUT, "receiver_meta.json"), "w"), indent=1); log("maps:", info)
    C_ho = [C["texts"][k] for k in sorted(ho)][: (3 if SMOKE else None)]
    base_nll = nll(tok, m, C_ho); org = FT.Organ(m, RL); neutral_r = Yc[~is_ho]
    for seed in SEEDS:
        fpath = os.path.join(OUT, f"receiver_seed{seed}.json")
        if os.path.exists(fpath): log(f"seed {seed} done, skipping"); continue
        S = ST.seed_setup(seed); D = np.load(os.path.join(OUT, f"donor_organ_seed{seed}.npz"))
        pw = [w for w, _ in S["pool"]]; Hr = cap_last(tok, m, pw, RL); Hd = D["pool_states"]
        mv = lambda Wd, P=MP["P_task"], Q=MP["Qv"], M=t: move(Wd, P, Q, M["mx"], M["my"])
        d = D["true_W"].shape[0]; nrm = np.linalg.norm(D["true_W"]); rs = np.random.RandomState(900 + seed)
        src = {"transfer": D["true_W"], "wrong-skill organ": D["wrong_W"]}
        for k in range(N_RANDOM):
            Mr = rs.randn(d, RANK) @ rs.randn(RANK, d); src[f"random organ #{k}"] = (Mr / np.linalg.norm(Mr) * nrm).astype(np.float32)
        arms = {n: (*mv(W), W) for n, W in src.items()}
        Z = np.zeros((m.config.hidden_size,) * 2, np.float32); kk = min(d, Z.shape[0]); Z[:kk, :kk] = D["true_W"][:kk, :kk]
        arms["no translation (truncated/padded copy)"] = (Z, None, D["true_W"])
        if not LIGHT or os.environ.get("NP_ABLATIONS") == "1":
            arms["ablation: plain read + vocabulary write"] = (*mv(D["true_W"], P=MP["P_plain"], M=pl), D["true_W"])
            arms["ablation: task read + Procrustes write"] = (*mv(D["true_W"], Q=MP["Q_proc"]), D["true_W"])
            if not LIGHT:
                true_pool = [(w, S["rule"][ci]) for w, ci in S["pool"]]
                Wg, _, _ = FT.grow(tok, m, labids, true_pool[:64], RL, neutral_r, 700 + seed + 64)
                arms["reference: receiver-grown organ, 64 own labels"] = (Wg, None, None)
        pu = FT.predict(tok, m, labids, TW)
        res = {"untouched": {"test": ST.correct_vec(pu, ST.TEST, S["rule"]).tolist(), "pred": [int(x) for x in pu]}, "arms": {}}
        log(f"seed {seed}: untouched {np.mean(res['untouched']['test']):.3f}")
        for name, (W, c, Wd) in arms.items():
            rho_d = None if Wd is None else float((np.linalg.norm(Hd @ Wd, axis=1) / np.linalg.norm(Hd, axis=1)).mean())
            outr = Hr @ W + (0 if c is None else c)
            rho_r = float((np.linalg.norm(outr, axis=1) / np.linalg.norm(Hr, axis=1)).mean())
            a_star = None if rho_d is None else rho_d / rho_r
            curve = []
            for a in ALPHAS + ([a_star] if a_star else []):
                org.on(W, c, a); dmg = nll(tok, m, C_ho) - base_nll; org.off()
                val = FT.acc_with(tok, m, labids, org, W, c, a, pw, S["pool"], S["rule"]).mean()
                te = FT.acc_with(tok, m, labids, org, W, c, a, TW, ST.TEST, S["rule"])
                curve.append({"alpha": a, "damage": float(dmg), "val": float(val), "test": te.tolist(), "pred": [int(x) for x in FT.LAST_PRED["p"]]})
            res["arms"][name] = {"curve": curve, "alpha_star": a_star, "rho_donor": rho_d, "rho_receiver": rho_r}
            p1 = next(x for x in curve if x["alpha"] == 1)
            log(f"seed {seed} {name}: α=1 test {np.mean(p1['test']):.3f} (damage {p1['damage']:+.3f})" +
                (f"; α*={a_star:.3g} test {np.mean(curve[-1]['test']):.3f}" if a_star else ""))
        json.dump(res, open(fpath, "w"))


# ---------------------------------------------------------------- phase: report
def phase_report():
    R = [json.load(open(os.path.join(OUT, f"receiver_seed{s}.json"))) for s in SEEDS]
    info = json.load(open(os.path.join(OUT, "receiver_meta.json")))
    D = [np.load(os.path.join(OUT, f"donor_organ_seed{s}.npz")) for s in SEEDS]
    nI = len(TW); rng = np.random.RandomState(0); boots = [rng.randint(0, nI, (BOOT, nI)) for _ in SEEDS]
    B = lambda v: np.mean([v[i][boots[i]].mean(1) for i in range(len(SEEDS))], 0)
    def vec(name, which):
        out = []
        for r in R:
            ks = [k for k in r["arms"] if k.startswith("random organ #")] if name == "random" else [name]
            vs = []
            for k in ks:
                cv = r["arms"][k]["curve"]
                x = cv[-1] if which == "star" else next(c for c in cv if c["alpha"] == 1)
                vs.append(np.array(x["test"], float))
            out.append(np.mean(vs, 0))
        return out
    U = [np.array(r["untouched"]["test"], float) for r in R]
    copy = "no translation (truncated/padded copy)"
    L = [f"# Vocabulary-anchored transplant ({DONOR} → SmolLM2-360M), seeds {SEEDS}", "",
         f"Auto-generated by `NP_DONOR={DONOR} python vocab_test.py report`. Pre-registration: PREREG.md (H3 same family, H4 cross family).", "",
         "Maps: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in info.items()), "",
         "Donor organs (test accuracy inside the donor): " + "; ".join(
             f"seed {s}: untouched {float(d['donor_base_test_acc']):.3f}, true {float(d['true_donor_test_acc']):.3f}, wrong {float(d['wrong_donor_test_acc']):.3f} (own rule)"
             for s, d in zip(SEEDS, D)), ""]
    verdict = {}
    for which, title in (("one", "PRIMARY: α = 1"), ("star", "SECONDARY: label-free dose α* (H2 rule)")):
        names = ["transfer", "wrong-skill organ", "random", copy, "ablation: plain read + vocabulary write",
                 "ablation: task read + Procrustes write", "reference: receiver-grown organ, 64 own labels"]
        L += [f"## {title}", "", "| arm | " + " | ".join(f"s{s}" for s in SEEDS) + " | mean |", "|---|" + "---|" * (len(SEEDS) + 1)]
        L.append("| receiver untouched | " + " | ".join(f"{u.mean():.3f}" for u in U) + f" | {np.mean([u.mean() for u in U]):.3f} |")
        for n in names:
            if which == "star" and n.startswith("reference"): continue
            if n != "random" and n not in R[0]["arms"]: continue
            v = vec(n, which if which == "star" else "one")
            L.append(f"| {n}{' (mean of 5)' if n == 'random' else ''} | " + " | ".join(f"{x.mean():.3f}" for x in v) + f" | {np.mean([x.mean() for x in v]):.3f} |")
        t = B(vec("transfer", which))
        ds = {"untouched": t - B(U), "wrong-skill": t - B(vec("wrong-skill organ", which)),
              "random": t - B(vec("random", which)), "no translation": t - B(vec(copy, which))}
        ps = {k: float((d <= 0).mean()) for k, d in ds.items()}
        ok = all(np.percentile(d, 2.5) > 0 for d in ds.values())
        L += ["", "transfer vs " + "; ".join(f"{k} {d.mean():+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}] p={ps[k]:.4f}" for k, d in ds.items()),
              f"→ **rule {'PASSED' if ok else 'NOT MET'}**, hypothesis p (max of four) = {max(ps.values()):.4f}", ""]
        verdict[which] = {"pass": ok, "p": max(ps.values()), "diffs": {k: [float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))] for k, d in ds.items()}}
    open(os.path.join(OUT, "table.md"), "w").write("\n".join(L) + "\n"); json.dump(verdict, open(os.path.join(OUT, "verdict.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    import faulthandler, signal
    faulthandler.register(signal.SIGTERM, all_threads=True, chain=True)
    torch.manual_seed(0); np.random.seed(0)
    {"donor": phase_donor, "receiver": phase_receiver, "report": phase_report}[sys.argv[1]]()

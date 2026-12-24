"""Knowledge transplant (docs/KNOWLEDGE_DESIGN.md; H9 same family, H10 cross family): Zorb FACTS instead of a Zorb rule.

Every one of the 208 test words gets its own random letter A-D, balanced inside every category (13 per letter per
category), so category or any constant answer scores exactly 0.25. Only individual facts can beat chance.
The organ (rank-8, after the LAST decoder layer, as H3/H4/H6/H7) is grown in the donor on all 208 facts and moved to
SmolLM2-360M with the unchanged vocabulary-anchored maps of vocab_test.py (read map never sees a fact word).

    NP_DONOR=smollm17|qwen python knowledge_test.py pilot      donor only, seed 99, recall after 200/400/800 steps
    NP_DONOR=smollm17|qwen python knowledge_test.py donor      organs for NP_SEEDS (default 12-17), NP_STEPS steps
    NP_DONOR=smollm17|qwen python knowledge_test.py receiver   arms at α = 1, D0 bridge fidelity, D1 paraphrase, D2 damage
                           python knowledge_test.py report     H9 + H10 + Holm  -> results/KNOWLEDGE_RESULTS.md
Env: NP_SMOKE=1 (tiny run, separate *_smoke dirs), NP_STEPS, NP_SEEDS, NP_DEVICE_D / NP_DEVICE_R (mps).
"""
import itertools, json, os, sys, time, contextlib
import numpy as np
import torch
import torch.nn.functional as Fn
import skill_test as ST
import transplant_test as TT
import family_test as FT
import vocab_test as VT

ROOT = ST.ROOT
DONOR = os.environ.get("NP_DONOR", "smollm17")
DT = {"bfloat16": torch.bfloat16, "float32": torch.float32}[os.environ.get("NP_DONOR_DTYPE", "bfloat16")]
DEV_D, DEV_R = os.environ.get("NP_DEVICE_D", "mps"), os.environ.get("NP_DEVICE_R", "mps")
SMOKE = os.environ.get("NP_SMOKE") == "1"
SEEDS = [int(x) for x in os.environ.get("NP_SEEDS", "12,13,14,15,16,17").split(",")]
STEPS = int(os.environ.get("NP_STEPS", "0"))          # fixed from the pilot before registration
N_RANDOM, RANK, BOOT, MIN_ACC = 5, 8, 2000, 0.60
PILOT_SEED, PILOT_CKPT = 99, [200, 400, 800]
if SMOKE: SEEDS, STEPS, N_RANDOM, MIN_ACC, PILOT_CKPT = SEEDS[:1], 3, 1, 0.0, [2, 4]
SFX = "_smoke" if SMOKE else ""
OUT = os.path.join(ROOT, "results", f"knowledge_{DONOR}{SFX}"); os.makedirs(OUT, exist_ok=True)
EXP1 = os.path.join(ROOT, "results", "exp1")
TW = [w for w, _ in ST.TEST]; CATS = np.array([ci for _, ci in ST.TEST])
PARA = 'Q: What is the Zorb class of "{}"? Answer A, B, C or D.\nA:'     # D1: a template the organ never saw
IDENT = [0, 1, 2, 3]
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)


def facts(seed):
    """Per seed: one random letter per test word, 13 of each letter inside each category; wrong = letter + 1 mod 4."""
    rs = np.random.RandomState(10_000 + seed); lab = np.zeros(len(TW), int)
    for ci in range(4):
        idx = np.where(CATS == ci)[0]; assert len(idx) % 4 == 0
        lab[idx] = rs.permutation(np.repeat(np.arange(4), len(idx) // 4))
    true = [(w, int(l)) for w, l in zip(TW, lab)]; wrong = [(w, int((l + 1) % 4)) for w, l in zip(TW, lab)]
    return true, wrong


@contextlib.contextmanager
def template(t):
    old = ST.PROMPT; ST.PROMPT = t
    try: yield
    finally: ST.PROMPT = old


def recall(tok, m, labids, org, W, c, a, items):
    """(main-template correct vector, paraphrase correct vector, main preds, paraphrase preds)."""
    out = []
    for t in (ST.PROMPT, PARA):
        with template(t): cv = FT.acc_with(tok, m, labids, org, W, c, a, TW, items, IDENT); out.append((cv, FT.LAST_PRED["p"].copy()))
    return out[0][0], out[1][0], out[0][1], out[1][1]


def grow_ckpt(tok, m, labids, items, layer, neutral, seed, ckpts):
    """Exactly FT.grow (same init, batches, optimiser, penalty), returning W at every checkpoint step."""
    g = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    d = m.config.hidden_size; dev = m.device
    A = (torch.randn(RANK, d) / d ** 0.5).to(dev).requires_grad_(True); B = torch.zeros(d, RANK, device=dev, requires_grad=True)
    opt = torch.optim.AdamW([A, B], lr=FT.LR, weight_decay=0.0)
    for p in m.parameters(): p.requires_grad_(False)
    org = FT.Organ(m, layer); Nt = torch.as_tensor(neutral, dtype=torch.float32).to(dev); lab_d = labids.to(dev); out = {}
    for t in range(max(ckpts)):
        W = A.T @ B.T; org.on(W)
        bi = torch.randint(0, len(items), (ST.BATCH,), generator=g).tolist()
        loss = Fn.cross_entropy(ST.batch_logits(tok, m, dev, [items[i][0] for i in bi]).float(), lab_d[[items[i][1] for i in bi]])
        ni = torch.randint(0, len(Nt), (64,), generator=g).to(dev)
        pen = ((Nt[ni] @ W) ** 2).sum(1).mean() / (Nt[ni] ** 2).sum(1).mean()
        opt.zero_grad(); (loss + FT.NEUTRAL_PEN * pen).backward(); opt.step()
        if t % 100 == 0: log(f"   grow step {t}: loss {float(loss.detach()):.3f}")
        if t + 1 in ckpts: out[t + 1] = ((A.T @ B.T).detach().cpu().numpy(), float(loss.detach()), float(pen.detach()))
    org.off()
    return out


def donor_common(tok, m, L):
    """Corpus / matched positions exactly as vocab_test.phase_donor (same RNG seeds, so the maps are identical)."""
    from transformers import AutoTokenizer
    tok_r = AutoTokenizer.from_pretrained(os.path.join(ROOT, "smollm"))
    C = json.load(open(os.path.join(EXP1, "corpus.json")))
    rs = np.random.RandomState(99); P = [TT.matched_positions(t, tok, tok_r, rs) for t in C["texts"]]
    rz = np.random.RandomState(3); PZ = [TT.matched_positions(p, tok, tok_r, rz) for p in VT.PROMPTS_REST]
    ho = set(C["heldout_texts"]); is_ho = np.concatenate([[i in ho] * len(p[0]) for i, p in enumerate(P)])
    Xc = VT.cap_positions(tok, m, C["texts"], [p[0] for p in P], L - 1)
    return C, P, PZ, is_ho, Xc


def phase_pilot():
    tok, m, labids = FT.load(DONOR, DT, DEV_D); L = m.config.num_hidden_layers; DL = L - 1
    _, _, _, is_ho, Xc = donor_common(tok, m, L); org = FT.Organ(m, DL)
    true, _ = facts(PILOT_SEED); res = {"donor": DONOR, "layer": DL, "seed": PILOT_SEED, "steps": {}}
    t0 = time.time(); ck = grow_ckpt(tok, m, labids, true, DL, Xc[~is_ho], 500 + PILOT_SEED, PILOT_CKPT)
    res["train_seconds"] = time.time() - t0
    base = ST.correct_vec(FT.predict(tok, m, labids, TW), true, IDENT).mean(); res["untouched"] = float(base)
    for s, (W, loss, pen) in sorted(ck.items()):
        cv, cp, _, _ = recall(tok, m, labids, org, W, None, 1.0, true)
        res["steps"][s] = {"recall": float(cv.mean()), "recall_paraphrase": float(cp.mean()), "final_batch_loss": loss, "ordinary_text_ratio": pen}
        log(f"PILOT {DONOR} steps {s}: recall {cv.mean():.3f} (paraphrase {cp.mean():.3f}; untouched {base:.3f}), loss {loss:.3f}, ordinary-text ratio {pen:.4f}")
    json.dump(res, open(os.path.join(ROOT, "results", f"knowledge_pilot_{DONOR}{SFX}.json"), "w"), indent=1)


def phase_donor():
    assert STEPS > 0, "set NP_STEPS (fixed from the pilot, registered in PREREG.md)"
    tok, m, labids = FT.load(DONOR, DT, DEV_D); L = m.config.num_hidden_layers; DL = L - 1
    C, P, PZ, is_ho, Xc = donor_common(tok, m, L); org = FT.Organ(m, DL); FT.STEPS = STEPS
    for seed in SEEDS:
        fp = os.path.join(OUT, f"donor_organ_seed{seed}.npz")
        if os.path.exists(fp): log(f"seed {seed} exists, skipping"); continue
        true, wrong = facts(seed); res = {}
        res["donor_base"] = float(ST.correct_vec(FT.predict(tok, m, labids, TW), true, IDENT).mean())
        for name, items, sd in (("true", true, 500 + seed), ("wrong", wrong, 550 + seed)):
            W, loss, pen = FT.grow(tok, m, labids, items, DL, Xc[~is_ho], sd)
            cv, cp, _, _ = recall(tok, m, labids, org, W, None, 1.0, items)
            res[f"{name}_W"] = W.astype(np.float32); res[f"{name}_recall"] = float(cv.mean()); res[f"{name}_recall_para"] = float(cp.mean())
            log(f"seed {seed} donor {name}-facts organ: recall {cv.mean():.3f} (paraphrase {cp.mean():.3f}; untouched {res['donor_base']:.3f}), ordinary-text ratio {pen:.4f}")
            if name == "true" and cv.mean() < MIN_ACC:
                json.dump({"untestable": True, "seed": seed, "recall": float(cv.mean())}, open(os.path.join(OUT, "donor_meta.json"), "w"))
                raise SystemExit(f"PRECONDITION FAILED (seed {seed}): donor recall {cv.mean():.3f} < {MIN_ACC}: hypothesis untestable")
        np.savez(fp, **res)
    Xz = VT.cap_positions(tok, m, VT.PROMPTS_REST, [p[0] for p in PZ], DL)
    np.save(os.path.join(OUT, "d_corpus.npy"), Xc.astype(np.float16)); np.save(os.path.join(OUT, "d_zorb.npy"), Xz)
    np.save(os.path.join(OUT, "d_test_states.npy"), VT.cap_last(tok, m, TW, DL))           # for D0 (label-free)
    final_last = VT.cap_last(tok, m, VT.REST_W, L - 1)
    json.dump({"donor_layer": DL, "donor_layers": L, "steps": STEPS, "rms_final": float(np.sqrt((final_last ** 2).mean(1)).mean()),
               "pos_d": [p[0] for p in P], "pos_r": [p[1] for p in P], "posz_d": [p[0] for p in PZ], "posz_r": [p[1] for p in PZ]},
              open(os.path.join(OUT, "donor_meta.json"), "w"))
    log(f"donor done: layer {DL} of {L}, {STEPS} steps")


def phase_receiver():
    VT.DONOR = DONOR                                                    # head() of the right donor inside VT.maps
    tok, m, labids = FT.load("smollm", torch.float32, DEV_R)
    from transformers import AutoTokenizer
    tok_d = AutoTokenizer.from_pretrained(os.path.join(ROOT, DONOR))
    dm = json.load(open(os.path.join(OUT, "donor_meta.json"))); assert not dm.get("untestable")
    L = m.config.num_hidden_layers; RL = L - 1; FT.STEPS = dm["steps"]
    C = json.load(open(os.path.join(EXP1, "corpus.json"))); ho = set(C["heldout_texts"])
    is_ho = np.concatenate([[i in ho] * len(p) for i, p in enumerate(dm["pos_d"])])
    Yc = VT.cap_positions(tok, m, C["texts"], dm["pos_r"], RL); Yz = VT.cap_positions(tok, m, VT.PROMPTS_REST, dm["posz_r"], RL)
    Xc = np.load(os.path.join(OUT, "d_corpus.npy")).astype(np.float32); Xz = np.load(os.path.join(OUT, "d_zorb.npy"))
    rms_r = float(np.sqrt((VT.cap_last(tok, m, VT.REST_W, L - 1) ** 2).mean(1)).mean())
    MP = VT.maps(tok_d, tok, Xc[~is_ho], Yc[~is_ho], Xz, Yz, dm["rms_final"], rms_r); t = MP["task"]
    # D0: bridge fidelity. Receiver test-word states read into donor space; is the nearest donor test-word state the same word?
    Hr = VT.cap_last(tok, m, TW, RL); Hd = np.load(os.path.join(OUT, "d_test_states.npy"))
    Xr = (Hr - t["my"]) @ MP["P_task"] + t["mx"]
    nz = lambda A: (A - A.mean(0)) / np.linalg.norm(A - A.mean(0), axis=1, keepdims=True)
    S = nz(Xr) @ nz(Hd).T; rank = (S > S[np.arange(len(TW)), np.arange(len(TW))][:, None]).sum(1)
    d0 = {"top1": float((rank == 0).mean()), "top5": float((rank < 5).mean()), "chance_top1": 1 / len(TW), "median_rank": float(np.median(rank))}
    info = {**MP["info"], "receiver_layer": RL, "donor_layer": dm["donor_layer"], "D0": d0}
    json.dump(info, open(os.path.join(OUT, "receiver_meta.json"), "w"), indent=1); log("maps + D0:", info)
    C_ho = [C["texts"][k] for k in sorted(ho)][: (3 if SMOKE else None)]
    base_nll = VT.nll(tok, m, C_ho); org = FT.Organ(m, RL); neutral_r = Yc[~is_ho]
    for seed in SEEDS:
        fpath = os.path.join(OUT, f"receiver_seed{seed}.json")
        if os.path.exists(fpath): log(f"seed {seed} done, skipping"); continue
        true, wrong = facts(seed); D = np.load(os.path.join(OUT, f"donor_organ_seed{seed}.npz"))
        mv = lambda Wd: VT.move(Wd, MP["P_task"], MP["Qv"], t["mx"], t["my"])
        d = D["true_W"].shape[0]; nrm = np.linalg.norm(D["true_W"]); rs = np.random.RandomState(900 + seed)
        src = {"transfer": D["true_W"], "wrong-facts organ": D["wrong_W"]}
        for k in range(N_RANDOM):
            Mr = rs.randn(d, RANK) @ rs.randn(RANK, d); src[f"random organ #{k}"] = (Mr / np.linalg.norm(Mr) * nrm).astype(np.float32)
        arms = {n: mv(W) for n, W in src.items()}
        Z = np.zeros((m.config.hidden_size,) * 2, np.float32); kk = min(d, Z.shape[0]); Z[:kk, :kk] = D["true_W"][:kk, :kk]
        arms["no translation (truncated/padded copy)"] = (Z, None)
        Wg, _, _ = FT.grow(tok, m, labids, true, RL, neutral_r, 700 + seed)
        arms["reference: receiver-grown organ, 208 own labels"] = (Wg, None)
        pu = FT.predict(tok, m, labids, TW)
        with template(PARA): pup = FT.predict(tok, m, labids, TW)
        res = {"labels": [l for _, l in true], "untouched": {"pred": [int(x) for x in pu], "pred_para": [int(x) for x in pup]}, "arms": {}}
        log(f"seed {seed}: untouched {(pu == res['labels']).mean():.3f}")
        for name, (W, c) in arms.items():
            org.on(W, c, 1.0); dmg = VT.nll(tok, m, C_ho) - base_nll; org.off()
            cv, cp, p1, p2 = recall(tok, m, labids, org, W, c, 1.0, true)
            res["arms"][name] = {"test": cv.tolist(), "para": cp.tolist(), "pred": [int(x) for x in p1], "pred_para": [int(x) for x in p2], "damage": float(dmg)}
            log(f"seed {seed} {name}: recall {cv.mean():.3f} (paraphrase {cp.mean():.3f}), damage {dmg:+.3f}")
        json.dump(res, open(fpath, "w"))


def signflip(d):
    obs = d.mean(); return float(np.mean([np.mean(d * np.array(sg)) >= obs - 1e-12 for sg in itertools.product([1, -1], repeat=len(d))]))


def phase_report():
    H = {"H9": ("smollm17", "same family, SmolLM2-1.7B → SmolLM2-360M"), "H10": ("qwen", "cross family, Qwen2.5-0.5B → SmolLM2-360M")}
    copy, ref = "no translation (truncated/padded copy)", "reference: receiver-grown organ, 208 own labels"
    rng = np.random.RandomState(0); boots = [rng.randint(0, len(TW), (BOOT, len(TW))) for _ in SEEDS]
    B = lambda v: np.mean([np.asarray(v[i], float)[boots[i]].mean(1) for i in range(len(SEEDS))], 0)
    L = [f"# Knowledge transplant: Zorb facts (KNOWLEDGE_DESIGN.md / PREREG.md H9, H10), seeds {SEEDS}", "",
         "Every test word has its own random letter, balanced within categories: any constant or category-based answer scores exactly 0.25.", ""]
    V = {}
    for h, (donor, title) in H.items():
        d = os.path.join(ROOT, "results", f"knowledge_{donor}{SFX}"); fs = [os.path.join(d, f"receiver_seed{s}.json") for s in SEEDS]
        meta = os.path.join(d, "donor_meta.json")
        if os.path.exists(meta) and json.load(open(meta)).get("untestable"):
            L += [f"## {h}: {title}: UNTESTABLE (donor recall below {MIN_ACC})", ""]; V[h] = {"pass_rule": False, "p": 1.0, "untestable": True}; continue
        if not all(os.path.exists(f) for f in fs):
            L += [f"## {h}: {title}: MISSING ({sum(os.path.exists(f) for f in fs)}/{len(SEEDS)} seeds)", ""]; V[h] = {"pass_rule": False, "p": 1.0, "missing": True}; continue
        R = [json.load(open(f)) for f in fs]; Dn = [np.load(os.path.join(d, f"donor_organ_seed{s}.npz")) for s in SEEDS]
        info = json.load(open(os.path.join(d, "receiver_meta.json")))
        arm = lambda r, n, f="test": np.array(r["arms"][n][f], float)
        rnd = lambda r, f="test": np.mean([arm(r, k, f) for k in r["arms"] if k.startswith("random organ #")], 0)
        lab = [np.array(r["labels"]) for r in R]
        U = [(np.array(r["untouched"]["pred"]) == l).astype(float) for r, l in zip(R, lab)]
        T = [arm(r, "transfer") for r in R]; W = [arm(r, "wrong-facts organ") for r in R]; Rn = [rnd(r) for r in R]; Cp = [arm(r, copy) for r in R]
        did = []
        for r, l in zip(R, lab):
            pt, pw, lw = np.array(r["arms"]["transfer"]["pred"]), np.array(r["arms"]["wrong-facts organ"]["pred"]), (l + 1) % 4
            did.append(((pt == l).astype(float) - (pw == l)) + ((pw == lw).astype(float) - (pt == lw)))
        dd = np.array([x.mean() for x in did]); p_did = signflip(dd)
        tr = np.array([a.mean() - b.mean() for a, b in zip(T, Rn)]); p_tr = signflip(tr)
        cmp = {}
        for k, v in (("untouched", U), ("wrong-facts", W), ("random", Rn), ("no translation", Cp)):
            x = B(T) - B(v); cmp[k] = (float(x.mean()), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)), float((x <= 0).mean()))
        ok = all(c[1] > 0 for c in cmp.values()) and p_tr < 0.05 and p_did < 0.05
        p = max([c[3] for c in cmp.values()] + [p_tr, p_did])
        V[h] = {"pass_rule": bool(ok), "p": float(p), "p_did": p_did, "p_transfer_random_seeds": p_tr, "dids": dd.tolist(), "cmp": cmp, "D0": info["D0"]}
        L += [f"## {h}: {title}", "",
              f"Donor recall with its own organ: " + "; ".join(f"s{s} {float(x['true_recall']):.3f} (paraphrase {float(x['true_recall_para']):.3f})" for s, x in zip(SEEDS, Dn)), "",
              f"D0 bridge fidelity (label-free): top-1 {info['D0']['top1']:.3f}, top-5 {info['D0']['top5']:.3f}, median rank {info['D0']['median_rank']:.0f} of {len(TW)} (chance top-1 {info['D0']['chance_top1']:.4f})", "",
              "| seed | untouched | transfer | wrong-facts | random (5) | no translation | receiver-grown (208 labels) | DiD |", "|---|---|---|---|---|---|---|---|"]
        for i, s in enumerate(SEEDS):
            L.append(f"| {s} | {U[i].mean():.3f} | {T[i].mean():.3f} | {W[i].mean():.3f} | {Rn[i].mean():.3f} | {Cp[i].mean():.3f} | {arm(R[i], ref).mean():.3f} | {dd[i]:+.3f} |")
        mean = lambda v: np.mean([x.mean() for x in v])
        L.append(f"| mean | {mean(U):.3f} | {mean(T):.3f} | {mean(W):.3f} | {mean(Rn):.3f} | {mean(Cp):.3f} | {np.mean([arm(r, ref).mean() for r in R]):.3f} | {dd.mean():+.3f} |")
        para = lambda n: np.mean([arm(r, n, "para").mean() for r in R])
        dmg = lambda n: [r["arms"][n]["damage"] for r in R]
        L += ["", "transfer vs " + "; ".join(f"{k} {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]" for k, c in cmp.items()),
              f"seed-level: transfer > random in {int((tr > 0).sum())}/{len(SEEDS)} (sign-flip p {p_tr:.4f}); DiD > 0 in {int((dd > 0).sum())}/{len(SEEDS)} (sign-flip p {p_did:.4f})",
              f"→ own rule **{'PASSED' if ok else 'NOT MET'}**, hypothesis p = {p:.4f}", "",
              f"D1 paraphrase recall (descriptive): untouched {np.mean([(np.array(r['untouched']['pred_para']) == l).mean() for r, l in zip(R, lab)]):.3f}, "
              f"transfer {para('transfer'):.3f}, random {np.mean([rnd(r, 'para').mean() for r in R]):.3f}, receiver-grown {para(ref):.3f}",
              f"D2 damage, nats/token at α = 1: transfer {min(dmg('transfer')):+.3f} to {max(dmg('transfer')):+.3f}; receiver-grown {min(dmg(ref)):+.3f} to {max(dmg(ref)):+.3f}", ""]
    order = sorted(V, key=lambda h: V[h]["p"]); alive = True
    L += ["## Holm-Bonferroni over H9, H10 (family-wise 0.05; missing or untestable = not rejected)", "", "| hypothesis | own rule | p | threshold | confirmed |", "|---|---|---|---|---|"]
    for i, h in enumerate(order):
        thr = 0.05 / (len(V) - i); conf = alive and V[h]["pass_rule"] and V[h]["p"] <= thr; alive = alive and conf; V[h]["holm_confirmed"] = bool(conf)
        L.append(f"| {h} | {'PASSED' if V[h]['pass_rule'] else 'NOT MET'} | {V[h]['p']:.4f} | {thr:.4f} | {'**YES**' if conf else 'no'} |")
    open(os.path.join(ROOT, "results", f"KNOWLEDGE_RESULTS{SFX}.md"), "w").write("\n".join(L) + "\n")
    json.dump(V, open(os.path.join(ROOT, "results", f"knowledge_verdicts{SFX}.json"), "w"), indent=1); print("\n".join(L))


if __name__ == "__main__":
    import faulthandler, signal
    faulthandler.register(signal.SIGTERM, all_threads=True, chain=True)
    torch.manual_seed(0); np.random.seed(0)
    {"pilot": phase_pilot, "donor": phase_donor, "receiver": phase_receiver, "report": phase_report}[sys.argv[1]]()

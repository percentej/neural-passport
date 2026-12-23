"""Diagnostic for experiment 2 (research/IDEAS.md): WHERE does the translated organ break?

The donor organ (results/exp2/donor_organ_seed*.npz, M = 896x896, rank 8, after donor layer 14) does two things:
  READ  - looks at the donor's state h_d and
  WRITE - adds the output o = h_d·M, which steers the donor to the answer.
Transport (exp2) needs both sides to survive the translator T (donor layer 14 -> receiver layer 22).
Each side is tested on its own, at the answer position only, on the 208 test words:

  INPUT SIDE (run in the DONOR): give the donor the organ output computed from the RECEIVER's state
     translated back, o_t = T^-1(h_r)·M, added at the answer position. If T carries what the organ reads, the
     donor should answer as well as with its own o_d = h_d·M.
       reference  o_d (donor's own read, answer position only)
       null       o from the receiver's MEAN state (no word information)
  OUTPUT SIDE (run in the RECEIVER): give the receiver the donor's own organ output, translated forward,
     s·o_d·R, at the answer position. If T carries what the organ writes, the receiver should answer correctly.
       controls   wrong-skill organ output (same pipeline); random vector of equal norm (5 draws)
  MAP FIT on Zorb prompts: held-out R² of T on the 208 test words' answer-position states.

Two translators are compared (both label-free):
  plain   Procrustes on ordinary text (exactly the exp2 map)
  task    Procrustes on ordinary text + all matched positions of Zorb prompts of the 224 NON-test words
          (no labels; the two parts get equal total weight). Exploratory, as a pointer for the next design.
EXTRA (exploratory): full exp2-style transfer (organ at all positions, α = 1) with the task translator,
          with wrong-skill and random-organ controls through the same map.

READING RULES (fixed before running):
  input side works  if donor acc with o_t ≥ midpoint(null, reference) and its 95% CI vs null is above 0
  output side works if receiver acc with s·o_d·R beats random AND wrong-skill with 95% CIs above 0 at α = 1
Phases: python diag_test.py rstates | donor | receiver | report
"""
import json, os, sys, time
os.environ.setdefault("NP_DEVICE", "cpu")
import numpy as np
import torch
from transformers import AutoTokenizer
import skill_test as ST
import transplant_test as TT
import recipe_a_test as RA

ROOT = ST.ROOT
SMOKE = os.environ.get("NP_SMOKE") == "1"
OUT = os.path.join(ROOT, "results", "diag_smoke" if SMOKE else "diag"); os.makedirs(OUT, exist_ok=True)
EXP1, EXP2 = os.path.join(ROOT, "results", "exp1"), os.path.join(ROOT, "results", "exp2")
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

SEEDS = [0, 1, 2]
DL, RL = 14, 22                      # exp2's donor layer and the receiver layer it chose
OUT_ALPHAS = [0.5, 1, 2, 4]
N_RANDOM, BOOT = 5, 2000
if SMOKE: SEEDS, OUT_ALPHAS, N_RANDOM = [0], [1], 1

REST_W = [w for ci in range(4) for w in ST.REST[ci]]
TEST_W = [w for w, _ in ST.TEST]
PROMPTS_REST = [ST.PROMPT.format(w) for w in REST_W]


class LastAdd:
    """Adds a per-example vector at the answer (last) position after decoder layer `layer`."""
    def __init__(self, m, layer): self.m, self.layer, self.v, self.last, self.h = m, layer, None, None, None
    def _hook(self, mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h.clone(); h[torch.arange(len(self.last)), self.last] += self.v
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    @torch.no_grad()
    def predict(self, tok, labids, words, vecs, alpha=1.0, bs=32):
        preds = []
        self.h = self.m.model.layers[self.layer].register_forward_hook(self._hook)
        try:
            for i in range(0, len(words), bs):
                enc = tok([ST.PROMPT.format(w) for w in words[i:i + bs]], return_tensors="pt", padding=True)
                self.last = enc.attention_mask.sum(1) - 1
                self.v = alpha * torch.as_tensor(vecs[i:i + bs], dtype=torch.float32)
                lg = ST.batch_logits(tok, self.m, "cpu", words[i:i + bs], None)
                preds.append(lg[:, labids].argmax(1))
        finally:
            self.h.remove()
        return torch.cat(preds).numpy()


def wprocrustes(X, Y, w):
    """Weighted Procrustes with scale: rows weighted by w (sum normalised)."""
    w = w / w.sum(); mx, my = w @ X, w @ Y
    Xc, Yc = (X - mx) * np.sqrt(w)[:, None], (Y - my) * np.sqrt(w)[:, None]
    U, _, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    return dict(R=U @ Vt, s=np.linalg.norm(Yc) / np.linalg.norm(Xc), mx=mx, my=my)


def zorb_positions(tok_d, tok_r):
    rs = np.random.RandomState(3)
    P = [TT.matched_positions(p, tok_d, tok_r, rs) for p in PROMPTS_REST]
    return [p[0] for p in P], [p[1] for p in P]


# ---------------------------------------------------------------- phase: receiver states
def phase_rstates():
    tok, m, dev, labids = ST.load("smollm")
    tok_d = AutoTokenizer.from_pretrained(os.path.join(ROOT, "qwen"))
    C = json.load(open(os.path.join(EXP1, "corpus.json")))
    np.save(os.path.join(OUT, "r_corpus.npy"), TT.text_states(tok, m, C["texts"], C["pos_recv"], [RL])[:, 0].astype(np.float32))
    _, pr = zorb_positions(tok_d, tok)
    np.save(os.path.join(OUT, "r_zorb_rest.npy"), TT.text_states(tok, m, PROMPTS_REST, pr, [RL])[:, 0].astype(np.float32))
    np.save(os.path.join(OUT, "r_last_test.npy"), RA.last_states(tok, m, TEST_W, RL))
    np.save(os.path.join(OUT, "r_last_rest.npy"), RA.last_states(tok, m, REST_W, RL))
    log("receiver states saved")


# ---------------------------------------------------------------- phase: donor (maps + input-side test)
def fit_maps():
    C = json.load(open(os.path.join(EXP1, "corpus.json")))
    ho = set(C["heldout_texts"]); counts = [len(p) for p in C["pos_donor"]]
    is_ho = np.concatenate([[i in ho] * c for i, c in enumerate(counts)])
    Xc = np.load(os.path.join(EXP1, "donor_corpus_states.npy"))[:, TT.DONOR_LAYERS.index(DL)].astype(np.float32)[~is_ho]
    Yc = np.load(os.path.join(OUT, "r_corpus.npy"))[~is_ho]
    Xz, Yz = np.load(os.path.join(OUT, "d_zorb_rest.npy")), np.load(os.path.join(OUT, "r_zorb_rest.npy"))
    plain = TT.procrustes(Xc, Yc)
    w = np.concatenate([np.full(len(Xc), 0.5 / len(Xc)), np.full(len(Xz), 0.5 / len(Xz))])
    task = wprocrustes(np.concatenate([Xc, Xz]), np.concatenate([Yc, Yz]), w)
    return {"plain": plain, "task": task}


def fwd(P, X): return (X - P["mx"]) @ P["R"] * P["s"] + P["my"]
def back(P, Y): return (Y - P["my"]) @ P["R"].T / P["s"] + P["mx"]


def phase_donor():
    tok, m, dev, labids = ST.load("qwen")
    tok_r = AutoTokenizer.from_pretrained(os.path.join(ROOT, "smollm"))
    pdn, _ = zorb_positions(tok, tok_r)
    np.save(os.path.join(OUT, "d_zorb_rest.npy"), TT.text_states(tok, m, PROMPTS_REST, pdn, [DL])[:, 0].astype(np.float32))
    hd_test = RA.last_states(tok, m, TEST_W, DL)
    maps = fit_maps(); hr_test = np.load(os.path.join(OUT, "r_last_test.npy"))
    meta = {}
    for k, P in maps.items():
        meta[f"R2_{k}_on_test_answer_position"] = TT.r2(fwd(P, hd_test), hr_test)
        meta[f"R2_{k}_back_on_test_answer_position"] = TT.r2(back(P, hr_test), hd_test)
    log("map fit on the 208 test words' answer-position states: " + ", ".join(f"{k} {v:.3f}" for k, v in meta.items()))
    np.savez(os.path.join(OUT, "maps.npz"), **{f"{k}_{f}": v for k, P in maps.items() for f, v in P.items()})
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    la = LastAdd(m, DL); hr_mean = np.load(os.path.join(OUT, "r_last_rest.npy")).mean(0, keepdims=True)
    res = {}
    for seed in SEEDS:
        S = ST.seed_setup(seed); M = np.load(os.path.join(EXP2, f"donor_organ_seed{seed}.npz"))["true_W"]
        cv = lambda v: ST.correct_vec(la.predict(tok, labids, TEST_W, v), ST.TEST, S["rule"]).tolist()
        o_d = hd_test @ M
        r = {"donor untouched": ST.correct_vec(ST.predict(tok, m, dev, labids, TEST_W), ST.TEST, S["rule"]).tolist(),
             "reference: donor's own read (o_d)": cv(o_d),
             "null: read from receiver mean state": cv(np.repeat(back(maps["plain"], hr_mean) @ M, len(TEST_W), 0))}
        for k, P in maps.items():
            o_t = back(P, hr_test) @ M
            r[f"input via {k} translator (o_t)"] = cv(o_t)
            cos = (o_t * o_d).sum(1) / np.linalg.norm(o_t, axis=1) / np.linalg.norm(o_d, axis=1)
            meta[f"seed{seed}_cos_o_t_o_d_{k}"] = float(np.mean(cos))
        res[seed] = r
        log(f"seed {seed} INPUT side (donor acc): " + "; ".join(f"{k} {np.mean(v):.3f}" for k, v in r.items()))
    json.dump(res, open(os.path.join(OUT, "input_side.json"), "w")); json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    np.save(os.path.join(OUT, "d_last_test.npy"), hd_test)


# ---------------------------------------------------------------- phase: receiver (output-side test + task-map transfer)
def phase_receiver():
    tok, m, dev, labids = ST.load("smollm")
    Z = np.load(os.path.join(OUT, "maps.npz")); maps = {k: {f: Z[f"{k}_{f}"] for f in ("R", "s", "mx", "my")} for k in ("plain", "task")}
    hd_test = np.load(os.path.join(OUT, "d_last_test.npy"))
    la = LastAdd(m, RL); org = RA.Organ(m, RL)
    C = json.load(open(os.path.join(EXP1, "corpus.json"))); C_ho = [C["texts"][k] for k in sorted(set(C["heldout_texts"]))]
    base_nll = TT.neutral_nll(tok, m, C_ho)
    res = {}
    for seed in SEEDS:
        S = ST.seed_setup(seed); D = np.load(os.path.join(EXP2, f"donor_organ_seed{seed}.npz"))
        cvp = lambda p: ST.correct_vec(p, ST.TEST, S["rule"]).tolist()
        r = {"receiver untouched": cvp(ST.predict(tok, m, dev, labids, TEST_W)), "output": {}, "full transfer (task translator)": {}}
        rs = np.random.RandomState(950 + seed)
        for k, P in maps.items():
            ot = (hd_test @ D["true_W"]) @ P["R"] * P["s"]; ow = (hd_test @ D["wrong_W"]) @ P["R"] * P["s"]
            nrm = np.linalg.norm(ot, axis=1, keepdims=True)
            rnd = [rs.randn(*ot.shape) for _ in range(N_RANDOM)]; rnd = [x / np.linalg.norm(x, axis=1, keepdims=True) * nrm for x in rnd]
            for a in OUT_ALPHAS:
                r["output"][f"{k}|true|{a}"] = cvp(la.predict(tok, labids, TEST_W, ot, a))
                r["output"][f"{k}|wrong|{a}"] = cvp(la.predict(tok, labids, TEST_W, ow, a))
                r["output"][f"{k}|random|{a}"] = np.mean([cvp(la.predict(tok, labids, TEST_W, x, a)) for x in rnd], 0).tolist()
            log(f"seed {seed} OUTPUT side via {k} translator (receiver acc at α=1): true {np.mean(r['output'][f'{k}|true|1']):.3f}, "
                f"wrong-skill {np.mean(r['output'][f'{k}|wrong|1']):.3f}, random {np.mean(r['output'][f'{k}|random|1']):.3f}")
        # exploratory: full transfer with the task translator (same construction as exp2's theseus())
        P = maps["task"]
        def theseus(Mx):
            L = P["R"].T @ Mx @ P["R"]; return L, P["s"] * P["mx"] @ Mx @ P["R"] - P["my"] @ L
        arms = {"transfer": D["true_W"], "wrong-skill organ": D["wrong_W"]}
        nrmM = np.linalg.norm(D["true_W"])
        for j in range(N_RANDOM):
            Mr = rs.randn(D["true_W"].shape[0], RA.RANK) @ rs.randn(RA.RANK, D["true_W"].shape[0]); arms[f"random organ #{j}"] = Mr / np.linalg.norm(Mr) * nrmM
        for name, Mx in arms.items():
            W, c = theseus(Mx)
            org.on(W, c, 1.0); dmg = TT.neutral_nll(tok, m, C_ho) - base_nll
            p = ST.predict(tok, m, dev, labids, TEST_W); org.off()
            r["full transfer (task translator)"][name] = {"test": cvp(p), "damage": float(dmg)}
        log(f"seed {seed} full transfer, task translator, α=1: " + "; ".join(f"{k} {np.mean(v['test']):.3f}" for k, v in r["full transfer (task translator)"].items()))
        res[seed] = r
    json.dump(res, open(os.path.join(OUT, "output_side.json"), "w"))


# ---------------------------------------------------------------- phase: report
def phase_report():
    I = json.load(open(os.path.join(OUT, "input_side.json"))); O = json.load(open(os.path.join(OUT, "output_side.json")))
    meta = json.load(open(os.path.join(OUT, "meta.json"))); ks = [str(s) for s in SEEDS]
    nI = len(TEST_W); rng = np.random.RandomState(0); boots = [rng.randint(0, nI, (BOOT, nI)) for _ in SEEDS]
    B = lambda vs: np.mean([np.asarray(v, float)[boots[i]].mean(1) for i, v in enumerate(vs)], 0)
    ci = lambda x: f"[{np.percentile(x, 2.5):+.3f}, {np.percentile(x, 97.5):+.3f}]"
    row = lambda name, vs: f"| {name} | " + " | ".join(f"{np.mean(v):.3f}" for v in vs) + f" | {np.mean([np.mean(v) for v in vs]):.3f} |"
    L = ["# Diagnostic results: where does the translated organ break? (auto-generated by `python diag_test.py report`)", "",
         f"Donor layer {DL}, receiver layer {RL}, 208 test words, seeds {SEEDS}, chance 0.25.", "",
         "## Translator fit on the test words' answer-position states (held-out R²)", ""]
    L += [f"- {k}: {v:.3f}" for k, v in meta.items() if k.startswith("R2")]
    L += ["", "Mean cosine between the organ output computed from the translated receiver state (o_t) and the donor's own (o_d):", ""]
    L += [f"- {k}: {v:.3f}" for k, v in meta.items() if "cos" in k]
    L += ["", "## INPUT side (accuracy of the DONOR when its organ reads the receiver's state through the translator)", "",
          "| condition | seed 0 | seed 1 | seed 2 | mean |", "|---|---|---|---|---|"]
    names = list(I[ks[0]].keys())
    for n in names: L.append(row(n, [I[k][n] for k in ks]))
    ref, null = [I[k]["reference: donor's own read (o_d)"] for k in ks], [I[k]["null: read from receiver mean state"] for k in ks]
    mid = (np.mean([np.mean(v) for v in ref]) + np.mean([np.mean(v) for v in null])) / 2
    L += ["", f"Midpoint(null, reference) = {mid:.3f}", ""]
    for t in ("plain", "task"):
        v = [I[k][f"input via {t} translator (o_t)"] for k in ks]; d = B(v) - B(null)
        works = np.mean([np.mean(x) for x in v]) >= mid and np.percentile(d, 2.5) > 0
        L.append(f"- {t} translator: vs null {d.mean():+.3f} {ci(d)} → **input side {'WORKS' if works else 'BREAKS'}**")
    L += ["", "## OUTPUT side (accuracy of the RECEIVER given the donor's own organ output, translated forward, at the answer position)", "",
          "| translator · organ · α | seed 0 | seed 1 | seed 2 | mean |", "|---|---|---|---|---|", row("receiver untouched", [O[k]["receiver untouched"] for k in ks])]
    for t in ("plain", "task"):
        for a in OUT_ALPHAS:
            for o in ("true", "wrong", "random"):
                L.append(row(f"{t} · {o} · {a}", [O[k]["output"][f"{t}|{o}|{a}"] for k in ks]))
    L.append("")
    for t in ("plain", "task"):
        tv = B([O[k]["output"][f"{t}|true|1"] for k in ks])
        dw, dr = tv - B([O[k]["output"][f"{t}|wrong|1"] for k in ks]), tv - B([O[k]["output"][f"{t}|random|1"] for k in ks])
        works = np.percentile(dw, 2.5) > 0 and np.percentile(dr, 2.5) > 0
        L.append(f"- {t} translator, α=1: vs wrong-skill {dw.mean():+.3f} {ci(dw)}; vs random {dr.mean():+.3f} {ci(dr)} → **output side {'WORKS' if works else 'BREAKS'}**")
    L += ["", "## EXPLORATORY: full transfer with the task translator (organ at all positions, α = 1)", "",
          "| arm | seed 0 | seed 1 | seed 2 | mean | damage (nats/token) |", "|---|---|---|---|---|---|", row("receiver untouched", [O[k]["receiver untouched"] for k in ks]) + " – |"]
    F = lambda n: [O[k]["full transfer (task translator)"][n]["test"] for k in ks]
    Fd = lambda n: np.mean([O[k]["full transfer (task translator)"][n]["damage"] for k in ks])
    rnames = [n for n in O[ks[0]]["full transfer (task translator)"] if n.startswith("random")]
    L.append(row("transfer", F("transfer")) + f" {Fd('transfer'):+.3f} |")
    L.append(row("wrong-skill organ", F("wrong-skill organ")) + f" {Fd('wrong-skill organ'):+.3f} |")
    rv = [np.mean([O[k]["full transfer (task translator)"][n]["test"] for n in rnames], 0) for k in ks]
    L.append(row(f"random organ ({len(rnames)} draws)", rv) + f" {np.mean([Fd(n) for n in rnames]):+.3f} |")
    tv = B(F("transfer"))
    L += ["", f"- transfer vs wrong-skill: {(tv - B(F('wrong-skill organ'))).mean():+.3f} {ci(tv - B(F('wrong-skill organ')))}; "
              f"vs random: {(tv - B(rv)).mean():+.3f} {ci(tv - B(rv))}"]
    open(os.path.join(OUT, "diag_table.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    import faulthandler, signal
    faulthandler.register(signal.SIGTERM, all_threads=True, chain=True)
    torch.manual_seed(0); np.random.seed(0)
    {"rstates": phase_rstates, "donor": phase_donor, "receiver": phase_receiver, "report": phase_report}[sys.argv[1]]()

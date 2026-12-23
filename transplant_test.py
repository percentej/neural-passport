"""Experiment 1 (research/IDEAS.md, Recipe B, small version): a training-free, switched weight-edit
transplant of the donor's learned Zorb skill into the receiver.

THE PART THAT IS MOVED: for each word category c, the donor's "skill delta": how the donor's hidden
state (last token, middle layers) changes when it uses its learned skill (the soft prompt from Step 3),
averaged over transfer-pool words of that category. A chunk of numbers, not text.

PIPELINE (each piece adapted from a published method; see research/IDEAS.md):
  1. Translator: orthogonal Procrustes map (with scale) donor-layer -> receiver-layer, fitted on
     matched token positions of ordinary text the donor generates itself (thousands of positions,
     not the 200 sentences used in Step 1). Layer pairing and 4-layer window chosen by held-out R2
     of the map only (no skill labels involved).
  2. Topic orthogonalization: remove from the moved vector the receiver's own "this is category c"
     direction, keeping only what the skill adds.
  3. Switched install: for each category, a permanent rank-1 edit of down_proj in each window layer,
     W += (alpha/4) v w^T, where the switch w is ridge-fitted so w.x ~ 1 on the receiver's own MLP
     keys for words of category c and ~ 0 for other categories and ordinary text. The switch needs
     category membership of non-test words (the receiver already knows categories); it never sees a
     Zorb label.

ARMS (all use the identical switch and install; only the moved vector differs):
  transfer           donor true-skill delta -> Procrustes -> topic-orth
  transfer, no orth  same without step 2 (ablation)
  wrong-skill donor  donor delta for the deranged rule, same pipeline (control)
  random             norm-matched random vectors, 5 draws (control)
  no donor           receiver's own category direction, norm-matched (CRT's no-donor control)
  old translator     donor delta mapped by the Step-1-style ridge map on 200 sentences (diagnostic)
  ceiling            receiver's OWN skill delta (receiver prompt-tuned on true pool labels), no map:
                     how much this install mechanism can carry at all

ALPHA (edit strength) RULE, label-free, fixed in advance: alpha in ALPHAS; primary = largest alpha whose
damage (increase of mean next-token loss on held-out ordinary text) is <= DAMAGE_MAX nats/token; if none,
the smallest. Secondary (marked label-tuned): alpha with best accuracy on the transfer pool (validation).

SUCCESS (fixed in advance): at the primary alpha, "transfer" beats receiver untouched, wrong-skill donor,
random and no-donor on test accuracy, each with a paired bootstrap 95% CI entirely above 0.

Phases (one model in memory at a time):  python transplant_test.py donor | receiver | report
"""
import gc, json, os, random, sys, time
os.environ.setdefault("NP_DEVICE", "cpu")
import numpy as np
import torch
import torch.nn.functional as Fn
from transformers import AutoTokenizer
import skill_test as ST

ROOT = ST.ROOT
SMOKE = os.environ.get("NP_SMOKE") == "1"   # code-path test only: tiny sizes, separate output dir, meaningless numbers
OUT = os.path.join(ROOT, "results", "exp1_smoke" if SMOKE else "exp1"); os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

# ---------------------------------------------------------------- pre-registered settings
SEEDS = [0, 1, 2]
N_GEN, GEN_TOKENS, GEN_BATCH, MAX_POS_PER_TEXT = 300, 96, 20, 40
DONOR_LAYERS = list(range(8, 21))        # Qwen: 24 layers
RECV_LAYERS = list(range(10, 29))        # SmolLM: 32 layers
WINDOW, WINDOW_STARTS = 4, list(range(14, 22))   # window = 4 consecutive receiver layers within 14..24
HELDOUT_FRAC = 0.2
N_NEUTRAL_KEYS, GATE_LAMBDA_REL = 2000, 0.1
ALPHAS = [0.5, 1, 2, 4, 8, 16, 32]
DAMAGE_MAX = 0.05
N_RANDOM, BOOT = 5, 2000
if SMOKE: SEEDS, N_GEN, GEN_TOKENS, ALPHAS, N_RANDOM = [0], 20, 32, [1, 8], 5

TOPICS = """the history of clocks|how bridges are built|learning to play the piano|the water cycle|planning a small garden
|how trains changed travel|the invention of paper|why the sky looks blue|how computers store numbers|the life of a lighthouse
|building a wooden chair|how tides work|the first printing presses|caring for old books|how glass is made
|the rules of chess|how volcanoes form|writing a good letter|the history of maps|how a radio works
|organising a small library|the basics of photography|how rivers shape valleys|keeping a diary|the science of rainbows
|how mountains are measured|the story of the alphabet|repairing a bicycle|how sound travels|the history of bells
|learning a new language|how paint is mixed|the design of old castles|how weather is forecast|making a paper boat
|the history of calendars|how magnets work|choosing a good umbrella|the art of calligraphy|how clouds form""".replace("\n", "").split("|")
STYLES = ["Write a short paragraph about {}.", "Explain {} to a curious beginner.", "Here are some notes on {}:",
          "A short essay on {}.", "Describe {} in simple words.", "Some interesting facts about {}:",
          "Tell a calm story that involves {}.", "A teacher explains {} to a class."]


# ---------------------------------------------------------------- helpers
@torch.no_grad()
def word_states(tok, m, words, layers, soft=None, bs=32):
    """Last-token residual states after each layer in `layers` for the Zorb prompt of each word."""
    dev = next(m.parameters()).device; out = []
    for i in range(0, len(words), bs):
        enc = tok([ST.PROMPT.format(w) for w in words[i:i + bs]], return_tensors="pt", padding=True).to(dev)
        last = enc.attention_mask.sum(1) - 1
        if soft is None:
            hs = m.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, output_hidden_states=True).hidden_states
        else:
            sp = torch.as_tensor(soft, dtype=torch.float32, device=dev)
            emb = m.get_input_embeddings()(enc.input_ids)
            sp = sp.unsqueeze(0).expand(len(enc.input_ids), -1, -1)
            am = torch.cat([torch.ones(sp.shape[:2], dtype=enc.attention_mask.dtype, device=dev), enc.attention_mask], 1)
            hs = m.model(inputs_embeds=torch.cat([sp, emb], 1), attention_mask=am, output_hidden_states=True).hidden_states
            last = last + sp.shape[1]
        idx = torch.arange(len(last), device=dev)
        out.append(torch.stack([hs[l + 1][idx, last] for l in layers], 1).cpu().numpy())
    return np.concatenate(out)


def matched_positions(text, tok_a, tok_b, rs):
    """Token indices in both tokenizers whose tokens END at the same character (same text prefix)."""
    oa = tok_a(text, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
    ob = tok_b(text, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
    ea = {e: i for i, (_, e) in enumerate(oa) if i >= 3}
    eb = {e: i for i, (_, e) in enumerate(ob) if i >= 3}
    common = sorted(set(ea) & set(eb))
    if len(common) > MAX_POS_PER_TEXT: common = sorted(rs.choice(common, MAX_POS_PER_TEXT, replace=False).tolist())
    return [ea[e] for e in common], [eb[e] for e in common], common


@torch.no_grad()
def text_states(tok, m, texts, pos_lists, layers):
    out = []
    for t, pos in zip(texts, pos_lists):
        ids = tok(t, return_tensors="pt", add_special_tokens=False).input_ids
        hs = m.model(input_ids=ids, output_hidden_states=True).hidden_states
        out.append(torch.stack([hs[l + 1][0, pos] for l in layers], 1).numpy().astype(np.float16))
    return np.concatenate(out)


def step1_anchor_sentences():
    """The exact 200 neutral anchor sentences of run_test.py (same RNG sequence)."""
    random.seed(0)
    SUBJ = ["The teacher","A young engineer","My neighbour","The old fisherman","Our manager","The doctor","A small child","The musician","The committee","A tourist","The farmer","Her brother","The pilot","A journalist","The librarian","The mechanic","The students","A stranger","The chef","The mayor"]
    PRED = ["walked slowly through the market","explained the new plan to everyone","forgot to bring the documents","built a small wooden boat","read a long article about history","waited for the train in the rain","opened the window and looked outside","counted the coins on the table","wrote a letter to an old friend","repaired the broken clock","climbed the hill before sunrise","answered the phone quickly","painted the fence last week","asked a question about the schedule","carried the heavy boxes upstairs","studied the map carefully","planted trees along the road","checked the numbers twice","spoke quietly about the future","packed a bag for the journey"]
    allp = [f"{s} {p}." for s in SUBJ for p in PRED]; random.shuffle(allp); return allp[:200]


@torch.no_grad()
def sentence_last_states(tok, m, sents, layers):
    out = []
    for s in sents:
        hs = m.model(**tok(s, return_tensors="pt"), output_hidden_states=True).hidden_states
        out.append(np.stack([hs[l + 1][0, -1].numpy() for l in layers]))
    return np.stack(out)


def skill_delta(tok, m, words_by_cat, layers, soft):
    """Per category: mean over words of (state with skill soft prompt - state without)."""
    return np.stack([(word_states(tok, m, ws, layers, soft) - word_states(tok, m, ws, layers)).mean(0) for ws in words_by_cat])


def words_by_cat(items):
    return [[w for w, ci in items if ci == c] for c in range(4)]


# ---------------------------------------------------------------- phase: donor
def phase_donor():
    tok, m, dev, labids = ST.load("qwen")
    tok_r = AutoTokenizer.from_pretrained(os.path.join(ROOT, "smollm"))
    # 1. ordinary text written by the donor itself (no download, no Zorb content)
    cpath = os.path.join(OUT, "corpus.json")
    if not os.path.exists(cpath):
        torch.manual_seed(1234); rs = np.random.RandomState(1234)
        prompts = [STYLES[rs.randint(len(STYLES))].format(TOPICS[rs.randint(len(TOPICS))]) for _ in range(N_GEN)]
        tok.padding_side = "left"; texts = []
        for i in range(0, N_GEN, GEN_BATCH):
            enc = tok(prompts[i:i + GEN_BATCH], return_tensors="pt", padding=True)
            with torch.no_grad():
                g = m.generate(**enc, max_new_tokens=GEN_TOKENS, do_sample=True, temperature=0.9, top_p=0.95, pad_token_id=tok.pad_token_id)
            for p, row in zip(prompts[i:i + GEN_BATCH], g[:, enc.input_ids.shape[1]:]):
                texts.append(p + " " + tok.decode(row, skip_special_tokens=True).strip())
            log(f"generated {len(texts)}/{N_GEN} texts")
        tok.padding_side = "right"
        rs = np.random.RandomState(99); P = [matched_positions(t, tok, tok_r, rs) for t in texts]
        heldout = sorted(np.random.RandomState(7).choice(N_GEN, int(N_GEN * HELDOUT_FRAC), replace=False).tolist())
        json.dump({"texts": texts, "pos_donor": [p[0] for p in P], "pos_recv": [p[1] for p in P],
                   "char_ends": [p[2] for p in P], "heldout_texts": heldout}, open(cpath, "w"))
    C = json.load(open(cpath))
    log(f"corpus: {len(C['texts'])} texts, {sum(map(len, C['pos_donor']))} matched positions")
    # 2. donor states at matched positions, and for the 200 Step-1 anchor sentences
    np.save(os.path.join(OUT, "donor_corpus_states.npy"), text_states(tok, m, C["texts"], C["pos_donor"], DONOR_LAYERS))
    np.save(os.path.join(OUT, "donor_anchor200_states.npy"), sentence_last_states(tok, m, step1_anchor_sentences(), DONOR_LAYERS))
    log("donor corpus + anchor states saved")
    # 3. donor skill deltas (true skill and wrong skill) per seed, from Step 3's donor soft prompts
    for seed in SEEDS:
        S = ST.seed_setup(seed); D = np.load(os.path.join(ROOT, "results", "step3", f"donor_seed{seed}.npz"))
        res = {}
        for skill in ("true", "wrong"):
            res[f"{skill}_delta"] = skill_delta(tok, m, words_by_cat(S["pool"]), DONOR_LAYERS, D[f"{skill}_soft"])
            log(f"seed {seed} donor {skill}-skill delta norms (mid layer): {np.linalg.norm(res[f'{skill}_delta'][:, 6], axis=1).round(2)}")
        np.savez(os.path.join(OUT, f"donor_delta_seed{seed}.npz"), **res)
    ST.free(m)


# ---------------------------------------------------------------- phase: receiver
def r2(pred, Y): return float(1 - ((pred - Y) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def procrustes(X, Y):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    U, _, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    R = U @ Vt; s = np.linalg.norm(Yc) / np.linalg.norm(Xc)
    return dict(R=R, s=s, mx=mx, my=my)


def ridge200(X, Y):   # Step-1 style dual ridge (run_test.py)
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    K = Xc @ Xc.T; lam = 1e-2 * np.trace(K) / len(K)
    return dict(W=Xc.T @ np.linalg.solve(K + lam * np.eye(len(K)), Yc), mx=mx, my=my)


@torch.no_grad()
def mlp_keys(tok, m, layers, words=None, texts=None, pos_lists=None):
    """Inputs of down_proj (the MLP 'keys') at the last token of word prompts, or at given text positions."""
    cache = {}
    hooks = [m.model.layers[l].mlp.down_proj.register_forward_pre_hook(lambda mod, inp, l=l: cache.__setitem__(l, inp[0])) for l in layers]
    out = {l: [] for l in layers}
    try:
        if words is not None:
            for i in range(0, len(words), 32):
                enc = tok([ST.PROMPT.format(w) for w in words[i:i + 32]], return_tensors="pt", padding=True)
                last = enc.attention_mask.sum(1) - 1; m.model(**enc)
                for l in layers: out[l].append(cache[l][torch.arange(len(last)), last].numpy())
        else:
            for t, pos in zip(texts, pos_lists):
                m.model(input_ids=tok(t, return_tensors="pt", add_special_tokens=False).input_ids)
                for l in layers: out[l].append(cache[l][0, pos].numpy())
    finally:
        for h in hooks: h.remove()
    return {l: np.concatenate(v) for l, v in out.items()}


@torch.no_grad()
def neutral_nll(tok, m, texts):
    tot, n = 0.0, 0
    for t in texts:
        ids = tok(t, return_tensors="pt", add_special_tokens=False).input_ids
        lg = m(input_ids=ids).logits[0, :-1]
        tot += float(Fn.cross_entropy(lg, ids[0, 1:], reduction="sum")); n += ids.shape[1] - 1
    return tot / n


def phase_receiver():
    tok, m, dev, labids = ST.load("smollm")
    C = json.load(open(os.path.join(OUT, "corpus.json")))
    ho = set(C["heldout_texts"]); counts = [len(p) for p in C["pos_recv"]]
    is_ho = np.concatenate([[i in ho] * c for i, c in enumerate(counts)])
    Xd = np.load(os.path.join(OUT, "donor_corpus_states.npy")).astype(np.float32)
    Yr = text_states(tok, m, C["texts"], C["pos_recv"], RECV_LAYERS).astype(np.float32)
    A_d = np.load(os.path.join(OUT, "donor_anchor200_states.npy"))
    A_r = sentence_last_states(tok, m, step1_anchor_sentences(), RECV_LAYERS)
    log(f"receiver states: {Yr.shape}, held-out positions {is_ho.sum()}")

    # 1. translator: best donor layer per receiver layer, then best 4-layer window, by held-out R2 only
    R2 = np.zeros((len(RECV_LAYERS), len(DONOR_LAYERS)))
    for i in range(len(RECV_LAYERS)):
        for j in range(len(DONOR_LAYERS)):
            P = procrustes(Xd[~is_ho, j], Yr[~is_ho, i])
            R2[i, j] = r2((Xd[is_ho, j] - P["mx"]) @ P["R"] * P["s"] + P["my"], Yr[is_ho, i])
    best_d = R2.argmax(1)
    starts = [s for s in WINDOW_STARTS if s + WINDOW - 1 <= RECV_LAYERS[-1]]
    score = {s: np.mean([R2[RECV_LAYERS.index(l), best_d[RECV_LAYERS.index(l)]] for l in range(s, s + WINDOW)]) for s in starts}
    w0 = max(score, key=score.get); WIN = list(range(w0, w0 + WINDOW))
    pair = {l: DONOR_LAYERS[best_d[RECV_LAYERS.index(l)]] for l in WIN}
    maps, old, meta = {}, {}, {"window": WIN, "donor_layer_for": pair, "R2_procrustes": {}, "R2_old200": {}}
    for l in WIN:
        i, j = RECV_LAYERS.index(l), DONOR_LAYERS.index(pair[l])
        maps[l] = procrustes(Xd[~is_ho, j], Yr[~is_ho, i])
        old[l] = ridge200(A_d[:, j], A_r[:, i])
        meta["R2_procrustes"][l] = float(R2[i, j])
        meta["R2_old200"][l] = r2((Xd[is_ho, j] - old[l]["mx"]) @ old[l]["W"] + old[l]["my"], Yr[is_ho, i])
    log(f"window {WIN}, donor layers {pair}; held-out R2 new {meta['R2_procrustes']} vs old-200 {meta['R2_old200']}")
    del Xd, Yr

    # 2. receiver's own category directions and switches (no Zorb labels anywhere)
    rest = [(w, ci) for ci in range(4) for w in ST.REST[ci]]
    rw = [w for w, _ in rest]; rc = np.array([ci for _, ci in rest])
    H = word_states(tok, m, rw, WIN)                                       # (n, W, d)
    topic = np.stack([H[rc == c].mean(0) - H.mean(0) for c in range(4)])   # (4, W, d)
    Kw = mlp_keys(tok, m, WIN, words=rw)
    fit_ids = [i for i in range(len(C["texts"])) if i not in ho]
    Kn = mlp_keys(tok, m, WIN, texts=[C["texts"][i] for i in fit_ids], pos_lists=[C["pos_recv"][i] for i in fit_ids])
    rsel = np.random.RandomState(5)
    gates, meta["gate_sanity"] = {}, {}
    test_words = [w for w, _ in ST.TEST]; test_c = np.array([ci for _, ci in ST.TEST])
    Kt = mlp_keys(tok, m, WIN, words=test_words)
    for l in WIN:
        kn = Kn[l][rsel.choice(len(Kn[l]), min(N_NEUTRAL_KEYS, len(Kn[l])), replace=False)]
        X = np.concatenate([Kw[l], kn]).astype(np.float64)
        G = X.T @ X; lam = GATE_LAMBDA_REL * np.trace(G) / G.shape[0]
        for c in range(4):
            y = np.concatenate([(rc == c).astype(float), np.zeros(len(kn))])
            gates[(l, c)] = np.linalg.solve(G + lam * np.eye(G.shape[0]), X.T @ y).astype(np.float32)
            g = Kt[l] @ gates[(l, c)]
            meta["gate_sanity"][f"L{l} c{c}"] = [float(g[test_c == c].mean()), float(g[test_c != c].mean()), float((kn @ gates[(l, c)]).mean())]
    log("switch sanity (test words of the category / other test words / ordinary text): " +
        "; ".join(f"{k}: {v[0]:.2f}/{v[1]:.2f}/{v[2]:.2f}" for k, v in list(meta["gate_sanity"].items())[:4]))

    ho_texts = [C["texts"][i] for i in sorted(ho)]
    base_nll = neutral_nll(tok, m, ho_texts); meta["base_nll"] = base_nll
    W0 = {l: m.model.layers[l].mlp.down_proj.weight.data.clone() for l in WIN}
    json.dump(meta, open(os.path.join(OUT, "receiver_meta.json"), "w"), indent=1, default=str)

    def install(V, alpha):           # V: (4, W, d) vectors in receiver space
        for k, l in enumerate(WIN):
            dW = sum(np.outer(V[c, k], gates[(l, c)]) for c in range(4)) * (alpha / WINDOW)
            m.model.layers[l].mlp.down_proj.weight.data = W0[l] + torch.as_tensor(dW, dtype=torch.float32)

    def restore():
        for l in WIN: m.model.layers[l].mlp.down_proj.weight.data = W0[l].clone()

    def ortho(V):
        out = V.copy()
        for c in range(4):
            for k in range(len(WIN)):
                t = topic[c, k]; u = V[c, k] - (V[c, k] @ t) / (t @ t) * t
                out[c, k] = u / np.linalg.norm(u) * np.linalg.norm(V[c, k])
        return out

    tw = [w for w, _ in ST.TEST]
    for seed in SEEDS:
        fpath = os.path.join(OUT, f"receiver_seed{seed}.json")
        if os.path.exists(fpath): log(f"seed {seed} done, skipping"); continue
        S = ST.seed_setup(seed); Dd = np.load(os.path.join(OUT, f"donor_delta_seed{seed}.npz"))
        pw = [w for w, _ in S["pool"]]
        cv_test = lambda: ST.correct_vec(ST.predict(tok, m, dev, labids, tw), ST.TEST, S["rule"])
        cv_val = lambda: float(ST.correct_vec(ST.predict(tok, m, dev, labids, pw), S["pool"], S["rule"]).mean())

        def mapped(delta, which):
            V = np.zeros((4, len(WIN), H.shape[2]), dtype=np.float32)
            for k, l in enumerate(WIN):
                j = DONOR_LAYERS.index(pair[l])
                V[:, k] = delta[:, j] @ maps[l]["R"] * maps[l]["s"] if which == "new" else delta[:, j] @ old[l]["W"]
            return V

        Vt = ortho(mapped(Dd["true_delta"], "new")); nrm = np.linalg.norm(Vt, axis=2, keepdims=True)
        arms = {"transfer": Vt, "transfer, no topic-orth": mapped(Dd["true_delta"], "new"),
                "wrong-skill donor": ortho(mapped(Dd["wrong_delta"], "new")),
                "no donor (receiver's own category direction)": topic / np.linalg.norm(topic, axis=2, keepdims=True) * nrm,
                "old translator (200-sentence ridge)": ortho(mapped(Dd["true_delta"], "old"))}
        rs = np.random.RandomState(700 + seed)
        for k in range(N_RANDOM):
            Z = rs.randn(*Vt.shape).astype(np.float32); arms[f"random #{k}"] = Z / np.linalg.norm(Z, axis=2, keepdims=True) * nrm
        # ceiling: receiver's own skill (prompt-tuned on true pool labels, as in Step 3), no translation
        true_lab = [(w, S["rule"][ci]) for w, ci in S["pool"]]
        soft_own, _, _ = ST.train(tok, m, dev, labids, true_lab, 3000 + seed, "prompt")
        arms["ceiling (receiver's own skill delta)"] = ortho(skill_delta(tok, m, words_by_cat(S["pool"]), WIN, soft_own.numpy()))

        res = {"untouched": {"test": cv_test().tolist(), "val": cv_val()}, "arms": {}}
        log(f"seed {seed}: untouched test {np.mean(res['untouched']['test']):.3f}")
        for name, V in arms.items():
            curve = []
            for a in ALPHAS:
                install(V, a)
                curve.append({"alpha": a, "damage": neutral_nll(tok, m, ho_texts) - base_nll, "val": cv_val(), "test": cv_test().tolist()})
                restore()
            ok = [c for c in curve if c["damage"] <= DAMAGE_MAX]
            prim = max(ok, key=lambda c: c["alpha"]) if ok else curve[0]
            sec = max(curve, key=lambda c: (c["val"], -c["alpha"]))
            res["arms"][name] = {"curve": curve, "primary_alpha": prim["alpha"], "secondary_alpha": sec["alpha"]}
            log(f"seed {seed} {name}: primary alpha {prim['alpha']} test {np.mean(prim['test']):.3f} (damage {prim['damage']:+.3f}); "
                f"label-tuned alpha {sec['alpha']} test {np.mean(sec['test']):.3f}")
        json.dump(res, open(fpath, "w"))
    ST.free(m)


# ---------------------------------------------------------------- phase: report
def phase_report():
    R = [json.load(open(os.path.join(OUT, f"receiver_seed{s}.json"))) for s in SEEDS]
    meta = json.load(open(os.path.join(OUT, "receiver_meta.json")))
    S3 = [dict(zip([str(n) for n in z["names"]], z["correct"])) for z in
          [np.load(os.path.join(ROOT, "results", "step3", f"receiver_seed{s}.npz")) for s in SEEDS]]
    ORA = "oracle LoRA true labels @2048B"
    nI = len(ST.TEST); rng = np.random.RandomState(0); boots = [rng.randint(0, nI, (BOOT, nI)) for _ in SEEDS]
    base = [np.array(r["untouched"]["test"], float) for r in R]
    ora = [S3[i][ORA].astype(float) for i in range(len(SEEDS))]

    def vecs(name, which):
        out = []
        for r in R:
            if name.startswith("random"):
                cs = []
                for k in range(N_RANDOM):
                    a = r["arms"][f"random #{k}"]; al = a[f"{which}_alpha"]
                    cs.append(np.array(next(c for c in a["curve"] if c["alpha"] == al)["test"], float))
                out.append(np.mean(cs, 0))
            else:
                a = r["arms"][name]; al = a[f"{which}_alpha"]
                out.append(np.array(next(c for c in a["curve"] if c["alpha"] == al)["test"], float))
        return out

    B = lambda v: np.mean([v[i][boots[i]].mean(1) for i in range(len(SEEDS))], 0)
    ci = lambda x: (np.percentile(x, 2.5), np.percentile(x, 97.5))
    names = ["transfer", "transfer, no topic-orth", "wrong-skill donor", "random (5 draws)",
             "no donor (receiver's own category direction)", "old translator (200-sentence ridge)", "ceiling (receiver's own skill delta)"]
    Bb, Bo = B(base), B(ora)
    lines = ["# Experiment 1 results (auto-generated by `python transplant_test.py report`)", "",
             f"Test: {nI} words, seeds {SEEDS}, chance 0.25. TE uses Step 3's oracle (LoRA on 160 true labels) and this run's untouched receiver.", "",
             f"Translator window (receiver layers) {meta['window']}, donor layers {meta['donor_layer_for']}.", "",
             "| receiver layer | held-out R² new translator (thousands of positions) | held-out R² old translator (200 sentences) |", "|---|---|---|"]
    for l in meta["window"]:
        lines.append(f"| {l} | {meta['R2_procrustes'][str(l)]:.3f} | {meta['R2_old200'][str(l)]:.3f} |")
    for which, title in (("primary", "PRIMARY: label-free edit strength (largest alpha with damage ≤ %.2f nats/token)" % DAMAGE_MAX),
                         ("secondary", "SECONDARY (label-tuned: alpha chosen by transfer-pool accuracy)")):
        V = {n: vecs(n, which) for n in names}; Bv = {n: B(V[n]) for n in names}
        lines += ["", f"## {title}", "", "| arm | seed 0 | seed 1 | seed 2 | mean | Δ vs untouched [95% CI] | TE |", "|---|---|---|---|---|---|---|"]
        lines.append(f"| receiver untouched | " + " | ".join(f"{b.mean():.3f}" for b in base) + f" | {np.mean([b.mean() for b in base]):.3f} | – | 0.00 |")
        for n in names:
            acc = [v.mean() for v in V[n]]; d = Bv[n] - Bb; te = (Bv[n] - Bb) / (Bo - Bb)
            als = [r["arms"]["random #0" if n.startswith("random") else n][f"{which}_alpha"] for r in R]
            lines.append(f"| {n} (alpha {als}) | " + " | ".join(f"{x:.3f}" for x in acc) + f" | {np.mean(acc):.3f} | "
                         f"{np.mean(acc)-np.mean([b.mean() for b in base]):+.3f} [{ci(d)[0]:+.3f}, {ci(d)[1]:+.3f}] | {te.mean():+.2f} |")
        lines += ["", "Transfer vs each control (paired difference in accuracy, 95% CI):", ""]
        for c in ["wrong-skill donor", "random (5 draws)", "no donor (receiver's own category direction)"]:
            d = Bv["transfer"] - Bv[c]; lines.append(f"- vs {c}: {d.mean():+.3f} [{ci(d)[0]:+.3f}, {ci(d)[1]:+.3f}]")
        nte = (Bv["transfer"] - Bv["wrong-skill donor"]) / (Bo - Bb)
        lines.append(f"- NTE (TE transfer − TE wrong-skill donor): {nte.mean():+.2f} [{ci(nte)[0]:+.2f}, {ci(nte)[1]:+.2f}]")
        if which == "primary":
            passed = all(ci(Bv["transfer"] - Bv[c])[0] > 0 for c in ["wrong-skill donor", "random (5 draws)", "no donor (receiver's own category direction)"]) and ci(Bv["transfer"] - Bb)[0] > 0
            lines += ["", f"**Pre-registered success rule: {'PASSED' if passed else 'NOT MET'}**"]
    lines += ["", "## Damage and strength curves (mean over seeds: alpha → damage nats/token, validation acc)", ""]
    for n in [x for x in names if not x.startswith("random")] + ["random #0"]:
        row = []
        for a in ALPHAS:
            dm = np.mean([next(c for c in r["arms"][n]["curve"] if c["alpha"] == a)["damage"] for r in R])
            va = np.mean([next(c for c in r["arms"][n]["curve"] if c["alpha"] == a)["val"] for r in R])
            row.append(f"{a}: {dm:+.3f}, {va:.2f}")
        lines.append(f"- {n}: " + " | ".join(row))
    lines += ["", "Switch sanity (mean switch value: test words of the category / other test words / ordinary text):", ""]
    lines += [f"- {k}: {v[0]:.2f} / {v[1]:.2f} / {v[2]:.2f}" for k, v in meta["gate_sanity"].items()]
    lines.append(f"\nUntouched receiver loss on held-out ordinary text: {meta['base_nll']:.3f} nats/token")
    open(os.path.join(OUT, "exp1_table.md"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    import faulthandler, signal
    faulthandler.register(signal.SIGTERM, all_threads=True, chain=True)
    torch.manual_seed(0); np.random.seed(0)
    {"donor": phase_donor, "receiver": phase_receiver, "report": phase_report}[sys.argv[1]]()

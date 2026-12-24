"""Step 3: can a NEW skill learned by the donor (Qwen2.5-0.5B) be moved to the receiver (SmolLM2-360M)?

Skill ("Zorb class"): every word gets an arbitrary label A/B/C/D determined by its semantic category
(animal / food / country / occupation). The category->label mapping is a random permutation chosen
per seed, so each seed is a different made-up rule and chance accuracy is 25%.
Scoring: forced choice, argmax over the 4 label tokens at the answer position.

Phases (one model in memory at a time, each phase is its own process):
  python skill_test.py check      # base accuracy of both models (must be near chance) + MPS check
  python skill_test.py pilot      # oracle/donor learnability on DEV items only (seed 100); hard-stop gate
  python skill_test.py donor      # donor learns true + wrong skill by prompt-tuning; labels the pool
  python skill_test.py receiver   # all receiver arms, seeds 0,1,2
  python skill_test.py report     # tables, bootstrap CIs, TE / NTE -> results/step3/

Everything below (thresholds, caps, hyper-parameters, arm definitions) was fixed BEFORE any run.
"""
import gc, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
SMOKE = os.environ.get("NP_SMOKE") == "1"     # code-path test only: 2 training steps, seed 0, separate dir
OUT = os.path.join(ROOT, "results", "step3_smoke" if SMOKE else "step3"); os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

# ---------------------------------------------------------------- pre-registered settings
SEEDS = [0, 1, 2]
PILOT_SEED = 100
N_TEST_PER_CAT, N_DONOR_PER_CAT, N_POOL_PER_CAT = 52, 16, 40     # 208 test, 64 donor-train, 160 pool
BYTE_CAPS = [128, 512, 2048]                                      # payload = "word\tLABEL\n" lines
SOFT_K = 8                                                        # donor soft-prompt length
LORA_R, LORA_ALPHA, LORA_LR, LORA_STEPS, BATCH = 8, 16, 1e-3, 120, 16
PT_STEPS, PT_LR_REL = 200, 0.1                                    # prompt tuning; lr = 0.1 * emb coord std
N_ANCHOR_TOK, N_RANDOM_SOFT = 4000, 5
ORACLE_MIN_ACC, ORACLE_MIN_GAIN = 0.60, 0.25                      # hard-stop rule
BOOT = 2000
if SMOKE: SEEDS, LORA_STEPS, PT_STEPS, N_RANDOM_SOFT, BOOT = [0], 2, 2, 1, 50

LABELS = [" A", " B", " C", " D"]
PROMPT = "Every word has a Zorb class: A, B, C or D.\nWord: {}\nZorb class:"

ANIMALS = """dog cat horse cow pig sheep goat lion tiger bear wolf fox rabbit deer elephant giraffe zebra monkey gorilla
kangaroo koala panda camel donkey mouse rat squirrel hedgehog bat otter beaver raccoon badger moose buffalo hippo rhino
leopard cheetah jaguar hyena eagle owl parrot pigeon sparrow crow swan duck goose hen penguin ostrich flamingo peacock
hawk falcon robin shark whale dolphin octopus jellyfish frog toad snake lizard tortoise crocodile alligator spider ant
bee wasp butterfly moth beetle mosquito snail worm seal walrus lynx llama alpaca ferret mole weasel chimpanzee orangutan
antelope bison gazelle hamster skunk porcupine armadillo vulture stork heron pelican cobra python scorpion caterpillar
grasshopper cricket ladybug dragonfly reindeer coyote puma panther mule pony""".split()
FOODS = """bread cheese butter rice pasta pizza soup salad sandwich burger sausage bacon ham steak apple banana grape mango
peach pear plum cherry strawberry blueberry raspberry lemon lime pineapple watermelon melon kiwi coconut apricot fig potato
tomato carrot onion garlic cabbage lettuce spinach broccoli cauliflower cucumber pumpkin mushroom celery corn peas beans
lentils oats cereal porridge pancake waffle muffin cookie biscuit cake pie donut croissant bagel toast yogurt cream honey
jam chocolate candy popcorn noodles dumpling sushi taco burrito curry omelette tofu avocado olive walnut almond peanut
cashew raisin pudding custard lasagna risotto spaghetti ravioli hummus pretzel brownie cupcake sorbet gelato meatball
kebab falafel quiche granola ketchup mustard mayonnaise vinegar syrup caramel tortilla salami pickle""".split()
COUNTRIES = """France Germany Italy Spain Portugal Greece Poland Sweden Norway Finland Denmark Ireland Austria Switzerland
Belgium Netherlands Hungary Romania Bulgaria Croatia Serbia Ukraine Russia Egypt Morocco Algeria Tunisia Libya Nigeria
Ghana Kenya Ethiopia Somalia Sudan Uganda Tanzania Zambia Zimbabwe Angola Namibia Botswana Madagascar Senegal Mali
Cameroon India China Japan Korea Vietnam Thailand Cambodia Laos Myanmar Malaysia Singapore Indonesia Philippines Pakistan
Bangladesh Nepal Bhutan Afghanistan Iran Iraq Syria Jordan Lebanon Israel Yemen Oman Qatar Kuwait Mongolia Kazakhstan
Uzbekistan Australia Fiji Canada Mexico Brazil Argentina Peru Colombia Venezuela Ecuador Bolivia Paraguay Uruguay Cuba
Jamaica Haiti Panama Guatemala Honduras Nicaragua Iceland Estonia Latvia Lithuania Slovakia Slovenia Albania Armenia
Azerbaijan Cyprus Malta Luxembourg Tajikistan Kyrgyzstan Belarus Moldova Rwanda Malawi Mozambique Liberia""".split()
JOBS = """teacher doctor nurse lawyer engineer farmer baker butcher carpenter plumber electrician mechanic pilot sailor
soldier firefighter judge dentist surgeon pharmacist architect accountant banker cashier waiter chef barber tailor painter
sculptor musician singer dancer actor writer poet journalist editor photographer designer programmer scientist chemist
physicist biologist astronaut librarian professor secretary receptionist manager clerk salesman janitor gardener fisherman
miner builder welder driver courier postman veterinarian therapist psychologist priest coach athlete referee lifeguard
detective diplomat politician mayor senator economist historian translator interpreter tutor nanny butler jeweler florist
locksmith blacksmith shepherd cowboy potter weaver cobbler surveyor geologist astronomer auditor broker consultant analyst
inspector paramedic midwife optician novelist composer conductor magician comedian cartoonist illustrator mathematician
philosopher sheriff ranger""".split()
CATS = [ANIMALS, FOODS, COUNTRIES, JOBS]
NEED = N_TEST_PER_CAT + N_DONOR_PER_CAT + N_POOL_PER_CAT


def dedupe(xs):
    seen, out = set(), []
    for x in xs:
        if x.lower() not in seen: seen.add(x.lower()); out.append(x)
    return out


CATS = [dedupe(c) for c in CATS]
_all = [w.lower() for c in CATS for w in c]
assert len(_all) == len(set(_all)), "a word appears in two categories"
for c in CATS: assert len(c) >= NEED, (len(c), NEED)
CATS = [c[:NEED] for c in CATS]

# fixed test set (same for all seeds)
_rs = np.random.RandomState(12345)
_perm = [list(_rs.permutation(len(c))) for c in CATS]
TEST = [(CATS[ci][i], ci) for ci in range(4) for i in _perm[ci][:N_TEST_PER_CAT]]
REST = [[CATS[ci][i] for i in _perm[ci][N_TEST_PER_CAT:]] for ci in range(4)]


# distinct made-up rules: seeds 0,1,2 and the pilot each get a different category->label permutation
_rr, RULES = np.random.RandomState(2026), []
while len(RULES) < len(SEEDS) + 1:
    p = [int(x) for x in _rr.permutation(4)]
    if p not in RULES: RULES.append(p)
RULE_OF = {**{s: RULES[i] for i, s in enumerate(SEEDS)}, PILOT_SEED: RULES[-1]}
# replication seeds (added 2026-12-24, before any run on them): rules continue the SAME random stream, so the
# rules of seeds 0-2 and the pilot are unchanged; each new seed gets a rule distinct from all earlier ones
REPL_SEEDS = [3, 4, 5, 6, 7, 8, 9, 10, 11]   # 6-11 added 2026-12-24 for H5, before any run on them
_n0 = len(RULES)
while len(RULES) < _n0 + len(REPL_SEEDS):
    p = [int(x) for x in _rr.permutation(4)]
    if p not in RULES: RULES.append(p)
RULE_OF.update({s: RULES[_n0 + i] for i, s in enumerate(REPL_SEEDS)})


def seed_setup(seed):
    """Per seed: the made-up rule (category->label), the wrong rule, and the donor/pool split."""
    rs = np.random.RandomState(seed)
    rule = RULE_OF[seed]                              # category ci -> label index rule[ci]
    wrong = [rule[(ci + 1) % 4] for ci in range(4)]   # derangement: every category gets another label
    donor_items, pool = [], []
    for ci in range(4):
        ws = list(rs.permutation(REST[ci]))
        donor_items += [(w, ci) for w in ws[:N_DONOR_PER_CAT]]
        pool += [(w, ci) for w in ws[N_DONOR_PER_CAT:N_DONOR_PER_CAT + N_POOL_PER_CAT]]
    order = rs.permutation(len(pool)); pool = [pool[i] for i in order]   # payload order for byte caps
    return dict(rule=rule, wrong=wrong, donor_items=donor_items, pool=pool)


def cap_items(items_with_labels, cap):
    """Largest prefix whose text payload fits in `cap` bytes."""
    out, used = [], 0
    for w, lab in items_with_labels:
        b = len(f"{w}\t{LABELS[lab].strip()}\n".encode())
        if used + b > cap: break
        out.append((w, lab)); used += b
    return out, used


# ---------------------------------------------------------------- model utilities
def pick_device(tok, m):
    if os.environ.get("NP_DEVICE"): return os.environ["NP_DEVICE"]     # forced device (receiver phase: cpu, see README)
    if not torch.backends.mps.is_available(): return "cpu"
    x = tok([PROMPT.format("tiger"), PROMPT.format("France")], return_tensors="pt", padding=True)
    with torch.no_grad():
        a = m(**x).logits[:, -1]
        m.to("mps"); b = m(**{k: v.to("mps") for k, v in x.items()}).logits[:, -1].cpu(); m.to("cpu")
    d = float((a - b).abs().max()); log(f"MPS vs CPU max |logit diff| = {d:.2e}")
    return "mps" if d < 1e-2 else "cpu"


def load(path):
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, path))
    tok.padding_side = "right"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(os.path.join(ROOT, path), dtype=torch.float32, low_cpu_mem_usage=True).eval()
    dev = pick_device(tok, m); m.to(dev)
    lab = [tok.encode(l, add_special_tokens=False) for l in LABELS]
    assert all(len(x) == 1 for x in lab), lab
    return tok, m, dev, torch.tensor([x[0] for x in lab])


def batch_logits(tok, m, dev, words, soft=None):
    """Logits at the answer position. soft: (K, d) tensor prepended as input embeddings."""
    enc = tok([PROMPT.format(w) for w in words], return_tensors="pt", padding=True).to(dev)
    last = enc.attention_mask.sum(1) - 1
    # LM head applied only at the answer position (identical result, avoids seq x vocab logits)
    if soft is None:
        h = m.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask).last_hidden_state
    else:
        emb = m.get_input_embeddings()(enc.input_ids)
        sp = soft.unsqueeze(0).expand(len(words), -1, -1).to(dev)
        am = torch.cat([torch.ones(len(words), sp.shape[1], dtype=enc.attention_mask.dtype, device=dev), enc.attention_mask], 1)
        h = m.model(inputs_embeds=torch.cat([sp, emb], 1), attention_mask=am).last_hidden_state
        last = last + sp.shape[1]
    return m.lm_head(h[torch.arange(len(words), device=dev), last])


@torch.no_grad()
def predict(tok, m, dev, labids, words, soft=None, bs=32):
    preds = []
    for i in range(0, len(words), bs):
        lg = batch_logits(tok, m, dev, words[i:i + bs], soft)
        preds.append(lg[:, labids.to(dev)].argmax(1).cpu())
    return torch.cat(preds).numpy()


def correct_vec(preds, items, rule): return (preds == np.array([rule[ci] for _, ci in items])).astype(np.int8)


class LoRA(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.s = base, alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / base.in_features ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
    def forward(self, x): return self.base(x) + (x @ self.A.T @ self.B.T) * self.s


def add_lora(m):
    saved = []
    for layer in m.model.layers:
        for name in ("q_proj", "v_proj"):
            base = getattr(layer.self_attn, name); saved.append((layer.self_attn, name, base))
            setattr(layer.self_attn, name, LoRA(base, LORA_R, LORA_ALPHA))
    return saved


def remove_lora(saved):
    for mod, name, base in saved: setattr(mod, name, base)


def train(tok, m, dev, labids, train_items, seed, mode):
    """mode 'lora' -> LoRA on q,v; mode 'prompt' -> SOFT_K-token prompt tuning. Returns soft prompt or saved LoRA handles.
    Loss: full-vocabulary cross-entropy on the label token. Batches sampled with replacement (seeded)."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)          # LoRA init uses the global RNG: re-seed so each arm is reproducible on its own
    for p in m.parameters(): p.requires_grad_(False)
    E = m.get_input_embeddings().weight
    if mode == "lora":
        saved = add_lora(m)
        params = [p for mod, name, _ in saved for p in getattr(mod, name).parameters() if p.requires_grad]
        soft, opt, steps = None, torch.optim.AdamW(params, lr=LORA_LR, weight_decay=0.0), LORA_STEPS
    else:
        idx = torch.randint(1000, 20000, (SOFT_K,), generator=g)
        soft = E[idx.to(E.device)].detach().clone().requires_grad_(True)
        lr = PT_LR_REL * float(E.detach().std())
        opt, steps, saved = torch.optim.Adam([soft], lr=lr), PT_STEPS, None
    m.train() if mode == "lora" else m.eval()
    for t in range(steps):
        bi = torch.randint(0, len(train_items), (BATCH,), generator=g).tolist()
        words = [train_items[i][0] for i in bi]
        tgt = labids[[train_items[i][1] for i in bi]].to(dev)
        loss = Fn.cross_entropy(batch_logits(tok, m, dev, words, soft), tgt)
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return (soft.detach() if soft is not None else None), saved, float(loss.detach())


def free(*objs):
    for o in objs: del o
    gc.collect()
    if torch.backends.mps.is_available(): torch.mps.empty_cache()


# ---------------------------------------------------------------- phases
def phase_check():
    res = {}
    for path in ("smollm", "qwen"):
        tok, m, dev, labids = load(path)
        preds = predict(tok, m, dev, labids, [w for w, _ in TEST])
        res[path] = {"device": dev, "pred_label_counts": np.bincount(preds, minlength=4).tolist(),
                     "acc_per_seed_rule": {s: float(correct_vec(preds, TEST, seed_setup(s)["rule"]).mean()) for s in SEEDS + [PILOT_SEED]}}
        log(path, res[path]); free(m)
    json.dump(res, open(os.path.join(OUT, "check.json"), "w"), indent=1)


def phase_pilot():
    """Learnability on DEV items only (never the test set). Seed 100's rule. Gate for the main run."""
    S = seed_setup(PILOT_SEED); res = {}
    tr = [(w, S["rule"][ci]) for w, ci in S["pool"]]
    dev_items = S["donor_items"]
    for path in ("smollm", "qwen"):
        tok, m, dev, labids = load(path)
        dw = [w for w, _ in dev_items]
        base = correct_vec(predict(tok, m, dev, labids, dw), dev_items, S["rule"]).mean()
        r = {"base_dev_acc": float(base)}
        if path == "smollm":
            _, saved, l = train(tok, m, dev, labids, tr, PILOT_SEED, "lora")
            r["lora_oracle_dev_acc"] = float(correct_vec(predict(tok, m, dev, labids, dw), dev_items, S["rule"]).mean()); r["lora_final_loss"] = l
            remove_lora(saved)
        soft, _, l = train(tok, m, dev, labids, tr, PILOT_SEED, "prompt")
        r["prompt_tuning_dev_acc"] = float(correct_vec(predict(tok, m, dev, labids, dw, soft), dev_items, S["rule"]).mean()); r["pt_final_loss"] = l
        res[path] = r; log(path, r); free(m)
    json.dump(res, open(os.path.join(OUT, "pilot.json"), "w"), indent=1)


def phase_donor():
    tok, m, dev, labids = load("qwen")
    E = m.get_input_embeddings().weight.detach().cpu()
    # anchor tokens shared (same string) by both vocabularies, excluding task words and labels
    va = tok.get_vocab(); vb = AutoTokenizer.from_pretrained(os.path.join(ROOT, "smollm")).get_vocab()
    banned = {w.lower() for c in CATS for w in c} | {"a", "b", "c", "d", "zorb"}
    shared = sorted(k for k in va if k in vb and k.startswith("Ġ") and k[1:].isalpha() and len(k) > 3 and k[1:].lower() not in banned)
    rs = np.random.RandomState(7); pick = sorted(rs.choice(len(shared), N_ANCHOR_TOK, replace=False))
    anchors = [shared[i] for i in pick]
    np.savez(os.path.join(OUT, "anchors_donor.npz"), tokens=np.array(anchors), X=E[[va[t] for t in anchors]].numpy())
    log(f"{len(shared)} shared anchor-eligible tokens; using {len(anchors)}")
    tw = [w for w, _ in TEST]
    for seed in SEEDS:
        if os.path.exists(os.path.join(OUT, f"donor_seed{seed}.npz")): log(f"seed {seed} donor already done, skipping"); continue
        S = seed_setup(seed); rec = {}
        for skill in ("true", "wrong"):
            mp = S["rule"] if skill == "true" else S["wrong"]
            tr = [(w, mp[ci]) for w, ci in S["donor_items"]]                       # donor learns from 64 true items
            soft, _, l = train(tok, m, dev, labids, tr, 1000 + seed, "prompt")
            acc = float(correct_vec(predict(tok, m, dev, labids, tw, soft), TEST, mp).mean())
            pool_pred = predict(tok, m, dev, labids, [w for w, _ in S["pool"]], soft)  # donor answers on unseen pool
            pool_acc = float(correct_vec(pool_pred, S["pool"], mp).mean())
            rec[skill] = dict(soft=soft.cpu().numpy(), test_acc=acc, pool_answers=pool_pred, pool_acc=pool_acc, loss=l)
            log(f"seed {seed} donor {skill}-skill: test acc {acc:.3f}, pool-answer acc {pool_acc:.3f}, final loss {l:.3f}")
        base = float(correct_vec(predict(tok, m, dev, labids, tw), TEST, S["rule"]).mean())
        np.savez(os.path.join(OUT, f"donor_seed{seed}.npz"), base_test_acc=base,
                 **{f"{k}_{f}": v[f] for k, v in rec.items() for f in ("soft", "test_acc", "pool_answers", "pool_acc", "loss")})
    free(m)


def emb_maps(Xd, Yr):
    """Donor->receiver input-embedding maps fitted on shared anchor tokens."""
    mx, my = Xd.mean(0), Yr.mean(0); Xc, Yc = Xd - mx, Yr - my
    lam = 1e-2 * np.trace(Xc.T @ Xc) / Xc.shape[1]
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(Xc.shape[1]), Xc.T @ Yc)
    Dn = Xc / np.linalg.norm(Xc, axis=1, keepdims=True); Rn = Yc / np.linalg.norm(Yc, axis=1, keepdims=True)
    ratio = np.median(np.linalg.norm(Yc, axis=1)) / np.median(np.linalg.norm(Xc, axis=1))
    def ridge(P): return (P - mx) @ W + my
    def anchor(P):
        out = []
        for p in P - mx:
            v = Rn.T @ (Dn @ (p / np.linalg.norm(p)))
            out.append(v / np.linalg.norm(v) * np.linalg.norm(p) * ratio)
        return np.array(out) + my
    # fit quality on the anchors themselves (in-sample R^2 of ridge)
    r2 = 1 - ((Xc @ W - Yc) ** 2).sum() / (Yc ** 2).sum()
    return ridge, anchor, float(r2)


def phase_receiver():
    tok, m, dev, labids = load("smollm")
    A = np.load(os.path.join(OUT, "anchors_donor.npz"))
    vr = tok.get_vocab(); Er = m.get_input_embeddings().weight.detach().cpu().numpy()
    ridge, anchor, r2 = emb_maps(A["X"], Er[[vr[str(t)] for t in A["tokens"]]])
    log(f"embedding ridge map in-sample R2 on anchors: {r2:.3f}")
    tw = [w for w, _ in TEST]
    T = lambda soft=None: predict(tok, m, dev, labids, tw, None if soft is None else torch.tensor(soft, dtype=torch.float32))
    meta = {"ridge_anchor_r2": r2}
    for seed in SEEDS:
        if os.path.exists(os.path.join(OUT, f"receiver_seed{seed}.npz")): log(f"seed {seed} receiver already done, skipping"); continue
        S = seed_setup(seed); D = np.load(os.path.join(OUT, f"donor_seed{seed}.npz"))
        cv = lambda p: correct_vec(p, TEST, S["rule"])
        # checkpoint after every arm (the process can be killed externally; see README)
        part = os.path.join(OUT, f"receiver_seed{seed}_partial.json")
        P_ = json.load(open(part)) if os.path.exists(part) else {"C": {}, "info": {}}
        C = {k: np.array(v, dtype=np.float32) for k, v in P_["C"].items()}; info = P_["info"]
        if C: log(f"seed {seed}: resuming, {len(C)} arms already done")

        def arm(name, fn):
            if name in C: return
            vec, inf = fn(); C[name] = np.asarray(vec, dtype=np.float32); info[name] = inf
            json.dump({"C": {k: v.tolist() for k, v in C.items()}, "info": info}, open(part + ".tmp", "w"))
            os.replace(part + ".tmp", part)
            log(f"seed {seed} {name}: acc {C[name].mean():.3f} " + json.dumps(inf))

        def lora_fn(items, s, used):
            def f():
                _, saved, l = train(tok, m, dev, labids, items, s, "lora")
                v = cv(T()); remove_lora(saved); free()
                return v, {"n_items": len(items), "bytes": used, "final_loss": l}
            return f

        arm("receiver untouched", lambda: (cv(T()), {}))
        true_lab = [(w, S["rule"][ci]) for w, ci in S["pool"]]
        donor_lab = [(w, int(l)) for (w, _), l in zip(S["pool"], D["true_pool_answers"])]
        wrong_lab = [(w, int(l)) for (w, _), l in zip(S["pool"], D["wrong_pool_answers"])]
        rl = np.random.RandomState(500 + seed).randint(0, 4, len(S["pool"]))
        rand_lab = [(w, int(l)) for (w, _), l in zip(S["pool"], rl)]
        for cap in BYTE_CAPS:
            for nm, lab in (("oracle LoRA true labels", true_lab), ("distill LoRA donor answers", donor_lab),
                            ("wrong-skill donor answers", wrong_lab), ("random labels", rand_lab)):
                items, used = cap_items(lab, cap)
                arm(f"{nm} @{cap}B", lora_fn(items, 2000 + seed, used))

        def own_pt():   # receiver's own prompt-tuning on the full pool (reference for the soft-prompt transfer arms)
            soft_own, _, l = train(tok, m, dev, labids, true_lab, 3000 + seed, "prompt")
            return cv(T(soft_own.cpu().numpy())), {"n_items": len(true_lab), "final_loss": l}
        arm("receiver own soft prompt (true labels, full pool)", own_pt)
        # training-free soft-prompt transfer
        for skill, tag in (("true", "transfer"), ("wrong", "wrong-skill donor")):
            Pd = D[f"{skill}_soft"]
            arm(f"{tag}: soft prompt via ridge map", lambda Pd=Pd: (cv(T(ridge(Pd))), {}))
            arm(f"{tag}: soft prompt via anchor coords", lambda Pd=Pd: (cv(T(anchor(Pd))), {}))

        def rand_soft():
            Pr = ridge(D["true_soft"]); rs = np.random.RandomState(600 + seed); draws = []
            for _ in range(N_RANDOM_SOFT):
                Z = rs.randn(*Pr.shape); Z = Z / np.linalg.norm(Z, axis=1, keepdims=True) * np.linalg.norm(Pr - Er.mean(0), axis=1, keepdims=True)
                draws.append(cv(T(Z + Er.mean(0))))
            return np.mean(draws, 0), {"per_draw_acc": [float(d.mean()) for d in draws]}   # per-item mean correctness
        arm("random soft prompt (norm-matched, 5 draws)", rand_soft)
        arm("donor soft prompt, NO mapping (dims truncated/padded)",
            lambda: (cv(T(np.pad(D["true_soft"], ((0, 0), (0, Er.shape[1] - D["true_soft"].shape[1]))))), {}))
        np.savez(os.path.join(OUT, f"receiver_seed{seed}.npz"), names=np.array(list(C)), correct=np.array([C[k] for k in C], dtype=np.float32))
        json.dump(info, open(os.path.join(OUT, f"receiver_seed{seed}_info.json"), "w"), indent=1)
        log(f"seed {seed} receiver done")
    json.dump(meta, open(os.path.join(OUT, "receiver_meta.json"), "w"), indent=1)
    free(m)


def phase_report():
    R = [np.load(os.path.join(OUT, f"receiver_seed{s}.npz")) for s in SEEDS]
    D = [np.load(os.path.join(OUT, f"donor_seed{s}.npz")) for s in SEEDS]
    names = [str(n) for n in R[0]["names"]]
    Cs = [dict(zip([str(n) for n in r["names"]], r["correct"])) for r in R]
    ORA, BASE = f"oracle LoRA true labels @{BYTE_CAPS[-1]}B", "receiver untouched"
    acc = {n: np.array([c[n].mean() for c in Cs]) for n in names}
    rng = np.random.RandomState(0); nI = len(TEST)
    boots = [rng.randint(0, nI, (BOOT, nI)) for _ in SEEDS]                # paired: same items for all arms
    bmean = lambda n: np.mean([Cs[i][n][boots[i]].mean(1) for i in range(len(SEEDS))], 0)   # (BOOT,)
    B = {n: bmean(n) for n in names}
    ci = lambda x: (np.percentile(x, 2.5), np.percentile(x, 97.5))
    gain = acc[ORA].mean() - acc[BASE].mean()
    lines = ["# Step 3 results (auto-generated by `python skill_test.py report`)", "",
             f"Test items: {nI} (fixed), seeds {SEEDS}, chance = 0.25. Bootstrap: {BOOT} paired resamples of test items within each seed.", "",
             "## Hard-stop check", "",
             f"Oracle ({ORA}) mean acc {acc[ORA].mean():.3f}; gain over untouched {gain:+.3f}. "
             f"Rule: stop if acc < {ORA_MIN} or gain < {ORACLE_MIN_GAIN}. -> "
             + ("**PASSED** (oracle learns the skill)" if acc[ORA].mean() >= ORA_MIN and gain >= ORACLE_MIN_GAIN else "**FAILED: STOP, oracle cannot learn the skill**"), "",
             "## Donor (learns the skill by prompt-tuning on 64 true items)", "",
             "| seed | donor untouched acc | donor true-skill acc (test) | donor answers acc on pool | donor wrong-skill acc on its own (wrong) rule |", "|---|---|---|---|---|"]
    for s, d in zip(SEEDS, D):
        lines.append(f"| {s} | {float(d['base_test_acc']):.3f} | {float(d['true_test_acc']):.3f} | {float(d['true_pool_acc']):.3f} | {float(d['wrong_test_acc']):.3f} |")
    lines += ["", "## Receiver arms (accuracy on the TRUE rule)", "",
              "| arm | seed 0 | seed 1 | seed 2 | mean ± std | Δ vs untouched [95% CI] | TE [95% CI] |", "|---|---|---|---|---|---|---|"]
    TEb = {n: (B[n] - B[BASE]) / (B[ORA] - B[BASE]) for n in names}
    TE = {n: (acc[n].mean() - acc[BASE].mean()) / gain for n in names}
    for n in names:
        a = acc[n]; d = B[n] - B[BASE]
        lines.append(f"| {n} | " + " | ".join(f"{x:.3f}" for x in a) + f" | {a.mean():.3f} ± {a.std(ddof=1):.3f} | "
                     f"{a.mean()-acc[BASE].mean():+.3f} [{ci(d)[0]:+.3f}, {ci(d)[1]:+.3f}] | {TE[n]:+.2f} [{ci(TEb[n])[0]:+.2f}, {ci(TEb[n])[1]:+.2f}] |")
    # NTE pairs: each transfer arm vs the same pipeline fed by the wrong-skill donor
    pairs = [(f"distill LoRA donor answers @{c}B", f"wrong-skill donor answers @{c}B") for c in BYTE_CAPS] + \
            [("transfer: soft prompt via ridge map", "wrong-skill donor: soft prompt via ridge map"),
             ("transfer: soft prompt via anchor coords", "wrong-skill donor: soft prompt via anchor coords")]
    lines += ["", "## Net Transfer Efficiency  NTE = TE_arm − TE_wrong_donor", "",
              "TE = (acc_arm − acc_untouched) / (acc_oracle − acc_untouched), oracle = " + ORA + ".", "",
              "| arm | TE | TE wrong-skill donor | NTE [95% CI] | arm − random control acc [95% CI] |", "|---|---|---|---|---|"]
    for a, w in pairs:
        rnd = f"random labels @{a.split('@')[1]}" if "@" in a else "random soft prompt (norm-matched, 5 draws)"
        nte = TEb[a] - TEb[w]; dr = B[a] - B[rnd]
        lines.append(f"| {a} | {TE[a]:+.2f} | {TE[w]:+.2f} | {TE[a]-TE[w]:+.2f} [{ci(nte)[0]:+.2f}, {ci(nte)[1]:+.2f}] | "
                     f"{acc[a].mean()-acc[rnd].mean():+.3f} [{ci(dr)[0]:+.3f}, {ci(dr)[1]:+.3f}] (vs {rnd}) |")
    info = json.load(open(os.path.join(OUT, f"receiver_seed{SEEDS[0]}_info.json")))
    lines += ["", "## Payload sizes (seed 0)", "", "| arm | items | bytes |", "|---|---|---|"]
    for k, v in info.items():
        if "bytes" in v: lines.append(f"| {k} | {v['n_items']} | {v['bytes']} |")
    lines.append(f"| donor soft prompt (any mapping) | {SOFT_K} vectors × 896 | {SOFT_K*896*2} (fp16) / {SOFT_K*896*4} (fp32) |")
    lines.append(f"\nEmbedding ridge map in-sample R² on {N_ANCHOR_TOK} anchor tokens: {json.load(open(os.path.join(OUT,'receiver_meta.json')))['ridge_anchor_r2']:.3f}")
    open(os.path.join(OUT, "step3_table.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


ORA_MIN = ORACLE_MIN_ACC

if __name__ == "__main__":
    import faulthandler, signal
    faulthandler.register(signal.SIGTERM, all_threads=True, chain=True)   # diagnostic: dump stacks if killed
    torch.manual_seed(0); np.random.seed(0)
    {"check": phase_check, "pilot": phase_pilot, "donor": phase_donor, "receiver": phase_receiver, "report": phase_report}[sys.argv[1]]()

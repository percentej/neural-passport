"""Export the H4 (cross-family, last-layer) organs of seed 3 for the 3D viewer, recomputing the maps exactly as
vocab_test.py's receiver phase does, and checking the moved organ reproduces H4's seed-3 test accuracy.
    NP_DONOR=qwen python viz/make_top_organs.py  -> results/viz_top_organs_seed3.npz"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
os.environ.setdefault("NP_DONOR", "qwen")
import numpy as np, torch
import skill_test as ST, family_test as FT, vocab_test as VT
from transformers import AutoTokenizer
OUT = VT.OUT; SEED = 3
tok, m, labids = FT.load("smollm", torch.float32, os.environ.get("NP_DEVICE_R", "mps"))
tok_d = AutoTokenizer.from_pretrained(os.path.join(VT.ROOT, "qwen"))
dm = json.load(open(os.path.join(OUT, "donor_meta.json"))); L = m.config.num_hidden_layers; RL = L - 1
C = json.load(open(os.path.join(VT.EXP1, "corpus.json"))); ho = set(C["heldout_texts"])
is_ho = np.concatenate([[i in ho] * len(p) for i, p in enumerate(dm["pos_d"])])
Yc = VT.cap_positions(tok, m, C["texts"], dm["pos_r"], RL); Yz = VT.cap_positions(tok, m, VT.PROMPTS_REST, dm["posz_r"], RL)
Xc = np.load(os.path.join(OUT, "d_corpus.npy")).astype(np.float32); Xz = np.load(os.path.join(OUT, "d_zorb.npy"))
rms_r = float(np.sqrt((VT.cap_last(tok, m, VT.REST_W, L - 1) ** 2).mean(1)).mean())
MP = VT.maps(tok_d, tok, Xc[~is_ho], Yc[~is_ho], Xz, Yz, dm["rms_final"], rms_r); t = MP["task"]
D = np.load(os.path.join(OUT, f"donor_organ_seed{SEED}.npz"))
Wt, ct = VT.move(D["true_W"], MP["P_task"], MP["Qv"], t["mx"], t["my"]); Ww, cw = VT.move(D["wrong_W"], MP["P_task"], MP["Qv"], t["mx"], t["my"])
S = ST.seed_setup(SEED); org = FT.Organ(m, RL)
acc = FT.acc_with(tok, m, labids, org, Wt, ct, 1.0, VT.TW, ST.TEST, S["rule"]).mean()
ref = np.mean(next(c for c in json.load(open(os.path.join(OUT, f"receiver_seed{SEED}.json")))["arms"]["transfer"]["curve"] if c["alpha"] == 1)["test"])
print(f"moved organ, seed {SEED}: test {acc:.3f} (H4 receiver phase: {ref:.3f})")
assert abs(acc - ref) < 0.02, "does not reproduce H4"
np.savez(os.path.join(VT.ROOT, "results", "viz_top_organs_seed3.npz"), qwen_layer=dm["donor_layer"], smollm_layer=RL,
         qwen_true_W=D["true_W"], qwen_wrong_W=D["wrong_W"], smollm_true_W=Wt, smollm_true_c=ct, smollm_wrong_W=Ww, smollm_wrong_c=cw,
         seed=SEED, rule=np.array(S["rule"]), test_acc=acc)
print("saved")

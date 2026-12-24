"""MPS stability gate for experiment 3 (the brief: "use MPS only if it is stable").
Runs the 208 Zorb test prompts on a reference (CPU) and on MPS, reports answer agreement over A-D and the largest
difference in A-D log-probabilities; then checks one training step (backward pass) works on MPS.
    python stability_check.py <model_dir> <ref_dtype: float32|bfloat16> <mps_dtype: bfloat16|float16|float32>
Gate (fixed before running): A-D argmax agreement >= 0.97 and the backward step gives finite gradients."""
import json, os, sys, time
import numpy as np, torch
import skill_test as ST
import family_test as FT
D = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
name, ref_dt, mps_dt = sys.argv[1], D[sys.argv[2]], D[sys.argv[3]]
words = [w for w, _ in ST.TEST]

def run(dev, dt):
    tok, m, lab = FT.load(name, dt, dev); t0 = time.time(); out = []
    with torch.no_grad():
        for i in range(0, len(words), 32):
            out.append(torch.log_softmax(ST.batch_logits(tok, m, m.device, words[i:i + 32]).float(), -1)[:, lab.to(m.device)].cpu())
    lp = torch.cat(out).numpy(); sec = time.time() - t0
    grad_ok = None
    if dev == "mps":
        A = torch.zeros(8, m.config.hidden_size, device=dev, requires_grad=True)
        B = (torch.randn(m.config.hidden_size, 8) * 0.01).to(dev).requires_grad_(True)
        org = FT.Organ(m, round(14 / 24 * m.config.num_hidden_layers)); org.on(A.T @ B.T)
        for p in m.parameters(): p.requires_grad_(False)
        loss = torch.nn.functional.cross_entropy(ST.batch_logits(tok, m, dev, words[:8]).float(), lab.to(dev)[torch.arange(8) % 4])
        loss.backward(); org.off()
        grad_ok = bool(torch.isfinite(A.grad).all() and torch.isfinite(B.grad).all() and A.grad.abs().sum() > 0)
    del m; import gc; gc.collect()
    if dev == "mps": torch.mps.empty_cache()
    return lp, sec, grad_ok

ref, t_ref, _ = run("cpu", ref_dt)
mps, t_mps, grad_ok = run("mps", mps_dt)
agree = float((ref.argmax(1) == mps.argmax(1)).mean()); maxd = float(np.abs(ref - mps).max())
res = {"model": name, "ref": f"cpu {sys.argv[2]}", "test": f"mps {sys.argv[3]}", "argmax_agreement": agree,
       "max_abs_logprob_diff": maxd, "backward_finite": grad_ok, "sec_ref": round(t_ref, 1), "sec_mps": round(t_mps, 1),
       "PASS": agree >= 0.97 and bool(grad_ok)}
print(json.dumps(res, indent=1))
os.makedirs(os.path.join(ST.ROOT, "results", "exp3_stability"), exist_ok=True)
json.dump(res, open(os.path.join(ST.ROOT, "results", "exp3_stability", f"{name}_{sys.argv[3]}.json"), "w"), indent=1)

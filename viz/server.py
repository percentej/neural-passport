"""Neural Passport viewer: runs one of the two local models and returns what happens inside it.

    python viz/server.py            ->  http://127.0.0.1:8790

Python standard-library HTTP server only (no extra packages). One model in memory at a time, CPU, float32.
Listens on 127.0.0.1 only.
"""
import gc, json, os, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("PORT", "8790"))
MODELS = {"qwen": "Qwen2.5-0.5B-Instruct — the donor (big model)",
          "smollm": "SmolLM2-360M-Instruct — the receiver (small model)"}
LABELS = [" A", " B", " C", " D"]
MAX_TOKENS = 48
MLP_BINS = 96
torch.set_grad_enabled(False)
LOCK = threading.Lock()
S = {}


# ---------------------------------------------------------------- models and organs
def load(name):
    if S.get("name") == name: return
    S.clear(); gc.collect()
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, name))
    m = AutoModelForCausalLM.from_pretrained(os.path.join(ROOT, name), dtype=torch.float32,
                                             attn_implementation="eager").eval()
    S.update(name=name, tok=tok, m=m, lab=[tok.encode(l, add_special_tokens=False)[0] for l in LABELS])


TOP = os.path.join(ROOT, "results", "viz_top_organs_seed3.npz")


def organs(name):
    e2 = os.path.join(ROOT, "results", "exp2", "donor_organ_seed0.npz")
    dg = os.path.join(ROOT, "results", "diag", "maps.npz")
    out = ["none"]
    if os.path.exists(e2):
        if name == "qwen": out += ["Zorb organ (true skill, seed 0)", "Zorb organ (wrong skill, seed 0)"]
        elif os.path.exists(dg): out += ["transplanted organ — plain translator", "transplanted organ — task translator",
                                         "transplanted WRONG-skill organ — task translator"]
    if os.path.exists(TOP):     # overnight 2026-12-24: organ after the LAST layer, moved across families (H4, seed 3)
        out += (["Zorb organ, top layer (seed 3)", "Zorb organ, top layer, WRONG rule (seed 3)"] if name == "qwen" else
                ["transplanted organ — top layer (from Qwen)", "transplanted WRONG-rule organ — top layer (from Qwen)"])
    return out


def organ_spec(name, organ):
    """-> (layer, W, c) in the current model's space, or None."""
    if organ == "none" or organ not in organs(name): return None
    if "top layer" in organ:
        Z = np.load(TOP); k = "wrong" if "WRONG" in organ else "true"
        if name == "qwen": return int(Z["qwen_layer"]), Z[f"qwen_{k}_W"], None
        return int(Z["smollm_layer"]), Z[f"smollm_{k}_W"], Z[f"smollm_{k}_c"]
    D = np.load(os.path.join(ROOT, "results", "exp2", "donor_organ_seed0.npz"))
    if name == "qwen":
        return 14, D["wrong_W" if "wrong" in organ else "true_W"], None
    Z = np.load(os.path.join(ROOT, "results", "diag", "maps.npz"))
    k = "task" if "task" in organ else "plain"
    R, s, mx, my = (Z[f"{k}_{f}"] for f in ("R", "s", "mx", "my"))
    M = D["wrong_W" if "WRONG" in organ else "true_W"]
    L = R.T @ M @ R
    return 22, L, s * mx @ M @ R - my @ L


def hook_organ(m, spec):
    layer, W, c = spec
    W = torch.as_tensor(W, dtype=torch.float32); c = None if c is None else torch.as_tensor(c, dtype=torch.float32)
    def f(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        add = h @ W + (0 if c is None else c)
        return (h + add,) + tuple(out[1:]) if isinstance(out, tuple) else h + add
    return m.model.layers[layer].register_forward_hook(f)


# ---------------------------------------------------------------- one forward pass, opened up
def r(x, d=4): return np.round(np.asarray(x, dtype=np.float64), d).tolist()


def forward(ids, spec):
    m, tok = S["m"], S["tok"]
    mlp_last, hooks = {}, []
    for i, layer in enumerate(m.model.layers):
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(
            lambda mod, inp, i=i: mlp_last.__setitem__(i, inp[0][0, -1].clone())))
    if spec is not None: hooks.append(hook_organ(m, spec))
    try:
        out = m(input_ids=ids, output_hidden_states=True, output_attentions=True)
    finally:
        for h in hooks: h.remove()
    hs, nL = out.hidden_states, len(m.model.layers)
    norms, lens_tok, lens_p, abcd = [], [], [], []
    for i, h in enumerate(hs):
        x = h[0]
        norms.append(r(x.norm(dim=-1), 2))
        logits = m.lm_head(x if i == nL else m.model.norm(x))     # the last entry is already normalised
        p = logits.softmax(-1)
        top = p.max(-1)
        lens_tok.append([tok.decode([int(t)]) for t in top.indices])
        lens_p.append(r(top.values, 3))
        abcd.append(r(p[-1, S["lab"]], 4))
    pf = out.logits[0, -1].softmax(-1); tv = pf.topk(10)
    mlp = []
    for i in range(nL):
        a = mlp_last[i].abs().numpy()
        mlp.append(r([b.max() for b in np.array_split(a, MLP_BINS)], 3))
    return {"norms": norms, "lens_tok": lens_tok, "lens_p": lens_p, "abcd": abcd,
            "attn": [r(a[0], 3) for a in out.attentions], "mlp": mlp,
            "final": [[tok.decode([int(t)]), round(float(v), 4)] for v, t in zip(tv.values, tv.indices)]}


def run(q):
    name, prompt, organ = q["model"], q["prompt"], q.get("organ", "none")
    load(name)
    ids = S["tok"](prompt, return_tensors="pt").input_ids[:, :MAX_TOKENS]
    spec = organ_spec(name, organ)
    res = {"model": name, "tokens": [S["tok"].decode([int(t)]) for t in ids[0]], "labels": [l.strip() for l in LABELS],
           "base": forward(ids, None)}
    if spec is not None:
        res["organ"] = forward(ids, spec); res["organ_layer"] = spec[0]; res["organ_name"] = organ
    return res


def pool(W, n=160):
    """Shrink a weight matrix to at most n x n cells, keeping the strongest (signed) value of each block."""
    rows, cols = np.array_split(np.arange(W.shape[0]), min(n, W.shape[0])), np.array_split(np.arange(W.shape[1]), min(n, W.shape[1]))
    out = np.zeros((len(rows), len(cols)))
    for a, rr in enumerate(rows):
        blk = W[rr[0]:rr[-1] + 1]
        for b, cc in enumerate(cols):
            x = blk[:, cc[0]:cc[-1] + 1]; i = np.abs(x).argmax(); out[a, b] = x.flat[i]
    return out


def weights(q):
    name = q["model"]; load(name); m = S["m"]
    mat = q.get("mat", "q_proj"); layer = int(q.get("layer", 0))
    if mat == "organ":
        spec = organ_spec(name, q.get("organ", "none"))
        if spec is None: return {"error": "pick an organ first"}
        layer, W = spec[0], np.asarray(spec[1], np.float64)
        sv = np.linalg.svd(W, compute_uv=False)[:16]
        extra = {"singular_values": r(sv, 4), "note": f"organ installed after layer {layer}"}
    else:
        L = m.model.layers[layer]
        mod = getattr(L.self_attn, mat, None) or getattr(L.mlp, mat)
        W = mod.weight.detach().numpy().astype(np.float64); extra = {}
    hist, edges = np.histogram(W, bins=60)
    return {"mat": mat, "layer": layer, "shape": list(W.shape), "pooled": r(pool(W), 4),
            "hist": hist.tolist(), "edges": r(edges, 4), "mean": float(W.mean()), "std": float(W.std()),
            "absmax": float(np.abs(W).max()), "params": int(W.size), **extra}


def meta(q):
    """Facts for the 3D story, read from saved experiment results (nothing is recomputed). The story shows the
    overnight top-layer transplant (H4, Qwen -> SmolLM, seed 3); the earlier mid-layer result is kept for comparison."""
    import sys; sys.path.insert(0, os.path.join(ROOT, "experiments"))
    import skill_test as ST
    cats = ["animals", "foods", "countries", "jobs"]
    quick = []
    for ci in range(4): quick += [w for w, c in ST.TEST if c == ci][:2]
    word_cat = {w: c for w, c in ST.TEST}; word_cat.update({w: ci for ci in range(4) for w in ST.REST[ci]})
    def load_runs(d, seeds): return [json.load(open(os.path.join(ROOT, "results", d, f"receiver_seed{k}.json"))) for k in seeds]
    def acc(R, name):
        if name == "untouched": return float(np.mean([np.mean(x["untouched"]["test"]) for x in R]))
        ks = [k for k in R[0]["arms"] if (k.startswith("random organ #") if name == "random organ" else k == name)]
        return float(np.mean([np.mean(next(c for c in x["arms"][k]["curve"] if c["alpha"] == 1)["test"]) for x in R for k in ks]))
    def wrong_on_wrong(R, seeds):
        return float(np.mean([ST.correct_vec(np.array(next(c for c in x["arms"]["wrong-skill organ"]["curve"] if c["alpha"] == 1)["pred"]),
                                             ST.TEST, ST.seed_setup(k)["wrong"]).mean() for x, k in zip(R, seeds)]))
    E2 = load_runs("exp2", [0, 1, 2]); H4 = load_runs("vocab_qwen", [3, 4, 5]); H7 = load_runs("vocab_qwen_h7", list(range(6, 12)))
    D = [np.load(os.path.join(ROOT, "results", "vocab_qwen", f"donor_organ_seed{k}.npz")) for k in (3, 4, 5)]
    vm = json.load(open(os.path.join(ROOT, "results", "vocab_qwen", "receiver_meta.json")))
    sv = np.linalg.svd(D[0]["true_W"].astype(np.float64), compute_uv=False)[:8]
    return {"cats": cats, "rule": [int(x) for x in ST.RULE_OF[3]], "seed": 3, "labels": [l.strip() for l in LABELS], "quick": quick, "word_cat": word_cat,
            "organ": {"numbers": int(D[0]["true_W"].size), "rank": 8, "sv": r(sv, 3), "trained_on": 64,
                      "donor_acc": float(np.mean([float(d["true_donor_test_acc"]) for d in D])),
                      "donor_base": float(np.mean([float(d["donor_base_test_acc"]) for d in D]))},
            "translator": {"r2_task": vm["R2_task_heldout"], "r2_plain": vm["R2_plain_heldout"], "shared_vocab": vm["shared_vocab"],
                           "vocab_r2": vm["vocab_map_R2"]},
            "results": {"receiver untouched": acc(H4, "untouched"), "receiver + transplanted organ": acc(H4, "transfer"),
                        "receiver + random organ": acc(H4, "random organ"), "receiver + wrong-skill organ": acc(H4, "wrong-skill organ"),
                        "wrong-skill organ, scored on its own rule": wrong_on_wrong(H4, [3, 4, 5]),
                        "receiver + untranslated copy": acc(H4, "no translation (truncated/padded copy)"),
                        "receiver grows its own organ (64 examples)": acc(H4, "reference: receiver-grown organ, 64 own labels"),
                        "six fresh seeds: transplanted": acc(H7, "transfer"), "six fresh seeds: untouched": acc(H7, "untouched"),
                        "six fresh seeds: random organ": acc(H7, "random organ"),
                        "mid layer (old): transplanted": acc(E2, "transfer"), "mid layer (old): random organ": acc(E2, "random organ"),
                        "mid layer (old): untouched": acc(E2, "untouched"),
                        "donor without organ": float(np.mean([float(d["donor_base_test_acc"]) for d in D])),
                        "donor with organ": float(np.mean([float(d["true_donor_test_acc"]) for d in D]))}}


def info(q):
    name = q.get("model", S.get("name") or "qwen"); load(name); c = S["m"].config
    return {"models": MODELS, "model": name, "organs": organs(name), "layers": c.num_hidden_layers,
            "heads": c.num_attention_heads, "hidden": c.hidden_size, "mlp": c.intermediate_size,
            "params": int(sum(p.numel() for p in S["m"].parameters())), "vocab": c.vocab_size}


# ---------------------------------------------------------------- http
class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path in ("/", "/index.html"):
            return self._send(200, open(os.path.join(HERE, "story3d.html"), "rb").read(), "text/html; charset=utf-8")
        if u.path == "/lab":
            return self._send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
        if u.path.startswith("/vendor/"):
            f = os.path.basename(u.path)
            fp = os.path.join(HERE, "vendor", f)
            if f.endswith(".js") and os.path.isfile(fp):
                return self._send(200, open(fp, "rb").read(), "text/javascript; charset=utf-8")
            return self._send(404, {"error": "not found"})
        api = {"/api/info": info, "/api/weights": weights, "/api/meta": meta}.get(u.path)
        if not api: return self._send(404, {"error": "not found"})
        try:
            with LOCK, torch.no_grad(): return self._send(200, api(q))
        except Exception as e: return self._send(500, {"error": repr(e)})

    def do_HEAD(self):
        self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers()

    def do_POST(self):
        if urlparse(self.path).path != "/api/run": return self._send(404, {"error": "not found"})
        try:
            q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            with LOCK, torch.no_grad(): return self._send(200, run(q))
        except Exception as e: return self._send(500, {"error": repr(e)})

    def log_message(self, fmt, *a): print("[viz]", fmt % a, flush=True)


if __name__ == "__main__":
    print(f"[viz] Neural Passport viewer on http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()

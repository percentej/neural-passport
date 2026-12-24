# The Last Layer Is All You Need?

**Transplanting skills and facts between language models without training the receiver**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25604795.svg)](https://doi.org/10.5281/zenodo.25604795)

[Paper (PDF)](paper/preprint.pdf) · [Zenodo record](https://doi.org/10.5281/zenodo.25604795) · [Pre-registration](PREREG.md) · [Results index](results/README.md) · [Run notes](docs/RUN_NOTES.md)

Can a skill that one language model has learned be cut out as a small block of numbers and pasted into a *different*
model, with no training of the receiving model? This repository contains every script, pre-registered success rule,
log and result table behind the paper.

<p align="center"><img src="paper/fig_method.svg" width="820" alt="Method overview: an organ grown in the donor is translated by a read map P and a write map Q and inserted into the receiver"></p>

## In plain words

We invent a skill that neither model knows and grow it as a small add-on (an **organ**) inside a **donor** model
while the donor itself stays frozen. We then translate the organ into a **receiver** model, using maps fitted on text
that both models read and no answers. Each transplant is compared with fake transplants that get exactly the same
treatment: an organ trained on a wrong answer key, random organs of the same size, and the organ copied without
translation. Every success rule was committed to git before the run it governs, and all failures are reported.

## Main results

Receiver: SmolLM2-360M-Instruct. Accuracy on 208 held-out test words, where chance is 0.25. "6/6" means the
transplant beat the random-organ control in all six fresh seeds, the best possible score (exact sign-flip test,
p = 1/64), and passed the Holm correction.

| where the organ sits | donor → receiver | untouched | **transplant** | wrong-rule organ | random organs | verdict |
|---|---|---|---|---|---|---|
| middle of the network | Qwen2.5-0.5B → SmolLM2-360M | 0.210 | 0.208 | 0.234 | 0.233 | no transfer |
| middle of the network | SmolLM2-1.7B → SmolLM2-360M (H5) | – | 0.245 | – | 0.222 | not reliable (4/6 seeds) |
| **after the last layer** | SmolLM2-1.7B → SmolLM2-360M (H6) | 0.216 | **0.983** | 0.004 | 0.216 | **confirmed, 6/6** |
| **after the last layer** | Qwen2.5-0.5B → SmolLM2-360M (H7) | 0.216 | **0.933** | 0.006 | 0.198 | **confirmed, 6/6** |

**Facts the receiver cannot infer (H9, H10).** Each test word gets its own random letter, so the answers can only be
remembered, never worked out.

| donor → receiver | untouched | **transplant** | wrong-facts organ | random organs | organ trained in the receiver | verdict |
|---|---|---|---|---|---|---|
| SmolLM2-1.7B → SmolLM2-360M (H9) | 0.246 | **0.395** | 0.191 | 0.250 | 0.924 | confirmed, 6/6, partial |
| Qwen2.5-0.5B → SmolLM2-360M (H10) | 0.246 | **0.353** | 0.216 | 0.247 | 0.925 | confirmed, 6/6, partial |

<p align="center"><img src="paper/fig_main.svg" width="820" alt="Receiver accuracy for every transfer setting"></p>

**What this shows.**
- A rule moves almost completely, within and across model families, but only when the organ sits after the
  **last** decoder layer, where its output feeds only the unembedding.
- Arbitrary facts move as well, but only about a fifth of them arrive.
- Wrong-rule and wrong-facts organs install their *own* wrong content, so the transplant carries content rather than
  a generic push.

**What it does not show.**
- That knowledge a model acquired in pre-training can be moved this way. The facts here were taught to the donor's
  organ for this test.
- Anything beyond small models (0.36–1.7B parameters), one receiver and single-token answers.
- That a transplant is cheaper than teaching the receiver directly. For one receiver and an easy skill, it is not
  (paper, Section 5.12).

## Repository layout

```
.
├── PREREG.md               pre-registered hypotheses H1–H10 and success rules (each committed before its run)
├── paper/                  preprint (Markdown source, HTML, PDF), figures, build script
├── experiments/            one script per experiment; every phase loads a single model
│   ├── vocab_test.py         output-interface (last-layer) transplant: H3, H4, H6, H7, E6
│   ├── knowledge_test.py     knowledge (facts) transplant: H9, H10
│   ├── family_test.py        mid-layer organ: experiment 3, H1, H2, H5
│   ├── recipe_a_test.py      mid-layer organ across families: experiment 2
│   ├── diag_test.py          which side of the organ breaks: diagnostic
│   ├── transplant_test.py    switched rank-one weight edits: experiment 1
│   ├── skill_test.py         the Zorb task, soft prompts, answer distillation (shared helpers)
│   ├── glim_test.py          second, spelling-based skill: H8
│   ├── label_curve.py        label-equivalence curve: E5
│   ├── analyze_*.py, explore_*.py   pre-registered analyses and labelled exploratory checks
│   └── toy/                  toy-network re-implementation (not in the paper)
├── scripts/                the exact run queues used for the paper (resumable, retry on failure)
├── results/                every table and per-seed JSON behind the paper; see results/README.md
├── logs/                   run logs
├── docs/                   design notes, literature survey, chronological run notes
└── viz/                    optional local viewer (3D walkthrough; needs three.js copied into viz/vendor/)
```

## Setup

Tested on macOS (Apple silicon, 16 GB memory) with Python 3.14.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# models: public Hugging Face checkpoints, downloaded into the repository root
hf download Qwen/Qwen2.5-0.5B-Instruct          --local-dir qwen
hf download HuggingFaceTB/SmolLM2-360M-Instruct --local-dir smollm
hf download HuggingFaceTB/SmolLM2-1.7B-Instruct --local-dir smollm17
```

Only one model is held in memory at a time: each phase (`donor`, `receiver`, `report`) runs as its own process.
Donors run in bfloat16 and receivers in float32 on Apple MPS. For CPU, set `NP_DEVICE_D=cpu NP_DEVICE_R=cpu
NP_DONOR_DTYPE=float32` (slower). Other accelerators are untested.

## Reproducing the main results

Run every command from the repository root. Each phase resumes per seed, so an interrupted run can simply be
started again.

| result | command | output |
|---|---|---|
| H3, H4 (last layer, seeds 3–5) | `NP_DONOR=smollm17` or `NP_DONOR=qwen`, plus `NP_DONOR_DTYPE=bfloat16 NP_DEVICE_D=mps NP_DEVICE_R=mps NP_SEEDS=3,4,5`, then `python experiments/vocab_test.py donor`, then `receiver`, then `report` | `results/vocab_*/table.md` |
| H6, H7 (last layer, seeds 6–11) | as above with `NP_SEEDS=6,7,8,9,10,11 NP_LIGHT=1 NP_TAG=_h6` (or `_h7` with `NP_DONOR=qwen`), then `python experiments/analyze_family2.py` | `results/FAMILY2_RESULTS.md` |
| H9, H10 (facts, seeds 12–17) | `zsh scripts/run_knowledge.sh` | `results/KNOWLEDGE_RESULTS.md` |
| H1–H4 in one queue | `zsh scripts/night_queue.sh`, then `python experiments/analyze_night.py` | `results/NIGHT_RESULTS.md` |
| H5–H7, E5 in one queue | `zsh scripts/night_queue2b.sh` | `results/FAMILY2_RESULTS.md`, `results/label_curve.md` |
| figures | `python paper/make_figures.py` | `paper/fig_*.svg` |
| paper | `zsh paper/build.sh` (needs pandoc and Google Chrome) | `paper/preprint.pdf` |

Commands for every other experiment (steps 1–3, experiments 1–3, the diagnostic, H8, E6) are in
[docs/RUN_NOTES.md](docs/RUN_NOTES.md). Measured runtimes on the laptop above: 20–50 minutes per last-layer hypothesis (from
`logs/night*.log`), and about 5 hours for H9 and H10 together.

## Pre-registration

[PREREG.md](PREREG.md) fixes, before each run, the hypotheses, seeds, controls, success rules and multiple-testing
correction. Its git history shows when each part was committed relative to the run it governs. Deviations are logged
in the same file. Results marked *exploratory* in the paper were not pre-registered.

*Note on paths.* After all runs had finished, the files were moved into the `experiments/`, `scripts/` and `docs/`
folders. Historical records (PREREG.md, result files, logs) keep the original flat file names, for example
`vocab_test.py` for `experiments/vocab_test.py`.

## Citation

```bibtex
@misc{gokani2026lastlayer,
  title  = {The Last Layer Is All You Need? Transplanting Skills and Facts Between Language Models Without Training the Receiver},
  author = {Gokani, Tej},
  year   = {2026},
  publisher = {Zenodo},
  doi    = {10.5281/zenodo.25604795},
  note   = {Preprint},
  url    = {https://doi.org/10.5281/zenodo.25604795}
}
```

## License and acknowledgements

Code: [MIT](LICENSE). The models are used under their own licences (Qwen2.5 and SmolLM2: Apache 2.0). The experiment
code and the first draft of the paper were written with the help of an AI assistant (Claude, by Anthropic) under the
author's direction; see the paper's acknowledgements.

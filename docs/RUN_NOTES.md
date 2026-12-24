# Run notes (lab notebook)

Detailed, chronological notes on how each experiment was run, including machine-specific details of the
original laptop (memory watchdog, power settings). For a clean overview start with the top-level README.md.
Script paths below use the current layout (`experiments/`, `scripts/`); the scripts that paused the author's
personal memory watchdog are not part of the repository.

## Original project brief

Question: can a skill or behaviour learned by one LLM be moved to a different LLM in a compact
form, with no weight copying, more cheaply than just training the receiver?

- donor: `./qwen` (Qwen2.5-0.5B-Instruct, hidden 896, 24 layers)
- receiver: `./smollm` (SmolLM2-360M-Instruct, Llama-type, hidden 960, 32 layers)

All models run in float32. Only one LLM is in memory at a time: every phase is its own process.
Results are in `./results/`, logs are in `./logs/`, and the write-up is `results/SUMMARY.md`.

## Environment

```bash
source ~/np/bin/activate      # python 3.14, torch 2.16, transformers 5.27, numpy 2.5
```

No extra packages are needed. `peft` and `matplotlib` are NOT installed:
- LoRA is implemented by hand in `skill_test.py` (class `LoRA`, rank 8 on q_proj/v_proj).
- The toy plot is drawn as SVG and converted to PNG with macOS `qlmanage`. If matplotlib is
  installed later, the script uses it automatically.

## Step 1: steering-direction transfer (`run_test.py`)

```bash
python experiments/run_test.py 2>&1 | tee out.txt          # ~4 min on CPU
```

Outputs: `results.csv` (the original location), `results/step1/results.csv`, and
`results/step1/random_draws.csv` (every random-direction draw).

The original script ran without errors. Changes made, all of which leave every existing row
reproducing to the last digit:
- `torch_dtype=` changed to `dtype=` (deprecation in transformers 5).
- `gc.collect()` after deleting the donor.
- Stricter control added: a `random direction (max |effect|, 10 draws)` row, using the same
  10 draws as the mean row, plus per-draw values saved to `random_draws.csv`.

The unmodified script is kept at `results/step1/run_test_original.py`. The user's own
run at 18:35 is preserved as `results/step1/out_userrun_1835.txt` and
`results/step1/results_userrun_1835.csv`.

Known quirk, left in to keep the design unchanged: `NOUNS` lists "show" twice, so 8 of the
120+120 sentiment sentences are duplicates.

## Step 2: toy networks (`toy/toy_transfer.py`)

```bash
python experiments/toy/toy_transfer.py                      # ~4 min, CPU, 3 seeds
python experiments/toy/toy_transfer.py --plot-only          # rebuild table + plot from saved JSON
```

Outputs: `results/toy/toy_results.json`, `results/toy/toy_table.md`, and
`results/toy/answers_sweep.png` (plus `.svg`).

This is a re-implementation from the written description, because the original toy code is not
on this machine. Choices not fixed by the description are marked `CHOICE` in the file's
docstring.

## Step 3: new-skill transfer (`skill_test.py`)

Run the phases in order. Each phase loads one model:

```bash
python experiments/skill_test.py check      > logs/step3_check.log    2>&1   # base acc of both models (must be ~chance)
python experiments/skill_test.py pilot      > logs/step3_pilot.log    2>&1   # learnability on dev items only (gate)
python experiments/skill_test.py donor      > logs/step3_donor.log    2>&1   # donor learns true + wrong skill, labels pool
python experiments/skill_test.py receiver   > logs/step3_receiver.log 2>&1   # all receiver arms, seeds 0,1,2
python experiments/skill_test.py report     > logs/step3_report.log   2>&1   # tables, bootstrap CIs, TE, NTE
```

Outputs are in `results/step3/`: `check.json`, `pilot.json`, `donor_seed*.npz`,
`receiver_seed*.npz` (per-item correctness for every arm), `receiver_seed*_info.json`
(item counts, bytes, final losses), and `step3_table.md`.

All settings (seeds, byte caps, hyper-parameters, hard-stop thresholds, arm definitions) are
constants at the top of `skill_test.py`, and were fixed before any Step 3 result was seen.
The pilot uses a separate seed (100) and a separate rule, and is evaluated on dev items, not
the test set.

## Notes

- MPS is used when its logits match CPU to within 1e-2. Measured differences were 3e-5 to 9e-5.
- **Memory watchdog.** `~/Library/LaunchAgents/com.acl3d.memwatch.plist` runs
  `~/Library/Application Support/acl3d-guard/memwatch.sh` every 10 s. It SIGTERMs the largest
  Python process over 0.5 GB whenever swap use exceeds 2048 MB, and any Python over 6 GB. Kills are
  logged in `~/Library/Logs/acl3d-memwatch.log`. Every "exit 143" in `logs/` comes from this watchdog.
  `run_step3.sh` waits for swap < 1900 MB before each attempt, and resumes from checkpoints.

- **Low priority / Low Power Mode.** zsh's `BG_NICE` renices background jobs by +5 per level, and
  macOS then starves them of CPU/GPU time. Both scripts set `NO_BG_NICE`. Low Power Mode slows the
  receiver phase about 5×.

How the final Step 3 run was launched (receiver on CPU; watchdog swap rule paused with the user's
OK, other watchdog rules kept, agent reloaded on exit):

```bash
bash -c 'nohup caffeinate -i ./with_watchdog_paused.sh env SKIP_SWAP_WAIT=1 NP_DEVICE=cpu ./run_step3.sh > logs/step3_wrapper.log 2>&1 &'
tail -f logs/step3_main.log logs/step3_receiver.log
```

Without pausing the watchdog, drop the wrapper and `SKIP_SWAP_WAIT=1`: the runner then waits for
swap < 1900 MB before each attempt.

Code-path smoke test (2 training steps, seed 0, writes to `results/step3_smoke/`; needs
`donor_seed0.npz` and `anchors_donor.npz` copied there first):

```bash
NP_SMOKE=1 NP_DEVICE=cpu python experiments/skill_test.py receiver && NP_SMOKE=1 python experiments/skill_test.py report
```

Timing at normal power: donor phase ~25 min (MPS); receiver phase ~70 min (CPU, ~80 s per LoRA arm).

## Experiment 1: switched weight-edit transplant (docs/IDEAS.md, Recipe B)

```
zsh scripts/run_exp1.sh            # donor -> receiver -> report, about 85 min on CPU; log: logs/exp1_main.log
NP_SMOKE=1 python experiments/transplant_test.py donor   # (then receiver, report) code-path test, results/exp1_smoke, meaningless numbers
```
Needs Step 3 results (results/step3/donor_seed*.npz, receiver_seed*.npz). Output: results/exp1/exp1_table.md.

## Experiment 2: grow an organ, transport it closed-form (docs/IDEAS.md, Recipe A)

```
zsh scripts/run_exp2.sh            # donor -> receiver -> report, about 1.5 h on CPU; resumable (skips finished seeds); log: logs/exp2_main.log
NP_SMOKE=1 python experiments/recipe_a_test.py donor     # (then receiver, report) code-path test, results/exp2_smoke, meaningless numbers
```
Needs results/exp1 (corpus and donor states) and Step 3 results. Output: results/exp2/exp2_table.md.

## Viewer: see inside the models (localhost)

```
python viz/server.py        # then open http://localhost:8790  (3D story)  or  /lab  (detailed charts)
```
`/` is a 3D, step-by-step story of both models and the transplant (Three.js 0.187, copied locally into viz/vendor from
another project on this Mac, MIT licence in viz/vendor/THREE-LICENSE; no network needed). Click any layer, the organ, the
translator bridge or the answer bars for details. Scoreboard numbers are read from results/exp2 and results/diag.
Standard-library server only, binds to 127.0.0.1, one model in memory at a time. Shows, for any prompt: the A–D answer
forming layer by layer, a logit lens grid, residual-stream norms, attention maps, MLP neuron activity at the answer
position, and weight matrices, with or without the experiment-2 organ (donor) or the transplanted organ (receiver).

## Experiment 3: same-family transplant (SmolLM2-1.7B → SmolLM2-360M)

```
# needs ./smollm17 (HuggingFaceTB/SmolLM2-1.7B-Instruct: config, model.safetensors, tokenizer files)
python experiments/stability_check.py smollm17 bfloat16 bfloat16   # MPS gate (pass = >=0.97 answer agreement + finite gradients)
zsh scripts/run_exp3.sh                                       # donor (bf16, MPS) -> receiver (fp32, CPU) -> report; log logs/exp3_main.log
zsh scripts/run_exp3_rest.sh                                  # receiver + report only; waits for swap < 1900 MB (memory watchdog)
```
Table: results/exp3_smollm17/exp3_table.md (same family next to experiment 2).

## Overnight run (2026-12-24): pre-registered hypotheses H1-H8 and E5

Hypotheses, success rules and every deviation: `PREREG.md` (git history shows each rule committed before its run).
All runs on Apple MPS unless noted (stability gates: `python experiments/stability_check.py <model> <ref dtype> <mps dtype>`).
The memory watchdog's swap rule was paused for the night with `./watchdog_night.sh pause` (restore: `./watchdog_night.sh restore`;
it also restores itself after 9 h); its 6 GB-per-Python and free-memory rules stayed active.

```
zsh scripts/night_queue.sh        # H1 (family_test.py, seeds 3-5, NP_TAG=_repl) -> H3 (vocab_test.py, smollm17) -> H4 (vocab_test.py, qwen) -> H2 (family_test.py dose)
zsh scripts/night_queue2b.sh      # H6, H7 (vocab_test.py, seeds 6-11, light) -> H5 (family_test.py, seeds 6-11, light) -> E5 (label_curve.py) -> analyses -> figures
zsh scripts/run_h8.sh             # H8: second skill "Glim" (spelling), glim_test.py, CPU float32
zsh scripts/run_h8x.sh            # exploratory H8 follow-up with the donor precondition disabled
python experiments/analyze_night.py     # H1-H4 + Holm  -> results/NIGHT_RESULTS.md
python experiments/analyze_family2.py   # H5-H7 + Holm  -> results/FAMILY2_RESULTS.md
python experiments/explore_h1.py        # exploratory checks of H1 (seed-level test, answer patterns, difference-in-differences)
python paper/make_figures.py
```
Each phase resumes per seed if interrupted. Preprint draft: `paper/preprint.md`.

## Knowledge transplant: Zorb facts (docs/KNOWLEDGE_DESIGN.md; H9, H10)

```
source ~/np/bin/activate
NP_DONOR=qwen NP_SMOKE=1 python experiments/knowledge_test.py pilot|donor|receiver|report     # smoke test
NP_DONOR=qwen     python experiments/knowledge_test.py pilot                                  # donor-only pilot, seed 99
NP_DONOR=smollm17 python experiments/knowledge_test.py pilot
NP_DONOR=smollm17 NP_STEPS=<from pilot> python experiments/knowledge_test.py donor && NP_DONOR=smollm17 python experiments/knowledge_test.py receiver   # H9
NP_DONOR=qwen     NP_STEPS=<from pilot> python experiments/knowledge_test.py donor && NP_DONOR=qwen     python experiments/knowledge_test.py receiver   # H10
python experiments/knowledge_test.py report                                                   # -> results/KNOWLEDGE_RESULTS.md
```

# Neural Passport: results summary (2026-12-22)

Status: **all three steps ran to completion.** Every number below is copied from files in
`results/`. Nothing is estimated. The full auto-generated Step 3 table, including all controls and
payload sizes, is in `results/step3/step3_table.md`.

---

## Step 1: steering-direction transfer, Qwen → SmolLM (`run_test.py`)

Setup, unchanged from the original script: layer at 50% depth (donor layer 12, receiver layer 16);
last-token activations; directions are mean differences in the donor; 200 neutral anchor sentences.
Effect = score(+a) − score(−a), where score is the log-odds of positive-class vs negative-class
first tokens, averaged over 4–5 prompts. Single deterministic run; there are no seeds to vary.

| axis | arm | cos to receiver's own | effect a=1 | effect a=2 |
|---|---|---|---|---|
| sentiment | donor own direction (sanity, in donor) | 1.00 | 8.72 | 7.98 |
| sentiment | receiver own direction (oracle) | 1.00 | 10.58 | 13.70 |
| sentiment | transfer: anchor coordinates | 0.24 | 2.39 | 2.07 |
| sentiment | transfer: ridge map | 0.18 | 2.66 | 2.87 |
| sentiment | wrong axis via anchors | −0.05 | 0.67 | 0.08 |
| sentiment | wrong axis via ridge | −0.03 | −2.73 | −3.11 |
| sentiment | random, mean \|effect\| (10 draws) | – | 1.12 | 1.65 |
| sentiment | random, max \|effect\| (10 draws) | – | 1.94 | 3.42 |
| topic | donor own direction (sanity, in donor) | 1.00 | 3.10 | 4.60 |
| topic | receiver own direction (oracle) | 1.00 | 4.35 | 8.26 |
| topic | transfer: anchor coordinates | 0.31 | 1.25 | 2.50 |
| topic | transfer: ridge map | 0.22 | 0.02 | 0.29 |
| topic | wrong axis via anchors | 0.01 | 0.84 | 0.84 |
| topic | wrong axis via ridge | 0.03 | 0.84 | 2.05 |
| topic | random, mean \|effect\| (10 draws) | – | 0.67 | 1.55 |
| topic | random, max \|effect\| (10 draws) | – | 1.80 | 3.38 |

The "max |effect|" row is new, a stricter control computed from the same 10 draws. Per-draw values
are in `results/step1/random_draws.csv`. Every original row matched your 18:35 run exactly.

How many of the 10 random draws have |effect| at least as large as each arm (a=1 / a=2):

| axis | arm | a=1 | a=2 |
|---|---|---|---|
| sentiment | transfer: anchor coordinates | 0/10 | 4/10 |
| sentiment | transfer: ridge map | 0/10 | 1/10 |
| sentiment | wrong axis via ridge | 0/10 | 1/10 |
| topic | transfer: anchor coordinates | 2/10 | 2/10 |
| topic | transfer: ridge map | 10/10 | 9/10 |

**Verdict against the pre-set criterion** ("transfer beats both wrong-axis and random rows
clearly"): **not met.**
- Sentiment: both transfer arms beat every random draw at a=1. At a=2, 1 or 4 of the 10 draws are as
  large. The arms reach 18–25% of the receiver's own-direction effect. The wrong-axis ridge arm
  (the topic direction sent through the same ridge map) moves sentiment by a similar magnitude with
  the opposite sign (−2.73 / −3.11), so the ridge map's output carries a large sentiment-relevant
  component whatever direction goes in.
- Topic: anchor transfer is inside the random range; ridge transfer is about zero.
- Random directions have a positive mean signed sentiment effect (1.02 / 1.54 over 10 draws).

---

## Step 2: toy networks (`toy/toy_transfer.py`, a re-implementation)

The original toy code was not available, so this rebuilds the setup from your description. Choices
it didn't fix: an 8-dim random-Fourier function family; two hidden layers of the stated width.
Numbers differ from your earlier ones, as expected. Medians over 3 seeds; each value is the mean R²
over 8 new (or 8 held-out) skills.

| quantity | seed 0 | seed 1 | seed 2 | median |
|---|---|---|---|---|
| donor's own R² on new skill (sanity) | 0.988 | 0.985 | 0.988 | 0.988 |
| E1 new skill, linear translator (training-free) | −8.700 | −1.294 | −0.735 | −1.294 |
| E1 nothing added | −2.103 | −2.656 | −1.161 | −2.103 |
| E1 wrong skill | −6.285 | −1.980 | −1.573 | −1.980 |
| E2 held-out known, linear translator (40 anchors) | −4.753 | −4.686 | −2.975 | −4.686 |
| E2 held-out known, RBF translator (40 anchors) | −2.503 | −2.292 | −1.493 | −2.292 |
| E2 nothing added | −2.227 | −5.999 | −1.734 | −2.227 |
| E2 receiver's own vector | 0.997 | 0.996 | 0.997 | 0.997 |
| E3 receiver vector fitted on 500 donor answers | 0.828 | 0.939 | 0.929 | 0.929 |
| E3 receiver vector fitted on 500 true answers | 0.849 | 0.932 | 0.930 | 0.930 |

Answers sweep, the new experiment (`results/toy/answers_sweep.png`):

| N answers | donor answers, median (min–max) | true answers, median (min–max) |
|---|---|---|
| 5 | 0.438 (0.191–0.500) | 0.436 (0.077–0.497) |
| 10 | 0.593 (0.530–0.645) | 0.555 (0.541–0.588) |
| 25 | 0.830 (0.774–0.871) | 0.838 (0.734–0.861) |
| 50 | 0.884 (0.853–0.905) | 0.887 (0.822–0.910) |
| 100 | 0.893 (0.775–0.911) | 0.887 (0.781–0.919) |
| 250 | 0.910 (0.790–0.926) | 0.916 (0.844–0.930) |
| 500 | 0.929 (0.828–0.939) | 0.930 (0.849–0.932) |

Answers needed to reach a given R² (log-linear interpolation of the median curve): R² 0.5 needs ≈7
for both; R² 0.8 needs ≈22 for both; R² 0.9 needs ≈145 donor vs ≈151 true; R² 0.95 is not reached
by 500.

Reading:
- Training-free translation of skill vectors fails. Every translator R² is negative.
- New skill: the linear translator (−1.29) is less bad than nothing added (−2.10) and the wrong
  skill (−1.98), but far below zero.
- Held-out known skills: both translators score below nothing added. RBF is less bad than linear.
- Fitting only the receiver's 10-d skill vector on donor answers matches fitting on true answers at
  every N. It plateaus at about 0.93, below the 0.997 the receiver reaches on its own trained skills.

Caveats:
- Seed 0's curve is not monotone (0.853 at N=50, then 0.775 at N=100). The vector fit (Adam from
  zero, 800 steps, one restart) is likely landing in different local optima. I did not retune it
  after seeing this.
- "Nothing added" R² values depend on the function scale I chose, so compare them only within this
  table.

---

## Step 3: new skill, Qwen → SmolLM (`skill_test.py`)

**Design (fixed before any result).** The skill is "Zorb class": a word's label (A/B/C/D) is set by
its category (animal / food / country / occupation) through a category→label permutation that is
different for each seed. Answers are forced choice over the 4 label tokens; chance is 0.25. There
are 208 fixed test words. Per seed, 64 words teach the donor and 160 words form the transfer pool;
the splits are disjoint. The "wrong skill" is a derangement of the true rule: every category gets a
different label. Hard stop: oracle accuracy < 0.60 or gain < 0.25.

**Verified first:**
- Neither model has the skill. Untouched receiver: 0.130 / 0.197 / 0.303 (it answers A or B almost
  always). Untouched donor: 0.250 (it always answers A).
- **Hard stop: PASSED.** The oracle (receiver LoRA on all 160 true labels) scores 0.990 ± 0.005,
  a gain of +0.780.
- The donor learned the skill by prompt-tuning (8 soft tokens) from 64 true items: test accuracy
  0.889 / 0.957 / 0.899. Its answers on the 160-item pool are 93.1% / 97.5% / 86.3% correct.

**Receiver arms.** Accuracy on the true rule, mean ± std over 3 seeds. Δ is the change vs the
untouched receiver, with a 95% paired bootstrap CI over test items.

| arm | payload | mean ± std | Δ vs untouched [95% CI] | TE |
|---|---|---|---|---|
| receiver untouched | – | 0.210 ± 0.087 | – | 0.00 |
| oracle LoRA, true labels | 128 B (13 items) | 0.784 ± 0.144 | +0.574 [+0.529, +0.615] | 0.74 |
| **distill LoRA, donor answers** | 128 B (13 items) | 0.721 ± 0.109 | +0.511 [+0.466, +0.553] | 0.66 |
| wrong-skill donor answers | 128 B | 0.143 ± 0.099 | −0.067 [−0.111, −0.022] | −0.09 |
| random labels | 128 B | 0.149 ± 0.133 | −0.061 [−0.103, −0.021] | −0.08 |
| oracle LoRA, true labels | 512 B (53–55 items) | 0.974 ± 0.011 | +0.764 [+0.731, +0.798] | 0.98 |
| **distill LoRA, donor answers** | 512 B | 0.942 ± 0.038 | +0.732 [+0.697, +0.768] | 0.94 |
| wrong-skill donor answers | 512 B | 0.038 ± 0.055 | −0.171 [−0.208, −0.136] | −0.22 |
| random labels | 512 B | 0.159 ± 0.049 | −0.051 [−0.096, −0.008] | −0.07 |
| oracle LoRA, true labels (TE denominator) | ~1.5 KB (160 items) | 0.990 ± 0.005 | +0.780 [+0.748, +0.812] | 1.00 |
| **distill LoRA, donor answers** | ~1.5 KB | 0.963 ± 0.032 | +0.753 [+0.720, +0.785] | 0.97 |
| wrong-skill donor answers | ~1.5 KB | 0.008 ± 0.010 | −0.202 [−0.234, −0.168] | −0.26 |
| random labels | ~1.5 KB | 0.213 ± 0.097 | +0.003 [−0.035, +0.042] | 0.00 |
| receiver's own soft prompt, true labels (reference) | 160 items | 0.946 ± 0.026 | +0.736 [+0.699, +0.771] | 0.94 |
| **transfer: donor soft prompt via ridge map** | 14.3 KB (fp16) | 0.221 ± 0.054 | +0.011 [−0.014, +0.035] | 0.01 |
| **transfer: donor soft prompt via anchor coords** | 14.3 KB | 0.252 ± 0.003 | +0.042 [+0.011, +0.071] | 0.05 |
| wrong-skill donor soft prompt via ridge map | 14.3 KB | 0.213 ± 0.045 | +0.003 [−0.019, +0.026] | 0.00 |
| wrong-skill donor soft prompt via anchor coords | 14.3 KB | 0.264 ± 0.025 | +0.054 [+0.027, +0.082] | 0.07 |
| random soft prompt (norm-matched, 5 draws) | – | 0.229 ± 0.054 | +0.020 [−0.004, +0.042] | 0.03 |
| donor soft prompt, no mapping (zero-padded) | – | 0.288 ± 0.058 | +0.079 [+0.045, +0.114] | 0.10 |

**Net Transfer Efficiency** (NTE = TE_arm − TE_wrong_donor, 95% bootstrap CI):

| arm | TE | TE wrong donor | NTE [95% CI] |
|---|---|---|---|
| distill @128 B | 0.66 | −0.09 | +0.74 [+0.68, +0.81] |
| distill @512 B | 0.94 | −0.22 | +1.16 [+1.10, +1.22] |
| distill @~1.5 KB | 0.97 | −0.26 | +1.22 [+1.17, +1.28] |
| soft prompt via ridge map | 0.01 | 0.00 | +0.01 [−0.01, +0.03] |
| soft prompt via anchor coords | 0.05 | 0.07 | −0.02 [−0.04, +0.00] |

NTE above 1 is a property of the pre-set definition, not extra transfer. The wrong-skill donor
teaches a derangement, so the receiver goes *below* its untouched accuracy, TE_wrong is negative,
and NTE becomes larger than TE. Read TE together with TE_wrong. The random-label control gives the
same conclusion: distillation beats it by +0.57 / +0.78 / +0.75 accuracy at the three caps.

**Reading:**
- Distillation through a few hundred bytes of donor answers transfers the new skill. At 512 B it
  reaches TE 0.94, against 0.98 for the same number of true labels. The gap to the oracle at equal
  bytes is small: −0.03 at 512 B, −0.06 at 128 B. That is consistent with the donor's answers being
  5–14% wrong.
- Training-free soft-prompt transfer does not work. The ridge map gives TE 0.01, inside the random
  control. Anchor coordinates give TE 0.05, but the wrong-skill donor through the same map gives
  0.07, and the unmapped zero-padded prompt gives 0.10. On seeds 0 and 2 the anchor-mapped prompt
  scores exactly 0.250 (one label for every word). The small gains in these rows look like answer
  bias, not the skill.
- This matches the toy result (Step 2): moving the vector does nothing, while a short trained step
  on donor answers works nearly as well as true answers.

**Step 3 caveats:**
- *Cost.* This does **not** show transfer is cheaper than training the receiver. The donor needed
  64 true labels to learn the skill; the receiver reaches 0.974 from 53–55 true labels on its own.
  Donor answers replace true labels almost one-for-one. That saves cost only if the donor already
  has the skill and true labels are expensive, which this experiment does not model.
- Bootstrap CIs resample test items within each seed. They do not include variation between
  training runs. With 3 seeds, the std column is the only measure of that, and it is large at
  128 B (oracle std 0.144).
- When all of the donor's answers in the 13-item 128 B payload were correct (seeds 0 and 1), the
  distill and oracle arms trained on identical data and give identical results.
- Devices: the donor phase ran on MPS. Every receiver arm ran on CPU, because background MPS
  throughput was throttled. Arms from an aborted MPS attempt are kept, unused, in
  `results/step3/aborted_mps_attempt/`.
- Only one skill type is tested: a category→label rule with 4 single-token answers.
  `results/step3_smoke/` is a 2-step code-path test only; its numbers are meaningless.

---

## What is supported, what is contradicted, what is NOT shown

- **Supported:** a new skill learned by Qwen2.5-0.5B can be moved to SmolLM2-360M with no weight
  copying, by sending its answers (≤ 512 bytes of text) and running a short LoRA on the receiver
  (TE 0.94, far above the wrong-skill and random-label controls). The toy shows the same pattern
  (R² 0.929 from donor answers vs 0.930 from true answers).
- **Contradicted:** training-free transfer of vectors or activations, at every level tested.
  - Step 1 steering directions do not clearly beat the controls.
  - Step 2 toy translators give negative R².
  - Step 3 mapped soft prompts are no better than random, wrong-skill or unmapped prompts.
- **NOT shown:**
  - Lower total cost than training the receiver directly. True-label cost is about the same.
  - Any other skill type, model pair, or larger models.
  - Whether an answer-sending payload stays small for harder skills.
  - Seed-level CIs: there are 3 seeds, and Step 1 is a single deterministic run with 4–5 prompts
    per axis.

---

## Run notes

- A memory watchdog on this Mac (`com.acl3d.memwatch`) killed early Step 3 attempts while swap was
  stuck above 2048 MB. With the user's approval, its swap rule was switched off during the final
  run only (`with_watchdog_paused.sh`); its other rules stayed active, and the agent was reloaded
  at 22:22:33.
- zsh's default `BG_NICE` reniced background jobs. Combined with Low Power Mode, that slowed one
  attempt about 5×. Both are fixed or turned off now, and none of this changes any result.

---

## Experiment 1 (2026-12-22/23): switched weight-edit transplant (research/IDEAS.md, Recipe B small)

Script `transplant_test.py`, full table `results/exp1/exp1_table.md`, log `logs/exp1_main.log`. Design and success rule were fixed in the script header before the run.

- **Translator:** Procrustes map on 12,000 matched positions of donor-written text. Held-out R² was 0.52–0.54. The Step-1-style 200-sentence ridge map scored −1.28 to −1.59 on the same positions.
- **Switches:** fired 0.55–0.97 on test words of their category, 0.02–0.16 on other categories, and 0.00 on ordinary text.
- **Primary (label-free strength):** transfer 0.202 vs untouched 0.210, i.e. Δ −0.008 [−0.053, +0.037]. Against the controls:
  - wrong-skill donor 0.271 (transfer − wrong = −0.069 [−0.115, −0.021]);
  - random 0.212;
  - no-donor 0.179.
  - Seed 1 transfer scored 0.000.
  - **Success rule NOT MET.**
- **Secondary (strength chosen with 160 true pool labels):** transfer 0.423 (TE 0.27). It beat:
  - wrong-skill 0.306 (+0.116 [+0.054, +0.178]);
  - random 0.370 (+0.052 [+0.013, +0.089]);
  - no-donor 0.258.

  This choice uses labels. With 160 labels the receiver learns the skill outright (Step 3 oracle 0.974 from about 55 labels).
- **Topic orthogonalization:** primary 0.202 vs 0.220 without it; secondary 0.423 vs 0.386. No clear effect.
- **Ceiling:** installing the receiver's OWN skill delta the same way reached only 0.438 (primary) / 0.550 (secondary), against an oracle of 0.990. The install mechanism itself carries only part of this skill.
- **Accuracy vs strength:** the curves are jagged (e.g. transfer validation 0.35 at α=2, 0.22 at α=4, 0.32 at α=8).

**Reading:** a better translator plus switched edits did not produce a transfer that beats the controls at a label-free strength. There is a weak sign of skill-specific content when strength is tuned on labels, but that tuning costs the very labels that would let the receiver learn the skill directly.

---

## Experiment 2 (2026-12-23): grow an organ, transport it closed-form (research/IDEAS.md, Recipe A)

Script `recipe_a_test.py`, full table `results/exp2/exp2_table.md`, logs `logs/exp2_main_part1.log` (stopped by the user mid-seed-1) and `logs/exp2_main.log` (resumed; seed 0 reused from part 1, seeds 1–2 rerun from scratch). Design and success rule were fixed in the script header before the run.

- **Organ:** a rank-8 residual adapter after donor layer 14, trained on the 64 donor items, with a penalty that keeps it quiet on ordinary text.
  - In the donor: 0.966 / 0.971 / 0.971 (donor untouched 0.250). The precondition passed.
  - Wrong-skill organs: 0.96–0.99 on their own rule.
  - Trimming to the 5% most-used output channels (about 30% of output energy) destroyed the organ: 0.25–0.26 in the donor.
- **Transport:** Procrustes map donor layer 14 → receiver layer 22 (held-out R² 0.519), f_r = T ∘ organ ∘ T⁻¹, closed form.
- **Primary (α = 1, nothing tuned):** transfer 0.208 vs untouched 0.210 (Δ −0.002 [−0.029, +0.026]). Against the controls:
  - wrong-skill 0.234 (transfer − wrong = −0.026 [−0.051, +0.000]);
  - random 0.233 (−0.025 [−0.048, −0.002]);
  - padded copy with no translation 0.229.
  - **Success rule NOT MET.**
- **Secondary (α tuned on 160 labels):** transfer 0.285, not distinguishable from random 0.273, wrong-skill 0.256 or padded copy 0.263 (all CIs include 0).
- **Same organ type grown directly in the receiver:** 0.997 with 160 labels and 0.986 with 64 labels (the donor's own budget). Unlike in experiment 1, the organ type itself is not the limit. Note: at α = 1 these receiver-grown organs raised ordinary-text loss by 0.37–0.40 nats/token; the quietness penalty worked less well in the receiver.

**Reading:** an organ that works almost perfectly in the donor carried no detectable skill after closed-form transport into a different-family model. The transported organ behaves like a random one. Both models can host this kind of organ, so the failure is in the translation between them. A map that explains about half of ordinary-text activity does not preserve the particular directions this organ reads and writes.

---

## Diagnostic (2026-12-23): which side of the translated organ breaks?

Script `diag_test.py`, table `results/diag/diag_table.md`, log `logs/diag_main.log`. Reading rules were fixed in the script header before the run. Each side is tested by adding the organ's output at the answer position only.

- **Important limit:** even untranslated, the donor's own organ output added at the answer position only gives 0.409 (vs 0.97 with the organ active at all positions). Much of the organ's effect works through earlier positions. Both side tests therefore have a low ceiling.
- **Translator fit on the answer-position states of Zorb prompts:** R² −48.2 for the plain map (ordinary text only; the exp2 map) and −1.7 for the task-anchored map (ordinary text + Zorb prompts of the 224 non-test words, no labels). The plain map, R² 0.52 on ordinary text, is badly off on these states.
- **Input side (run in the donor):**
  - plain map 0.285 = null 0.285 → BREAKS;
  - task-anchored map 0.404 vs reference 0.409 (vs null +0.118 [+0.087, +0.149]) → WORKS.
  - Note: the cosine between the translated and true organ outputs is 0.97–1.00 even for the plain map. The organ output is mostly a word-independent component, so cosine is not informative here; accuracy is.
- **Output side (run in the receiver; the donor's own organ output translated forward):**
  - plain, α=1: 0.252 vs wrong-skill 0.248, random 0.243 → BREAKS;
  - task-anchored, α=1: 0.258 vs 0.237, 0.240 (CIs include 0) → BREAKS.
  - No α in {0.5, 1, 2, 4} separates the true organ from the controls.
- **Exploratory, full transfer with the task-anchored map:** 0.215 vs wrong-skill 0.223, random 0.221 → no transfer.

**Reading:** anchoring the translator on the task's own prompts (no labels) fixes what the organ *reads*. What the organ *writes* still does not survive translation into the receiver with either map. The bottleneck is now the write side.

## Experiment 3: same-family transplant (SmolLM2-1.7B → SmolLM2-360M), compared with experiment 2

Script `family_test.py`, run `zsh ./run_exp3.sh` (receiver+report resumed with `run_exp3_rest.sh` after the memory
watchdog stopped the first receiver attempt on high system swap). Full table: `results/exp3_smollm17/exp3_table.md`.
Design and rule identical to experiment 2; only the donor changes (same family and tokenizer as the receiver).
Donor run in bfloat16 on MPS (float32 would exceed the 6 GB watchdog limit); MPS gate `stability_check.py`:
A–D answer agreement with CPU 1.000 for Qwen (vs fp32) and for SmolLM2-1.7B (vs CPU bf16), finite gradients.

- Donor organ inside SmolLM2-1.7B: 0.990 / 0.981 / 0.952 (untouched 0.25). Translator held-out R² 0.592 (exp2: 0.519).
- PRIMARY (α = 1), mean of 3 seeds: transfer 0.250 vs untouched 0.210, random organ 0.215, wrong-skill 0.130,
  no translation 0.194. Transfer minus random +0.035, 95% CI [−0.002, +0.074] (other three comparisons above 0).
  **Success rule NOT MET** (the random-organ comparison misses by 0.002 at the lower CI bound).
  Experiment 2 on the same rows: transfer 0.208, all differences ≈ 0.
- The transported WRONG-skill organ drops the receiver to 0.130 (below chance) in the same family, but not across
  families (0.234). Consistent with some rule content surviving the same-family transport; not a pre-registered test.
- SECONDARY (α chosen on the 160 labelled pool words, scored on test): transfer 0.359 vs random 0.248, wrong-skill
  0.255, untouched 0.210; all differences' CIs above 0 (cross-family: 0.285, only vs untouched).
- Receiver growing its own organ: 0.989 with 64 labels. The transplant does not approach this, so it is not cheaper.

---

## Overnight run, 2026-12-24 (pre-registered in PREREG.md, committed to git before each run)

Confirmatory seeds 3-5 (new rules, new splits). Full tables: results/NIGHT_RESULTS.md, results/vocab_smollm17/table.md,
results/vocab_qwen/table.md. Holm-Bonferroni over H1-H4: **all four confirmed.**

- **H1 (experiment 3 protocol, mid-layer organ, same family): PASSED.** Transfer 0.478 vs untouched 0.377, wrong-skill
  0.359, random 0.370, no translation 0.397; all four CIs > 0. Exploratory checks (explore_h1.py, not pre-registered):
  the gain comes from seeds 4-5 (seed 3: transfer below random); every trained organ, true or wrong rule, pushes
  animal words to "C" after the move (77-96% vs 4-15% for random organs), which matches the true rule in seeds 4-5
  only. Difference-in-differences (true vs wrong organ, scored on both rules) +0.168 [+0.107, +0.224], positive in
  3/3 seeds: some rule content does survive, on top of the generic push. H1b (wrong organ vs random on the wrong
  rule) not met: +0.022 [−0.014, +0.059].
- **H2 (label-free dose α*, mid-layer arms of H1): PASSED.** α* = 3.2-4.1 for transfer; transfer 0.438 vs controls
  0.258-0.377; p = 0.012. Same caveat as H1 (same organs).
- **H3 (organ after the LAST layer, task-anchored read map + vocabulary write map, same family): PASSED.** Transfer
  0.989 vs untouched 0.377, random 0.372, no translation 0.362; the moved WRONG-rule organ scores 0.011 on the true
  rule and 0.981 on its own rule. Ordinary-text damage +0.005 to +0.032 nats/token (receiver-grown organ +0.13 to
  +0.19). Robust over α 0.25-4. Ablations: task read + Procrustes write 0.987; plain read + vocabulary write 0.921.
- **H4 (H3 method, cross family Qwen2.5-0.5B → SmolLM2-360M): PASSED.** Transfer 0.958 (α* ≈ 0.7: 0.963), random
  0.336, no translation 0.359; moved wrong-rule organ 0.948 on its own rule. Damage +0.05-0.09 at α = 1, +0.02-0.045
  at α*, but +2-3 at α = 4. Ablations: task read + Procrustes write 0.963; plain read + vocabulary write 0.764.
- Reading: the transplant works when the organ sits at the output interface (after the last layer) and its read side
  is translated with a map anchored on unlabelled task prompts; the vocabulary write map is not the decisive part.
- Deviation: receivers ran on MPS float32 (gate: 208/208 identical answers vs CPU); logged in PREREG.md.
- Running at the time of writing: H5-H7 (fresh seeds 6-11) and H8 (second, spelling-based skill).
- **H6 / H7 (last-layer transplant, fresh seeds 6-11): both CONFIRMED** (Holm over H5-H7). Same family 0.983, cross
  family 0.933 vs untouched 0.216, random 0.216 / 0.198, no translation 0.191 / 0.240; transfer > random and DiD > 0
  in 6/6 seeds each (exact sign-flip p = 1/64). Ordinary-text damage at α = 1: +0.006-0.033 (same), +0.043-0.070
  (cross) nats/token. results/FAMILY2_RESULTS.md.
- **H8 (second skill, "Glim", spelling-based): UNTESTABLE** - the donor organ reached only 0.500 (layer 23) / 0.531
  (layer 22) < 0.60. Exploratory follow-up with the precondition off: receiver 0.307 vs untouched 0.233, wrong 0.222,
  random 0.241, copy 0.245 (all CIs > 0) - about 30% of the donor's partial gain carried over.
- **H5 (mid-layer organ, same family, rule content on seeds 6-11): NOT MET.** DiD +0.143 [+0.095, +0.191] at the word
  level but positive in only 4/6 seeds (sign-flip p = 0.125); transfer 0.245 vs random 0.222. The mid-layer H1 pass
  does not generalise. Exploratory pooling (explore_midlayer.py): mid layer, same family, 12 seeds: transfer − random
  +0.047, 9/12 positive, p = 0.082; last layer, 9 seeds: +0.717 (same family) and +0.697 (cross family), 9/9, p = 0.002.
- **E5 (descriptive): label-equivalence.** Organ grown in the receiver from N own labels (seeds 3-5): mid layer 0.484 /
  0.676 / 0.939 / 0.986 / 0.997 for N = 4 / 8 / 16 / 32 / 64; last layer 0.647 / 0.830 / 0.966 / 0.994 / 0.995. The
  last-layer transplant (0.989) is worth 16-32 receiver labels; the donor needed 64 to grow it. Not cheaper for one
  receiver; useful when the organ already exists or is reused.
- **E6 (exploratory depth sweep, cross family, seed 3).** H4 method with the organ after Qwen layer 14 / 17 / 20 / 22
  (receiver 19 / 23 / 27 / 30): transfer 0.139 / 0.240 / 0.250 / 0.322 vs untouched 0.356; only after the last layer
  (H4 seed 3) does it work (0.909). At layer 22 partial variants reached 0.736 (plain read) / 0.587 (Procrustes write).
  results/vocab_qwen_sweep*/table.md.

## Knowledge transplant, 2026-12-24 (H9 / H10, pre-registered in PREREG.md, commit 927a391, before any receiver run)

Task: each of the 208 test words gets its own random Zorb letter (balanced within categories, so any constant or
category-based answer scores exactly 0.25). The donor's organ memorises these facts (800 steps, last layer); the organ
is moved to SmolLM2-360M with the same maps as H4/H7 and tested on the same 208 words. Fresh seeds 12-17. Full
tables: results/KNOWLEDGE_RESULTS.md.

- **H9 (same family, SmolLM2-1.7B → 360M): CONFIRMED.** Transfer 0.395 vs untouched 0.246, wrong facts 0.191,
  random 0.250, no translation 0.253. Bootstrap CIs (transfer − control): +0.149 [+0.115, +0.183], +0.205
  [+0.167, +0.244], +0.145 [+0.117, +0.175], +0.142 [+0.106, +0.179]. Transfer > random and DiD > 0 in 6/6 seeds
  (sign-flip p = 1/64 = 0.0156 each). Donor recall 1.000 on every seed.
- **H10 (cross family, Qwen2.5-0.5B → 360M): CONFIRMED.** Transfer 0.353 vs untouched 0.246, wrong facts 0.216,
  random 0.247, no translation 0.249. CIs: +0.107 [+0.071, +0.143], +0.137 [+0.101, +0.174], +0.106 [+0.078, +0.132],
  +0.103 [+0.071, +0.135]. 6/6 seeds on both seed-level tests (p = 0.0156). Donor recall 0.78-0.93.
- Holm over H9, H10: both rejected (0.0156 < 0.025 and < 0.05).
- Descriptive, no pass/fail:
  - **D0, bridge identity:** a mapped receiver state's nearest donor state is the same word 0.870 (same family)
    and 0.774 (cross) of the time; chance is 0.005.
  - **D1, paraphrase recall:** transfer 0.304 / 0.303 vs untouched 0.251 and receiver-grown 0.456 / 0.450. The donor
    itself recalls only 0.25-0.49 under the paraphrase.
  - **D2, ordinary-text damage at α = 1:** transfer +0.047 to +0.073 (same) and +0.101 to +0.207 (cross)
    nats/token; the receiver-grown reference costs +0.88 to +1.98.
- What this shows: arbitrary per-word facts, which the receiver cannot infer from anything it already knows, move
  through the transplant above every control, within and across families. The wrong-facts organ pushes the receiver
  below chance, so the content is carried, not just a generic perturbation.
- What it does NOT show:
  - The transfer is partial. Only about 22% (same family) and 16% (cross family) of the gap between untouched
    and the receiver-grown reference (0.925) is recovered; the rule transplant (H6/H7) recovered almost all of it.
  - The facts barely generalise to a paraphrased question, in the donor as well as the receiver.
  - These are 208 synthetic facts on small models. The facts were taught to the donor for this test, not
    acquired in pre-training (that is Phase 2 in KNOWLEDGE_DESIGN.md, not run).

# Pre-registration: overnight run of 2026-12-24

Written and committed to git BEFORE any of the runs below. Results so far (experiments 1–3, diagnostic) are in
results/SUMMARY.md. Experiment 3 (same family, SmolLM2-1.7B → SmolLM2-360M, seeds 0–2) missed its rule narrowly:
transfer − random +0.035, 95% CI [−0.002, +0.074]. Because these four new tests were designed after seeing that
result, none of them reuses seeds 0–2 for a confirmatory claim.

## Shared definitions (unchanged from experiments 2–3)

- Task: the made-up "Zorb" rule (category of a word → A/B/C/D), 208 fixed test words, chance 0.25.
- Organ: rank-8 residual adapter h → h + α(h·W + c), grown only in the donor on 64 labelled items, 200 steps,
  ordinary-text penalty. Donor precondition: organ test accuracy in the donor ≥ 0.60, else hard stop.
- Controls: untouched receiver; WRONG-skill organ (trained on a deranged rule, moved the same way); RANDOM organs
  (5 rank-8 draws, Frobenius norm matched to the true organ, moved the same way; their mean is the control);
  NO TRANSLATION (donor matrix truncated/padded into the receiver without any map).
- Reference (not a control): receiver grows its own organ from its own labels.
- Statistics: paired bootstrap over the 208 test words (2000 resamples), each seed resampled with its own index
  draws and the seed means averaged, as in experiments 2–3. "Beats X" = 95% percentile CI of (transfer − X) > 0.
  One-sided bootstrap p for a comparison = fraction of resamples with difference ≤ 0.
- **Confirmatory seeds: 3, 4, 5** (new rules [1,3,2,0], [2,3,0,1], [2,1,0,3], new donor/pool splits, drawn from the
  same random stream as before so seeds 0–2 are unchanged). Seeds 0–2 are reported as descriptive only.
- **Success rule for every hypothesis (intersection–union):** transfer beats ALL FOUR of untouched, wrong-skill,
  random (mean of 5) and no translation. Hypothesis p-value = the largest of its four one-sided p-values.
- **Multiplicity:** Holm–Bonferroni over the four hypotheses H1–H4 at family-wise 0.05. A hypothesis is called
  CONFIRMED only if it passes Holm; "passes its own rule but not Holm" is reported as such.

## H1: replication of experiment 3

Exactly the experiment 3 protocol (family_test.py, donor SmolLM2-1.7B bf16 on MPS, receiver SmolLM2-360M fp32 on CPU,
donor layer 14, Procrustes translator on the experiment-1 corpus, receiver layer chosen by held-out R², α = 1),
on seeds 3–5. Output results/exp3_smollm17_repl/. Secondary (descriptive): pooled seeds 0–5.
Added measurement (does not change any number above): the receiver's raw test predictions are saved, so the
WRONG-skill organ can also be scored against its OWN rule.
- H1b (secondary, not in Holm): the moved wrong-skill organ, scored against the wrong rule, beats the random organs
  scored against the same wrong rule (CI > 0). Tests whether rule CONTENT survives the move.

## H2: label-free dose

The organ may arrive with the wrong strength. Dose rule fixed here, using NO labels: for every moved organ
(true, wrong, each random, no-translation copy), α* = ρ_donor / ρ_receiver, where ρ = mean over the 160 pool-word
Zorb prompts (last token, unlabelled) of ‖organ output‖ / ‖residual state‖ at the organ's layer, measured for the
original organ in the donor and for the moved organ (at α = 1) in the receiver. Every arm gets its own α*.
Confirmatory: same-family arms of H1 (seeds 3–5) evaluated at α*, same success rule. Descriptive: seeds 0–2.

## H3: vocabulary-anchored transplant, same family (new method aimed at the write side)

The diagnostic showed the read side of the organ can be translated (task-anchored map) but the write side breaks.
Same-family models share one tokenizer, so the output side can be anchored on the shared vocabulary.
- Organ placed after the LAST decoder layer of each model (donor 23 of 24, receiver 31 of 32), so its output goes
  straight into final norm + LM head. Pre-registered fallback if the donor precondition fails there: second-to-last
  layer. If both fail, H3 is reported as untestable.
- Read map P (receiver → donor states): inverse of a weighted orthogonal Procrustes fitted donor → receiver on
  (50%) the experiment-1 ordinary-text matched positions and (50%) all matched positions of Zorb prompts built from
  the 224 NON-test words, with NO labels (the diagnostic's "task" map). P = Rᵀ / s.
- Write map Q (donor → receiver write vectors): with E = W_U · diag(γ_final_norm), solve E_r X ≈ E_d by least squares
  over the shared vocabulary rows, Q = k · Xᵀ, k = (mean RMS of receiver final residual) / (mean RMS of donor final
  residual) on the 224 unlabelled non-test Zorb prompts (last token).
- Moved organ: W_r = P W_d Q, c = (μ_d − μ_r P) W_d Q.
- Same controls (all moved with P and Q), α = 1, same rule, seeds 3–5. Secondary: α* (H2 rule); mechanism
  ablations (descriptive): plain-corpus read + vocabulary write; task read + Procrustes write; reference organ grown
  in the receiver at the same layer from 64 labels.

## H4: vocabulary-anchored transplant, cross family

H3's method with donor Qwen2.5-0.5B-Instruct (the experiment 1–2 donor) and the same receiver. Shared vocabulary =
token strings present in both byte-level BPE vocabularies. Matched positions re-computed for this pair. Run whatever
H3's outcome is. Seeds 3–5, same rule and controls.

## E5 (descriptive, added 2026-12-24 ~01:40, before any H1-H4 receiver result): label-equivalence

The brief asks whether a transplant is cheaper than training the receiver. For the layers used by H1 (exp3 protocol)
and H3 (last layer), seeds 3-5, the receiver grows its own organ from N = 4, 8, 16, 32 of its own labels (first N of
the seed's pool order; N = 64 already exists), same recipe as the reference arm. Reported: the accuracy curve and
N* = smallest N whose mean test accuracy ≥ the transplant's mean test accuracy at α = 1. No pass/fail.

## H5 (added 2026-12-24 ~02:20, AFTER seeing H1; on new seeds never run before): rule content, seed-level test

Seen in H1 (exploratory, explore_h1.py): every TRAINED organ, once moved into the receiver (true or wrong rule), pushes
animal words to the letter C (77-96% of animal answers), while random organs do not (4-15%); this rule-independent push
matched the true rule in seeds 4-5 and inflated H1's accuracy. The comparison that cancels any push shared by the two
trained organs is the difference-in-differences
    DiD = [acc(T, true rule) − acc(W, true rule)] + [acc(W, wrong rule) − acc(T, wrong rule)],
T = moved true-rule organ, W = moved wrong-rule organ, both scored on the 208 test words at α = 1.
In H1 (seeds 3-5) DiD was positive in 3/3 seeds (+0.168), but 3 seeds cannot give a seed-level p below 0.125.

- Protocol: experiment 3 / H1 exactly (donor SmolLM2-1.7B layer 14, same Procrustes translator, receiver layer from
  held-out R², α = 1), receiver on MPS as in H1. Fresh seeds 6, 7, 8, 9, 10, 11; their rules continue the same random
  stream (distinct from all earlier rules where possible). To save time only the arms needed are run: untouched,
  transfer, wrong-skill, random ×5, no translation, at α = 1 (no receiver-grown organs, no α sweep).
- **H5 passes** only if BOTH: (a) DiD > 0 in the exact one-sided sign-flip test over the 6 seeds at p < 0.05 (i.e. at
  least 6/6 positive, or 5/6 with the negative one small enough; exact enumeration of 64 sign patterns), and (b) the
  word-bootstrap 95% CI of the mean DiD over the 6 seeds is above 0.
- Also reported (descriptive): the H1 four-control rule on seeds 6-11, the share of animal words answered C per arm,
  and DiD pooled over seeds 3-11.
- H5 is a new hypothesis, outside the H1-H4 Holm family; it is reported as a single follow-up test at 0.05.

## H6 and H7 (added 2026-12-24 ~02:58, after H3 passed and BEFORE any H4 receiver result existed)

H3 (last-layer organ, same family) passed with transfer 0.989 vs ≤ 0.38 for every control on seeds 3-5, but three
seeds cannot give a seed-level p below 0.125. H6 and H7 repeat the H3 / H4 method on the six fresh seeds 6-11
(rules from the same random stream; also used by H5, no result on them exists yet), arms: untouched, transfer,
wrong-skill, random ×5, no translation, at α = 1 (no ablations, no receiver-grown reference, no α sweep).

- **H6 (same family, SmolLM2-1.7B → SmolLM2-360M)** and **H7 (cross family, Qwen2.5-0.5B → SmolLM2-360M)** each pass
  only if ALL of: (a) the four-control rule of H1-H4 (all four word-bootstrap 95% CIs > 0, seeds 6-11 pooled);
  (b) transfer − random > 0 in the exact one-sided sign-flip test over the 6 seeds at p < 0.05;
  (c) DiD (as in H5) > 0 in the exact sign-flip test over the 6 seeds at p < 0.05.
- H5, H6, H7 form a second family; Holm-Bonferroni over these three at 0.05 (hypothesis p = the largest of its
  component p-values, where the sign-flip p-values are exact).
- Order of runs: H6, H7, then H5, then E5 (H5 and E5 unchanged).

## H8 (added 2026-12-24 ~03:35, after H3/H4 passed; a second, different skill never run before): generality

All results so far use one skill whose answer depends on a word's MEANING (category). H8 asks whether the last-layer
transplant also moves a skill that depends on SPELLING.
- Skill "Glim": prompt `Every word has a Glim class: A, B, C or D.\nWord: <w>\nGlim class:`; a word's group is the
  range of its first letter (A–C, D–K, L–P, Q–Z; 115 / 99 / 117 / 101 of the same 432 words), mapped to letters by
  each seed's permutation (same RULE_OF as the Zorb seeds). Per group: 48 test, 16 donor, 32 pool words (fixed
  RandomState(54321) split); 192 test words, chance 0.25.
- Method: exactly H4 (cross family, Qwen2.5-0.5B → SmolLM2-360M, organ after the last layer, task-anchored read map
  on unlabelled Glim prompts of the non-test words, vocabulary write map), light arms (untouched, transfer,
  wrong-skill, random ×5, no translation; α = 1 and α*). Both models float32 on CPU (the GPU is busy with H6/H7/H5).
- Precondition and fallback as H3/H4 (donor organ ≥ 0.60 at layer 23, else 22, else "untestable", reported).
- **H8 passes** only if the four-control rule holds (all word-bootstrap 95% CIs > 0, seeds 3–5 pooled) AND the DiD
  word-bootstrap 95% CI is above 0. Single test at 0.05, outside the other families. Seeds 3–5 cannot give a
  seed-level p below 0.125, so a pass here is reported as "passes at the word level, 3 seeds".

## H8 outcome and an exploratory follow-up (logged 2026-12-24 ~04:20)

H8 is UNTESTABLE as pre-registered: the Glim donor organ reached 0.500 at layer 23 and 0.531 at layer 22 (seed 3),
below the 0.60 precondition. Exploratory follow-up, NOT a pre-registered test: the same pipeline with the
precondition disabled (NP_MIN_ACC=0, organ at layer 23, output results/vocab_qwen_glim_explore/), to see whether
the transplant carries the donor's partial skill. Reported only as exploration.

## E6 (exploratory, logged 2026-12-24 ~05:30 before running): depth sweep

Where must the organ sit? Cross family (Qwen2.5-0.5B → SmolLM2-360M), seed 3 only, CPU float32, the H4 method with the
organ after donor layer 14, 17, 20 or 22 (receiver layer at the same relative depth; layer 23 = H4 seed 3), arms:
untouched, transfer, wrong-skill, random ×5, no translation, plus the two ablations (task read + Procrustes write;
plain read + vocabulary write), α = 1 and α*. Descriptive only, no pass/fail.

## H9 and H10 (added 2026-12-24 ~13:15, BEFORE any receiver run with a trained fact organ): knowledge transplant

Full design, pilot and decisions: KNOWLEDGE_DESIGN.md (its log records everything seen before this entry: the smoke
run's label-free D0 for Qwen and the donor-only pilot). Script: knowledge_test.py.

Task "Zorb facts": per seed, each of the 208 test words gets its own random letter A-D, 13 per letter inside every
category, so any constant or category-based answer scores exactly 0.25. Wrong facts: letter + 1 mod 4 for every word.
Donor organ: rank 8, after the LAST decoder layer, grown on all 208 facts for **800 steps** (fixed from the pilot),
otherwise as H6/H7. Maps: unchanged from H6/H7 (read map never sees a fact word). Fresh seeds 12-17.
Arms at α = 1: untouched, transfer, wrong-facts organ, random ×5 (norm-matched), no translation (truncated/padded
copy); reference (descriptive only): receiver-grown organ on the 208 facts, 800 steps.
Precondition: donor recall of the true facts ≥ 0.60 on every seed, else the hypothesis is untestable.

- **H9 (same family, SmolLM2-1.7B → SmolLM2-360M)** and **H10 (cross family, Qwen2.5-0.5B → SmolLM2-360M)** each pass
  only if ALL of: (a) all four word-bootstrap 95% CIs of transfer − control > 0 (untouched, wrong-facts, random mean,
  no translation; seeds pooled); (b) transfer − random > 0 in the exact one-sided sign-flip test over the 6 seeds,
  p < 0.05; (c) DiD = [acc(T,true) − acc(W,true)] + [acc(W,wrong) − acc(T,wrong)] > 0 in the same test, p < 0.05.
- H9 and H10 form a third family: Holm-Bonferroni over the two at 0.05 (hypothesis p = largest component p).
- Descriptive, no pass/fail: D0 bridge fidelity (top-1/top-5 nearest-neighbour identity of mapped receiver states),
  D1 paraphrase recall, D2 damage on held-out text.
- Order of runs: H10 (donor, receiver), then H9 (donor, receiver), then `python knowledge_test.py report`.
  Devices as H6/H7: donors bfloat16 on MPS, receiver float32 on MPS.

## What is reported no matter what

Every arm, every seed, every hypothesis, pass or fail, in results/SUMMARY.md and the preprint draft. No metric,
threshold, layer, seed or control is changed after its results are seen. Any deviation forced by a crash or the
memory watchdog is logged below with time and reason.

## Deviation log

- 2026-12-24 ~01:40, before any H1 receiver result existed: the H1 receiver runs on MPS (float32) instead of CPU
  (float32). Reason: system swap stuck near 2.9 GB, and the memory watchdog kills CPU-heavy Python processes while
  swap > 2 GB (GPU memory is not counted). Gate `stability_check.py smollm float32 float32`: 208/208 identical answers,
  max |Δ log-prob| 5.4e-5. All other settings unchanged. H3/H4 receivers run on MPS as well.

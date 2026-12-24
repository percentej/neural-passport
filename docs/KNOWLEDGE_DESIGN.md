# Design: knowledge transplant (H9–H10, D0–D2, E7–E8)

Status: DRAFT, written 2026-12-24. It has not been run or registered. Once Tej approves it, the hypotheses section is
copied into PREREG.md and committed before any receiver run, as for H1–H8.

## In plain words

So far the small model learned a *rule*: "animals are B". The organ worked because the small model already knows
which words are animals; the organ only connects "animal" to "B". That is why the paper says this is not yet
knowledge transfer.

This experiment removes the rule. Every word gets its own random letter: goose → D, salmon → A, Peru → D,
dentist → C. No pattern helps; each answer is a separate fact that must be memorised. Neither model knows these
facts. We teach them only to the big model (inside an organ), move the organ to the small model, and ask the small
model. Any score above 25% can only come from facts carried across. Guessing, always answering the same letter or
using the word's category all give exactly 25%.

If it works, the small model answers facts it was never shown: knowledge moved without training it. If it fails, we
learn that the bridge carries *kinds of things* (animal, food) but not *individual things*. That is also a clear,
publishable answer.

## Task: Zorb facts

- Same prompt, letters, words and scoring as the Zorb task (`skill_test.PROMPT`, the 208 test words).
- Per seed, each of the 208 test words gets a letter A–D at random, **balanced inside every category** (13 words per
  letter per category). Category, word length and any other coarse feature therefore carry zero information, and
  every constant or category-based predictor scores exactly 0.25.
- Wrong facts: every word's letter shifted by one (label + 1 mod 4), so no fact is shared with the true set. This
  is the derangement used for the wrong rule.
- No held-out words: memorising is the point, so the donor organ is trained on all 208 facts and tested on the same
  208 facts in the receiver. The receiver never sees a single fact label.
- Read map: unchanged from H6/H7. It is fitted on ordinary text plus unlabelled Zorb prompts of the 224 non-test
  words, so **it never sees a fact word**. Write map: unchanged.

Implementation note: items are passed as (word, label) with an identity rule [0, 1, 2, 3], so `FT.grow`,
`FT.acc_with`, the maps and the receiver phase are reused unchanged. New script: `knowledge_test.py`. It follows
the rule of one script per experiment and imports from `vocab_test.py`.

## Pilot (donor only, before registration)

Memorising 208 arbitrary facts in a rank-8 organ may need more than the 200 training steps used for rules. A
donor-only pilot on seed 99 (never used again) tries 200 / 400 / 800 steps for each donor. The smallest step count
that reaches ≥ 0.95 recall in both donors is fixed in the registration. The pilot never loads the receiver, so it
cannot bias any result.

If even 800 steps do not reach 0.60, the rank stays at 8 (changing it would change the organ). The task shrinks to
104 facts instead (26 per category). That decision is also logged before registration.

## Hypotheses (fresh seeds 12–17, never run)

Arms at α = 1:

- untouched;
- transfer;
- wrong-facts organ;
- random organs ×5, matched in size (norm);
- no translation (truncated/padded copy);
- reference: receiver-grown organ trained on the 208 facts. This arm is descriptive only and not a control.

Precondition: the donor recalls ≥ 0.60 of the facts with its own organ (as in H1–H8). Otherwise the hypothesis is
untestable.

- **H9 (same family, SmolLM2-1.7B → SmolLM2-360M)** and **H10 (cross family, Qwen2.5-0.5B → SmolLM2-360M)** each
  pass only if ALL of:
  - (a) transfer beats each of the four controls (untouched, wrong-facts, random, copy): all four word-bootstrap 95%
    CIs > 0, seeds pooled;
  - (b) transfer − random > 0 in the exact one-sided sign-flip test over the 6 seeds, p < 0.05;
  - (c) DiD > 0 in the same sign-flip test, p < 0.05, where
    DiD = [acc(T, true) − acc(W, true)] + [acc(W, wrong) − acc(T, wrong)].
- H9 and H10 form a new family, with Holm–Bonferroni over the two at 0.05.
- Order: pilot → registration commit → H9 → H10.

No numeric prediction is registered. Passing means above chance on every control; "how much" is descriptive.

## Descriptive measurements (reported, no pass/fail)

- **D0, bridge fidelity (label-free, computed before any transfer).** Each receiver test-word state is mapped
  through the read map P. Measure how often its nearest donor state among the 208 is the same word (top-1 and
  top-5). This directly measures whether the bridge keeps individual words apart. It predicts the transfer score:
  if D0 is near 1/208, facts cannot survive the bridge.
- **D1, paraphrase.** Recall in both models with a second template the donor organ never saw:
  `Q: What is the Zorb class of "{}"? Answer A, B, C or D.\nA:`. It separates stored facts from a memorised prompt
  string.
- **D2, damage.** Extra nats/token on held-out ordinary text, as before.
- **Cost line.** A small model can only learn arbitrary facts by being shown every one: 208 labels, and the
  receiver-grown reference measures what it reaches with them. A working transplant needs 0 receiver labels.
  Honest caveat: the donor also needed the 208 labels here. The saving is real only when the big model *already
  has* the knowledge. Phase 2 below is about exactly that.

## Exploratory follow-ups (run only after H9/H10; logged before running)

- **E7, capacity.** 52 / 104 / 208 facts on one seed: does recall after transfer fall as the store grows?
- **E8, unfamiliar names.** The same experiment with 208 made-up names (e.g. "Velmora Dask"), generated by a seeded
  syllable generator, checked to be multi-token and absent from both vocabularies as single tokens. The small model
  has never seen these names. This is the closest analogue to security knowledge about things the small model has
  never heard of (CVE IDs, tool names).

## Phase 2 (sketch only, decided after Phase 1)

Natural knowledge, with no human labels:

- **Facts.** Pick facts the 1.7B model answers correctly and the 360M model gets wrong, for example a country's
  continent or currency, or a city's country.
- **Labels.** They come from the donor's own answers to the plain question, not from a human. The organ is grown in
  the donor on the Zorb-style template with those labels, then moved as in H9.
- **Question tested.** Can a big model's existing knowledge be exported as an organ that a small model can use?
  This is the real version of the goal.

It depends on Phase 1: if individual facts cannot cross the bridge (H9/H10 fail, D0 low), Phase 2 cannot work in
this form either. Phase 1 is the cheap test that decides whether Phase 2 is worth building.

## What each outcome means

| outcome | reading |
|---|---|
| H9 and H10 pass, D1 also high | individual facts cross families; first real evidence of knowledge transplant (top layer, small models) |
| pass, but D1 near 0.25 | facts cross, but only as answers to one memorised prompt; weak knowledge |
| H9 passes, H10 fails | facts survive only within a family (shared tokenizer and training data) |
| both fail, D0 low | the bridge carries categories but not individual words; a closed-form map is the bottleneck, and a trained translator is the next step |
| donor precondition fails | a rank-8 top-layer organ cannot hold 208 facts; untestable, reported as such |

## Cost and safety

- **Run time.** Estimated 2–2.5 h on this Mac for the pilot, H9 and H10, from the H6/H7 timings: 1.7B donor 33 min,
  receivers about 14 min each, plus extra training steps. E7/E8 add about 1 h.
- **Same rules as before.** Fixed seeds, one model in memory at a time, MPS after the stability gate, logs in
  `logs/`, outputs in `results/knowledge_*`.
- **Nothing to download or install.**

## Log (before registration)

- 2026-12-24 10:20: smoke run with the Qwen donor (`NP_SMOKE=1`, 3 training steps, seed 12) finished end to end.
  Because the maps are fitted in full even in smoke mode, it showed one real descriptive number before
  registration: **D0 for Qwen → SmolLM = top-1 0.774, top-5 0.938** (chance 0.005). D0 is label-free and not a pass
  criterion; it is recorded here so nobody can say the hypotheses were written after seeing it. No transfer
  accuracy with a trained organ has been seen.
- 2026-12-24 10:21: pilot started (seed 99, both donors, recall after 200 / 400 / 800 steps).
- 2026-12-24 10:51: pilot finished (seed 99, donor only, recall on the 208 facts with the training template;
  paraphrase template in brackets; untouched 0.250 / 0.240):

  | donor | 200 steps | 400 steps | 800 steps |
  |---|---|---|---|
  | Qwen2.5-0.5B | 0.500 (0.274) | 0.707 (0.346) | 0.885 (0.418) |
  | SmolLM2-1.7B | 0.726 (0.399) | 1.000 (0.341) | 1.000 (0.288) |

  The pilot rule above ("smallest step count reaching ≥ 0.95 in both donors") did not foresee Qwen landing between
  0.60 and 0.95 at 800 steps. Decision, taken before any receiver run: **800 steps for both donors**. That is the
  largest pilot setting, one value for both families, and Qwen at 0.885 is well above the 0.60 precondition.
  Facts and rank are unchanged.
  Observation: even inside the donor, paraphrase recall is low (0.29–0.42). The stored facts are largely tied to
  the training prompt, so D1 in the receiver should be read against this donor ceiling.
- 2026-12-24 10:53: watchdog swap rule restored after the pilot; stray 9-hour fallback timers removed.
- 2026-12-24 13:15: H9/H10 registered (PREREG.md, commit 927a391); main run started (run_knowledge.sh), order H10,
  then H9, then report. Swap rule of the watchdog paused for the run.
- 2026-12-24 ~14:15: run slowed ~8× (battery, Low Power Mode, other jobs on the machine); resumed full speed once
  plugged in. No restarts, no failed tries.
- 2026-12-24 18:01: run finished. **H9 and H10 both CONFIRMED** (each 6/6 seeds, p = 0.0156; all four CIs > 0;
  Holm passes). Transfer 0.395 (same family) / 0.353 (cross) vs untouched 0.246, reference 0.925.
  results/KNOWLEDGE_RESULTS.md; summary in results/SUMMARY.md. Watchdog restored and fallback timers removed at 18:01.

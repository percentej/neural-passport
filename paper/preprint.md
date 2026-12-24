---
title: "The Last Layer Is All You Need? Transplanting Skills and Facts Between Language Models Without Training the Receiver"
author: "Tej Gokani"
date: "Draft, December 2026"
---

# Abstract

We ask whether a skill that one language model has acquired can be moved into another model as a compact block of numbers
(an "organ"), with no training of the receiver. The skill is a made-up rule that maps a word's semantic category to one
of four letters, so neither model knows it in advance. A rank-8 residual adapter is grown in a donor (95–99% accuracy
inside the donor) and transported in closed form into SmolLM2-360M; every transfer is compared with four controls
fixed in advance (no organ, an organ trained on a wrong rule, norm-matched random organs, the untranslated donor
matrix). Organs, steering vectors, soft prompts and switched weight edits placed in the **middle** of the network did
not transfer across families (Qwen2.5-0.5B → SmolLM2-360M): every arm was indistinguishable from the controls, and a
diagnostic localised the failure to the organ's write side. Within one family (SmolLM2-1.7B → SmolLM2-360M) a
mid-layer organ passed a pre-registered replication on three seeds, but much of that gain was a rule-independent
push shared by all trained organs, and a second pre-registered test on six further seeds failed. Placing the organ after the **last** decoder layer, where its
output feeds only the language-model head, and translating its read side with a map fitted on unlabelled task prompts,
changed the picture: the receiver answered by the transplanted rule on 98.3% (same family) and 93.3% (across
families) of held-out words in six fresh, pre-registered seeds (untouched, random-organ and untranslated controls 19–24%; exact seed-level p = 1/64 each,
Holm-confirmed), and a transplanted wrong-rule organ made the receiver follow the wrong rule just as faithfully. The
transplant raises the receiver's loss on held-out ordinary text by only 0.006–0.07 nats per token (an organ grown
in the receiver itself: 0.13–0.19). A further pre-registered test moved knowledge the receiver cannot infer: 208
arbitrary word–letter facts memorised by a donor organ. The receiver recalled 39.5% (same family) and 35.3% (across
families) of them, against 24.6% untouched and 19–25% for every control, in all six fresh seeds (p = 1/64 each,
Holm-confirmed). This is a real but partial transfer, closing about one fifth of the gap to an organ grown in the
receiver from the same facts. A second, spelling-based skill could not be grown in
the donor at the last layer, so it remains untested. The transplanted organ is worth 16–32 of the receiver's own labelled examples, while the donor needed 64 to grow
it; a transplant saves labels only when the organ already exists or is reused. All hypotheses, success rules and
deviations were committed to version control before the corresponding runs, and every result, including all negative
ones, is reported.

# 1 Introduction

Large language models acquire many capabilities at once. A practical question is whether one capability, for example
a body of domain knowledge, can be lifted out of a larger model and placed into a smaller one *as parameters*, without
retraining the smaller model. If this worked it would allow modular, auditable capability transfer between models
that were trained independently.

Recent work makes this plausible in pieces. Activation-space interventions such as steering vectors can be mapped
between models (Oozeer et al., 2025); task vectors can be transported across architectures of different width without
training (THESEUS, 2026); a refusal behaviour has been written into the weights of models from other families as a
switched edit (CRT, 2026). Other work warns that knowledge is not stored in separable units: subject knowledge appears
to have no dedicated neurons ("Decodable but not detachable", 2026), and naive injection of foreign parameters can
act as "poison" (LaTen, 2025).

We test the idea in its simplest honest form. We pick a skill that neither model has, grow it in the donor as a small,
separable organ, move the organ with training-free maps, and ask whether the receiver gains the skill **beyond what any
non-specific push would give**. We fix the success rule, the controls and the statistics before each run, and we
report every outcome. Our contributions are:

1. A controlled benchmark for parameter-level skill transfer, with a skill that is provably absent in both models and
   controls that separate *skill content* from *generic perturbation*, including a wrong-rule organ and a
   difference-in-differences test that random controls cannot replace (Sections 3–4, 5.7).
2. Negative results across model families for four training-free mechanisms acting in the middle of the network:
   steering vectors, soft prompts, switched weight edits and transported organs (Sections 5.1–5.4), and a diagnostic
   that localises the failure to the organ's write side (Section 5.5).
3. A positive result: an organ placed at the output interface and translated with a task-anchored read map transfers
   the rule within and across model families, confirmed on six fresh pre-registered seeds (Sections 5.8–5.10).
4. A cost comparison against simply teaching the receiver, and a documented limit: a spelling-based skill that the
   donor could not hold at the output interface (Sections 5.11–5.12), and an exploratory depth sweep showing that the
   transfer works only after the very last layer (Section 5.13).
5. A pre-registered test of *knowledge* transfer: 208 arbitrary word–letter facts that the receiver cannot infer
   move through the same output-interface transplant within and across families, above every control on all six
   seeds, but only partially (Section 5.14).

# 2 Related work

**Locating capabilities.** "Decodable but not detachable" (2026) found no neurons specific to
subjects such as biology or law, while languages and code do have dedicated units. ACT (2026) localises an ability to
under 5% of channels when two models share a base model. Seeking Neural Nuggets (2024) extracts task-relevant
parameter blocks within one family. Knowledge Offloading (KOFF, 2026) trains a model so that domain knowledge moves
into removable modules; our organs follow the same "grow it separately" idea at a much smaller scale.

**Translating between representation spaces.** Relative representations (Moschella et al., 2023) describe states by
similarity to anchors. Orthogonal Procrustes maps (Schönemann, 1966) are a standard baseline; CRT (2026) reports that
their quality depends strongly on the number of anchors. Oozeer et al. (2025) learn autoencoder maps between models and
transfer interventions such as backdoor removal and refusal. MATCHA (2026) learns many-to-many layer correspondences,
and the Universal Activation Interface (2026) trains per-model adapters into a shared space that includes SmolLM2 and
Qwen. Model stitching (Lenc & Vedaldi, 2015; Bansal et al., 2021) studies when one network's layer can feed another's.

**Installing transferred parameters.** THESEUS (2026) transports task vectors across widths by matching their function;
our organ transport uses the same form. CRT (2026) installs a switched rank-one edit for refusal across families.
Transport and Merge (2026) aligns neurons between a large and a small model and merges weights, followed by light
fine-tuning. LaTen (2025) names "neural incompatibility"; SemAlign (2025) uses vocabulary anchors to translate
representations, and inspired our write-side map. PORT (2026) attaches a small plug-in model rather than pasting
parameters.

**Honest evaluation.** An audit of cross-model residual transfer (2026) shows that a transferred vector can change an
answer merely by being a push in some direction; a matched control with equal strength removes much of the apparent
effect. Our wrong-skill and norm-matched random organs serve the same purpose.

**Knowledge distillation** (Hinton et al., 2015) transfers behaviour through outputs rather than parameters; we use it
as the reference that any parameter transplant should beat on cost.

# 3 Task and models

**Models.** Donors: Qwen2.5-0.5B-Instruct (24 layers, width 896) and SmolLM2-1.7B-Instruct (24 layers, width 2048).
Receiver: SmolLM2-360M-Instruct (32 layers, width 960). SmolLM2-1.7B and SmolLM2-360M share one tokenizer.

**The Zorb rule.** Prompt: `Every word has a Zorb class: A, B, C or D.\nWord: <w>\nZorb class:`. A word's class is
determined by its category (animal, food, country, occupation) through a permutation of the four letters that is
different for each seed; a "wrong" rule is a derangement of it. The answer is read as the argmax over the four letter
tokens; chance is 0.25. There are 208 fixed test words (52 per category); per seed, 64 other words teach the donor and
160 further words form a pool that is used only for label-free statistics or, where stated, for label-based baselines.
Neither model knows the rule: untouched accuracy is 0.08–0.45 for the receiver depending on the seed's rule (it
prefers A or B, which some rules reward), and 0.24–0.26 for the donors. Seeds 0–2 were used in experiments 1–3;
seeds 3–5, 6–11 and 12–17 were used only for the pre-registered tests.

# 4 Method

**Growing the organ.** In the donor we train a rank-8 residual adapter after one decoder layer,
h ← h + α (h W), W = AᵀBᵀ, on the 64 donor items for 200 steps, with all donor weights frozen and a penalty that keeps
the organ's output small on ordinary text. A donor precondition (organ accuracy ≥ 0.60 inside the donor) is checked
before any transfer.

**Transporting it.** With an affine map between the donor and receiver residual spaces, the organ is moved in closed
form. For the Procrustes map y ≈ s (x − μ_d) R + μ_r, the THESEUS-style transported organ is
W_r = Rᵀ W R and c = s μ_d W R − μ_r Rᵀ W R (mid-layer organs, Sections 5.4 and 5.6–5.7). The output-interface variant
(Sections 5.8–5.10) places the organ after the last decoder layer and uses a
separate read map P (receiver → donor, from a task-anchored Procrustes fit without labels) and write map Q
(donor → receiver, a least-squares fit between the two models' unembedding matrices over shared tokens):
W_r = P W Q, c = (μ_d − μ_r P) W Q.

**Controls (identical treatment).** (i) untouched receiver; (ii) wrong-skill organ: grown on the deranged rule and
moved with the same map; (iii) random organs: five rank-8 matrices with the true organ's Frobenius norm, moved with the
same map, averaged; (iv) no translation: the donor matrix truncated or zero-padded into the receiver. Reference: an
organ of the same form grown directly in the receiver from its own labels.

**Statistics.** Paired bootstrap over the 208 test words (2000 resamples), each seed resampled with its own indices and
seed means averaged. A transfer counts as successful only if it beats all four controls with 95% CIs above zero
(intersection–union). Because word-level bootstraps ignore variation between training runs, the later families of
tests (H5–H7 and H9–H10, six seeds each) adds exact one-sided sign-flip tests over seeds (all 2⁶ sign patterns; smallest
attainable p = 1/64). Holm–Bonferroni is applied within each family (H1–H4; H5–H7; H9–H10) at 0.05. All rules were written
before the corresponding runs: in script headers for experiments 1–3 and in PREREG.md, committed to git before each
run, for H1–H10 and the descriptive analyses E5–E6. Exploratory analyses are labelled as such. Experiments 1–2 ran in
float32 on CPU. From experiment 3 on, donors ran in bfloat16 on Apple MPS and receivers in float32 (on CPU in
experiment 3, on MPS in H1–H10; the exploratory runs of Sections 5.11 and 5.13 on CPU), each configuration after a
stability gate (identical answers to a CPU reference on all 208 test prompts).

# 5 Results

All numbers below are copied from the result files named in each subsection; none is estimated.

## 5.1 Steering directions across families (exploration, no seeds)

Mean-difference directions for sentiment and topic, mapped from Qwen2.5-0.5B layer 12 to SmolLM2-360M layer 16 with a
200-sentence ridge map or anchor coordinates, reached 18–25% of the receiver's own-direction effect for sentiment, but
a *topic* direction sent through the same ridge map moved sentiment by a similar amount with the opposite sign, and
random directions reached up to 3.42 (vs 2.07–2.87 for transfer at α = 2). Topic transfer was inside the random range.
The pre-set criterion (beat wrong-axis and random clearly) was not met (`results/step1/`).

## 5.2 Soft prompts versus answer distillation (3 seeds)

The donor learned the Zorb rule as an 8-token soft prompt (test accuracy 0.889 / 0.957 / 0.899). Mapped into the
receiver with a ridge map or anchor coordinates, the prompt gave 0.221 and 0.252, indistinguishable from the
wrong-skill prompt (0.213 / 0.264), norm-matched random prompts (0.229) and the unmapped, zero-padded prompt (0.288).
Sending the donor's *answers* instead, 512 bytes of text, and training a LoRA (Hu et al., 2021) on the receiver gave
0.942, against 0.974 for the same number of true labels and 0.038 for the wrong-skill donor's answers
(`results/step3/step3_table.md`). Output-level transfer works; parameter-level transfer of the prompt does not.

## 5.3 Switched rank-one weight edits across families (experiment 1, 3 seeds)

Following CRT, we wrote per-category switched edits into the receiver, translated with a Procrustes map fitted on
12,000 matched positions of donor-written text (held-out R² 0.52–0.54, against −1.28 to −1.59 for a 200-sentence ridge
map). At the label-free strength, transfer scored 0.202 vs 0.210 untouched and 0.271 for the wrong-skill edits: **not
met**. Even installing the receiver's *own* skill delta through the same mechanism reached only 0.438, so this
installation route carries only part of the skill (`results/exp1/exp1_table.md`).

## 5.4 Transported organs across families (experiment 2, 3 seeds)

The rank-8 organ after Qwen layer 14 reached 0.966 / 0.971 / 0.971 inside the donor (untouched 0.250). Transported to
receiver layer 22 (held-out R² 0.519), at α = 1 it scored 0.208, against 0.210 untouched, 0.234 wrong-skill, 0.233
random and 0.229 untranslated: **not met**, every difference within ±0.03. No strength in {0.25, …, 4} separated it
from the controls (Figure 2, left).

![**Figure 2.** Accuracy as a function of the strength α of a mid-layer organ, for the transplanted organ, the
wrong-rule organ and random organs. Left: across families (experiment 2). Right: within one family (experiment 3 and
H1, seeds 0–5). No strength separates the transplanted organ from the controls across families; within one family the
organ pulls ahead at α ≥ 1, but see Sections 5.7 and 5.10 for why this mid-layer effect is not reliable.](fig_dose.svg) The same organ type grown in the receiver from 64 of its own labels reached 0.986
(`results/exp2/exp2_table.md`). Both models can host the organ; the translation between them is what fails.

## 5.5 Which side of the organ breaks? (diagnostic, 3 seeds)

We tested the two halves of the organ separately by adding its output at the answer position only (a limited test:
even the donor's own untranslated organ reaches only 0.409 this way). **Read side** (receiver states translated into
the donor, donor organ applied there): a map fitted on ordinary text gave 0.285 = null, but a *task-anchored* map,
fitted without labels on ordinary text plus Zorb prompts of the 224 non-test words, gave 0.404 against the 0.409
reference: the read side can be translated. **Write side** (the donor organ's output translated into the receiver):
0.252–0.258 against wrong-skill 0.237–0.248 and random 0.240–0.243 with both maps, at every strength
(`results/diag/diag_table.md`). The failure is localised to what the organ writes.

## 5.6 The same organ within one family (experiment 3, seeds 0–2)

With SmolLM2-1.7B as donor (organ accuracy in the donor 0.990 / 0.981 / 0.952) and the identical protocol, the
translator fit improved to R² 0.592 and the transported organ scored 0.250 against 0.210 untouched, 0.130 wrong-skill,
0.215 random and 0.194 untranslated. Three of the four comparisons had CIs above zero; transfer − random was +0.035,
95% CI [−0.002, +0.074]: **not met**, by 0.002 (`results/exp3_smollm17/exp3_table.md`).

## 5.7 Pre-registered replication on fresh seeds (H1, seeds 3–5)

Repeating experiment 3 exactly on three new seeds, each with a new rule and new data splits, the transported organ
scored 0.478 against 0.377 untouched, 0.359 wrong-skill, 0.370 random and 0.397 untranslated. All four differences were
above zero (+0.101 [+0.064, +0.138], +0.118 [+0.082, +0.157], +0.108 [+0.073, +0.144], +0.080 [+0.046, +0.115];
one-sided p < 0.001 each), so H1 **passed its pre-registered rule and survives Holm correction**
(`results/NIGHT_RESULTS.md`). The receiver-grown reference reached 0.997.

Two exploratory checks (not pre-registered; `explore_h1.py`) qualify this result substantially.

*Seed-level variation.* The gain came from seeds 4 and 5 (transfer − random +0.262 and +0.129); in seed 3 the organ
*lowered* accuracy (−0.066). The pre-registered bootstrap resamples test words, not training runs. Treating seeds as
the unit, transfer beat random in 5 of the 6 same-family seeds (0–5), exact one-sided sign-flip p = 0.109.

*A rule-independent push.* The answer patterns show that every trained organ, once moved, pushes animal words to the
letter C, whatever rule it was trained on: in seeds 3–5, 77 / 87 / 52% of animal answers were C for the true organ and
96 / 79 / 60% for the wrong-rule organ, against 4–15% for random organs and 10% untouched. In seeds 4 and 5 the true
rule happens to map animals to C, which inflates the headline accuracy; in seed 3 it maps them to B, and the same push
costs accuracy. Random organs cannot control for such a push because they were never trained on the task.

*Rule content beyond the shared push.* Comparing the moved true-rule organ T with the moved wrong-rule organ W on both
rules cancels anything the two trained organs share: DiD = [acc(T, true) − acc(W, true)] + [acc(W, wrong) −
acc(T, wrong)]. DiD was +0.346, +0.048 and +0.111 in seeds 3–5 (mean +0.168, word-bootstrap 95% CI [+0.107, +0.224]),
i.e. each organ carries some of *its own* rule into the receiver. With three seeds the smallest attainable seed-level
p is 0.125, so we pre-registered a new test on six fresh seeds (H5, Section 5.10) before running it. That test failed (Section 5.10): the mid-layer effect does not hold up across seeds.

*Label-free dose (H2).* Setting each moved organ's strength so that its relative output size in the receiver matches
the donor's (computed on unlabelled pool prompts) gave α* = 3.2–4.1 for the true organ, 2.8–3.5 for the wrong-rule
organ, 1.35–1.58 for random organs and 11–18 for the untranslated copy. At α*, transfer scored 0.438 against 0.351
(wrong-skill), 0.362 (random), 0.258 (no translation) and 0.377 (untouched); all four CIs were above zero (H2
**passed**, p = 0.012). H2 uses the same mid-layer organs as H1, so the same caveat about the rule-independent push
applies.

## 5.8 Transplanting at the output interface (H3, same family, seeds 3–5)

Motivated by the diagnostic, H3 places the organ after the **last** decoder layer of both models, where its output
passes only through the final norm and the language-model head, and translates its two sides separately: the read
side with the task-anchored map (no labels), the write side with a least-squares map between the two models'
(norm-scaled) unembedding matrices over their shared vocabulary (49,149 tokens; the map explains 27% of the variance of
the donor's unembedding). The organ again worked inside the donor at this layer (0.966 / 0.962 / 0.957).

| arm (α = 1, mean of seeds 3–5) | accuracy on the true rule | accuracy on the wrong rule | ordinary-text damage (nats/token) |
|---|---|---|---|
| receiver untouched | 0.377 | – | – |
| **transplanted organ** | **0.989** | 0.003 | +0.005 to +0.032 |
| transplanted wrong-rule organ | 0.011 | **0.981** | +0.016 to +0.040 |
| random organs (mean of 5) | 0.372 | – | +0.005 to +0.013 (draw #0) |
| donor matrix, no translation | 0.362 | – | +0.004 to +0.008 |
| ablation: plain read + vocabulary write | 0.921 | – | – |
| ablation: task read + Procrustes write | 0.987 | – | – |
| reference: organ grown in the receiver from 64 labels | 0.995 | – | +0.13 to +0.19 |

The transplanted organ beat every control by more than 0.6 (all four CIs above +0.57; H3 **passed**, p < 0.001,
`results/vocab_smollm17/table.md`). The wrong-rule organ installs *its own* rule almost perfectly (0.98 on the wrong
rule), so the receiver gains rule content, not a generic push. The organ is robust to its strength (0.90–0.995 for
α from 0.25 to 4; the label-free α* = 1.09–1.35 gave 0.990) and damages ordinary text less than an organ the receiver
grows itself. The ablations locate the cause: once the organ sits at the output interface, even the plain Procrustes
write map works (0.987); a task-anchored read map adds a few points over a plain one (0.989 vs 0.921). Within one
family the decisive factor is therefore *where* the organ is transplanted, not the vocabulary write map.

## 5.9 Across families at the output interface (H4, Qwen2.5-0.5B → SmolLM2-360M, seeds 3–5)

The same method across families, with the shared vocabulary defined as the 39,234 token strings present in both
byte-level BPE vocabularies (the write map explains 40% of the variance of Qwen's unembedding on them). The organ
worked in the Qwen donor at its last layer (0.981 / 0.976 / 0.957).

| arm (mean of seeds 3–5) | true rule, α = 1 | wrong rule, α = 1 | damage, α = 1 | true rule, label-free α* | damage, α* |
|---|---|---|---|---|---|
| receiver untouched | 0.377 | – | – | 0.377 | – |
| **transplanted organ** | **0.958** | 0.029 | +0.05 to +0.09 | **0.963** (α* 0.67–0.73) | +0.017 to +0.045 |
| transplanted wrong-rule organ | 0.043 | **0.948** | +0.05 to +0.08 | 0.046 | – |
| random organs (mean of 5) | 0.336 | – | – | 0.303 | – |
| donor matrix, no translation | 0.359 | – | – | 0.306 | – |
| ablation: plain read + vocabulary write | 0.764 | – | – | 0.761 | – |
| ablation: task read + Procrustes write | 0.963 | – | – | 0.963 | – |
| reference: receiver-grown organ, 64 labels | 0.995 | – | – | – | – |

All four comparisons were far above zero (+0.58 to +0.92; H4 **passed**, p < 0.001,
`results/vocab_qwen/table.md`). Across families the organ is more sensitive to strength than within one family:
damage on ordinary text rises to +0.4–0.6 nats/token at α = 2 and +2.0–3.2 at α = 4, while accuracy stays above 0.90.
The label-free dose rule (α* ≈ 0.7) gives the best accuracy with the least damage. As within one family, the
vocabulary write map is not what makes this work (Procrustes write 0.963); the read map matters more (0.764 with a map
fitted on ordinary text only, 0.958 with the task-anchored map). The task-anchored map uses 224 *unlabelled* prompts
built from words of the four categories; the ordinary-text-only map, which uses no task data at all, still transfers
most of the skill (0.764 vs 0.34–0.38 for the controls).

## 5.10 Confirmation on six fresh seeds (H5–H7, seeds 6–11)

Because three seeds cannot give a seed-level p below 0.125, we pre-registered a second family of tests on six new
seeds (new rules and splits) after seeing H1–H4, with seed-level exact sign-flip tests (smallest attainable p = 1/64)
and Holm correction across the family (`results/FAMILY2_RESULTS.md`).

| seeds 6–11 | untouched | **transplant** | wrong-rule organ | random (5) | no translation | seeds transfer > random | seeds DiD > 0 |
|---|---|---|---|---|---|---|---|
| H6, same family, last layer | 0.216 | **0.983** (0.942–1.000) | 0.004 | 0.216 | 0.191 | 6/6 | 6/6 |
| H7, cross family, last layer | 0.216 | **0.933** (0.846–0.981) | 0.006 | 0.198 | 0.240 | 6/6 | 6/6 |

![**Figure 1.** Receiver accuracy on the 208 held-out test words (mean over seeds) for every transfer setting. Mid-layer
organs (left three groups) do not reliably beat the controls; organs placed after the last decoder layer (right four
groups) reach the level of an organ grown in the receiver from its own labels, within and across model families. Bars:
untouched receiver, transplanted organ, transplanted wrong-rule organ, random organs (mean of 5), donor matrix without
translation, organ grown in the receiver from 64 labels (not run in the six-seed confirmations). Dashed line: chance.](fig_main.svg)

Both pass every component of their rule (all four word-level CIs above +0.69; both sign-flip p = 0.0156) and are
confirmed under Holm (thresholds 0.0167 and 0.025). The difference-in-differences is close to its maximum of 2
(+1.94 and +1.84): the moved true-rule organ answers by the true rule and the moved wrong-rule organ by the wrong rule.

**H5, the mid-layer organ on the same six seeds, was not met.** Its pre-registered test (the difference-in-differences
between true- and wrong-rule organs, seed-level) gave +0.143 on average, word-bootstrap CI [+0.095, +0.191], but was
positive in only 4 of 6 seeds (sign-flip p = 0.125); transfer beat random organs in 4 of 6 seeds (0.245 vs 0.222).
The mid-layer replication of H1 therefore did not generalise to new seeds.

Pooling all same-protocol seeds (exploratory, `explore_midlayer.py`) makes the contrast between the two placements
explicit:

| placement (seeds pooled) | transfer − random, mean (sd over seeds) | seeds positive | exact sign-flip p |
|---|---|---|---|
| mid layer, same family (12 seeds: 0–11) | +0.047 (0.110) | 9/12 | 0.082 |
| last layer, same family (9 seeds: 3–11) | +0.717 (0.101) | 9/9 | 0.002 |
| last layer, cross family (9 seeds: 3–11) | +0.697 (0.102) | 9/9 | 0.002 |

## 5.11 A second, spelling-based skill (H8; untestable as pre-registered, plus exploration)

To test generality we pre-registered a second skill whose answer depends on a word's *spelling*: "Glim" classes are
the range of a word's first letter (A–C, D–K, L–P, Q–Z), mapped to letters by each seed's rule (192 test words), moved
across families with the H4 method. The donor precondition failed: a rank-8 organ after Qwen's last layer reached only
0.500 / 0.531 (layers 23 / 22, seed 3) against the 0.60 threshold, so **H8 is untestable** as pre-registered.

*Exploration (not pre-registered; `results/vocab_qwen_glim_explore/table.md`).* With the precondition disabled, the
partially trained donor organs (0.500 / 0.505 / 0.526 in the donor) were moved anyway. The receiver rose from 0.233 to
0.307, while the wrong-rule organ (0.222), random organs (0.241) and the untranslated matrix (0.245) did not; all four
differences had 95% CIs above zero (+0.063 to +0.085). The transplant therefore carried roughly 30% of the donor's
own gain over chance (+0.07 of +0.26). We read this as a hint that output-interface transplants are not specific to
the category rule, with the caveat that the donor itself could not represent the spelling rule well at that layer.

## 5.12 Is the transplant cheaper than teaching the receiver? (E5, descriptive, seeds 3–5)

We grew the same organ directly in the receiver from N of its own labels (`results/label_curve.md`):

| organ position | untouched | transplant (no receiver labels) | N = 4 | 8 | 16 | 32 | 64 | labels the transplant is worth |
|---|---|---|---|---|---|---|---|---|
| mid layer (receiver layer 19; H1) | 0.377 | 0.478 | 0.484 | 0.676 | 0.939 | 0.986 | 0.997 | ≈ 4 |
| last layer (receiver layer 31; H3) | 0.377 | 0.989 | 0.647 | 0.830 | 0.966 | 0.994 | 0.995 | 16–32 |

The output-interface transplant gives the receiver what it would otherwise need 16–32 of its own labelled examples
for, with no gradient step on the receiver. The donor, however, needed 64 labelled examples to grow the organ. In
labels alone the transplant is therefore cheaper only when the donor already holds the organ, or when one organ is
reused by several receivers; for a single receiver and a skill this easy, teaching the receiver directly is as cheap.


## 5.13 How close to the output must the organ sit? (E6, exploratory, cross family, seed 3)

We repeated the H4 method with the organ after Qwen layers 14, 17, 20 and 22 (receiver layer at the same relative
depth), on seed 3 only, CPU float32; layer 23 is H4's seed 3 (`results/vocab_qwen_sweep*/table.md`,
`results/vocab_qwen/receiver_seed3.json`). The donor organ worked at every depth (0.93–0.995 inside the donor).

| donor → receiver layer | untouched | transfer | wrong-rule | random (5) | no translation | plain read + vocab write | task read + Procrustes write |
|---|---|---|---|---|---|---|---|
| 14 → 19 | 0.356 | 0.139 | 0.101 | 0.295 | 0.288 | 0.356 | 0.365 |
| 17 → 23 | 0.356 | 0.240 | 0.250 | 0.308 | 0.317 | 0.303 | 0.226 |
| 20 → 27 | 0.356 | 0.250 | 0.250 | 0.277 | 0.298 | 0.240 | 0.250 |
| 22 → 30 | 0.356 | 0.322 | 0.188 | 0.288 | 0.279 | 0.736 | 0.587 |
| **23 → 31 (last; H4)** | 0.356 | **0.909** | 0.000 | 0.288 | 0.308 | 0.981 | 0.918 |

The transfer is confined to the very end of the network. Up to layer 20 no variant beat the untouched receiver by more than 0.01; one
layer before the last, two partial variants did (0.59–0.74) but the full method did not; only after the last layer did
every variant work. With a single seed this is descriptive, but it agrees with the diagnostic of Section 5.5: whatever
the organ writes must reach the unembedding without passing through further model-specific layers.

## 5.14 Moving facts the receiver cannot infer (H9, H10, seeds 12–17)

The Zorb rule maps a feature the receiver already computes onto letters, so a successful transplant could in
principle be little more than a re-labelling of existing knowledge. To test whether the method can carry
*information the receiver does not have*, we pre-registered a knowledge task (H9 same family, H10 cross family;
`KNOWLEDGE_DESIGN.md`, PREREG.md, committed before any receiver run). Each of the 208 test words gets its own random
letter, balanced so that every letter occurs 13 times within each category. Any constant answer and any answer
computed from the category therefore scores exactly 0.25. The wrong-facts control uses letter + 1 (mod 4) for every
word. A rank-8 organ after the donor's last layer memorises all 208 facts (800 steps, fixed from a donor-only pilot
on a separate seed before any receiver run; the pilot rule had not foreseen Qwen landing between 0.60 and 0.95, and
this deviation is logged). The organ is then moved with the H4/H7 method (Section 5.9) and tested on the same 208
words with the training prompt. The success rule, controls and statistics are those of H6/H7. H9 and H10 form their
own Holm family.

| seeds 12–17 | donor (own organ) | untouched | **transplant** | wrong-facts organ | random (5) | no translation | receiver-grown (208 labels) | seeds transfer > random | seeds DiD > 0 |
|---|---|---|---|---|---|---|---|---|---|
| H9, same family | 1.000 | 0.246 | **0.395** (0.351–0.447) | 0.191 | 0.250 | 0.253 | 0.924 | 6/6 | 6/6 |
| H10, cross family | 0.78–0.93 | 0.246 | **0.353** (0.298–0.389) | 0.216 | 0.247 | 0.249 | 0.925 | 6/6 | 6/6 |

Both hypotheses pass every component of their rule and are confirmed under Holm (both p = 0.0156; thresholds 0.025
and 0.05; `results/KNOWLEDGE_RESULTS.md`). The word-bootstrap 95% CIs of transplant minus control are +0.106 to +0.244
(same family) and +0.071 to +0.174 (cross family) across the four controls. The wrong-facts organ pushes the receiver
*below* chance (0.191, 0.216), so the transplant carries the specific word–letter pairs rather than a generic push.
Three descriptive measures, registered without pass/fail rules:

- **Bridge identity (D0, label-free).** For 87.0% (same family) and 77.4% (cross family) of the 208 test words, the
  receiver's translated last-layer state is nearer to the donor's state for the same word than to any other word's
  (top-5: 97.6%, 93.8%; chance 0.5%). The read map therefore preserves word identity, not only category.
- **Paraphrase (D1).** Asked in a different wording, the transplant gives 0.304 / 0.303 against 0.251 untouched, and
  the receiver-grown organ gives 0.456 / 0.450. The donor itself recalls only 0.25–0.49 under the paraphrase: the
  facts are largely bound to the training prompt, in every model.
- **Damage (D2).** The transplant raises the loss on held-out ordinary text by 0.047–0.073 (same family) and
  0.101–0.207 (cross family) nats per token. The organ grown in the receiver costs 0.88–1.98.

The transfer is real but partial. It closes about 22% (same family) and 16% (cross family) of the gap between the
untouched receiver and an organ grown in the receiver from the 208 labels, whereas the rule transplant of H6/H7
closed almost all of it. These facts were taught to the donor for this test rather than acquired in pre-training.

# 6 Discussion

**Where the organ sits decides whether it can be moved.** The same organ design, trained the same way, failed to
transfer across families when placed after a middle layer and succeeded when placed after the last layer (Figure 1). A depth sweep (Section 5.13) shows how sharp this is: even one layer before the last, the full method
failed.
The diagnostic of Section 5.5 suggests why. What an organ reads can be translated by a linear map fitted on unlabelled
task prompts, but what a mid-layer organ writes is processed further by model-specific downstream layers, and a linear
map between the two residual streams does not preserve the directions those layers react to. After the last layer
the organ's output meets only the final norm and the unembedding, and both models' unembeddings index (largely) the
same tokens. Our ablations show that, once the organ sits there, an ordinary Procrustes write map works as well as the
vocabulary-anchored one (0.987 and 0.963 versus 0.989 and 0.958). The read map matters more: a map fitted on ordinary
text alone transfers most of the skill across families (0.764), while one anchored on unlabelled task prompts
transfers nearly all of it (0.958).

**What exactly moves.** The Zorb skill is a mapping from a feature both models already compute, a word's category, to
an answer letter. The transplanted organ supplies that mapping; it does not create the feature. The knowledge test
(Section 5.14) removes the shortcut: each word's letter is arbitrary, so the receiver can only answer above chance if
the organ carries word-specific information. It does, within and across families, but only about one fifth of it
arrives. The read map preserves word identity well (77–87% nearest-neighbour identity), yet most of the stored
facts are lost. We did not test where they are lost. One possibility is that telling 208 individual words apart needs
a more exact translation of the organ's input than telling four categories apart. Our attempt at a second skill that depends on spelling did not get that far, since the donor
itself could not hold the spelling rule in a last-layer organ (0.50 against the 0.60 precondition). Whether
output-interface transplants extend to skills that need intermediate computation, multi-token answers or knowledge
acquired in pre-training is open.

**Controls that matter.** Norm-matched random organs were not enough to detect the artifact we found in H1: every
*trained* organ, whatever rule it encoded, pushed animal words towards one letter after transport, while random organs
did not. A wrong-rule organ, moved the same way, together with the difference-in-differences between the two organs, is the control that
separates rule content from such a shared push; we recommend it for transfer studies generally.

**Is it cheaper than teaching the receiver?** Not for one receiver and an easy skill. The receiver reaches 0.966 from
16 and 0.994 from 32 of its own labels, the donor needed 64 to grow the organ, and Section 5.2 shows that simply
sending the donor's answers also works. The transplant's advantage is different: it needs no labels, no gradient steps
and no task-specific training run on the receiver, so an organ that already exists can be installed into several
receivers, including receivers from another model family, at the cost of a linear map fitted on unlabelled text.

**Relation to the original goal.** The motivating question was whether a domain such as security could be cut out of a
large multi-domain model and pasted into a smaller one. Our results support a much narrower statement: a
compact, separately grown organ that maps features the receiver already has onto output tokens can be pasted across
model families without training the receiver, if it is placed at the output interface. Arbitrary facts held in such
an organ also move, but only in part, and they stay bound to the wording they were learned with. These results do not
show that knowledge a model acquired in pre-training can be moved this way. The literature suggests that such subject
knowledge is not stored in separable units, whereas our facts were placed in a separable organ by construction.

# 7 Limitations

- **One working skill type.** The positive results concern a category-to-letter rule with single-token answers. A second,
  spelling-based skill could not be held by the donor at the output interface (H8 untestable); the exploratory
  transfer of its partial organ is suggestive only. Skills that need multi-step computation or multi-token answers
  are untested.
- **Knowledge transfer is partial and synthetic.** The rule transplant maps features the receiver already represents
  (word category) onto answer tokens. The knowledge test (H9/H10) shows that word-specific facts also move, but
  only about 16–22% of the attainable gain arrives. The facts were memorised by the donor's organ for this test, not
  acquired in pre-training, and they barely survive a paraphrase in either model.
- **Small models, one receiver.** 0.36–1.7B parameters, a single receiver (SmolLM2-360M) and two donors, on one laptop.
- **Unlabelled in-domain data for the read map.** The best read map uses 224 unlabelled prompts built from words of the
  task's categories. A map fitted on ordinary text alone transfers less (0.764 vs 0.958 across families).
- **Seeds.** Pre-registered tests used 3 (H1–H4) or 6 (H5–H7, H9–H10) seeds. The last-layer rule result is consistent
  across all 18 of its seeds and the knowledge result across all 12; the mid-layer results vary strongly between seeds.
- **Tested on the training prompt.** In the knowledge test the organ is trained and tested on the same 208 words,
  because the task is memorisation; generalisation is measured only through the paraphrase prompt (descriptive).
- **Closed-form maps only.** Trained translators (e.g. MATCHA or adapter interfaces) were not compared.
- **Numerical settings.** bfloat16 donors and MPS receivers, after stability gates; deviations are logged in PREREG.md.

# 8 Reproducibility

All scripts, logs, pre-registration and result tables are kept in the project's git repository (to be released with
this preprint) (git history shows that PREREG.md
was committed before the corresponding runs). Each experiment is one script with fixed seeds; README.md lists the exact
commands.

# References

- Bansal, Y., Nakkiran, P., Barak, B. (2021). Revisiting Model Stitching to Compare Neural Representations. NeurIPS. arXiv:2106.07682.
- Decodable But Not Detachable: Training Data Granularity Determines Parametric Modularity in Large Language Models (2026). arXiv:2608.10214.
- Jin, S., Zhou, K., Li, W., Wang, P., Huang, B. (2026). Ability Transfer and Recovery via Modularized Parameters Localization (ACT). arXiv:2601.09398.
- Zhong, M., An, C., Chen, W., Han, J., He, P. (2024). Seeking Neural Nuggets: Knowledge Transfer in Large Language Models from a Parametric Perspective. ICLR. arXiv:2310.11451.
- Galliamov, K., Choenni, R., Titov, I. (2026). Knowledge Offloading: Decomposing LLMs into Sparse Backbones and Memory Modules (KOFF). arXiv:2605.29075.
- Moschella, L. et al. (2023). Relative representations enable zero-shot latent space communication. ICLR. arXiv:2209.15430.
- Oozeer, N. F., Nathawani, D., Prakash, N., Lan, M., Harrasse, A., Abdullah, A. (2025). Activation Space Interventions Can Be Transferred Between Large Language Models. ICML. arXiv:2503.04429.
- Sudakov, A., Bar-Shalom, G., Frasca, F., Maron, H. (2026). Learning Cross-Model Activation Alignments with Explicit Many-to-Many Layer Maps (MATCHA). arXiv:2610.09058.
- One Adapter Pair per Model: A Universal Activation Interface for Language Models (2026). arXiv:2608.09521.
- Cross-model Refusal Transfer, CRT (2026). arXiv:2612.11053.
- Rinaldi, F., Panariello, A., Salici, G., Porrello, A., Calderara, S. (2026). Transporting Task Vectors across Different Architectures without Training (Theseus). ICML. arXiv:2602.12952.
- Cui, C., Yang, B., Shen, F., Chen, Y., Zheng, J., Wang, X., Zhang, A., Chua, T.-S. (2026). Transport and Merge: Cross-Architecture Merging for Large Language Models. ICML. arXiv:2602.05495.
- Tan, Y., He, S., Liu, K., Zhao, J. (2025). Neural Incompatibility: The Unbridgeable Gap of Cross-Scale Parametric Knowledge Transfer in Large Language Models (LaTen). ACL. arXiv:2505.14436.
- Gu, J., Aleti, A., Chen, C., Zhang, H. (2025). Beyond Neural Incompatibility: Easing Cross-Scale Knowledge Transfer in Large Language Models through Latent Semantic Alignment (SemAlign). arXiv:2510.24208.
- Zhai, W., Liu, X., Li, Z., Fan, Y., Qian, R., Huang, Q., Liu, L., Dou, D. (2026). PORT: Plug-In Capability Transfer Across Model Families. arXiv:2612.32946.
- Auditing Current-Vector Selectivity in Cross-Model Residual Transfer (2026). arXiv:2611.38621.
- Hinton, G., Vinyals, O., Dean, J. (2015). Distilling the Knowledge in a Neural Network. arXiv:1503.02531.
- Hu, E. et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685.
- Schönemann, P. H. (1966). A generalized solution of the orthogonal Procrustes problem. Psychometrika 31(1).
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics 6(2).
- Lenc, K., Vedaldi, A. (2015). Understanding image representations by measuring their equivariance and equivalence. CVPR. arXiv:1411.5908.

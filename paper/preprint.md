---
title: "Can a Skill Be Transplanted Between Language Models Without Training the Receiver? Pre-registered Tests Within and Across Model Families"
author: "Tej Gokani"
date: "Draft, December 2026"
---

# Abstract

We ask whether a narrowly defined skill learned by one language model can be moved into a different model as a compact
block of numbers ("an organ"), with no gradient step on the receiver, and whether this is cheaper than teaching the
receiver directly. The skill is a made-up rule that maps a word's semantic category to one of four letters, so neither
model knows it in advance and success cannot come from prior knowledge. We grow a rank-8 residual adapter in a donor
(it reaches 95–100% accuracy inside the donor) and transport it in closed form into SmolLM2-360M, comparing it with
four controls fixed in advance: no organ, an organ trained on a wrong rule, norm-matched random organs, and the
untranslated donor matrix. Across families (Qwen2.5-0.5B → SmolLM2-360M), every training-free method we tried, steering
vectors, soft prompts, switched weight edits and transported organs, was indistinguishable from the controls.
Within one family (SmolLM2-1.7B → SmolLM2-360M) the transported organ moved the receiver slightly towards the rule
(0.250 vs 0.215 for random organs on three seeds), but missed the pre-registered criterion by 0.002 at the lower 95%
bound. RESULTS_ABSTRACT_PLACEHOLDER
A diagnostic shows why: the part of the organ that reads the input can be translated with a task-anchored map, but
the part that writes the answer does not survive translation. In contrast, sending a few hundred bytes of the donor's
answers and training the receiver briefly transfers the skill almost perfectly, and the receiver can also learn the
rule from about 64 of its own labels. We report every arm, including all negative results, and release the code.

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
   four controls that separate *skill content* from *generic perturbation*.
2. Negative results across model families for four training-free transfer mechanisms (Sections 5.1–5.3).
3. A read-side / write-side diagnostic that localises the failure to the organ's output (Section 5.4).
4. A same-family comparison, a pre-registered replication on fresh seeds, a label-free dose rule and a
   vocabulary-anchored write-side translator (Sections 5.5–5.8).
5. A cost comparison against simply teaching the receiver (Section 5.9).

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
Neither model knows the rule: untouched accuracy is 0.13–0.30 for the receiver (it prefers A or B) and 0.25 for the
donors.

# 4 Method

**Growing the organ.** In the donor we train a rank-8 residual adapter after one decoder layer,
h ← h + α (h W), W = AᵀBᵀ, on the 64 donor items for 200 steps, with all donor weights frozen and a penalty that keeps
the organ's output small on ordinary text. A donor precondition (organ accuracy ≥ 0.60 inside the donor) is checked
before any transfer.

**Transporting it.** With an affine map between the donor and receiver residual spaces, the organ is moved in closed
form. For the Procrustes map y ≈ s (x − μ_d) R + μ_r, the THESEUS-style transported organ is
W_r = Rᵀ W R and c = s μ_d W R − μ_r Rᵀ W R (Sections 5.5–5.6). The vocabulary-anchored variant (Section 5.8) uses a
separate read map P (receiver → donor, from a task-anchored Procrustes fit without labels) and write map Q
(donor → receiver, a least-squares fit between the two models' unembedding matrices over shared tokens):
W_r = P W Q, c = (μ_d − μ_r P) W Q.

**Controls (identical treatment).** (i) untouched receiver; (ii) wrong-skill organ: grown on the deranged rule and
moved with the same map; (iii) random organs: five rank-8 matrices with the true organ's Frobenius norm, moved with the
same map, averaged; (iv) no translation: the donor matrix truncated or zero-padded into the receiver. Reference: an
organ of the same form grown directly in the receiver from its own labels.

**Statistics.** Paired bootstrap over the 208 test words (2000 resamples), each seed resampled with its own indices and
seed means averaged. A transfer counts as successful only if it beats all four controls with 95% CIs above zero
(intersection–union). For the overnight hypotheses H1–H4 we apply Holm–Bonferroni across hypotheses. All rules were
written before the corresponding runs (script headers for experiments 1–3; PREREG.md, committed to git before the runs,
for H1–H4 and E5).

# 5 Results

RESULTS_SECTIONS_PLACEHOLDER

# 6 Discussion

DISCUSSION_PLACEHOLDER

# 7 Limitations

- **One synthetic skill.** The Zorb rule is a category-to-letter lookup with single-token answers. It was chosen
  because it is provably absent in both models, not because it resembles domain knowledge such as security.
- **Small models.** 0.36–1.7B parameters, run on one laptop (CPU and Apple MPS). Larger models may carry more
  linearly shared structure, or less.
- **Three seeds per confirmatory test.** Bootstrap intervals resample test words; variation between training runs is
  captured only through the seeds.
- **Closed-form maps only.** We did not train a translator per model pair (e.g. MATCHA or adapter-based interfaces),
  which recent work suggests would translate better; such a translator would also cost data and compute that our cost
  comparison would have to count.
- **Numerical settings.** The 1.7B donor was run in bfloat16 on MPS, and some receivers on MPS, after a stability
  gate (identical answers on all 208 test prompts versus the CPU reference).

# 8 Reproducibility

All scripts, logs, pre-registration and result tables are in the project repository (git history shows that PREREG.md
was committed before the corresponding runs). Each experiment is one script with fixed seeds; README.md lists the exact
commands.

# References

- Bansal, Y., Nakkiran, P., Barak, B. (2021). Revisiting Model Stitching to Compare Neural Representations. NeurIPS. arXiv:2106.07682.
- Decodable But Not Detachable (2026). arXiv:2608.10214.
- ACT: Ability Transfer and Recovery via Modularized Parameters Localization (2026). arXiv:2601.09398.
- Seeking Neural Nuggets (2024). ICLR. arXiv:2310.11451.
- Knowledge Offloading, KOFF (2026). arXiv:2605.29075.
- Moschella, L. et al. (2023). Relative representations enable zero-shot latent space communication. ICLR. arXiv:2209.15430.
- Oozeer, N. et al. (2025). Activation Space Interventions Can Be Transferred Between Large Language Models. ICML. arXiv:2503.04429.
- MATCHA: Learning Cross-Model Activation Alignments with Many-to-Many Layer Maps (2026). arXiv:2610.09058.
- One Adapter Pair per Model: A Universal Activation Interface (2026). arXiv:2608.09521.
- Cross-model Refusal Transfer, CRT (2026). arXiv:2612.11053.
- THESEUS: Transporting Task Vectors across Different Architectures without Training (2026). ICML. arXiv:2602.12952.
- Transport and Merge (2026). arXiv:2602.05495.
- Neural Incompatibility, LaTen (2025). ACL. arXiv:2505.14436.
- Beyond Neural Incompatibility, SemAlign (2025). arXiv:2510.24208.
- PORT: Plug-In Capability Transfer Across Model Families (2026). arXiv:2612.32946.
- Auditing Current-Vector Selectivity in Cross-Model Residual Transfer (2026). arXiv:2611.38621.
- Hinton, G., Vinyals, O., Dean, J. (2015). Distilling the Knowledge in a Neural Network. arXiv:1503.02531.
- Hu, E. et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685.
- Schönemann, P. H. (1966). A generalized solution of the orthogonal Procrustes problem. Psychometrika 31(1).
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics 6(2).
- Lenc, K., Vedaldi, A. (2015). Understanding image representations by measuring their equivariance and equivalence. CVPR. arXiv:1411.5908.

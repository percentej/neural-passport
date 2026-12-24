# Partial brain transplant between AIs: what exists, and what we can combine

**Goal (your words, shortened):** a big AI knows many subjects. Take out only one part, for example
"defense and security". The part should be a chunk of numbers, not text. Put it into a smaller,
different AI so that the smaller one behaves like the big one on security tasks.

Every method below was checked against the paper itself (read 2026-12-22). Numbers are the
papers' own; links are at the end. Where something is my reasoning, not a paper's result, it says
so.

---

## Part 1: The building blocks that already exist

Think of a transplant as four jobs: **find** the part, **translate** it (the two brains are wired
differently), **install** it, and **check** honestly that it worked.

### Job 1: Finding the part

| Method | What it does, in plain words | Key fact | Catch |
|---|---|---|---|
| **"Decodable but not detachable"** (2026) | Looks for neurons that belong to only one subject | **Subjects (biology, law, physics…) have no dedicated neurons:** 0 out of 939,008 were more than 60% specific to a subject. But **languages and code do** (0.65–1.14% of neurons each). Turning off the "code" neurons cut maths accuracy by 16–24 points | **Big warning for us:** "security knowledge" may not exist as a separate organ in a normal model. The AI can *tell* a security question apart (over 85%), but the knowledge is smeared across shared neurons |
| **ACT** (2026) | Compares a specialist model with a general one, and finds the channels whose activity differs most | An ability lives in **under 5% of channels**. Moving only those (4.73% of the parameters) brought back a lost skill without breaking others | Only works when both models come from **the same base model** |
| **Seeking Neural Nuggets** (ICLR 2024) | Finds the weights most important for a task, using about 32 examples | Knowledge sits in **blocks of connections**, mostly in the "memory" layers (FFN), not in single neurons | Same family only (Llama 13B→7B). Later work found it unstable |
| **Knowledge Offloading, KOFF** (2026) | *Reorganises* a model during training so that domain knowledge moves into swappable modules | Can remove about 12% of a model and keep the knowledge in removable "cartridges" (MMLU stays at 0.52 vs 0.56; without the cartridges it falls to 0.25) | You have to *train* the organ into a separate place first |

**Lesson:** for a subject like security, the "organ" probably doesn't exist naturally. Either
**grow it on purpose** (KOFF's idea), or define it as **"what changed when the model learned
security"** (ACT's idea).

### Job 2: Translating between two different brains

| Method | What it does | Key fact | Catch |
|---|---|---|---|
| **Relative representations** (ICLR 2023) | Describes every thought by how similar it is to a fixed set of "anchor" examples | This is **exactly the anchor method we used in Step 1** | Our version used only 200 anchors |
| **Orthogonal / ridge maps**, as used in CRT (2026) | A rotation that lines up one model's thoughts with the other's | Built from **1,900** ordinary prompts, it explained about 58% of the target's thoughts (R² 0.578). With **10× fewer anchors (200)**, it fell to 0.433, and the transfer lost 26 points | **We used 200 sentences. This is the most likely reason Step 1 failed** |
| **Autoencoder maps** (ICML 2025) | A small learned translator network between two models | Worked better than a straight-line map. Moved backdoor-removal and refusal behaviors, and worked better when the **tokenizers were similar** (Qwen→Llama good, Gemma→Llama worse) | Moving actual *knowledge* from one layer reached only **6.34%** success |
| **MATCHA** (2026) | Learns which layers of model A correspond to which layers of model B, many-to-many | Tested on 42 model pairs (1B–8B). A layer of one model usually matches a *band* of layers in the other | Needs training per pair |
| **Universal Activation Bus** (2026) | A shared "socket": every model gets its own small plug, all into one common space | **Includes SmolLM2 and Qwen.** Signals from one model, passed through the socket, could be read by another model's upper layers, which then predicted the same next word as that model 72–88% of the time. A new model plugs in with only about 10,000 examples | Trained on about 1.4 million text positions; only works for "compatible" models (it screens them first) |

### Job 3: Installing the part

| Method | What it does | Key fact | Catch |
|---|---|---|---|
| **CRT, Cross-model Refusal Transfer** (Dec 2026) | Takes one behavior (refusing harmful requests) from an aligned model, translates it, **strips out the subject part**, and writes it permanently into the receiver's weights as a **switch that turns on only for harmful prompts** | **No training at all, across different model families** (Llama→Yi, Qwen→Mistral and others). Safe-refusal rate rose from 4–19% to 73–85%, and general ability stayed the same (±0.4%). A constant push with no switch **wrecked the model**: maths fell below 1.2% | One simple behavior, not a body of knowledge. Tested on 7–9B models |
| **THESEUS** (ICML 2026) | Moves a "task vector" (the weight change from learning a task) into a model of a different width, with **no training** | Matches *what the change does* rather than the raw numbers, using a rotation. Worked on vision models and T5 | Tested on width changes; depth handled roughly. Not tested on Qwen→SmolLM-type pairs |
| **Transport & Merge** (2026) | Works out which neurons in the big model correspond to which in the small one, from about 2,000 examples, then merges weights | Big Llama/Qwen models → 1B models; Thai maths 0.50→0.72 before the final light tuning | Ends with light fine-tuning |
| **LaTen** (ACL 2025) | Locates knowledge neurons, aligns them with a small learned network, then injects them | Names the core problem **"neural incompatibility"**: unaligned injection "acts as poison", sometimes dropping accuracy to near zero. The attention parts are the least compatible | Modest gains (maths 16.07→20.47), same family |
| **SemAlign** (2025) | Uses the model's own vocabulary as anchors to translate *thoughts*, then trains the student towards them | MMLU 44.2→50.3, with the teacher at 52.9 | Needs training; same family |
| **PORT** (Dec 2026) | Packages a skill as a small 0.5B **plug-in model that runs alongside** any target and blends its word predictions | Works across *any* family, including different vocabularies. Biomedical skill moved to 12 different models | It's an **attached helper**, not a pasted part, and makes the model 1.1–6.4× slower |

### Job 4: Checking honestly

| Method | Key fact |
|---|---|
| **Matched-donor audit** (2026) | A transferred vector can change the answer just by being *a push in a direction*, not by carrying real content. Their test: swap in an equally strong vector **from a different example** that points to the same answer. In one case, a +1.98 effect over "nothing" was **≈0** against that swap |

Our earlier Step 3 used a "wrong skill" and a random control for this reason. This paper gives a
stricter version.

---

## Part 2: Why our earlier transplant attempts failed

Our failure fits the pattern in these papers. These are my diagnoses, not proven yet for our
models:

1. **The translator had too little data.** We built it from 200 sentences for an 896-number
   thought. CRT shows that 200 anchors clearly break the transfer; the Bus paper uses millions of
   positions.
2. **One layer, one direction.** Skills use many layers (MATCHA, the Oozeer paper). We moved a
   single vector at a single layer.
3. **A constant push, with no switch.** We added the direction on every word. CRT shows that this
   is exactly what wrecks a model, and that a switch which fires only on relevant inputs fixes it.
4. **Topic mixed with behavior.** A "sentiment" or "security" direction contains both *what the
   text is about* and *what the model does with it*. CRT removes the first part (topic
   orthogonalization).
5. **We moved the part at the input layer** (the soft prompt), the hardest place to translate:
   our map reached only R² 0.58 there.

---

## Part 3: New combinations

Each recipe joins existing pieces in a way none of these papers did. ★ marks the part we add
ourselves.

### Recipe A: "Grow the organ, then transplant it"
KOFF + ACT + THESEUS + Universal Bus

1. **Grow:** teach the donor security in a *removable* add-on (a LoRA). That add-on **is** the
   "security part" as numbers, which solves the "no natural organ" problem.
2. **Trim:** keep only the channels where the add-on actually changes the donor's thinking on
   security inputs (ACT's test), so the organ is small and specific.
3. **Translate:** build a proper translator between donor and receiver (Bus-style socket or
   orthogonal map) from **thousands** of ordinary texts, with no security text.
4. **Install:** move the trimmed change into the receiver by matching *what it does* (THESEUS),
   not the raw numbers.

**Why it's new:** THESEUS was never tested between different LLM families, and nobody has combined
it with "grow a removable organ first". ★ Our addition: "trim before transplant" makes the organ
the smallest piece that does the job.

### Recipe B: "CRT, but for a whole domain instead of one behavior"
CRT + shared feature dictionary + MATCHA

CRT moved **one** behavior as **one** direction with a switch. A domain is many things, so we move
a **small set** of directions:
1. Find the security "features" in the donor (contrast security vs non-security inputs, one
   direction per sub-topic: malware, network, cryptography…).
2. Translate each one, and strip out the receiver's own topic signal (CRT's step).
3. Write them into the receiver as **switched** weight edits that fire only on security inputs.
   This is closed-form and takes seconds, with no training.

**Why it's new:** CRT did one behavior; ★ we test whether the same machinery can carry a
*domain*. Honest risk: behaviors (refuse, answer in an expert style) may transfer this way;
**facts** may not. The experiment would tell us which.

### Recipe C: "Universal socket + organ catalogue"
Universal Activation Bus + shared feature dictionary + switched edit

Plug both models into one shared socket, and learn a single "dictionary" of concepts in that
socket. Then a domain becomes **a list of dictionary entries**: pick the security entries in the
donor, decode them into the receiver, install them with switches.

**Why it's new:** ★ this uses the shared dictionary as a *catalogue of transplantable parts*. Once
built, any new model that plugs into the socket can receive parts without a new translator.
This is the most ambitious recipe, and the closest to your "passport" idea.

### Recipe D (applies to all of them): "Surgery + recovery that never sees the subject"
Seeking Nuggets / LaTen + our own control

After installing, allow a **short recovery** (light training) **only on general text that
contains no security material at all.** ★ This is our main methodological contribution. If the
receiver then gets better at security, the skill can only have come from the transplanted part,
since recovery never showed it any security. It separates "the organ worked" from "the receiver
just learned it".

### Our evaluation package (★ ours, used by every recipe)
- **Gain on security** vs **damage everywhere else**: the transplant must not break finance or
  literature.
- **Controls:** a *finance* organ instead of security (wrong part), a random organ of the same
  size, and the matched-donor swap from the audit paper.
- **Cost:** bytes of the part, minutes of compute, and labelled examples used, measured against
  our baseline: **0.94 of the skill from 512 bytes of donor answers** (Step 3).

---

## Part 4: What to try first on this laptop (16 GB, Qwen-0.5B → SmolLM-360M)

| Order | Experiment | Why first | Effort |
|---|---|---|---|
| 1 | **Recipe B, small version, on our existing Zorb skill.** Better translator (thousands of texts, not 200) + topic stripping + switched weight edit | Re-uses everything we built and directly fixes diagnoses 1, 3 and 4. Closed-form: seconds per try. If it beats the controls, it's the first real "pasted part" result | ~1 day |
| 2 | **Recipe A** on Zorb: grow the organ as a LoRA in the donor, trim it, transport it | Tests "grow then move", the core of your idea | ~2–3 days |
| 3 | Move from Zorb to a **real security domain**. Start with the code-like side of security (commands, exploit snippets, config files), because code is where natural organs exist, according to the "decodable" paper | Real goal, real data | Needs a dataset download (**I'll ask you first**) |
| 4 | **Recipe C** (socket + catalogue) | Highest payoff, biggest build | ~1 week |

Recipe D's recovery control and the evaluation package apply at every step.

**Feasibility note:** most of these papers used 1B–9B models on GPUs. Ours are smaller, which
helps memory, but small models also hold less knowledge to move. The Bus paper already includes
SmolLM2 and Qwen, and its quick screen (a simple map scoring 90% or more on matching) tells us in
minutes whether our pair is "compatible enough" before we invest in it.

---

## Sources (all read on 2026-12-22)

- Decodable But Not Detachable — https://arxiv.org/abs/2608.10214
- ACT: Ability Transfer and Recovery via Modularized Parameters Localization — https://arxiv.org/abs/2601.09398
- Seeking Neural Nuggets — https://arxiv.org/abs/2310.11451
- Knowledge Offloading (KOFF) — https://arxiv.org/abs/2605.29075
- Relative representations enable zero-shot latent space communication — https://arxiv.org/abs/2209.15430 (title verified; method as used in our Step 1)
- Activation Space Interventions Can Be Transferred Between LLMs — https://arxiv.org/abs/2503.04429
- MATCHA: Learning Cross-Model Activation Alignments with Many-to-Many Layer Maps — https://arxiv.org/abs/2610.09058
- One Adapter Pair per Model: A Universal Activation Interface — https://arxiv.org/abs/2608.09521
- Cross-model Refusal Transfer (CRT) — https://arxiv.org/abs/2612.11053
- THESEUS: Transporting Task Vectors across Different Architectures without Training — https://arxiv.org/abs/2602.12952
- Transport and Merge — https://arxiv.org/abs/2602.05495
- Neural Incompatibility (LaTen) — https://arxiv.org/abs/2505.14436
- Beyond Neural Incompatibility (SemAlign) — https://arxiv.org/abs/2510.24208
- PORT: Plug-In Capability Transfer Across Model Families — https://arxiv.org/abs/2612.32946
- Auditing Current-Vector Selectivity in Cross-Model Residual Transfer — https://arxiv.org/abs/2611.38621

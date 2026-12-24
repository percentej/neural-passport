# Good morning: what happened overnight (2026-12-24)

## The one-line answer

**A skill moved between two different AIs without training the small one, and it worked on every one of 18 fresh test runs, including across model families.** The trick was *where* the skill part sits: right before the AI produces its answer, not in the middle.

## In plain words

- **Last night's starting point:** the transplant had only been tried in the *middle* of the network, and it failed everywhere. The same-family test missed the bar by a hair.
- **Step 1 – re-test that "hair" fairly (H1).** On three new random seeds it passed. Then I checked it hard, and it looked suspicious:
  - It came from 2 of the 3 seeds; on the third it made things worse.
  - Much of the gain was a generic push: any trained organ pushes "animal" words towards the letter C, whatever its rule says, and that happened to match the right answer on two seeds.
  - I wrote a stricter test (H5) and ran it on six more new seeds. **It failed.** Middle-layer transplants are unreliable.
- **Step 2 – move the organ to the very top of the network (H3, H4),** right before the AI picks its answer. There, both AIs speak the same "language": their vocabulary. The results:

| Small AI (SmolLM2-360M) with… | right answers |
|---|---|
| nothing added | 22–38% |
| a random organ | 20–37% |
| the big AI's organ copied without translating | 19–36% |
| **the big AI's organ, translated and placed at the top** | **93–99%** |
| a *wrong-rule* organ, translated the same way | follows the wrong rule 94–98% of the time (averages per run) |

- **The wrong-rule result is the strongest evidence.** It proves the organ really carries the rule's content, not just a random push.
- **This holds within one family** (SmolLM2-1.7B → SmolLM2-360M, 98.3%) **and across families** (Qwen2.5-0.5B → SmolLM2-360M, 93.3%), on six brand-new seeds each (H6, H7). Every seed was positive; that's the strongest result six seeds can give (p = 1/64), and it survives the multiple-testing correction.
- **It barely harms the small AI's normal abilities.** Its loss on ordinary text rises by only 0.006–0.07, less than when the small AI learns the skill itself (0.13–0.19).

## What did NOT work (it goes in the paper too)

- **Any position except the very top (E6, one seed, exploratory):** I tried the ring at four lower depths. Even one layer below the top, the full method failed (32% vs 36% for the small AI on its own); only the very last layer works (91% on that seed).

- **Middle-layer transplants (H5):** unreliable; 9 of 12 seeds positive, not significant.
- **A second, spelling-based skill (H8):** untestable. The big AI itself could not learn it well enough at the top layer: 0.50 against the 0.60 bar. An exploratory try still showed some transfer (0.31 vs controls 0.22–0.25).
- **Cost (E5):** the transplant is worth 16–32 of the small AI's own training examples, but the big AI needed 64 to grow the organ. It only saves effort when the organ already exists or is reused for several small AIs.

## Your goal (security knowledge), honestly

- **What this shows:** a skill part can be moved between different AI families with no training, as long as it maps something the small AI already understands (here: what kind of thing a word is) onto its answer.
- **What it does not show:** that *knowledge* the small AI lacks can be moved. The rule here is simple, with one-word answers.
- **The next real step:** a domain-style skill with richer answers.

## Where everything is

- **`paper/preprint.pdf`**: the full draft paper, about 12 pages. It covers every experiment (failures included), the statistics, two figures, and the limitations. Rebuild it with `paper/build.sh`.
- **`PREREG.md`**: every hypothesis and pass/fail rule, written *before* each run. `git log` timestamps prove the order.
- **Results:**
  - `results/SUMMARY.md`: everything so far;
  - `results/NIGHT_RESULTS.md`: H1–H4;
  - `results/FAMILY2_RESULTS.md`: H5–H7;
  - `results/label_curve.md`: cost;
  - `results/vocab_*/table.md`: full tables.
- **`README.md`**: exact commands.

## Decisions I took on my own overnight (please check)

1. **Paused only the swap rule of your memory watchdog**, for up to 9 hours, as you had approved on 22 Dec (`watchdog_night.sh`). Its 6 GB and free-memory rules stayed on. It is restored when the work ends, or automatically by about 10:20.
2. **Ran most models on the Mac's GPU (MPS),** each after a stability check: 208/208 answers matched the CPU. Logged as a deviation in PREREG.md.
3. **Downloaded nothing new and installed nothing.** The figures are hand-made SVG, because matplotlib isn't installed.
4. **Kept everything local:** made a local git repo in `~/neural-passport`, committed as you, and pushed nothing.
5. **The paper is written in your name as sole author.** Please read it fully before you share it. Everything in it is checked against the result files, but the wording is mine.

## Not done / not verified

- **The 3D viewer** (http://127.0.0.1:8790, restart with `~/np/bin/python viz/server.py`) now tells the new story: the ring sits at the top, and the live run on "goose" goes from A to the right answer B. Its seed-3 organ was checked to reproduce the paper result exactly (0.909).
- **No one but me has reviewed the paper.** Check the related-work descriptions against the papers themselves before submitting anywhere.

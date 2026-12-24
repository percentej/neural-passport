# Results index

Every number in the paper is read from a file in this folder. Large arrays (`*.npy`, `*.npz`: organs, hidden states)
are not tracked; rerunning the matching script regenerates them. Run logs are in [`../logs/`](../logs/).

| paper section | what | files |
|---|---|---|
| summary of everything | chronological write-up of all steps | [`SUMMARY.md`](SUMMARY.md) |
| 5.1 | steering directions across families (exploration) | [`step1/`](step1/) |
| 5.2 | soft prompts vs answer distillation | [`step3/step3_table.md`](step3/step3_table.md) |
| 5.3 | switched rank-one weight edits (experiment 1) | [`exp1/exp1_table.md`](exp1/exp1_table.md) |
| 5.4 | transported mid-layer organ, cross family (experiment 2) | [`exp2/exp2_table.md`](exp2/exp2_table.md) |
| 5.5 | which side of the organ breaks (diagnostic) | [`diag/diag_table.md`](diag/diag_table.md) |
| 5.6 | mid-layer organ, same family (experiment 3) | [`exp3_smollm17/exp3_table.md`](exp3_smollm17/exp3_table.md), stability gate in [`exp3_stability/`](exp3_stability/) |
| 5.7 | **H1, H2** (pre-registered, seeds 3–5) | [`NIGHT_RESULTS.md`](NIGHT_RESULTS.md), [`exp3_smollm17_repl/`](exp3_smollm17_repl/), [`night_verdicts.json`](night_verdicts.json) |
| 5.8 | **H3** last-layer transplant, same family | [`vocab_smollm17/table.md`](vocab_smollm17/table.md) |
| 5.9 | **H4** last-layer transplant, cross family | [`vocab_qwen/table.md`](vocab_qwen/table.md) |
| 5.10 | **H5–H7** confirmation on seeds 6–11 | [`FAMILY2_RESULTS.md`](FAMILY2_RESULTS.md), [`vocab_smollm17_h6/`](vocab_smollm17_h6/), [`vocab_qwen_h7/`](vocab_qwen_h7/), [`exp3_smollm17_h5/`](exp3_smollm17_h5/), [`family2_verdicts.json`](family2_verdicts.json) |
| 5.11 | **H8** spelling skill (untestable) and exploration | [`vocab_qwen_glim/`](vocab_qwen_glim/), [`vocab_qwen_glim_explore/table.md`](vocab_qwen_glim_explore/table.md) |
| 5.12 | **E5** label-equivalence curve | [`label_curve.md`](label_curve.md) |
| 5.13 | **E6** depth sweep (exploratory) | [`vocab_qwen_sweep14/`](vocab_qwen_sweep14/), [`17`](vocab_qwen_sweep17/), [`20`](vocab_qwen_sweep20/), [`22`](vocab_qwen_sweep22/) |
| 5.14 | **H9, H10** knowledge transplant (seeds 12–17) | [`KNOWLEDGE_RESULTS.md`](KNOWLEDGE_RESULTS.md), [`knowledge_smollm17/`](knowledge_smollm17/), [`knowledge_qwen/`](knowledge_qwen/), pilots `knowledge_pilot_*.json` |
| not in paper | toy-network re-implementation | [`toy/`](toy/) |

Folder names come from the scripts' `NP_TAG` settings: `vocab_*` = `experiments/vocab_test.py` (output-interface
transplant), `exp3_*` = `experiments/family_test.py` (mid-layer organ), `knowledge_*` = `experiments/knowledge_test.py`.

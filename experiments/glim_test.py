"""H8 (PREREG.md): the last-layer transplant on a second, spelling-based skill ("Glim").
A word's group is the range of its first letter (A-C, D-K, L-P, Q-Z); each seed maps groups to letters.
This file only swaps the task definition inside skill_test, then runs vocab_test unchanged.
    NP_DONOR=qwen NP_TAG=_glim NP_LIGHT=1 NP_SEEDS=3,4,5 NP_DEVICE_D=cpu NP_DEVICE_R=cpu NP_DONOR_DTYPE=float32 \\
        python glim_test.py donor|receiver|report
"""
import sys
import numpy as np
import skill_test as ST

GROUPS = ["ABC", "DEFGHIJK", "LMNOP", "QRSTUVWXYZ"]
N_TEST, N_DONOR, N_POOL = 48, 16, 32
words = sorted({w for c in ST.CATS for w in c})
groups = [[w for w in words if w[0].upper() in g] for g in GROUPS]
assert sum(len(g) for g in groups) == len(words) and min(len(g) for g in groups) >= N_TEST + N_DONOR + N_POOL, [len(g) for g in groups]
_rs = np.random.RandomState(54321)
_perm = [list(_rs.permutation(len(g))) for g in groups]
ST.TEST = [(groups[gi][i], gi) for gi in range(4) for i in _perm[gi][:N_TEST]]
ST.REST = [[groups[gi][i] for i in _perm[gi][N_TEST:]] for gi in range(4)]
ST.N_DONOR_PER_CAT, ST.N_POOL_PER_CAT, ST.N_TEST_PER_CAT = N_DONOR, N_POOL, N_TEST
ST.PROMPT = "Every word has a Glim class: A, B, C or D.\nWord: {}\nGlim class:"

import vocab_test as VT   # noqa: E402  (must be imported after the task swap: it reads ST.TEST / ST.REST at import)
assert len(VT.TW) == 4 * N_TEST and VT.PROMPTS_REST[0].startswith("Every word has a Glim class")

if __name__ == "__main__":
    import torch
    torch.manual_seed(0); np.random.seed(0)
    {"donor": VT.phase_donor, "receiver": VT.phase_receiver, "report": VT.phase_report}[sys.argv[1]]()

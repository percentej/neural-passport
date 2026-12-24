#!/bin/zsh
# EXPLORATORY follow-up to H8 (PREREG.md): Glim with the donor precondition disabled. Log logs/h8x.log
setopt NO_BG_NICE
cd "$(dirname "$0")/.."   # repository root; activate your Python environment first
export NP_DONOR=qwen NP_TAG=_glim_explore NP_LIGHT=1 NP_SEEDS=3,4,5 NP_DEVICE_D=cpu NP_DEVICE_R=cpu NP_DONOR_DTYPE=float32 NP_MIN_ACC=0
for ph in donor receiver report; do echo "=== $ph $(date)"; python experiments/glim_test.py $ph || { echo "=== $ph FAILED $?"; exit 1; }; done
echo "=== H8x done $(date)"

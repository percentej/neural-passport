#!/bin/zsh
# E6 (PREREG.md, exploratory): depth sweep, cross family, seed 3, CPU. Log logs/e6.log
setopt NO_BG_NICE
cd "$(dirname "$0")/.."   # repository root; activate your Python environment first
for DLY in 14 17 20 22; do
  export NP_DONOR=qwen NP_TAG=_sweep$DLY NP_DLAYER=$DLY NP_LIGHT=1 NP_ABLATIONS=1 NP_SEEDS=3 NP_DEVICE_D=cpu NP_DEVICE_R=cpu NP_DONOR_DTYPE=float32 NP_MIN_ACC=0
  for ph in donor receiver report; do echo "=== layer $DLY $ph $(date)"; python experiments/vocab_test.py $ph || echo "=== layer $DLY $ph FAILED $?"; done
done
echo "=== E6 done $(date)"

#!/bin/zsh
# Experiment 3 (same family: SmolLM2-1.7B -> SmolLM2-360M), full run: donor -> receiver -> report. Log: logs/exp3_main.log
setopt NO_BG_NICE
cd "$(dirname "$0")/.."   # repository root; activate your Python environment first
export NP_DONOR=smollm17 NP_DONOR_DTYPE=bfloat16 NP_DONOR_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=0
for ph in donor receiver report; do
  echo "=== phase $ph $(date)"; python experiments/family_test.py $ph || { echo "phase $ph FAILED ($?)"; exit 1; }
done
echo "=== all done $(date)"

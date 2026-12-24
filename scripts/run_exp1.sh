#!/bin/zsh
# Experiment 1, full run: donor -> receiver -> report. Logs to logs/exp1_main.log
setopt NO_BG_NICE
cd "$(dirname "$0")/.."   # repository root; activate your Python environment first
for ph in donor receiver report; do
  echo "=== phase $ph $(date)"; python experiments/transplant_test.py $ph || { echo "phase $ph FAILED ($?)"; exit 1; }
done
echo "=== all done $(date)"

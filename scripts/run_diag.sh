#!/bin/zsh
# Read/write diagnostic: rstates -> donor -> receiver -> report. Log: logs/diag_main.log
setopt NO_BG_NICE
cd "$(dirname "$0")/.."   # repository root; activate your Python environment first
for ph in rstates donor receiver report; do
  echo "=== phase $ph $(date)"; python experiments/diag_test.py $ph || { echo "phase $ph FAILED ($?)"; exit 1; }
done
echo "=== all done $(date)"

#!/bin/zsh
# Experiment 3, receiver + report phases (donor phase already done). Waits until swap < 1900 MB so the memory
# watchdog (kills the largest Python when swap > 2048 MB) does not stop it. Log: logs/exp3_main.log (appended)
setopt NO_BG_NICE
cd "$(dirname "$0")/.."   # repository root; activate your Python environment first
export NP_DONOR=smollm17 NP_DONOR_DTYPE=bfloat16
while (( $(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9]+).*/\1/') > 1900 )); do sleep 30; done
for ph in receiver report; do
  echo "=== phase $ph $(date)"; python experiments/family_test.py $ph || { echo "phase $ph FAILED ($?)"; exit 1; }
done
echo "=== all done $(date)"

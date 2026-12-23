#!/bin/zsh
# Experiment 2 (Recipe A), full run: donor -> receiver -> report. Log: logs/exp2_main.log
setopt NO_BG_NICE
cd ~/neural-passport && source ~/np/bin/activate
for ph in donor receiver report; do
  echo "=== phase $ph $(date)"; python recipe_a_test.py $ph || { echo "phase $ph FAILED ($?)"; exit 1; }
done
echo "=== all done $(date)"

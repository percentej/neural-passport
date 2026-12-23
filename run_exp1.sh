#!/bin/zsh
# Experiment 1, full run: donor -> receiver -> report. Logs to logs/exp1_main.log
setopt NO_BG_NICE
cd ~/neural-passport && source ~/np/bin/activate
for ph in donor receiver report; do
  echo "=== phase $ph $(date)"; python transplant_test.py $ph || { echo "phase $ph FAILED ($?)"; exit 1; }
done
echo "=== all done $(date)"

#!/bin/zsh
# H8 (PREREG.md): Glim (spelling) skill, cross-family last-layer transplant, CPU float32. Log logs/h8.log
setopt NO_BG_NICE
cd "$(dirname "$0")/.."   # repository root; activate your Python environment first
export NP_DONOR=qwen NP_TAG=_glim NP_LIGHT=1 NP_SEEDS=3,4,5 NP_DEVICE_D=cpu NP_DEVICE_R=cpu NP_DONOR_DTYPE=float32
for ph in donor receiver report; do
  for try in 1 2 3; do echo "=== $ph try $try $(date)"; python experiments/glim_test.py $ph && break; echo "=== $ph exited $? $(date)"; [[ $try == 3 ]] && exit 1; sleep 30; done
done
echo "=== H8 done $(date)"

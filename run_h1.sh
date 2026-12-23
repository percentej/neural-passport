#!/bin/zsh
# H1 (PREREG.md): experiment 3 protocol on fresh seeds 3,4,5. Log logs/h1.log
setopt NO_BG_NICE
cd ~/neural-passport && source ~/np/bin/activate
export NP_DONOR=smollm17 NP_DONOR_DTYPE=bfloat16 NP_DONOR_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=0 NP_SEEDS=3,4,5 NP_TAG=_repl
for ph in ${@:-donor receiver report}; do
  while (( $(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9]+).*/\1/') > 1900 )); do echo "waiting for swap $(date)"; sleep 60; done
  echo "=== phase $ph $(date)"; python family_test.py $ph || { echo "phase $ph FAILED ($?)"; exit 1; }
done
echo "=== all done $(date)"

#!/bin/zsh
# H1 (PREREG.md): experiment 3 protocol on fresh seeds 3,4,5. Log logs/h1.log
# Each phase resumes per seed; a phase killed by the memory watchdog is retried (up to 6 tries) after swap drops.
setopt NO_BG_NICE
cd "$(dirname "$0")/.."   # repository root; activate your Python environment first
export NP_DONOR=smollm17 NP_DONOR_DTYPE=bfloat16 NP_DONOR_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=0 NP_SEEDS=3,4,5 NP_TAG=_repl
phases=($@); (( $#phases )) || phases=(donor receiver report)
for ph in $phases; do
  for try in 1 2 3 4 5 6; do
    while (( $(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9]+).*/\1/') > 1900 )); do echo "waiting for swap $(date)"; sleep 60; done
    echo "=== phase $ph try $try $(date)"; python experiments/family_test.py $ph && break
    echo "phase $ph exited $? $(date)"; [[ $try == 6 ]] && exit 1; sleep 30
  done
done
echo "=== all done $(date)"

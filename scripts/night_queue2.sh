#!/bin/zsh
# Second overnight queue: starts after night_queue.sh finishes. H5 (PREREG.md) then E5, then all analyses. Log logs/night2.log
setopt NO_BG_NICE
cd "$(dirname "$0")/.."   # repository root; activate your Python environment first
export PYTORCH_ENABLE_MPS_FALLBACK=0
step() { local name=$1; shift
  for try in 1 2 3; do
    echo "=== $name try $try $(date)"; env "$@" && { echo "=== $name OK $(date)"; return 0; }
    echo "=== $name exited $? $(date)"; sleep 30
  done; echo "=== $name GAVE UP $(date)"; return 1; }
while pgrep -f night_queue.sh >/dev/null; do sleep 30; done
H5=(NP_DONOR=smollm17 NP_DONOR_DTYPE=bfloat16 NP_DONOR_DEVICE=mps NP_SEEDS=6,7,8,9,10,11 NP_TAG=_h5 NP_DEVICE_R=mps NP_LIGHT=1)
step "H5 donor" $H5 python experiments/family_test.py donor && step "H5 receiver" $H5 python experiments/family_test.py receiver
step "H5 analysis" python experiments/analyze_h5.py
step "E5 label curve" python experiments/label_curve.py
step "night analysis" python experiments/analyze_night.py
step "figures" python paper/make_figures.py
echo "=== queue2 done $(date)"

#!/bin/zsh
# Second overnight queue (replaces night_queue2.sh, which only waited): after night_queue.sh -> H6, H7, H5, E5, analyses.
# Log logs/night2.log. Order fixed in PREREG.md.
setopt NO_BG_NICE
cd "$(dirname "$0")/.."   # repository root; activate your Python environment first
export PYTORCH_ENABLE_MPS_FALLBACK=0
step() { local name=$1; shift
  for try in 1 2 3; do
    echo "=== $name try $try $(date)"; env "$@" && { echo "=== $name OK $(date)"; return 0; }
    echo "=== $name exited $? $(date)"; sleep 30
  done; echo "=== $name GAVE UP $(date)"; return 1; }
while pgrep -f "night_queue.sh" >/dev/null; do sleep 30; done
S611=(NP_SEEDS=6,7,8,9,10,11 NP_LIGHT=1 NP_DONOR_DTYPE=bfloat16 NP_DEVICE_D=mps NP_DEVICE_R=mps)
H6=($S611 NP_DONOR=smollm17 NP_TAG=_h6); H7=($S611 NP_DONOR=qwen NP_TAG=_h7)
step "H6 donor" $H6 python experiments/vocab_test.py donor && step "H6 receiver" $H6 python experiments/vocab_test.py receiver && step "H6 report" $H6 python experiments/vocab_test.py report
step "H7 donor" $H7 python experiments/vocab_test.py donor && step "H7 receiver" $H7 python experiments/vocab_test.py receiver && step "H7 report" $H7 python experiments/vocab_test.py report
step "family-2 analysis (H6, H7 so far)" python experiments/analyze_family2.py
H5=(NP_DONOR=smollm17 NP_DONOR_DTYPE=bfloat16 NP_DONOR_DEVICE=mps NP_SEEDS=6,7,8,9,10,11 NP_TAG=_h5 NP_DEVICE_R=mps NP_LIGHT=1)
step "H5 donor" $H5 python experiments/family_test.py donor && step "H5 receiver" $H5 python experiments/family_test.py receiver
step "family-2 analysis" python experiments/analyze_family2.py
step "E5 label curve" python experiments/label_curve.py
step "night analysis" python experiments/analyze_night.py
step "figures" python paper/make_figures.py
echo "=== queue2 done $(date)"

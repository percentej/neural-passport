#!/bin/zsh
# Overnight queue 2026-12-24 (PREREG.md): H1 -> H3 -> H4 -> H2. Everything on MPS (see deviation log).
# Each step resumes per seed and is retried up to 3 times. Log: logs/night.log
setopt NO_BG_NICE
cd "$(dirname "$0")/.."   # repository root; activate your Python environment first
export PYTORCH_ENABLE_MPS_FALLBACK=0
step() { local name=$1; shift
  for try in 1 2 3; do
    echo "=== $name try $try $(date)"; env "$@" && { echo "=== $name OK $(date)"; return 0; }
    echo "=== $name exited $? $(date)"; sleep 30
  done; echo "=== $name GAVE UP $(date)"; return 1; }
while pgrep -f "family_test.py donor" >/dev/null; do sleep 30; done      # H1 donor started earlier, still running
H1=(NP_DONOR=smollm17 NP_DONOR_DTYPE=bfloat16 NP_DONOR_DEVICE=mps NP_SEEDS=3,4,5 NP_TAG=_repl NP_DEVICE_R=mps)
step "H1 donor (resume)" $H1 python experiments/family_test.py donor
step "H1 receiver" $H1 python experiments/family_test.py receiver
step "H1 report" $H1 python experiments/family_test.py report
H3=(NP_DONOR=smollm17 NP_DONOR_DTYPE=bfloat16 NP_DEVICE_D=mps NP_DEVICE_R=mps NP_SEEDS=3,4,5)
step "H3 donor" $H3 python experiments/vocab_test.py donor && step "H3 receiver" $H3 python experiments/vocab_test.py receiver && step "H3 report" $H3 python experiments/vocab_test.py report
H4=(NP_DONOR=qwen NP_DONOR_DTYPE=bfloat16 NP_DEVICE_D=mps NP_DEVICE_R=mps NP_SEEDS=3,4,5)
step "H4 donor" $H4 python experiments/vocab_test.py donor && step "H4 receiver" $H4 python experiments/vocab_test.py receiver && step "H4 report" $H4 python experiments/vocab_test.py report
if grep -q "def phase_dose" family_test.py; then
  step "H2 dose, seeds 3-5" $H1 python experiments/family_test.py dose
  step "H2 dose, seeds 0-2" NP_DONOR=smollm17 NP_DONOR_DTYPE=bfloat16 NP_DONOR_DEVICE=mps NP_SEEDS=0,1,2 NP_DEVICE_R=mps python experiments/family_test.py dose
fi
echo "=== queue done $(date)"

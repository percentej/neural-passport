#!/bin/zsh
setopt NO_BG_NICE   # zsh would otherwise renice every background job by +5 (starves CPU/GPU on macOS)
# Step 3 main run (donor -> receiver -> report). Resumable at seed (donor) / arm (receiver) level.
# The user's memory watchdog (~/Library/LaunchAgents/com.acl3d.memwatch.plist) SIGTERMs the largest
# Python > 0.5 GB whenever swap use > 2048 MB. So before every attempt we wait until swap < 1900 MB,
# and a phase killed with exit 143 is resumed from its last checkpoint (max 30 attempts per phase).
cd "$(dirname "$0")"; source ~/np/bin/activate; mkdir -p logs
swap_mb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/' | cut -d. -f1; }
for ph in donor receiver report; do
  for attempt in {1..30}; do
    while [[ -z "$SKIP_SWAP_WAIT" ]] && (( $(swap_mb) > 1900 )); do echo "=== waiting: swap $(swap_mb) MB > 1900 MB $(date)" >> logs/step3_main.log; sleep 120; done
    echo "=== phase $ph attempt $attempt $(date)" >> logs/step3_main.log
    python -u skill_test.py $ph >> logs/step3_$ph.log 2>&1 &
    py=$!
    # stall detector: no new log output for 10 min (a normal arm takes ~1.5 min) -> SIGTERM;
    # faulthandler in skill_test.py dumps the hung stack, then this loop resumes from the checkpoint
    while kill -0 $py 2>/dev/null; do
      sleep 30
      age=$(( $(date +%s) - $(stat -f %m logs/step3_$ph.log) ))
      (( age > 600 )) && { echo "=== stall: no log output for ${age}s, SIGTERM $py $(date)" >> logs/step3_main.log; kill -TERM $py; }
    done
    wait $py; rc=$?; echo "=== phase $ph exit $rc $(date)" >> logs/step3_main.log
    [ $rc -eq 143 ] && { sleep 10; continue; }
    break
  done
  [ $rc -ne 0 ] && { echo "=== stopping chain: $ph failed ($rc)" >> logs/step3_main.log; exit $rc; }
done

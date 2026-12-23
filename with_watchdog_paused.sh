#!/bin/zsh
setopt NO_BG_NICE   # zsh would otherwise renice every background job by +5 (starves CPU/GPU on macOS)
# Runs "$@" with the user's memory watchdog (com.acl3d.memwatch) PARTLY paused, as approved by the user
# on 2026-12-22: the launchd agent is unloaded and, instead, the user's own memwatch.sh is run every 10 s
# with SWAP_MB raised (swap rule off). Its other rules stay active: any Python > 6 GB, or free memory
# < 12% -> largest Python > 0.5 GB killed. The agent is re-loaded on exit, and a detached fallback
# re-loads it after 4 h in any case (e.g. if this script is SIGKILLed).
cd "$(dirname "$0")"
PLIST=~/Library/LaunchAgents/com.acl3d.memwatch.plist
WATCH=~/Library/Application\ Support/acl3d-guard/memwatch.sh
DOM=gui/$(id -u)
restore() {
  kill $SHADOW 2>/dev/null
  launchctl print $DOM/com.acl3d.memwatch >/dev/null 2>&1 || launchctl bootstrap $DOM $PLIST
  echo "=== watchdog restored $(date)" >> logs/step3_main.log
}
trap restore EXIT INT TERM
nohup zsh -c "sleep 14400; launchctl print $DOM/com.acl3d.memwatch >/dev/null 2>&1 || launchctl bootstrap $DOM $PLIST" >/dev/null 2>&1 &!
launchctl bootout $DOM $PLIST 2>/dev/null
echo "=== watchdog swap rule paused $(date)" >> logs/step3_main.log
( while true; do SWAP_MB=1000000 zsh "$WATCH"; sleep 10; done ) &
SHADOW=$!
"$@"

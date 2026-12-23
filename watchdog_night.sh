#!/bin/zsh
# Overnight 2026-12-24: same partial pause as with_watchdog_paused.sh (approved by the user 2026-12-22): only the
# swap rule is off; the user's own memwatch.sh still runs every 10 s with its 6 GB-per-Python and free-memory<12%
# rules. Not tied to one command: `watchdog_night.sh pause` / `watchdog_night.sh restore`.
# A detached fallback re-loads the launchd agent after 9 h no matter what.
PLIST=~/Library/LaunchAgents/com.acl3d.memwatch.plist
WATCH=~/Library/Application\ Support/acl3d-guard/memwatch.sh
DOM=gui/$(id -u); PIDF=~/neural-passport/logs/watchdog_shadow.pid
case $1 in
pause)
  nohup zsh -c "sleep 32400; pkill -F $PIDF 2>/dev/null; launchctl print $DOM/com.acl3d.memwatch >/dev/null 2>&1 || launchctl bootstrap $DOM $PLIST; echo \"=== watchdog fallback-restored \$(date)\" >> ~/neural-passport/logs/watchdog_night.log" >/dev/null 2>&1 &!
  launchctl bootout $DOM $PLIST 2>/dev/null
  nohup zsh -c "while true; do SWAP_MB=1000000 zsh '$WATCH'; sleep 10; done" >/dev/null 2>&1 &!
  echo $! > $PIDF
  echo "=== watchdog swap rule paused $(date), shadow pid $(cat $PIDF)" >> ~/neural-passport/logs/watchdog_night.log ;;
restore)
  pkill -F $PIDF 2>/dev/null
  launchctl print $DOM/com.acl3d.memwatch >/dev/null 2>&1 || launchctl bootstrap $DOM $PLIST
  echo "=== watchdog restored $(date)" >> ~/neural-passport/logs/watchdog_night.log ;;
esac

#!/bin/bash
# Copies the small results of the final tests (settings, scores of the networks, logs; no rating, no image, no weights) to the branch
# a100-results of the repository.   bash code/server/backup.sh key | once | loop [minutes]
# key: makes the key of this server (if there is none) and prints its public half, which the owner adds to this one repository.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
KEYS="$RCME_HOME/keys" B="$RCME_HOME/backup" BR=a100-results LOG="$RCME_HOME/logs"
mkdir -p "$KEYS"; chmod 700 "$KEYS"
echo "[ssh.github.com]:443 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl" > "$KEYS/known_hosts"  # published by GitHub (api.github.com/meta)
export GIT_SSH_COMMAND="ssh -i '$KEYS/deploy' -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile='$KEYS/known_hosts'"

once() {
  if [ ! -d "$B/.git" ]; then
    git init -q "$B" && git -C "$B" remote add origin ssh://git@ssh.github.com:443/ayushcoder894/RCME-FR-IQA.git
    git -C "$B" config user.name "RCME A100 server"; git -C "$B" config user.email "a100-server@users.noreply.github.com"
    if git -C "$B" fetch -q origin "$BR" 2>/dev/null; then git -C "$B" checkout -q -b "$BR" FETCH_HEAD; else git -C "$B" checkout -q --orphan "$BR"; fi
  fi
  mkdir -p "$B/poolfr" "$B/logs"
  find "$RCME_ROOT/results/exp/poolfr" -maxdepth 1 \( -name 'f[125789]-*.json' -o -name 'f[125789]-*.npz' -o -name 'final_tests.json' -o -name 'f[3456789]_*.json' -o -name 'f1[0-6]_*.json' -o -name 'f1[145]-*.json' -o -name 'f[3456789]_*.npz' -o -name 'f1[0-6]_*.npz' -o -name 'f1[145]-*.npz' \) ! -name '*.tmp.npz' -exec cp -p {} "$B/poolfr/" \;
  find "$LOG" -maxdepth 1 \( -name 'f[125789]-*.log' -o -name 'run_final.log' -o -name 'timing.log' -o -name 'final_tests.log' -o -name 'f[3456789]_*.log' -o -name 'run_f5.log' -o -name 'run_f7.log' -o -name 'run_f8.log' -o -name 'run_f9.log' -o -name 'f1[0-6]_*.log' -o -name 'f1[145]-*.log' -o -name 'run_f11.log' -o -name 'run_f14.log' -o -name 'run_f15.log' \) -exec cp -p {} "$B/logs/" \;
  git -C "$B" add -A
  git -C "$B" diff --cached --quiet || git -C "$B" commit -q -m "Results of the A100 server, $(date '+%F %H:%M')"
  git -C "$B" push -q origin "$BR" && echo "$(date '+%F %T') backup pushed"
}

case "${1:-}" in
  key) [ -e "$KEYS/deploy" ] || ssh-keygen -q -t ed25519 -N '' -C rcme-a100-server -f "$KEYS/deploy"; cat "$KEYS/deploy.pub" ;;
  once) once ;;
  loop) exec 8> "$LOG/backup.lock"; flock -n 8 || { echo "a backup loop is active"; exit 1; }
    while :; do once || echo "$(date '+%F %T') backup failed, next try later"; sleep $((${2:-30} * 60)); done ;;
  *) echo "usage: backup.sh key|once|loop [minutes]"; exit 1 ;;
esac

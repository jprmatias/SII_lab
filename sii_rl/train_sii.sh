#!/usr/bin/env bash
# Train SIIPickCube in WSL.
# Usage: [ENV_NAME=SIIPickCubeDeploy] bash train_sii.sh [logdir_name] [max_seconds] [start_checkpoint.pt]
# The optional checkpoint starts from an existing policy (fine-tuning), e.g. the stock
# SO101PickCube policy, which already knows how to grasp and lift.
#
# Exit status: 0 = training finished, 124 = stopped by the time limit (checkpoints are
# still valid), anything else = training failed (see the log).
set -uo pipefail
NAME="${1:-sii_pick_cube}"
MAXS="${2:-1500}"
START="${3:-}"
ENV_NAME="${ENV_NAME:-SIIPickCube}"
EXTRA=()
if [ -n "$START" ]; then EXTRA=(--resume_path="$START"); fi
LOG="$HOME/sii_playground/logs/$NAME.txt"
source "$HOME/sii_playground/.venv/bin/activate"
cd "$(dirname "$0")"
mkdir -p "$HOME/sii_playground/logs"
echo "start $(date) -> $HOME/sii_playground/logs/$NAME"
timeout "$MAXS" python train_sii.py --env="$ENV_NAME" \
  --logdir="$HOME/sii_playground/logs/$NAME" "${EXTRA[@]}" 2>&1 | tee "$LOG"
STATUS=${PIPESTATUS[0]}
case "$STATUS" in
  0)   echo "end $(date): TRAINING FINISHED" ;;
  124) echo "end $(date): STOPPED BY TIME LIMIT (${MAXS}s); last saved checkpoint is valid" ;;
  *)   echo "end $(date): TRAINING FAILED with status $STATUS - see $LOG" >&2 ;;
esac
exit "$STATUS"

#!/usr/bin/env bash
# Final-presentation study (9 Dec): the three known planted cases under three deciders at one
# fixed budget of 44 CPU-hours per study (twice Lab Report 4's 22, so that after a typical round 0
# of 7-21 CPU-hours there is room for at least one decision to be carried out):
#   optuna   Optuna over hyperparameters and menu together, no decisions (the baseline)
#   agent    the diagnostician loop
#   rules    the rule-table loop
# One case at a time, all three deciders, so a stopped study still leaves whole comparisons.
# Roughly 7-8 h of laptop time per study, about 3 days in all. Keep the laptop plugged in and the
# lid open: Modern Standby pauses training.
# Usage (repo root): bash scripts/run_dec9_study.sh                # everything
#                    bash scripts/run_dec9_study.sh collapse       # one case
# Log: runs/logs/dec9-study.log. A step whose folder exists is skipped, so after an interruption
# move the half-finished folder aside (runs/interrupted-...) and run the script again.
set -u
PY=.venv/Scripts/python
P="$PY -m agents.diagnostician.planted"
LOG=runs/logs/dec9-study.log
CPU=44
mkdir -p runs/logs

step() {
  local name=$1; shift
  if [ -e "runs/$name" ]; then echo "$name skipped (runs/$name exists) $(date)" >> "$LOG"; return; fi
  echo "$name start $(date)" >> "$LOG"
  "$@" > "runs/logs/$name.log" 2>&1
  echo "$name exit $? at $(date)" >> "$LOG"
}

case_all() {
  local c=$1
  step "planted-$c-optuna-$CPU" $P optuna --case "$c" --cpu-hours $CPU --name "planted-$c-optuna-$CPU"
  step "planted-$c-agent-$CPU"  $P loop --case "$c" --decider agent --cpu-hours $CPU --name "planted-$c-agent-$CPU"
  step "planted-$c-rules-$CPU"  $P loop --case "$c" --decider rules --cpu-hours $CPU --name "planted-$c-rules-$CPU"
}

for c in "${@:-units_low_lr collapse width_trap}"; do
  for x in $c; do case_all "$x"; done
done
echo "all done $(date)" >> "$LOG"

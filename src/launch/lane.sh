# Helpers for a lane: a chain of commands run one after another in a tmux window (sourced, not run).
# Source from the repo root:  source src/launch/lane.sh
# Each lane runs its steps from a snapshot of src/ taken at launch, so editing the checkout while a lane runs never
# changes what its later steps import. Stop a lane with Ctrl-C in its window (SIGINT), never kill.
REPO=$PWD
PY=$REPO/.venv/bin/python

# Refuse unless the GPU is empty: under <max MiB> in use and no compute process
require_empty_gpu() {  # usage: require_empty_gpu <gpu index> <max MiB>
  local used processes
  used=$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits)
  processes=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader | wc -l)
  if [ "$used" -ge "$2" ] || [ "$processes" -gt 0 ]; then echo "GPU $1 busy ($used MiB, $processes processes)"; return 1; fi
}

# Record the code an experiment ran with: git state, uncommitted diff, untracked code, the launch scripts
record_git_state() {  # usage: record_git_state <exp folder name> [launch scripts dir]
  local exp=$1 logs=storage/experiments/$1/logs
  mkdir -p "$logs"
  git rev-parse HEAD > "experiments/$exp/git_head.txt"
  git status --short > "experiments/$exp/git_status.txt"
  git diff > "$logs/code_at_launch.diff"
  git ls-files --others --exclude-standard src configs | tar czf "$logs/untracked_code_at_launch.tgz" -T -  # -T -: file list from stdin
  if [ -n "${2:-}" ]; then tar czf "$logs/launch_scripts.tgz" "$2"; fi
}

# Copy src/ (and a launch scripts dir) into <artifacts dir>/code, link the data folders next to them; sets CODE
snapshot_code() {  # usage: snapshot_code <artifacts dir> [launch scripts dir]
  CODE=$REPO/$1/code
  rm -rf "$CODE/src" "$CODE/scripts"
  mkdir -p "$CODE"
  cp -r src "$CODE/src"
  if [ -n "${2:-}" ]; then mkdir -p "$CODE/$(dirname "$2")" && cp -r "$2" "$CODE/$2"; fi
  for path in configs experiments storage data manifests externals .venv; do ln -sfn "$REPO/$path" "$CODE/$path"; done
}

# Run one step inside the snapshot, log to <log file>; stop the lane on failure
step() {  # usage: step <log file> <command...>
  local log=$REPO/$1; shift
  echo "=== $(basename "$log" .log) start $(date '+%F %T')"
  (cd "$CODE" && PYTHONPATH="$CODE" "$@") > "$log" 2>&1
  local status=$?
  echo "=== $(basename "$log" .log) exit $status $(date '+%F %T')"
  if [ $status -ne 0 ]; then echo "LANE STOPPED at $log"; exit $status; fi
}

# Run every listed command of one experiment, each with its run config, in order
command_chain() {  # usage: command_chain <exp folder name> <command...>
  local exp=$1 art=storage/experiments/$1; shift
  for command in "$@"; do
    step "$art/logs/$command.log" "$PY" -m "src.pipelines.$command" --config "experiments/$exp/configs/$command.yaml"
  done
}

# Write the lane's exit status to <file> however it ends (another lane may be waiting for it)
write_exit_status_on_exit() {  # usage: write_exit_status_on_exit <file>
  LANE_EXIT_FILE=$REPO/$1
  mkdir -p "$(dirname "$LANE_EXIT_FILE")"
  rm -f "$LANE_EXIT_FILE"
  trap 'echo "LANE EXIT $? $(date "+%F %T")" > "$LANE_EXIT_FILE"' EXIT
}

# Block until another lane's exit file exists
wait_for_lane() {  # usage: wait_for_lane <exit file>
  echo "waiting for $1"
  while [ ! -f "$REPO/$1" ]; do sleep 60; done
}

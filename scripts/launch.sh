#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_dir/scripts/env.sh"
cd "$repo_dir"

exec 9>"$repo_dir/training.lock"
flock -n 9 || { echo "The training GPU lock is already held."; exit 1; }

config="${1:-$repo_dir/configs/config.json}"
base_config="${2:-$repo_dir/configs/base.json}"
run_dir="$("$CUDA_HOME/bin/python" -B - "$config" <<'PY'
import json, sys
from pathlib import Path
training = json.loads(Path(sys.argv[1]).read_text())["training"]
print(Path(training["output"]) / training["exp"])
PY
)"

mkdir -p "$run_dir"
cp "$config" "$run_dir/config.used.json"
cp "$base_config" "$run_dir/base.used.json"

date -Iseconds >> "$run_dir/launch_history.log"
if "$CUDA_HOME/bin/python" -B tools/pretrain_ctarm_ibot.py \
    --config "$run_dir/config.used.json" --base-config "$run_dir/base.used.json" \
    --require-cuda >> "$run_dir/train.log" 2>&1; then
    echo 0 > "$run_dir/exit_code"
else
    code=$?
    echo "$code" > "$run_dir/exit_code"
    exit "$code"
fi

#!/usr/bin/env bash
set -euo pipefail
base=/root/shared-nvme/k1-course-20261102
source /root/Workspace/activate_env.sh
export PYTHONPATH="$base/reference-109ae12c:$base/reference-109ae12c/rsl_rl:${PYTHONPATH:-}"
cd "$base/reference-109ae12c"
test "$(cat "$base/evidence/smoke.exit")" = 0
python - <<'PY'
import json
from pathlib import Path
r = json.loads(Path('/root/shared-nvme/k1-course-20261102/evidence/smoke_audit.json').read_text())
assert r['actor_max_weight_change'] > 0
assert r['discriminator_max_weight_change'] > 0
assert all(c['finite_policy'] and c['finite_discriminator'] for c in r['checkpoints'])
assert all(v['finite'] for v in r['scalars'].values())
PY
printf '%s\n' "$$" > "$base/evidence/train_wrapper.pid"
date -Iseconds > "$base/evidence/train.started"
set +e
python -u legged_lab/scripts/train.py --task=k1_walk --headless --logger=tensorboard --num_envs=4096 --max_iterations=60001 --seed=42 --run_name=course_k1_reference_seed42
rc=$?
printf '%s\n' "$rc" > "$base/evidence/train.exit"
date -Iseconds > "$base/evidence/train.finished"
exit "$rc"

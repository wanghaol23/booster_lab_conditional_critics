#!/usr/bin/env bash
set -euo pipefail
source /root/Workspace/activate_env.sh
export PYTHONPATH=/root/shared-nvme/k1-course-20261102/reference-109ae12c:/root/shared-nvme/k1-course-20261102/reference-109ae12c/rsl_rl:${PYTHONPATH:-}
cd /root/shared-nvme/k1-course-20261102/reference-109ae12c
set +e
python -u legged_lab/scripts/train.py --task=k1_walk --headless --logger=tensorboard --num_envs=64 --max_iterations=10 --seed=42 --run_name=course_k1_smoke
rc=$?
printf '%s\n' "$rc" > /root/shared-nvme/k1-course-20261102/evidence/smoke.exit
exit "$rc"

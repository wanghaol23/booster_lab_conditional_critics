# Paratera K1 AMP reference training — 2026-11-02

Status: started and running; not yet convergence- or behavior-verified.

## Experiment

- Remote: `ssh.bj8.bz1.paratera.com:2233`, account `root@ackcs-00gjhv66`. Credentials are not stored in this repository.
- Hardware: one NVIDIA RTX 4090, 24 GB; observed driver 580.105.08.
- Runtime: Python 3.11, PyTorch 2.7.0+cu128, Isaac Sim 5.1.0, Isaac Lab 2.3.1. Complete package snapshot: `pip-freeze.txt`.
- Isaac Lab source: `5c2ec81cb17532d32f7922dd7fcaae40d123b71a`.
- Training source: original `booster_lab@109ae12cb41b951acf6512c7616a9e675e7a03ff`, not the earlier course migration at `2e95cef5`.
- Only source modification: relocate the author's hard-coded log directory to the persistent experiment storage. Exact patch: `launch_compatibility.patch`.
- Code and source data fingerprints: `source_manifest.json`; remote archive checksum was compared to the local Git archive.
- Original source task name: `k1_walk` (single actor/critic + AMP discriminator, no multi-teacher distillation).
- Data: original seven reference clips and weights. Source rewards, gravel terrain, 80% RSI, control period and delayed actuators retained.
- Full run: seed 42, 4096 environments, 24 steps/rollout, 60,001 iterations, from scratch. Checkpoints every 1000 iterations as in source config.

## Remote paths

```text
/root/shared-nvme/k1-course-20261102/
  reference-109ae12c/     isolated source checkout
  evidence/smoke.log
  evidence/smoke.exit
  evidence/smoke_audit.json
  evidence/train.log
  evidence/train_wrapper.pid
  evidence/train.started
  evidence/train.exit    created only after the trainer exits
  logs/walk/2026-11-02_23-29-57_course_k1_smoke/
  logs/walk/2026-11-02_23-31-58_course_k1_reference_seed42/
```

Initial full-run wrapper PID: `3338`; trainer PID: `3347`. Use actual process state and progress to verify liveness, not a stale PID file alone. Processes are detached with nohup and persist after SSH disconnect. The existing `/root/Workspace/booster_lab` was not modified. Source and outputs are on the provided 50 GB persistent mount.

## Validation completed before full run

64 environments, ten training iterations, seed 42:

- Normal exit (`smoke.exit = 0`), `model_0.pt` and `model_9.pt` saved.
- Actual actor dimensions: 690 inputs, 20 actions; critic 740 inputs.
- Policy and discriminator state tensors finite; all recorded smoke scalars finite.
- Actor maximum weight change: `0.02416027896106243`.
- Discriminator maximum weight change: `0.044258635491132736`.
- Both PPO and AMP updates ran. This is startup validation, not evidence of walking convergence.

Snapshot: `smoke_env.yaml`, `smoke_agent.yaml`, `smoke_audit.json`.

The initial formal-run scalar snapshot in `launch_scalars.json` covers iterations 0–12. All serialized metrics were finite. At that early point average episode length was about 41 steps (0.82 s), so there is no basis yet for claiming stable walking. Initial throughput was about 27,000 environment transitions/s; roughly 3.6 s/iteration, suggesting about 60 hours for the source budget if speed stays constant. This estimate is provisional.

Full-run parameter snapshots are `train_env.yaml` and `train_agent.yaml`. These preserve actual simulator-expanded configuration, not a hand-written summary of defaults.

## Commands

Activate the prepared runtime and prefer the experiment source via PYTHONPATH:

```bash
source /root/Workspace/activate_env.sh
export PYTHONPATH=/root/shared-nvme/k1-course-20261102/reference-109ae12c:/root/shared-nvme/k1-course-20261102/reference-109ae12c/rsl_rl:${PYTHONPATH:-}
cd /root/shared-nvme/k1-course-20261102/reference-109ae12c
python -u legged_lab/scripts/train.py --task=k1_walk --headless --logger=tensorboard --num_envs=4096 --max_iterations=60001 --seed=42 --run_name=course_k1_reference_seed42
```

The command above documents the launched run; do not launch it again while the existing trainer is active. `train_reference.sh` records exit status and dates around the same command.

Read progress without changing training:

```bash
tail -c 4000 /root/shared-nvme/k1-course-20261102/evidence/train.log
python /root/shared-nvme/k1-course-20261102/live_scalars.py /root/shared-nvme/k1-course-20261102/logs/walk/2026-11-02_23-31-58_course_k1_reference_seed42
```

`audit_run.py` inspects complete checkpoints and events; `live_scalars.py` reads current TensorBoard metrics without changing the trainer. Wait for a checkpoint to finish writing before auditing it.

## Remaining evidence

Review longer training curves, checkpoint finiteness, default-pose/RSI survival and command tracking in Isaac and MuJoCo. Then reproduce the cleaned course implementation and compare seeds before claiming the course baseline is verified. No automatic follow-up chat or recurring monitor was created in this launch.

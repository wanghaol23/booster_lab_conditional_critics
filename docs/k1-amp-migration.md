# K1 AMP migration

Scope: add `k1_walk_amp` to the course repository. Existing T1 tasks remain available. This change adds no K1 Basic RL task.

This is an interface-tested migration, not a training-verified course baseline. The [course baseline review](k1-amp-course-baseline.md) records the recommended next reference version, reward structure and training evidence still needed before a reproducibility release.

## Source

The K1 environment, configuration, models, mesh and 47 motion clips come from the local `booster_lab` reference `origin/sandbox/zyf/k1`, commit:

```text
2e95cef5d77de67e972e030e9f59f5e056c5600f
```

The original upstream is `https://gitee.com/booster_robotics/booster_lab.git`. Original file headers are retained. The 23 referenced STL files and both serial model files are included; unused robot variants are omitted. The 47 motion files are copied byte for byte, total 17,928,589 bytes, with their original sampling rates and motion weights. They are tracked as ordinary Git files and require no additional LFS download.

## Reuse and compatibility changes

- Rename `k1_walk_env.py/cfg.py` to `k1_amp_env.py/cfg.py`, with `K1AMPEnv`, `K1AMPFlatEnvCfg` and `K1AMPAgentCfg`.
- Register `k1_walk_amp`, with logs under `logs/k1_walk_amp/`.
- Keep the source default pose, native implicit PD parameters, action delay, AMP settings and reference-motion resets. Start on a plane rather than the source gravel terrain.
- Preserve K1 COM randomization in a small `K1EventCfg` subclass; no shared event schema change is needed. Disable inherited T1 gain randomization for this source K1 profile.
- Retain fixed hand-end bodies during URDF import. K1 shoulder pitch names have an `A` prefix and there is no waist joint.
- Reuse the course `feet_roll` reward for the source `feet_roll_l2` term. Other rewards use existing implementations and source weights.
- Save `terminal_amp_states` before reset, as required by the current AMP runner.
- Port the source loader's joint-count/endpoint parameters, retaining a default of 21 joints for T1. Pass the active task's joint count from the runner. Reject missing or incompatible frame data clearly. The source layout remains class scoped; training runs one robot/task per process.
- Reuse the existing K1 MuJoCo preset and mappings. Apply the migrated training torque limits and armature to the loaded XML, and scale actor joint velocities by 0.1. Keep T1's scale at 1.0.
- Reuse the existing model exporter without modification. Check exported input/action dimensions before opening a deployment viewer.
- Migrate the source expert visualizer's robot selection, retaining T1 as the default.

## Interface

| Item | K1 AMP |
| --- | ---: |
| Active joints/actions | 20 |
| Actor single frame/history | 69 / 690 |
| Critic single frame/history | 74 / 740 |
| AMP single frame/5-frame discriminator input | 58 / 290 |
| Raw expert frame/retained RSI frame | 77 / 65 |
| Physics/control period | 0.005 s / 0.02 s |
| Action scale | 0.25 |

Raw expert layout: root position 3, root quaternion xyzw 4, joint positions 20, endpoint positions 12, root body-frame linear/angular velocities 6, joint velocities 20, endpoint velocities 12. Joint blocks are left arm, right arm, left leg, right leg; endpoints are left hand, right hand, left foot, right foot. Actor joint velocities use 0.1 scaling; AMP features and RSI velocities remain in physical units.

## Validation

`python -m unittest discover -s tests -v` covers the supplied motion set, loader dimensions, source expert/online AMP agreement under root rotation, actor/deployment ordering and scaling, terminal capture, model loading, applied physical parameters, headless MuJoCo steps, the unchanged exporter with a synthetic checkpoint, and existing T1 regressions.

Validation on this Mac does not run Isaac Lab or NVIDIA training. The commands in the README still need an Isaac Lab machine to verify actual training startup, convergence and learned-policy transfer. Motion clips are migrated without cleanup; this change does not make a new claim about their quality or reproduce a trained checkpoint.

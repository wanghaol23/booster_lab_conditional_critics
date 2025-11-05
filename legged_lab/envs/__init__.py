# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.


from legged_lab.envs.base.base_env import BaseEnv
from legged_lab.envs.base.base_env_config import BaseAgentCfg, BaseEnvCfg

from legged_lab.envs.booster.t1_env import T1Env
from legged_lab.envs.booster.t1_walk_cfg import (
    T1WalkAgentCfg, T1WalkFlatEnvCfg
)

from legged_lab.utils.task_registry import task_registry

task_registry.register("t1_walk", T1Env, T1WalkFlatEnvCfg(), T1WalkAgentCfg())

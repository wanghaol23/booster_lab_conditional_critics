"""CPU integration checks for migrated K1 assets, AMP data and deployment.

Run with numpy, torch and mujoco: python -m unittest discover -s tests -v
Only the Isaac simulator boundary is replaced; loader and environment methods
are evaluated from their actual sources, as in test_t1_rl.py.
"""

import ast
import contextlib
import glob
import importlib.util
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def definitions(path, namespace, names):
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


sim = load_file("k1_sim2sim", ROOT / "legged_lab/scripts/sim2sim.py")
motion_utils = load_file("k1_motion_utils", ROOT / "rsl_rl/rsl_rl/utils/motion_utils.py")
loader_ns = dict(vars(motion_utils), glob=glob, json=json)
Loader = definitions(ROOT / "rsl_rl/rsl_rl/utils/motion_loader.py", loader_ns, {"AMPLoader"})["AMPLoader"]


def quat_apply(q, v):
    xyz = q[..., 1:]
    cross = torch.cross(xyz, v, dim=-1)
    return v + 2 * (q[..., :1] * cross + torch.cross(xyz, cross, dim=-1))


Env = definitions(
    ROOT / "legged_lab/envs/booster/k1_amp_env.py",
    {
        "torch": torch,
        "np": np,
        "VecEnv": object,
        "K1AMPFlatEnvCfg": object,
        "AMPLoader": Loader,
        "quat_apply": quat_apply,
        "quat_conjugate": lambda q: torch.cat((q[..., :1], -q[..., 1:]), dim=-1),
    },
    {"K1AMPEnv"},
)["K1AMPEnv"]


class K1AMPTests(unittest.TestCase):
    def make_env(self):
        env = Env.__new__(Env)
        cfg = sim.get_robot_preset("k1")
        frame = torch.tensor(
            json.loads((ROOT / "legged_lab/envs/booster/datasets/k1_motion_amp/Stand-04.txt").read_text())["Frames"][0]
        )
        order = cfg["mujoco_to_isaac_idx"]
        reverse = cfg["isaac_to_mujoco_idx"]
        env.left_arm_ids, env.right_arm_ids = reverse[:4], reverse[4:8]
        env.left_leg_ids, env.right_leg_ids = reverse[8:14], reverse[14:20]
        env.elbow_body_ids, env.feet_body_ids = [0, 1], [2, 3]
        env.left_arm_local_vec = env.right_arm_local_vec = torch.zeros(1, 3)
        root = torch.tensor([[1.0, 2.0, 3.0, 0.70710678, 0.0, 0.0, 0.70710678]])
        bodies = torch.zeros(1, 4, 13)
        bodies[..., 3:7] = root[:, None, 3:7]
        bodies[..., :3] = quat_apply(root[:, None, 3:7].expand(-1, 4, -1), frame[27:39].reshape(1, 4, 3))
        bodies[..., :3] += root[:, None, :3]
        data = NS(
            root_state_w=root,
            body_state_w=bodies,
            joint_pos=frame[7:27][order].unsqueeze(0),
            joint_vel=frame[45:65][order].unsqueeze(0),
            default_joint_pos=torch.zeros(1, 20),
            default_joint_vel=torch.zeros(1, 20),
            root_lin_vel_b=frame[39:42].unsqueeze(0),
            root_ang_vel_b=frame[42:45].unsqueeze(0),
            root_ang_vel_w=torch.zeros(1, 3),
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
            body_lin_vel_w=torch.zeros(1, 4, 3),
        )
        env.robot = MagicMock(data=data)
        env.feet_cfg = NS(body_ids=[2, 3])
        env.contact_sensor = NS(
            data=NS(net_forces_w_history=torch.zeros(1, 3, 4, 3), net_forces_w=torch.zeros(1, 4, 3))
        )
        env.command_generator = MagicMock(command=torch.tensor([[0.5, 0.1, -0.2]]))
        env.obs_scales = NS(
            **{k: 1.0 for k in ["ang_vel", "projected_gravity", "commands", "joint_pos", "actions", "lin_vel"]},
            joint_vel=0.1
        )
        env.action_buffer = MagicMock()
        env.action_buffer._circular_buffer.buffer = torch.zeros(1, 1, 20)
        return env, frame, cfg

    def test_expert_layout_matches_policy_amp_in_rotated_root_frame(self):
        env, frame, _ = self.make_env()
        obs = env.get_amp_obs_for_expert_trans()
        self.assertEqual(obs.shape, (1, 58))
        # Includes hands before feet and physical (unscaled) joint velocities.
        torch.testing.assert_close(obs[0], frame[7:65], atol=1e-6, rtol=1e-5)

    def test_actor_scaling_and_joint_order_match_deployment(self):
        env, _, cfg = self.make_env()
        actor, critic = env.compute_current_observations()
        self.assertEqual(actor.shape, (1, 69))
        self.assertEqual(critic.shape, (1, 74))
        data = env.robot.data
        reverse = cfg["isaac_to_mujoco_idx"]
        deployed = sim.make_actor_observation(
            cfg,
            data.joint_pos[0, reverse].numpy(),
            data.joint_vel[0, reverse].numpy(),
            np.zeros(20),
            data.root_ang_vel_b[0].numpy(),
            data.projected_gravity_b[0].numpy(),
            env.command_generator.command[0].numpy(),
            np.zeros(20),
        )
        np.testing.assert_allclose(deployed, actor[0].numpy(), atol=1e-7)
        torch.testing.assert_close(actor[:, 29:49], data.joint_vel * 0.1)

    def test_terminal_amp_state_is_captured_before_reset(self):
        env, _, _ = self.make_env()
        expected = env.get_amp_obs_for_expert_trans().clone()
        env.cfg = NS(sim=NS(decimation=4))
        env.device, env.num_envs, env.headless = "cpu", 1, True
        env.action_scale, env.clip_actions, env.physics_dt, env.step_dt = 0.25, 100.0, 0.005, 0.02
        env.sim_step_counter = 0
        env.filtered_lin_vel = torch.zeros(1, 3)
        env.filtered_ang_vel = torch.zeros(1, 3)
        env.episode_length_buf = torch.zeros(1, dtype=torch.long)
        env.sim, env.scene, env.reward_manager = MagicMock(), MagicMock(), MagicMock()
        env.event_manager = NS(available_modes=[])
        env.extras = {}
        env.check_reset = lambda: (torch.tensor([True]), torch.tensor([False]))
        env.reset = lambda ids: env.robot.data.joint_pos.zero_()
        env.compute_observations = lambda: (torch.zeros(1, 690), torch.zeros(1, 740))
        env.action_buffer.compute.side_effect = lambda actions: actions
        env.step(torch.zeros(1, 20))
        torch.testing.assert_close(env.extras["terminal_amp_states"], expected)
        self.assertFalse(torch.equal(env.get_amp_obs_for_expert_trans(), expected))

    def test_migrated_motion_set_and_t1_default_loader(self):
        files = sorted((ROOT / "legged_lab/envs/booster/datasets/k1_motion_amp").glob("*.txt"))
        self.assertEqual(len(files), 47)
        with contextlib.redirect_stdout(io.StringIO()):
            loader = Loader("cpu", 0.02, 32, 5, motion_files=[str(p) for p in files], joint_size=20)
            self.assertEqual(loader.preloaded.shape, (5, 32, 65))
            batch = next(loader.feed_forward_generator(1, 4))
            self.assertEqual(batch.shape, (4, 5 * 58))
            self.assertTrue(torch.isfinite(batch).all())
            t1 = Loader(
                "cpu",
                0.02,
                8,
                5,
                motion_files=[str(next((ROOT / "legged_lab/envs/booster/datasets/motion_amp_expert").glob("*.txt")))],
            )
            self.assertEqual(t1.observation_dim, 60)
            self.assertEqual(t1.get_full_frame_batch(2).shape, (2, 67))
        with self.assertRaisesRegex(ValueError, "No AMP motion files"):
            Loader("cpu", 0.02, motion_files=[])
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "20 joints"):
            Loader(
                "cpu",
                0.02,
                8,
                5,
                motion_files=[str(next((ROOT / "legged_lab/envs/booster/datasets/motion_amp_expert").glob("*.txt")))],
                joint_size=20,
            )

    def test_assets_mapping_and_applied_physics_match_training(self):
        cfg = sim.get_robot_preset("k1")
        model = mujoco.MjModel.from_xml_path(str(ROOT / cfg["model_path"]))
        default, kp, kd = sim.configure_robot(model, cfg)
        self.assertEqual(model.nu, 20)
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in model.actuator_trnid[:, 0]]
        urdf = ET.parse(ROOT / "legged_lab/assets/booster_k1/K1_serial.urdf").getroot()
        self.assertEqual(names, [j.get("name") for j in urdf.findall("joint") if j.get("type") != "fixed"])
        xml = ET.parse(ROOT / cfg["model_path"]).getroot()
        bodies, isaac_names = list(xml.find("worldbody").findall("body")), []
        while bodies:
            isaac_names.extend(
                j.get("name") for body in bodies for j in body.findall("joint") if j.get("type") != "free"
            )
            bodies = [c for body in bodies for c in body.findall("body")]
        self.assertEqual([names[i] for i in cfg["mujoco_to_isaac_idx"]], isaac_names)
        np.testing.assert_array_equal(np.array(cfg["mujoco_to_isaac_idx"])[cfg["isaac_to_mujoco_idx"]], np.arange(20))

        source = ast.parse((ROOT / "legged_lab/assets/booster_k1/booster.py").read_text())
        asset = next(n.value for n in source.body if isinstance(n, ast.Assign) and n.targets[0].id == "K1_CFG")
        fields = {k.arg: k.value for k in asset.keywords}
        initial = {k.arg: ast.literal_eval(k.value) for k in fields["init_state"].keywords}
        actuators = [{k.arg: ast.literal_eval(k.value) for k in a.keywords} for a in fields["actuators"].values]
        for i, name in enumerate(names):
            rest = next((v for pattern, v in initial["joint_pos"].items() if re.fullmatch(pattern, name)), 0.0)
            self.assertAlmostEqual(default[i], rest)
            actuator = next(a for a in actuators if any(re.fullmatch(p, name) for p in a["joint_names_expr"]))
            actual = {
                "stiffness": kp[i],
                "damping": kd[i],
                "effort_limit_sim": model.actuator_ctrlrange[i, 1],
                "armature": model.dof_armature[model.jnt_dofadr[model.actuator_trnid[i, 0]]],
            }
            for key, value in actual.items():
                expected = actuator[key]
                if isinstance(expected, dict):
                    expected = next(v for pattern, v in expected.items() if re.fullmatch(pattern, name))
                self.assertAlmostEqual(value, expected, places=6)

        # Actual headless MuJoCo steps verify model and PD setup are executable.
        data = mujoco.MjData(model)
        model.opt.timestep = 0.005
        data.qpos[:] = np.r_[cfg["init_pos"], cfg["init_rot"], default]
        mujoco.mj_forward(model, data)
        for _ in range(100):
            data.ctrl[:] = np.clip(
                kp * (default - data.qpos[7:]) - kd * data.qvel[6:],
                model.actuator_ctrlrange[:, 0],
                model.actuator_ctrlrange[:, 1],
            )
            mujoco.mj_step(model, data)
        self.assertTrue(np.isfinite(data.qpos).all())

    def test_existing_exporter_accepts_k1_amp_checkpoint(self):
        # A synthetic checkpoint tests the actual exporter, not policy quality.
        def mlp(input_dim, output_dim):
            return torch.nn.Sequential(
                torch.nn.Linear(input_dim, 512),
                torch.nn.ELU(),
                torch.nn.Linear(512, 256),
                torch.nn.ELU(),
                torch.nn.Linear(256, 128),
                torch.nn.ELU(),
                torch.nn.Linear(128, output_dim),
            )

        actor, critic = mlp(690, 20), mlp(740, 1)
        state = {"actor." + k: v for k, v in actor.state_dict().items()}
        state.update({"critic." + k: v for k, v in critic.state_dict().items()})
        state["std"] = torch.ones(20)
        with tempfile.TemporaryDirectory() as folder:
            torch.save({"model_state_dict": state}, Path(folder) / "model_10.pt")
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "legged_lab/scripts/save_model.py"),
                    "--load_run",
                    folder,
                    "--robot_type",
                    "k1",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            policy = torch.jit.load(str(Path(folder) / "exported/exported_policy_k1.pt"))
            sample = torch.randn(1, 690)
            torch.testing.assert_close(policy(sample), actor(sample))


if __name__ == "__main__":
    unittest.main()

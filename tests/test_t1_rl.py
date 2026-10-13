"""CPU checks for RL/AMP separation and training-to-MuJoCo observation parity.

Run: python -m unittest discover -s tests -v
Isaac Lab is not required; only the environment's simulator boundary is stubbed.
"""

import ast
import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import MagicMock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def load_definitions(path, namespace, names):
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    exec(compile(tree, str(path), 'exec'), namespace)
    return namespace


rl_ns = load_definitions(ROOT / 'legged_lab/envs/booster/t1_rl_env.py',
                         {'torch': torch, 'VecEnv': object, 'T1RLFlatEnvCfg': object}, {'T1RLEnv'})
reward_ns = load_definitions(ROOT / 'legged_lab/mdp/rewards.py',
                             {'torch': torch}, {'feet_swing', 'base_height', 'upper_body_pose',
                                                 'arm_swing', 'upper_body_pose_without_swing', 'roll_orientation_l2',
                                                 '_roll_yaw_from_quat', 'feet_roll', 'feet_yaw_diff', 'feet_yaw_mean'})
spec = importlib.util.spec_from_file_location('sim2sim_rl', ROOT / 'legged_lab/scripts/sim2sim_rl.py')
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)


class RLTests(unittest.TestCase):
    def test_deployment_gravity_uses_inverse_body_rotation(self):
        # A yaw rotation leaves gravity unchanged; a 90-degree roll points it along -Y.
        gravity = np.array([0., 0., -1.])
        half_angle = np.pi / 4
        roll = np.array([np.sin(half_angle), 0., 0., np.cos(half_angle)])
        yaw = np.array([0., 0., np.sin(half_angle), np.cos(half_angle)])
        np.testing.assert_allclose(sim.quat_rotate_inverse(roll, gravity), [0., -1., 0.], atol=1e-7)
        np.testing.assert_allclose(sim.quat_rotate_inverse(yaw, gravity), gravity, atol=1e-7)
        np.testing.assert_allclose(sim.quat_rotate_inverse(-roll, gravity), [0., -1., 0.], atol=1e-7)

    def test_feet_orientation_rewards_and_yaw_wrap(self):
        def quat(degrees, axis):
            angle = torch.deg2rad(torch.tensor(degrees, dtype=torch.float32)) / 2
            result = torch.zeros(*angle.shape, 4)
            result[..., 0] = angle.cos()
            result[..., axis] = angle.sin()
            return result

        # Opposite foot rolls add; the middle body is deliberately not a foot.
        data = NS(body_quat_w=quat([[10., 90., -10.]], 1), root_quat_w=quat([0.], 3))
        env = NS(robot=NS(data=data), feet_body_ids=[0, 2])
        expected = 2 * torch.deg2rad(torch.tensor(10.)).square()
        torch.testing.assert_close(reward_ns['feet_roll'](env), expected.unsqueeze(0))

        # +/-179 degrees are two degrees apart, with a mean heading of 180.
        # A shared turn of both feet and trunk must not introduce a penalty.
        data.body_quat_w = quat([[179., 0., -179.], [40., 0., 40.], [10., 0., 10.]], 3)
        data.root_quat_w = quat([180., 40., 0.], 3)
        diff = reward_ns['feet_yaw_diff'](env)
        mean = reward_ns['feet_yaw_mean'](env)
        torch.testing.assert_close(diff, torch.deg2rad(torch.tensor([2., 0., 0.])).square(), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(mean, torch.deg2rad(torch.tensor([0., 0., 10.])).square(), atol=1e-6, rtol=1e-5)
        # Quaternion sign must not change the represented orientation.
        data.body_quat_w *= -1
        data.root_quat_w *= -1
        torch.testing.assert_close(reward_ns['feet_yaw_diff'](env), diff)
        torch.testing.assert_close(reward_ns['feet_yaw_mean'](env), mean)

    def test_roll_penalty_is_symmetric_and_ignores_pure_pitch(self):
        roll = torch.deg2rad(torch.tensor([0., 5., -5., 10., 0.]))
        pitch = torch.deg2rad(torch.tensor([0., 0., 0., 0., 15.]))
        gravity = torch.stack((pitch.sin(), -pitch.cos() * roll.sin(), -pitch.cos() * roll.cos()), dim=-1)
        env = NS(robot=NS(data=NS(projected_gravity_b=gravity)))
        reward = reward_ns['roll_orientation_l2'](env)
        self.assertEqual(reward.shape, (5,))
        self.assertEqual(reward[0], 0.)
        self.assertEqual(reward[4], 0.)
        self.assertEqual(reward[1], reward[2])
        self.assertGreater(reward[3], reward[1])
        self.assertAlmostEqual((-10 * reward[1]).item(), -0.0759612, places=6)

    def test_embedded_parameters_match_training_asset(self):
        # Read the actual asset definitions without requiring Isaac Lab to import.
        tree = ast.parse((ROOT / 'legged_lab/assets/booster_t1/booster.py').read_text())
        asset = next(n.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == 'T1_CFG')
        fields = {k.arg: k.value for k in asset.keywords}
        initial = {k.arg: ast.literal_eval(k.value) for k in fields['init_state'].keywords}
        actuators = [{k.arg: ast.literal_eval(k.value) for k in call.keywords}
                     for call in fields['actuators'].values]
        cfg = sim.get_robot_preset("t1")
        self.assertEqual(cfg['init_pos'], list(initial['pos']))
        model = ET.parse(ROOT / cfg['model_path']).getroot()
        motors = list(model.find('actuator'))
        joint_names = [motor.get('joint') for motor in motors]
        # Fixed mappings assume qpos, qvel, and actuators share XML joint order.
        self.assertEqual(joint_names, [j.get('name') for j in model.find('worldbody').iter('joint')
                                       if j.get('type') != 'free'])
        # Isaac Lab enumerates articulations breadth-first.
        bodies = list(model.find('worldbody').findall('body'))
        training_names = []
        while bodies:
            training_names.extend(j.get('name') for body in bodies for j in body.findall('joint')
                                  if j.get('type') != 'free')
            bodies = [child for body in bodies for child in body.findall('body')]
        mapped_names = [joint_names[i] for i in cfg['mujoco_to_isaac_idx']]
        self.assertEqual(mapped_names, training_names)
        np.testing.assert_array_equal(np.array(cfg['mujoco_to_isaac_idx'])[cfg['isaac_to_mujoco_idx']],
                                      np.arange(cfg['num_action']))
        for i, name in enumerate(training_names):
            default = next((v for pattern, v in initial['joint_pos'].items() if re.fullmatch(pattern, name)), 0.)
            default_from_preset = next((v for pattern, v in cfg['default_joint_angles'].items()
                                        if pattern in name), cfg['default_joint_angles']['default'])
            self.assertAlmostEqual(default_from_preset, default)
            actuator = next(a for a in actuators if any(re.fullmatch(p, name) for p in a['joint_names_expr']))
            for key in ('stiffness', 'damping', 'effort_limit_sim', 'armature'):
                value = actuator[key]
                if isinstance(value, dict):
                    value = next(v for pattern, v in value.items() if re.fullmatch(pattern, name))
                preset_value = cfg[key]
                if isinstance(preset_value, dict):
                    preset_value = next(v for pattern, v in preset_value.items() if pattern in name)
                else:
                    preset_value = preset_value[i]
                self.assertAlmostEqual(preset_value, value)

    def make_env(self):
        env = rl_ns['T1RLEnv'].__new__(rl_ns['T1RLEnv'])
        env.device = 'cpu'
        env.num_envs = 3
        env.cfg = NS(gait_command_threshold=0.05, gait_frequency_range=(1., 2.),
                     sim=NS(decimation=4), scene=NS(terrain_generator=None))
        env.command_generator = NS(command=torch.tensor([[0., 0., 0.], [0.5, 0., 0.], [0., 0., 0.5]]))
        env.gait_phase = torch.tensor([0.25, 0.25, 0.75])
        env.gait_frequency = torch.full((3,), 1.5)
        env.step_dt = 0.02
        data = NS(root_ang_vel_b=torch.zeros(3, 3), projected_gravity_b=torch.zeros(3, 3),
                  root_lin_vel_b=torch.zeros(3, 3), joint_pos=torch.zeros(3, 21),
                  default_joint_pos=torch.zeros(3, 21), joint_vel=torch.zeros(3, 21),
                  default_joint_vel=torch.zeros(3, 21))
        env.robot = NS(data=data)
        env.contact_sensor = NS(data=NS(net_forces_w_history=torch.zeros(3, 3, 2, 3)))
        env.feet_cfg = NS(body_ids=[0, 1])
        env.obs_scales = NS(**{k: 1. for k in ['ang_vel', 'projected_gravity', 'commands',
                                             'joint_pos', 'joint_vel', 'actions', 'lin_vel']})
        env.action_buffer = MagicMock()
        env.action_buffer._circular_buffer.buffer = torch.zeros(3, 2, 21)
        for key in ['avg_feet_force_per_step', 'avg_feet_speed_per_step',
                    'filtered_lin_vel', 'filtered_ang_vel']:
            setattr(env, key, torch.ones(3, 3))
        env.delay_substeps = torch.zeros(3, dtype=torch.long)
        env.episode_length_buf = torch.ones(3, dtype=torch.long)
        env.time_out_buf = torch.zeros(3, dtype=torch.bool)
        env.last_dof_targets = torch.ones(3, 21)
        env.sim_step_counter = 0
        env.extras = {}
        env.scene = MagicMock()
        env.sim = MagicMock()
        env.event_manager = MagicMock()
        env.event_manager.available_modes = ['reset']
        env.reward_manager = MagicMock()
        env.reward_manager.reset.return_value = {}
        env.actor_obs_buffer = MagicMock()
        env.critic_obs_buffer = MagicMock()
        env.command_generator.reset = MagicMock()
        return env

    def test_clock_standing_turning_and_reset(self):
        env = self.make_env()
        actor, critic = env.compute_current_observations()
        self.assertEqual(actor.shape, (3, 74))
        self.assertEqual(critic.shape, (3, 79))
        torch.testing.assert_close(actor[:, -2:], torch.tensor([[0., 0.], [0., 1.], [0., -1.]]), atol=1e-6, rtol=0)
        env.advance_gait()
        torch.testing.assert_close(env.gait_phase, torch.tensor([0.25, 0.28, 0.78]))
        env.reset(torch.tensor([1]))
        self.assertEqual(env.gait_phase[1].item(), 0.)
        self.assertAlmostEqual(env.gait_phase[2].item(), .78, places=6)
        self.assertTrue(1 <= env.gait_frequency[1] <= 2)

    def test_swing_reward_uses_left_right_contact_and_standing_mask(self):
        env = self.make_env()
        env.gait_feet_ids = [1, 0]  # Sensor ordering is deliberately reversed.
        forces = torch.zeros(3, 2, 3)
        forces[2, 0, 2] = 10.0
        env.contact_sensor = NS(data=NS(net_forces_w=forces))
        torch.testing.assert_close(reward_ns['feet_swing'](env, .2), torch.tensor([0., 1., 0.]))

    def test_deployment_observations_and_clock_match_training(self):
        env = self.make_env()
        tree = ast.parse((ROOT / 'legged_lab/scripts/sim2sim_rl.py').read_text())
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
        loop = next(node for node in ast.walk(main) if isinstance(node, ast.While))
        control = next(node for node in loop.body if isinstance(node, ast.If)
                       and isinstance(node.test, ast.Compare)
                       and isinstance(node.test.left, ast.BinOp))
        code = compile(ast.Module(body=[control], type_ignores=[]), '<sim2sim control>', 'exec')
        inputs = []

        def policy(obs):
            inputs.append(obs.clone())
            return torch.zeros(1, 21)

        cfg = sim.get_robot_preset('t1')
        state = dict(np=np, torch=torch, policy=policy, robot_preset=cfg,
                     num_action=21, num_obs_per_step=74, dt=.005, decimation=4,
                     gait_frequency=1.5, gait_phase=.25, gait_active=False,
                     base_ang_vel=np.zeros(3), projected_gravity=np.zeros(3),
                     lin_vel_x=.5, lin_vel_y=0., ang_vel_yaw=0.,
                     dof_pos=np.zeros(21), default_dof_pos=np.zeros(21), dof_vel=np.zeros(21),
                     actions=np.zeros(21), obs_history=np.zeros(740, dtype=np.float32),
                     mujoco_to_isaac_idx=cfg['mujoco_to_isaac_idx'])
        for step in range(5):
            state['it'] = step * 4
            exec(code, state)
            actor, _ = env.compute_current_observations()
            np.testing.assert_allclose(inputs[-1][-74:].numpy(), actor[1].numpy(), atol=1e-6)
            # Like sim2sim.py, history starts at zero and rolls in one frame at a time.
            history = inputs[-1].numpy().reshape(10, 74)
            np.testing.assert_array_equal(history[:9 - step], 0.)
            for i, previous in enumerate(inputs):
                np.testing.assert_array_equal(history[9 - step + i], previous[-74:].numpy())
            env.advance_gait()

    def test_deployment_smoothing_and_action_mapping_match_reference(self):
        tree = ast.parse((ROOT / 'legged_lab/scripts/sim2sim_rl.py').read_text())
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
        loop = next(node for node in ast.walk(main) if isinstance(node, ast.While))
        start = next(i for i, node in enumerate(loop.body) if isinstance(node, ast.Assign)
                     and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'smoothed_actions')
        code = compile(ast.Module(body=loop.body[start:start + 3], type_ignores=[]), '<sim2sim smoothing>', 'exec')
        cfg = sim.get_robot_preset('t1')
        for factor in (0., .5):
            actions = np.linspace(-1., 1., 21)
            state = dict(np=np, args=NS(smooth_factor=factor), num_action=21,
                         actions=actions, smoothed_actions=np.zeros(21),
                         default_dof_pos=np.zeros(21), dof_targets=np.zeros(21),
                         action_scale=.25, isaac_to_mujoco_idx=cfg['isaac_to_mujoco_idx'])
            for step in range(1, 4):
                exec(code, state)
                expected = actions * (1 - factor ** step)
                np.testing.assert_allclose(state['smoothed_actions'], expected)
                np.testing.assert_allclose(state['dof_targets'], .25 * expected[cfg['isaac_to_mujoco_idx']])

    def test_rl_reset_is_selective_and_uses_events(self):
        env = self.make_env()
        env.reset(torch.tensor([0, 2]))
        torch.testing.assert_close(env.gait_phase, torch.tensor([0., .25, 0.]))
        torch.testing.assert_close(env.episode_length_buf, torch.tensor([0, 1, 0]))
        torch.testing.assert_close(env.last_dof_targets[[0, 2]], torch.zeros(2, 21))
        torch.testing.assert_close(env.filtered_lin_vel[1], torch.ones(3))
        env.event_manager.apply.assert_called_once()
        env.command_generator.reset.assert_called_once()
        env.actor_obs_buffer.reset.assert_called_once()
        self.assertFalse(hasattr(env, 'amp_loader'))
        env.reset(torch.tensor([], dtype=torch.long))
        env.event_manager.apply.assert_called_once()

    def test_step_runs_control_and_returns_ppo_observations(self):
        env = self.make_env()
        env.physics_dt = .005
        env.clip_actions = 1.
        env.action_scale = .25
        env.headless = True
        env.num_dofs = env.num_actions = 21
        env.dof_targets = torch.zeros(3, 21)
        env.action_buffer.compute.side_effect = lambda actions: actions
        env.robot.set_joint_position_target = MagicMock()
        env.robot.data.root_ang_vel_w = torch.zeros(3, 3)
        env.robot.data.body_lin_vel_w = torch.zeros(3, 2, 3)
        env.contact_sensor.data.net_forces_w = torch.zeros(3, 2, 3)
        env.feet_body_ids = [0, 1]
        env.command_generator.compute = MagicMock()
        env.check_reset = lambda: (torch.zeros(3, dtype=torch.bool), torch.zeros(3, dtype=torch.bool))
        env.compute_observations = env.compute_current_observations
        env.reward_manager.compute.return_value = torch.ones(3)
        obs, rewards, dones, extras = env.step(torch.full((3, 21), 2.))
        self.assertEqual(obs.shape, (3, 74))
        self.assertEqual(extras['observations']['critic'].shape, (3, 79))
        self.assertEqual(env.sim.step.call_count, 4)
        self.assertEqual(env.sim_step_counter, 4)
        torch.testing.assert_close(env.dof_targets, torch.full((3, 21), .25))
        torch.testing.assert_close(env.gait_phase, torch.tensor([.25, .28, .78]))
        torch.testing.assert_close(rewards, torch.ones(3))
        self.assertFalse(dones.any())
        self.assertNotIn('terminal_amp_states', extras)

    def test_rl_has_no_amp_task_dependency(self):
        for filename in ('t1_rl_env.py', 't1_rl_cfg.py'):
            tree = ast.parse((ROOT / 'legged_lab/envs/booster' / filename).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn('t1_amp_env', node.module or '')
                    self.assertNotIn('t1_amp_cfg', node.module or '')
                if isinstance(node, ast.Name):
                    self.assertNotIn(node.id, ('T1AMPEnv', 'T1AMPFlatEnvCfg', 'AMPLoader'))
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, ('enable_amp', 'amp_loader', 'amp_motion_files'))
        self.assertEqual(rl_ns['T1RLEnv'].__bases__, (object,))  # VecEnv boundary stub

    def test_arm_swing_follows_hips_instead_of_air_time_clock(self):
        env = self.make_env()
        env.shoulder_pitch_ids = [4, 1]
        env.hip_pitch_ids = [7, 2]
        env.command_generator.command[:] = torch.tensor([[1., 0., 0.], [-1., 0., 0.], [1., 0., 0.]])
        env.robot.data.default_joint_pos[:, env.shoulder_pitch_ids] = .2
        env.robot.data.default_joint_pos[:, env.hip_pitch_ids] = -.2
        # Left leg forward / right backward, reversed gait, then common crouching.
        env.robot.data.joint_pos[:, env.hip_pitch_ids] = torch.tensor([[-.4, 0.], [0., -.4], [-.5, -.5]])
        env.robot.data.joint_vel[:, env.hip_pitch_ids] = torch.tensor([[-1., 1.], [1., -1.], [-1., -1.]])
        offset = .35 * torch.tanh(torch.tensor(.2 / .35))
        velocity = 1 - torch.tanh(torch.tensor(.2 / .35)).square()
        env.robot.data.joint_pos[:, env.shoulder_pitch_ids] = torch.tensor([
            [.2 + offset, .2 - offset], [.2 - offset, .2 + offset], [.2, .2]])
        env.robot.data.joint_vel[:, env.shoulder_pitch_ids] = torch.tensor([
            [velocity, -velocity], [-velocity, velocity], [0., 0.]])
        params = dict(max_amplitude=.35, hip_gain=1., position_std=.25, velocity_std=2.)
        torch.testing.assert_close(reward_ns['arm_swing'](env, **params), torch.ones(3))
        # Changing the arbitrary unloading clock must not change arm targets.
        env.gait_phase[:] = torch.tensor([.75, .25, .5])
        torch.testing.assert_close(reward_ns['arm_swing'](env, **params), torch.ones(3))
        # The same-side arm moving with its leg should score worse.
        env.robot.data.joint_pos[:, env.shoulder_pitch_ids] = torch.tensor([
            [.2 - offset, .2 + offset], [.2 + offset, .2 - offset], [.2, .2]])
        self.assertTrue((reward_ns['arm_swing'](env, **params)[:2] < 1.).all())

    def test_arm_target_saturation_has_consistent_velocity(self):
        env = self.make_env()
        env.shoulder_pitch_ids = [4, 1]
        env.hip_pitch_ids = [7, 2]
        env.command_generator.command[:, 0] = .5
        excursion = torch.tensor([.1, .4, 1.])
        env.robot.data.joint_pos[:, env.hip_pitch_ids] = torch.stack((-excursion, excursion), -1)
        env.robot.data.joint_vel[:, env.hip_pitch_ids] = torch.tensor([[-1., 1.]]).repeat(3, 1)
        target = .35 * torch.tanh(excursion / .35)
        eps = 1e-4
        derivative = (.35 * torch.tanh((excursion + eps) / .35) - .35 * torch.tanh((excursion - eps) / .35)) / (2 * eps)
        env.robot.data.joint_pos[:, env.shoulder_pitch_ids] = torch.stack((target, -target), -1)
        env.robot.data.joint_vel[:, env.shoulder_pitch_ids] = torch.stack((derivative, -derivative), -1)
        reward = reward_ns['arm_swing'](env, max_amplitude=.35, hip_gain=1., position_std=.25, velocity_std=2.)
        torch.testing.assert_close(reward, torch.ones(3), atol=1e-6, rtol=0.)
        self.assertTrue((target.abs() < .35).all())

    def test_arm_posture_does_not_penalize_swing_and_turning_targets_rest(self):
        env = self.make_env()
        env.shoulder_pitch_ids = [0, 1]
        env.upper_body_posture_ids = [2, 3, 4]
        env.hip_pitch_ids = [7, 8]
        env.command_generator.command[:] = torch.tensor([[0., 0., 0.], [0., .5, 0.], [0., 0., .5]])
        params = dict(max_amplitude=.35, hip_gain=1., position_std=.25, velocity_std=2.)
        torch.testing.assert_close(reward_ns['arm_swing'](env, **params), torch.ones(3))
        env.robot.data.joint_pos[:, 0] = .35
        self.assertTrue((reward_ns['arm_swing'](env, **params) < 1.).all())
        torch.testing.assert_close(reward_ns['upper_body_pose_without_swing'](env), torch.zeros(3))
        env.robot.data.joint_pos[:, 2] = .5
        torch.testing.assert_close(reward_ns['upper_body_pose_without_swing'](env), torch.full((3,), .25))


if __name__ == '__main__':
    unittest.main()

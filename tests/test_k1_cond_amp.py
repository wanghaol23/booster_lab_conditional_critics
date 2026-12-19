"""Comprehensive CPU unit tests for K1 Conditional AMP (Exp 3 & Exp 4) + Exp 1/2 regression."""

import glob
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "rsl_rl") not in sys.path:
    sys.path.insert(0, str(ROOT / "rsl_rl"))

import torch  # noqa: E402
from rsl_rl.algorithms.amp_ppo import AMPPPO  # noqa: E402
from rsl_rl.modules.actor_critic import ActorCritic  # noqa: E402
from rsl_rl.modules.discriminator import (  # noqa: E402
    ConditionalWassersteinDiscriminator,
    WassersteinDiscriminator,
)
from rsl_rl.storage.replay_buffer import ReplayBuffer  # noqa: E402
from rsl_rl.utils.amp_gating import (  # noqa: E402
    MODES,
    NUM_MODES,
    CommandModeGating,
    classify_velocity_windows_torch,
)
from rsl_rl.utils.motion_loader import AMPLoader  # noqa: E402
from rsl_rl.utils.utils import Normalizer  # noqa: E402


class TestConditionalAMP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        motion_dir = ROOT / "legged_lab" / "envs" / "booster" / "datasets" / "k1_motion_amp"
        cls.motion_files = sorted(glob.glob(str(motion_dir / "*.txt")))
        diag_path = ROOT / "docs" / "k1_amp_data_diagnosis.json"
        cls.exp2_weights = json.loads(diag_path.read_text(encoding="utf-8"))["exp2_motion_weights"]
        cls.loader = AMPLoader(
            device="cpu",
            time_between_frames=0.02,
            num_preload_transitions=600,
            preload_transition_steps=5,
            motion_files=cls.motion_files,
            joint_size=20,
            target_end_size=12,
            motion_weights_override=cls.exp2_weights,
        )

    def test_command_mode_gating_deadzone_and_ood(self):
        gating = CommandModeGating("cpu", temperature=0.60, ood_radius=1.8, ood_sigma=1.4, min_gamma=0.25)
        cmds = torch.tensor(
            [
                [0.0, 0.0, 0.0],       # stand
                [0.0, 0.15, 0.0],      # low-speed left sidestep (deadzone target)
                [0.0, -0.15, 0.0],     # low-speed right sidestep
                [0.6, 0.0, 0.0],       # walk_fwd
                [1.6, 0.0, 0.0],       # run_fwd
                [-0.7, 0.0, 0.0],      # backward
                [0.0, 0.0, 1.2],       # turn
                [-1.0, -0.6, 2.0],     # extreme OOD combo
            ],
            dtype=torch.float32,
        )
        alpha, gamma = gating.compute_gating(cmds)
        self.assertEqual(tuple(alpha.shape), (8, NUM_MODES))
        self.assertEqual(tuple(gamma.shape), (8,))
        self.assertTrue(torch.allclose(alpha.sum(dim=-1), torch.ones(8), atol=1e-5))
        # Verify each canonical command picks its intended mode
        self.assertGreater(alpha[0, 0].item(), 0.85)   # stand
        self.assertGreater(alpha[1, 4].item(), 0.75)   # +0.15 -> sidestep
        self.assertGreater(alpha[2, 4].item(), 0.75)   # -0.15 -> sidestep
        self.assertTrue(torch.allclose(alpha[1], alpha[2], atol=1e-5))  # L/R symmetry
        self.assertGreater(alpha[3, 1].item(), 0.90)   # walk_fwd
        self.assertGreater(alpha[4, 2].item(), 0.90)   # run_fwd
        self.assertGreater(alpha[5, 3].item(), 0.95)   # backward
        self.assertGreater(alpha[6, 5].item(), 0.95)   # turn
        # In-distribution gamma == 1.0, extreme OOD decays smoothly
        self.assertAlmostEqual(gamma[0].item(), 1.0, places=4)
        self.assertLess(gamma[7].item(), 0.65)
        self.assertGreaterEqual(gamma[7].item(), 0.25)

    def test_motion_loader_mode_buckets_and_mismatch_sampling(self):
        # All 6 mode buckets must be populated under exp2 weights
        for k, cnt in enumerate(self.loader.mode_counts):
            self.assertGreater(cnt, 0, f"Mode bucket {MODES[k]} is empty!")

        # Exact same-mode match check
        target_modes = torch.arange(NUM_MODES).repeat_interleave(16)
        matched_obs = self.loader.sample_by_mode(target_modes)
        self.assertEqual(tuple(matched_obs.shape), (len(target_modes), 290))
        # Recover 5-frame mean (vx, vy, wz) from flattened 290-dim AMP obs (frame width 58; lin_vel at 32:35, ang_vel at 35:38)
        frames = matched_obs.view(-1, 5, 58)
        mv = frames[:, :, 32:35].mean(dim=1)
        mw = frames[:, :, 35:38].mean(dim=1)
        reclassified = classify_velocity_windows_torch(mv[:, 0], mv[:, 1], mw[:, 2])
        self.assertTrue(torch.equal(reclassified, target_modes))

        # Exact mismatch check: every sample must come from j != k
        mismatch_obs = self.loader.sample_mismatched_by_mode(target_modes)
        self.assertEqual(tuple(mismatch_obs.shape), (len(target_modes), 290))
        mframes = mismatch_obs.view(-1, 5, 58)
        mmv = mframes[:, :, 32:35].mean(dim=1)
        mmw = mframes[:, :, 35:38].mean(dim=1)
        mreclassified = classify_velocity_windows_torch(mmv[:, 0], mmv[:, 1], mmw[:, 2])
        self.assertTrue(torch.all(mreclassified != target_modes))

    def test_replay_buffer_with_cond_wraparound(self):
        buf = ReplayBuffer(obs_dim=4, buffer_size=10, device="cpu", cond_dim=6)
        for step in range(3):
            s = torch.full((4, 4), float(step + 1))
            c = torch.full((4, 6), float(step + 1))
            buf.insert(s, conds=c)
        self.assertEqual(buf.num_samples, 10)
        for bs, bc in buf.feed_forward_generator_with_cond(3, 8):
            self.assertEqual(tuple(bs.shape), (8, 4))
            self.assertEqual(tuple(bc.shape), (8, 6))
            # State and cond must remain strictly aligned even after ring wraparound
            self.assertTrue(torch.allclose(bs[:, 0], bc[:, 0]))

    def _run_amp_ppo_cycle(self, cond_cfg):
        num_envs, num_steps = 16, 4
        policy = ActorCritic(690, 740, 20, actor_hidden_dims=[64, 32], critic_hidden_dims=[64, 32])
        normalizer = Normalizer(290)
        if cond_cfg is not None:
            disc = ConditionalWassersteinDiscriminator(
                290, amp_reward_coef=0.3, hidden_layer_sizes=[64, 32], device="cpu",
                num_heads=NUM_MODES, task_reward_lerp=0.7,
            )
            gating = CommandModeGating("cpu")
        else:
            disc = WassersteinDiscriminator(
                290, amp_reward_coef=0.3, hidden_layer_sizes=[64, 32], device="cpu", task_reward_lerp=0.7,
            )
            gating = None

        alg = AMPPPO(
            policy=policy,
            discriminator=disc,
            amp_data=self.loader,
            amp_normalizer=normalizer,
            amp_transition_steps=5,
            amp_replay_buffer_size=512,
            amp_conditional_cfg=cond_cfg,
            num_learning_epochs=2,
            num_mini_batches=2,
            device="cpu",
        )
        alg.init_storage("rl", num_envs, num_steps, [690], [740], [20])

        before_actor = policy.actor[0].weight.detach().clone()
        before_head = disc.amp_linear.weight.detach().clone()

        # Simulate 4 rollout steps with diverse commands covering all 6 modes
        diverse_cmds = torch.tensor(
            [
                [0.0, 0.0, 0.0], [0.0, 0.15, 0.0], [0.6, 0.0, 0.0], [1.6, 0.0, 0.0],
                [-0.7, 0.0, 0.0], [0.0, 0.4, 0.0], [0.0, -0.4, 0.0], [0.0, 0.0, 1.2],
            ] * 2,
            dtype=torch.float32,
        )
        for _ in range(num_steps):
            obs = torch.randn(num_envs, 690)
            cobs = torch.randn(num_envs, 740)
            amp_hist = torch.randn(num_envs, 5, 58)
            alg.act(obs, cobs, amp_hist[:, -1, :])
            task_r = torch.randn(num_envs)
            dones = torch.zeros(num_envs)
            infos = {"time_outs": torch.zeros(num_envs)}
            if gating is not None:
                alpha, gamma = gating.compute_gating(diverse_cmds)
                r, amp_r, _ = disc.predict_amp_reward(
                    amp_hist, task_r, normalizer=normalizer, mode_weights=alpha, ood_gamma=gamma
                )
                self.assertEqual(tuple(r.shape), (num_envs,))
                self.assertEqual(tuple(amp_r.shape), (num_envs,))
                alg.process_env_step(r, dones, infos, amp_hist, amp_cond=alpha)
            else:
                r, _, _ = disc.predict_amp_reward(amp_hist, task_r, normalizer=normalizer)
                alg.process_env_step(r, dones, infos, amp_hist)

        alg.compute_returns(torch.randn(num_envs, 740))
        loss_dict = alg.update()

        for k, v in loss_dict.items():
            self.assertTrue(torch.isfinite(torch.tensor(v)), f"Non-finite loss {k}={v}")
        self.assertGreater((policy.actor[0].weight - before_actor).abs().max().item(), 0.0)
        self.assertGreater((disc.amp_linear.weight - before_head).abs().max().item(), 0.0)
        return loss_dict

    def test_end_to_end_unconditional_regression(self):
        loss_dict = self._run_amp_ppo_cycle(cond_cfg=None)
        self.assertIn("amp", loss_dict)
        self.assertNotIn("amp_mismatch_pred", loss_dict)

    def test_end_to_end_exp3_conditional_amp(self):
        loss_dict = self._run_amp_ppo_cycle(
            cond_cfg={"enabled": True, "num_heads": 6, "mismatch_neg_weight": 0.0}
        )
        self.assertNotIn("amp_mismatch_pred", loss_dict)
        for m in MODES:
            self.assertIn(f"amp_head_{m}_pol", loss_dict)

    def test_end_to_end_exp4_with_mismatch_negatives(self):
        loss_dict = self._run_amp_ppo_cycle(
            cond_cfg={"enabled": True, "num_heads": 6, "mismatch_neg_weight": 0.25}
        )
        self.assertIn("amp_mismatch_pred", loss_dict)
        for m in MODES:
            self.assertIn(f"amp_head_{m}_pol", loss_dict)


if __name__ == "__main__":
    unittest.main()

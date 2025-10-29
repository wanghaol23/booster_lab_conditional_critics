import argparse
import os
import torch
import glob


def main():
    parser = argparse.ArgumentParser(description="Save trained model to a specified path.")
    parser.add_argument(
        "--load_run",
        type=str,
        required=True,
        help="Path to the run directory (e.g., 'logs/experiment_1/').",
    )
    parser.add_argument(
        "--step_num",
        type=str,
        required=False,
        default=None,
        help="Step number to load the model from.",
    )
    args = parser.parse_args()

    run_folder = args.load_run
    model_files = glob.glob(os.path.join(run_folder, "model_*.pt"))
    if not model_files:
        raise FileNotFoundError(f"No model_*.pt files found in {run_folder}")

    def extract_step(filename):
        basename = os.path.basename(filename)
        try:
            step_str = basename.split("model_")[1].split(".pt")[0]
            return int(step_str)
        except Exception:
            return -1

    model_files = [(extract_step(f), f) for f in model_files]
    model_files = [item for item in model_files if item[0] != -1]
    if not model_files:
        raise ValueError("No valid model_*.pt files found.")

    if args.step_num is not None:
        step_num = int(args.step_num)
        matching_files = [f for f in model_files if f[0] == step_num]
        if not matching_files:
            raise ValueError(f"No model file found for step {step_num}")
        run_path = matching_files[0][1]
        print(f"Loading model from: {run_path}")
    else:
        max_step_file = max(model_files, key=lambda x: x[0])[1]
        run_path = max_step_file
        print(f"Loading latest model from: {run_path}")

    loaded_dict = torch.load(run_path, weights_only=False)

    # # print contents of loaded_dict[model_state_dict]
    # print("Keys in loaded_dict['model_state_dict']:")
    # for key in loaded_dict.get("model_state_dict", {}):
    #     print(f"  {key}: type={type(loaded_dict['model_state_dict'][key])}, shape={getattr(loaded_dict['model_state_dict'][key], 'shape', 'N/A')}")

    # # print contents of loaded_dict['obs_norm_state_dict']
    # print("Keys in loaded_dict['obs_norm_state_dict']:")
    # for key in loaded_dict.get("obs_norm_state_dict", {}):
    #     print(f"  {key}: type={type(loaded_dict['obs_norm_state_dict'][key])}, shape={getattr(loaded_dict['obs_norm_state_dict'][key], 'shape', 'N/A')}")

    class ActorCritic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = torch.nn.Sequential(
                torch.nn.Linear(720, 512),
                torch.nn.ELU(),
                torch.nn.Linear(512, 256),
                torch.nn.ELU(),
                torch.nn.Linear(256, 128),
                torch.nn.ELU(),
                torch.nn.Linear(128, 21)
            )
            self.critic = torch.nn.Sequential(
                torch.nn.Linear(770, 512),
                torch.nn.ELU(),
                torch.nn.Linear(512, 256),
                torch.nn.ELU(),
                torch.nn.Linear(256, 128),
                torch.nn.ELU(),
                torch.nn.Linear(128, 1)
            )
            self.std = torch.nn.Parameter(torch.zeros(21), requires_grad=True)

        def forward(self, x):
            return self.actor(x)

    class ObsNormalizer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._mean = torch.nn.Parameter(torch.zeros(1, 720), requires_grad=False)
            self._var = torch.nn.Parameter(torch.ones(1, 720), requires_grad=False)
            self._std = torch.nn.Parameter(torch.ones(1, 720), requires_grad=False)
            self.count = torch.nn.Parameter(torch.tensor(0.), requires_grad=False)

        def forward(self, x):
            return (x - self._mean) / (self._std + 1e-8)

    actor_critic = ActorCritic()
    obs_normalizer = ObsNormalizer()
    actor_critic.load_state_dict(loaded_dict["model_state_dict"])
    obs_norm_state = loaded_dict.get("obs_norm_state_dict", {})
    for name, param in obs_normalizer.named_parameters():
        if name in obs_norm_state:
            param.data.copy_(obs_norm_state[name])

    class PolicyWrapper(torch.nn.Module):
        def __init__(self, actor, obs_normalizer):
            super().__init__()
            self.actor = actor
            self.obs_normalizer = obs_normalizer

        def forward(self, x):
            x_norm = self.obs_normalizer(x)
            return self.actor(x_norm)

    export_model_dir = os.path.join(run_folder, "exported")
    os.makedirs(export_model_dir, exist_ok=True)

    policy_cpu = PolicyWrapper(actor_critic.actor, obs_normalizer).to("cpu")
    policy_cpu.eval()
    script_module = torch.jit.script(policy_cpu)
    script_module.save(os.path.join(export_model_dir, f"exported_policy.pt"))
    print(f'[INFO] Exported JIT policy to: {os.path.join(export_model_dir, f"exported_policy.pt")}')


if __name__ == "__main__":
    main()

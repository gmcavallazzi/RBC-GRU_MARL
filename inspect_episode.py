import numpy as np
import torch
from utils import load_config
from env_rbc_multi import RBCMultiAgentEnv
from models import SharedPolicyMADDPG

config = load_config('config_rbc.yaml')
device = 'cpu'
env = RBCMultiAgentEnv(config)
env.warm_up_to_steady_state()

policy = SharedPolicyMADDPG(config, device=device)
ckpt = torch.load('checkpoints_rbc_multi/best_checkpoint.pth', map_location=device, weights_only=False)
policy.load_state_dict(ckpt['policy'])
policy.actor.eval()

n_agents = env.n_segments
observations, _ = env.reset()

for step in range(1, 201):
    obs_arr = np.stack([observations[f"agent_{i}"] for i in range(n_agents)])
    with torch.no_grad():
        actions_arr = policy.select_actions(torch.FloatTensor(obs_arr))
    actions_dict = {f"agent_{i}": actions_arr[i] for i in range(n_agents)}
    next_observations, _, _, _, infos = env.step(actions_dict)
    info = infos.get("agent_0", {})
    observations = next_observations

    if step in (100, 200):
        T_np = env.solver.get_fields()[2].cpu().numpy()
        seg_temps = np.array(info.get('segment_temps', []))
        print(f"\n=== Step {step} | Nu={info.get('nusselt', float('nan')):.4f} ===")
        print(f"T global:         min={T_np.min():.4f}  max={T_np.max():.4f}  mean={T_np.mean():.4f}")
        print(f"T row 0 (bottom): min={T_np[0].min():.4f}  max={T_np[0].max():.4f}  mean={T_np[0].mean():.4f}")
        print(f"T row -1 (top):   min={T_np[-1].min():.4f}  max={T_np[-1].max():.4f}  mean={T_np[-1].mean():.4f}")
        print(f"Column-avg profile: {np.round(T_np.mean(axis=1), 4)}")
        print(f"Wall T (T_H+pert): min={2+seg_temps.min():.4f}  max={2+seg_temps.max():.4f}  mean={2+seg_temps.mean():.4f}")
        E = float(np.mean(seg_temps**2))
        A_sine = np.sqrt(2 * E)
        print(f"Actuation energy E = mean(pert²) = {E:.6f}  →  equivalent sine amplitude A = sqrt(2E) = {A_sine:.4f}")

env.close()

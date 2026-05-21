"""
Train multi-agent (MARL) MADDPG for double-diffusive convection control.
Agents control bottom-wall salinity to maximize heat transfer (Nusselt number).
"""
import os
import sys
import json
import argparse
import numpy as np
import torch
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

# Add parent directory for replay_buffer import (append, not insert,
# so local models.py takes priority over parent's)
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from env_dd_multi import DDMultiAgentEnv
from models import SharedPolicyMADDPG
from replay_buffer import BatchedReplayBuffer, BatchedSequenceReplayBuffer
from utils_dd import load_config, log_episode_to_tensorboard


def train_dd_multi(config, checkpoint_dir='./checkpoints_dd_multi',
                   logs_dir='./logs_dd_multi', device=None, resume=False):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    env = DDMultiAgentEnv(config)
    n_agents = env.n_segments
    mc = config['maddpg']
    tc = config['training']

    print(f"=== Double-Diffusive MARL Training ===")
    print(f"Domain: {env.solver.Lx:.4f} x {env.solver.Ly}")
    print(f"Grid: {env.solver.nx} x {env.solver.ny}, dt={env.solver.dt}")
    print(f"Ra={env.solver.Ra:.0e}, Pr={env.solver.Pr}, Le={env.solver.Le}, N_rho={env.solver.N_rho}")
    print(f"N agents: {n_agents}, obs_width={env.obs_width}")
    print(f"MARL reward: beta={env.beta}, n_shift={env.n_shift}, m={env.m_scale}")
    print(f"Substeps per action: {env.n_substeps}")
    print(f"Episode length: {env.episode_length} actions")

    max_episodes = tc['max_episodes']
    batch_size = mc.get('batch_size', tc['batch_size'])
    learning_starts = tc['learning_starts']
    save_freq = tc['save_freq']
    buffer_size = tc['buffer_size']
    train_freq = mc.get('train_freq', tc['train_freq'])
    gradient_steps = mc.get('gradient_steps', tc['gradient_steps'])

    noise_cfg = mc.get('action_noise', {})
    initial_sigma = noise_cfg.get('initial_sigma', 0.1)
    final_sigma = noise_cfg.get('final_sigma', 0.01)
    decay_episodes = noise_cfg.get('decay_episodes', 100)

    policy = SharedPolicyMADDPG(config, device=device)
    recurrent = policy.recurrent

    n_channels = 5 if config.get('observation', {}).get('include_prev_action', False) else 4
    obs_shape = (n_channels, env.obs_ny, env.obs_width)

    if recurrent:
        replay_buffer = BatchedSequenceReplayBuffer(
            buffer_size // tc['episode_length'], n_agents, obs_shape, act_dim_per_agent=1)
    else:
        replay_buffer = BatchedReplayBuffer(buffer_size, n_agents, obs_shape, act_dim_per_agent=1)

    # Warm up to baseline
    env.warm_up_to_steady_state()

    total_steps = 0
    episode_num = 0
    best_reward = float('-inf')

    if resume:
        ckpt_files = sorted(
            [f for f in os.listdir(checkpoint_dir)
             if f.startswith('checkpoint_') and f.endswith('.pth') and not f.startswith('best_')],
            key=lambda f: int(f.split('_')[-1].split('.')[0])
        )
        if ckpt_files:
            latest = os.path.join(checkpoint_dir, ckpt_files[-1])
            sd = torch.load(latest, map_location=device, weights_only=False)
            policy.load_state_dict(sd['policy'])
            total_steps = sd.get('total_steps', 0)
            episode_num = sd.get('episode_num', 0)
            buf_ext = '.pkl' if recurrent else '.npz'
            buf_path = os.path.join(checkpoint_dir, f'replay_buffer{buf_ext}')
            if os.path.exists(buf_path):
                replay_buffer.load(buf_path)
            print(f"Resumed from {latest} at step {total_steps}")

    run_name = f"maddpg_dd_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    writer = SummaryWriter(f"{logs_dir}/{run_name}")
    with open(os.path.join(logs_dir, f"{run_name}_config.json"), 'w') as f:
        json.dump(config, f, indent=2)

    observations, infos = env.reset()
    prev_actions_arr = np.zeros((n_agents, 1), dtype=np.float32)
    hidden = policy.reset_hidden() if recurrent else None

    # Episode accumulators
    ep_reward = 0.0
    ep_steps = 0
    ep_nu_sum = 0.0
    ep_sh_sum = 0.0
    ep_critic_loss = 0.0
    ep_actor_loss = 0.0
    ep_q_sum = 0.0
    ep_train_count = 0
    ep_cfl_max = 0.0
    ep_actuation_energy = 0.0
    ep_temporal_sum = 0.0
    ep_z_loss = 0.0
    ep_s_loss = 0.0
    prev_action_flat = np.zeros(n_agents, dtype=np.float32)
    last_action_flat = None
    last_seg_salts = None
    action_history = []
    ep_nu_values = []

    snapshot_fracs = config.get('logging', {}).get('snapshot_fracs', [0.25, 0.5, 0.75])
    snapshot_steps_ep = [int(tc['episode_length'] * f) for f in snapshot_fracs]
    ep_snapshots = []

    print(f"\nStarting DD MARL training ({max_episodes} episodes)...")
    while episode_num < max_episodes:
        sigma = initial_sigma * (final_sigma / initial_sigma) ** min(
            episode_num / max(decay_episodes, 1), 1.0)

        obs_arr = np.stack([observations[f"agent_{i}"] for i in range(n_agents)])
        obs_tensor = torch.FloatTensor(obs_arr).to(device)

        if total_steps < learning_starts:
            actions_arr = np.random.uniform(-1.0, 1.0, size=(n_agents, 1)).astype(np.float32)
        elif recurrent:
            actions_arr, hidden = policy.select_actions(obs_tensor, hidden)
            noise = np.random.normal(0, sigma, size=actions_arr.shape).astype(np.float32)
            actions_arr = np.clip(actions_arr + noise, -1.0, 1.0)
        else:
            actions_arr = policy.select_actions(obs_tensor)
            noise = np.random.normal(0, sigma, size=actions_arr.shape).astype(np.float32)
            actions_arr = np.clip(actions_arr + noise, -1.0, 1.0)

        action_flat = actions_arr.squeeze(-1)

        if (ep_steps + 1) in snapshot_steps_ep:
            u, v, T, S = env.solver.get_fields()
            perturbations = env.solver.process_actions(
                torch.tensor(action_flat, device=env.solver.device, dtype=env.solver.dtype))
            seg_s = perturbations.cpu().numpy() if isinstance(perturbations, torch.Tensor) else perturbations
            ep_snapshots.append({
                'T': T.cpu().numpy(), 'S': S.cpu().numpy(),
                'u': u.cpu().numpy(), 'v': v.cpu().numpy(),
                'segment_salts': seg_s.tolist(), 'step': ep_steps + 1
            })

        actions_dict = {f"agent_{i}": actions_arr[i] for i in range(n_agents)}
        next_observations, rewards, terminations, truncations, infos = env.step(actions_dict)

        reward_val = np.mean([rewards[f"agent_{i}"] for i in range(n_agents)])

        # Intra-episode progress (every 10 actions)
        if (ep_steps + 1) % 10 == 0:
            nu_now = infos.get("agent_0", {}).get('nusselt', 0.0)
            cfl_now = infos.get("agent_0", {}).get('cfl', 0.0)
            print(f"  Ep {episode_num+1} | step {ep_steps+1:3d}/{tc['episode_length']} | Nu={nu_now:.4f} | CFL={cfl_now:.4f} | r={reward_val:+.3f}", flush=True)
        done = terminations.get("agent_0", False) or truncations.get("agent_0", False)

        next_obs_arr = np.stack([next_observations.get(f"agent_{i}",
                                 np.zeros(obs_shape, dtype=np.float32))
                                 for i in range(n_agents)])
        rews_arr = np.array([rewards[f"agent_{i}"] for i in range(n_agents)], dtype=np.float32)
        dones_arr = np.full(n_agents, float(done), dtype=np.float32)

        replay_buffer.add_batch(obs_arr, actions_arr, prev_actions_arr,
                                rews_arr, next_obs_arr, dones_arr)
        prev_actions_arr = actions_arr.copy()

        ep_reward += reward_val
        ep_steps += 1
        total_steps += 1
        nu_step = infos.get("agent_0", {}).get('nusselt', 0.0)
        sh_step = infos.get("agent_0", {}).get('sherwood', 0.0)
        ep_nu_sum += nu_step
        ep_sh_sum += sh_step
        ep_nu_values.append(nu_step)
        ep_cfl_max = max(ep_cfl_max, infos.get("agent_0", {}).get('cfl', 0.0))
        seg_salts = infos.get("agent_0", {}).get('segment_salts')
        if seg_salts is not None:
            seg_e = float(np.mean(np.array(seg_salts) ** 2))
            ep_actuation_energy += seg_e
        ep_temporal_sum += float(np.mean((action_flat - prev_action_flat) ** 2))
        prev_action_flat = action_flat.copy()
        last_action_flat = action_flat.copy()
        last_seg_salts = seg_salts
        action_history.append(action_flat.copy())

        if total_steps >= learning_starts and total_steps % train_freq == 0:
            for _ in range(gradient_steps):
                if recurrent:
                    seq_len = config.get('recurrence', {}).get('sequence_length', 16)
                    batch = replay_buffer.sample_sequences(batch_size, seq_len, device=device)
                else:
                    batch = replay_buffer.sample(batch_size, device=device)
                c_loss, a_loss, breakdown = policy.update(batch)
                ep_critic_loss += c_loss
                ep_actor_loss += a_loss
                ep_q_sum += breakdown.get('q_loss', 0.0)
                ep_z_loss += breakdown.get('zero_mean', 0.0)
                ep_s_loss += breakdown.get('spatial', 0.0)
                ep_train_count += 1

        observations = next_observations

        if done:
            episode_num += 1
            ep_data = {
                'reward': ep_reward,
                'nusselt_avg': ep_nu_sum / max(ep_steps, 1),
                'nusselt_late': float(np.mean(ep_nu_values[int(0.8 * len(ep_nu_values)):])),
                'sherwood_avg': ep_sh_sum / max(ep_steps, 1),
                'episode_length': ep_steps,
                'cfl_max': ep_cfl_max,
                'critic_loss': ep_critic_loss,
                'actor_loss': ep_actor_loss,
                'q_value': ep_q_sum,
                'z_loss': ep_z_loss,
                's_loss': ep_s_loss,
                'train_count': ep_train_count,
                'actuation_energy': ep_actuation_energy / max(ep_steps, 1),
                'action_mean': float(np.mean(last_action_flat)) if last_action_flat is not None else 0,
                'action_std': float(np.std(last_action_flat)) if last_action_flat is not None else 0,
                'action_rms': float(np.sqrt(ep_actuation_energy / max(ep_steps, 1))),
                'temporal_change': ep_temporal_sum / max(ep_steps, 1),
                'noise_sigma': sigma,
                'segment_salts_final': last_seg_salts,
                'snapshots': ep_snapshots,
                'action_history': action_history,
                'solver': env.solver,
            }
            log_episode_to_tensorboard(writer, episode_num, ep_data, config=config)

            if ep_reward > best_reward:
                best_reward = ep_reward
                torch.save({
                    'policy': policy.state_dict(),
                    'total_steps': total_steps,
                    'episode_num': episode_num,
                }, os.path.join(checkpoint_dir, 'best_checkpoint.pth'))

            avg_nu = ep_data['nusselt_avg']
            late_nu = ep_data['nusselt_late']
            avg_sh = ep_data['sherwood_avg']
            print(f"Ep {episode_num:3d} | R: {ep_reward:+.3f} | "
                  f"Nu_avg: {avg_nu:.3f} | Nu_late: {late_nu:.3f} | "
                  f"Sh_avg: {avg_sh:.3f} | "
                  f"CFL: {ep_cfl_max:.3f} | sigma: {sigma:.4f} | Best: {best_reward:.3f}")

            # Reset
            observations, infos = env.reset()
            prev_actions_arr = np.zeros((n_agents, 1), dtype=np.float32)
            hidden = policy.reset_hidden() if recurrent else None
            ep_reward = 0.0
            ep_steps = 0
            ep_nu_sum = 0.0
            ep_sh_sum = 0.0
            ep_critic_loss = 0.0
            ep_actor_loss = 0.0
            ep_q_sum = 0.0
            ep_train_count = 0
            ep_cfl_max = 0.0
            ep_actuation_energy = 0.0
            ep_temporal_sum = 0.0
            ep_z_loss = 0.0
            ep_s_loss = 0.0
            prev_action_flat = np.zeros(n_agents, dtype=np.float32)
            last_action_flat = None
            last_seg_salts = None
            action_history = []
            ep_nu_values = []
            ep_snapshots = []

            if episode_num % save_freq == 0:
                torch.save({
                    'policy': policy.state_dict(),
                    'total_steps': total_steps,
                    'episode_num': episode_num,
                }, os.path.join(checkpoint_dir, f'checkpoint_ep_{episode_num}.pth'))
                buf_ext = '.pkl' if recurrent else '.npz'
                replay_buffer.save(os.path.join(checkpoint_dir, f'replay_buffer{buf_ext}'))

    writer.close()
    print("DD MARL training finished.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train MARL MADDPG for DD control')
    parser.add_argument('--config', type=str, default='config_dd.yaml')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--device', type=str, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    train_dd_multi(config, device=args.device, resume=args.resume)

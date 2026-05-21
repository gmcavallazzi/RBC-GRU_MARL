"""
Train single-agent (SARL) TD3 for Rayleigh-Benard convection control.
Reproduces the SARL baseline from Vignon et al. (2023).
"""
import os
import json
import argparse
import numpy as np
import torch
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

from env_rbc_single import RBCSingleAgentEnv
from models import TD3Agent
from replay_buffer import ReplayBuffer, SequenceReplayBuffer
from utils import load_config, log_episode_to_tensorboard


def train_rbc_single(config, checkpoint_dir='./checkpoints_rbc_single',
                     logs_dir='./logs_rbc_single', device=None, resume=False):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    env = RBCSingleAgentEnv(config)
    obs_shape = env.observation_space.shape
    n_segments = env.n_segments

    print(f"=== RBC SARL Training ===")
    print(f"Domain: {env.solver.Lx:.4f} x {env.solver.Ly}")
    print(f"Grid: {env.solver.nx} x {env.solver.ny}, dt={env.solver.dt}")
    print(f"Ra={env.solver.Ra:.0e}, Pr={env.solver.Pr}")
    print(f"nu={env.solver.nu:.6f}, alpha={env.solver.alpha:.6f}")
    print(f"Fo={env.solver.compute_fourier():.4f}")
    print(f"Observation shape: {obs_shape}")
    print(f"N segments: {n_segments}")
    print(f"Substeps per action: {env.n_substeps}")
    print(f"Episode length: {env.episode_length} actions")

    tc = config['training']
    max_episodes = tc['max_episodes']
    batch_size = tc['batch_size']
    learning_starts = tc['learning_starts']
    save_freq = tc['save_freq']
    buffer_size = tc['buffer_size']
    train_freq = tc['train_freq']
    gradient_steps = tc['gradient_steps']

    agent = TD3Agent(config, device)
    recurrent = agent.recurrent
    if recurrent:
        replay_buffer = SequenceReplayBuffer(obs_shape, n_segments,
                                              max_episodes=buffer_size // tc['episode_length'])
    else:
        replay_buffer = ReplayBuffer(obs_shape, n_segments, max_size=buffer_size)

    # Warm up to baseline steady state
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
            agent.load_checkpoint(latest)
            total_steps = int(ckpt_files[-1].split('_')[-1].split('.')[0])
            episode_num = total_steps // env.episode_length
            buf_ext = '.pkl' if recurrent else '.npz'
            buf_path = os.path.join(checkpoint_dir, f'replay_buffer{buf_ext}')
            if os.path.exists(buf_path):
                replay_buffer.load(buf_path)
            print(f"Resumed from {latest} at step {total_steps}")

    run_name = f"td3_rbc_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    writer = SummaryWriter(f"{logs_dir}/{run_name}")
    with open(os.path.join(logs_dir, f"{run_name}_config.json"), 'w') as f:
        json.dump(config, f, indent=2)

    state, _ = env.reset()
    hidden = agent.reset_hidden() if recurrent else None

    # Episode accumulators
    ep_reward = 0.0
    ep_steps = 0
    ep_nu_sum = 0.0
    ep_critic_loss = 0.0
    ep_actor_loss = 0.0
    ep_q_sum = 0.0
    ep_train_count = 0
    ep_cfl_max = 0.0
    ep_actuation_energy = 0.0
    ep_temporal_sum = 0.0
    ep_z_loss = 0.0
    ep_s_loss = 0.0
    prev_action = np.zeros(n_segments, dtype=np.float32)
    last_action = None
    last_seg_temps = None
    action_history = []
    ep_nu_values = []

    snapshot_fracs = config.get('logging', {}).get('snapshot_fracs', [0.25, 0.5, 0.75])
    snapshot_steps = [int(env.episode_length * f) for f in snapshot_fracs]
    ep_snapshots = []

    print(f"\nStarting SARL training ({max_episodes} episodes)...")
    while episode_num < max_episodes:
        if total_steps < learning_starts:
            action = np.random.uniform(-1.0, 1.0, size=(n_segments,)).astype(np.float32)
        elif recurrent:
            action, hidden = agent.select_action(state, hidden, add_noise=True)
        else:
            action = agent.select_action(state, add_noise=True)

        if (ep_steps + 1) in snapshot_steps:
            u, v, T = env.solver.get_fields()
            perturbations = env.solver.process_actions(
                torch.tensor(action, device=env.solver.device, dtype=env.solver.dtype))
            seg_t = perturbations.cpu().numpy() if isinstance(perturbations, torch.Tensor) else perturbations
            ep_snapshots.append({
                'T': T.cpu().numpy(), 'u': u.cpu().numpy(), 'v': v.cpu().numpy(),
                'segment_temps': seg_t.tolist(), 'step': ep_steps + 1
            })

        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        replay_buffer.add(state, action, next_state, reward, float(terminated))

        ep_reward += reward
        ep_steps += 1
        total_steps += 1
        nu_step = info.get('nusselt', 0.0)
        ep_nu_sum += nu_step
        ep_nu_values.append(nu_step)
        ep_cfl_max = max(ep_cfl_max, info.get('cfl', 0.0))
        seg_temps = info.get('segment_temps')
        if seg_temps is not None:
            seg_e = float(np.mean(np.array(seg_temps) ** 2))
            ep_actuation_energy += seg_e
        ep_temporal_sum += float(np.mean((action - prev_action) ** 2))
        prev_action = action.copy()
        last_action = action.copy()
        last_seg_temps = seg_temps
        action_history.append(action.copy())

        if total_steps >= learning_starts and total_steps % train_freq == 0:
            for _ in range(gradient_steps):
                c_loss, a_loss, q_val, z_loss, s_loss = agent.train(replay_buffer, batch_size)
                ep_critic_loss += c_loss
                ep_actor_loss += a_loss
                ep_q_sum += q_val
                ep_z_loss += z_loss
                ep_s_loss += s_loss
                ep_train_count += 1

        state = next_state

        if done:
            episode_num += 1
            ep_data = {
                'reward': ep_reward,
                'nusselt_avg': ep_nu_sum / max(ep_steps, 1),
                'nusselt_late': float(np.mean(ep_nu_values[int(0.8 * len(ep_nu_values)):])),
                'episode_length': ep_steps,
                'cfl_max': ep_cfl_max,
                'critic_loss': ep_critic_loss,
                'actor_loss': ep_actor_loss,
                'q_value': ep_q_sum,
                'z_loss': ep_z_loss,
                's_loss': ep_s_loss,
                'train_count': ep_train_count,
                'actuation_energy': ep_actuation_energy / max(ep_steps, 1),
                'action_mean': float(np.mean(last_action)) if last_action is not None else 0,
                'action_std': float(np.std(last_action)) if last_action is not None else 0,
                'action_rms': float(np.sqrt(ep_actuation_energy / max(ep_steps, 1))),
                'temporal_change': ep_temporal_sum / max(ep_steps, 1),
                'segment_temps_final': last_seg_temps,
                'snapshots': ep_snapshots,
                'action_history': action_history,
                'solver': env.solver,
            }
            log_episode_to_tensorboard(writer, episode_num, ep_data, config=config)

            if ep_reward > best_reward:
                best_reward = ep_reward
                agent.save_checkpoint(os.path.join(checkpoint_dir, 'best_checkpoint.pth'))

            avg_nu = ep_data['nusselt_avg']
            late_nu = ep_data['nusselt_late']
            print(f"Ep {episode_num:3d} | R: {ep_reward:+.3f} | "
                  f"Nu_avg: {avg_nu:.3f} | Nu_late: {late_nu:.3f} | "
                  f"CFL: {ep_cfl_max:.3f} | Best: {best_reward:.3f}")

            # Reset
            state, _ = env.reset()
            hidden = agent.reset_hidden() if recurrent else None
            ep_reward = 0.0
            ep_steps = 0
            ep_nu_sum = 0.0
            ep_critic_loss = 0.0
            ep_actor_loss = 0.0
            ep_q_sum = 0.0
            ep_train_count = 0
            ep_cfl_max = 0.0
            ep_actuation_energy = 0.0
            ep_temporal_sum = 0.0
            ep_z_loss = 0.0
            ep_s_loss = 0.0
            prev_action = np.zeros(n_segments, dtype=np.float32)
            last_action = None
            last_seg_temps = None
            action_history = []
            ep_nu_values = []
            ep_snapshots = []

            if episode_num % save_freq == 0:
                agent.save_checkpoint(os.path.join(checkpoint_dir, f'checkpoint_ep_{episode_num}.pth'))
                buf_ext = '.pkl' if recurrent else '.npz'
                replay_buffer.save(os.path.join(checkpoint_dir, f'replay_buffer{buf_ext}'))

    env.close()
    writer.close()
    print("RBC SARL training finished.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train SARL TD3 for RBC control')
    parser.add_argument('--config', type=str, default='config_rbc.yaml')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints_rbc_single')
    parser.add_argument('--logs-dir', type=str, default='./logs_rbc_single')
    args = parser.parse_args()

    config = load_config(args.config)
    train_rbc_single(config, checkpoint_dir=args.checkpoint_dir,
                     logs_dir=args.logs_dir, device=args.device, resume=args.resume)

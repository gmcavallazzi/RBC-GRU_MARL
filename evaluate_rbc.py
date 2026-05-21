"""
evaluate_rbc.py — Evaluate a trained RBC policy (single-agent TD3 or multi-agent MADDPG).

Usage:
    python evaluate_rbc.py --checkpoint checkpoints_rbc_single/best_checkpoint.pth
    python evaluate_rbc.py --checkpoint checkpoints_rbc_single/best_checkpoint.pth --video out.mp4
    python evaluate_rbc.py --checkpoint checkpoints_rbc_multi/best_checkpoint.pth --video out.mp4 --fps 15
"""
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from utils import load_config
from env_rbc_single import RBCSingleAgentEnv
from env_rbc_multi import RBCMultiAgentEnv
from models import TD3Agent, SharedPolicyMADDPG


# ---------------------------------------------------------------------------
# Frame renderer
# ---------------------------------------------------------------------------

def render_frame(u_np, v_np, T_np, seg_temps_nx, Nu, step, dt_action, config,
                 T_vmin, T_vmax, vort_lim, wall_ylim):
    """
    Render one 2x2 evaluation frame for RBC.

    Layout:
      Top-left:    Temperature field (fixed colorbar)
      Top-right:   Streamlines
      Bottom-left: Bottom wall temperature profile, same x as temperature (sharex)
      Bottom-right: Vorticity (fixed colorbar)

    seg_temps_nx: (nx,) per-column interpolated wall perturbations from info['segment_temps'].
    T_vmin/T_vmax: global temperature limits (fixed across all frames).
    vort_lim:      global max |vorticity| (fixed across all frames).
    wall_ylim:     (ymin, ymax) for the wall temperature profile panel.
    """
    sc  = config['solver']
    T_H = sc.get('T_H', 2.0)
    Lx  = sc.get('Lx', 2 * np.pi)

    ny, nx = T_np.shape
    x = np.linspace(0, Lx, nx)
    y = np.linspace(-1, 1, ny)
    X, Y = np.meshgrid(x, y)

    speed = np.sqrt(u_np**2 + v_np**2)
    dvdx  = np.gradient(v_np, Lx / nx, axis=1)
    dudy  = np.gradient(u_np, 2.0 / ny, axis=0)
    vort  = dvdx - dudy

    T_wall = T_H + np.array(seg_temps_nx)  # actual bottom wall temperature, shape (nx,)

    fig = plt.figure(figsize=(14, 9), dpi=100)
    gs = gridspec.GridSpec(2, 2, figure=fig,
                           height_ratios=[2, 1],
                           hspace=0.45, wspace=0.35,
                           left=0.08, right=0.97, top=0.91, bottom=0.08)

    # ---- Top-left: Temperature (fixed colorbar) ----
    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.contourf(X, Y, T_np, levels=20, cmap='RdBu_r', vmin=T_vmin, vmax=T_vmax)
    plt.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)
    ax0.set_title('Temperature', fontsize=10)
    ax0.set_xlabel('x'); ax0.set_ylabel('y')

    # ---- Top-right: Streamlines ----
    ax1 = fig.add_subplot(gs[0, 1])
    speed_max = max(speed.max(), 1e-10)
    lw = 1.0 + 2.0 * speed / speed_max
    ax1.streamplot(X, Y, u_np, v_np, color=speed, cmap='viridis',
                   linewidth=lw, density=1.5, arrowsize=0.8)
    ax1.set_title('Streamlines', fontsize=10)
    ax1.set_xlabel('x'); ax1.set_ylabel('y')

    # ---- Bottom-left: Wall temperature profile (sharex with temperature) ----
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax0)
    ax2.plot(x, T_wall, color='tomato', linewidth=1.5)
    ax2.fill_between(x, T_H, T_wall, alpha=0.25, color='tomato')
    ax2.axhline(y=T_H, color='gray', linestyle='--', linewidth=0.8, label=f'T_H={T_H:.1f}')
    ax2.set_ylim(wall_ylim)
    ax2.set_xlabel('x'); ax2.set_ylabel('$T_{wall}$')
    ax2.set_title('Bottom wall temperature', fontsize=10)
    ax2.legend(fontsize=8, loc='upper right')

    # ---- Bottom-right: Vorticity (fixed colorbar) ----
    ax3 = fig.add_subplot(gs[1, 1])
    im3 = ax3.contourf(X, Y, vort, levels=20, cmap='RdBu_r', vmin=-vort_lim, vmax=vort_lim)
    plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)
    ax3.set_title('Vorticity', fontsize=10)
    ax3.set_xlabel('x'); ax3.set_ylabel('y')

    t_sim = step * dt_action
    fig.suptitle(f'Step {step}  |  t = {t_sim:.2f}  |  Nu = {Nu:.4f}', fontsize=12)

    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    frame = np.asarray(buf)[:, :, :3].copy()
    plt.close(fig)
    return frame


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def _detect_agent_type(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if 'actor' in ckpt:
        return 'single', ckpt
    if 'policy' in ckpt:
        return 'multi', ckpt
    raise ValueError(f"Unknown checkpoint format, keys: {list(ckpt.keys())}")


def _run_episode(env, agent_type_obj, multi_agent, config, episode_length, device):
    """
    Run one episode and return a list of per-step dicts with field arrays and metadata.
    Used to collect data for global limit computation before rendering.
    """
    cc = config['control']
    n_agents = env.n_segments if multi_agent else None

    if multi_agent:
        policy = agent_type_obj
        observations, _ = env.reset()
        recurrent = policy.recurrent
        hidden = policy.reset_hidden() if recurrent else None
    else:
        agent = agent_type_obj
        state, _ = env.reset()
        recurrent = agent.recurrent
        hidden = agent.reset_hidden() if recurrent else None

    records = []
    for step in range(1, episode_length + 1):
        if multi_agent:
            obs_arr = np.stack([observations[f"agent_{i}"] for i in range(n_agents)])
            obs_tensor = torch.FloatTensor(obs_arr).to(device)
            with torch.no_grad():
                if recurrent:
                    actions_arr, hidden = policy.select_actions(obs_tensor, hidden)
                else:
                    actions_arr = policy.select_actions(obs_tensor)
            actions_dict = {f"agent_{i}": actions_arr[i] for i in range(n_agents)}
            next_observations, rewards, terminations, truncations, infos = env.step(actions_dict)
            info = infos.get("agent_0", {})
            reward = rewards.get("agent_0", 0.0)
            terminated = terminations.get("agent_0", False)
            truncated  = truncations.get("agent_0", False)
            observations = next_observations
        else:
            with torch.no_grad():
                state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
                if recurrent:
                    action_t, hidden = agent.actor(state_t, hidden)
                    action = action_t.cpu().numpy()[0]
                else:
                    action = agent.actor(state_t).cpu().numpy()[0]
            next_state, reward, terminated, truncated, info = env.step(action)
            state = next_state

        u, v, T = env.solver.get_fields()
        records.append({
            'step':         step,
            'u':            u.cpu().numpy(),
            'v':            v.cpu().numpy(),
            'T':            T.cpu().numpy(),
            'seg_temps_nx': np.array(info.get('segment_temps', [])),
            'Nu':           info.get('nusselt', float('nan')),
            'reward':       reward,
        })

        if step % 20 == 0:
            print(f"  step {step:4d} | Nu={records[-1]['Nu']:.4f} | reward={reward:.4f}")

        if terminated or truncated:
            break

    return records


def evaluate(checkpoint_path, config_path='config_rbc.yaml', video_path=None,
             n_steps=None, fps=10, device=None, no_warmup=False):

    config = load_config(config_path)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    sc  = config['solver']
    cc  = config['control']
    tc  = config['training']
    T_H = sc.get('T_H', 2.0)
    C   = cc.get('action_scaling', 0.75)
    episode_length = n_steps or tc['episode_length']
    dt_action = sc['dt'] * cc.get('n_substeps', 750)

    agent_type, ckpt = _detect_agent_type(checkpoint_path, device)
    multi_agent = (agent_type == 'multi')
    print(f"Agent type: {agent_type}")

    if multi_agent:
        env = RBCMultiAgentEnv(config)
        policy = SharedPolicyMADDPG(config, device=device)
        policy.load_state_dict(ckpt['policy'])
        policy.actor.eval()
        agent_obj = policy
        print(f"Loaded MADDPG checkpoint: {checkpoint_path}")
    else:
        env = RBCSingleAgentEnv(config)
        agent = TD3Agent(config, device)
        agent.actor.load_state_dict(ckpt['actor'])
        agent.actor.eval()
        agent_obj = agent
        print(f"Loaded TD3 checkpoint: {checkpoint_path}")

    if not no_warmup:
        env.warm_up_to_steady_state()
        print("Warmed up to steady state.")

    print(f"Running episode ({episode_length} steps) to collect fields...")
    records = _run_episode(env, agent_obj, multi_agent, config, episode_length, device)

    Nu_history   = [r['Nu']     for r in records]
    reward_total = sum(r['reward'] for r in records)
    print(f"\nDone: mean Nu={np.mean(Nu_history):.4f}, total reward={reward_total:.3f}")

    if video_path and records:
        print("Computing global colorbar limits...")

        Lx = sc.get('Lx', 2 * np.pi)
        all_T    = np.stack([r['T'] for r in records])
        T_vmin   = float(all_T.min())
        T_vmax   = float(all_T.max())

        vort_lim = 0.01
        for r in records:
            ny, nx = r['T'].shape
            dvdx = np.gradient(r['v'], Lx / nx, axis=1)
            dudy = np.gradient(r['u'], 2.0 / ny, axis=0)
            vort_lim = max(vort_lim, float(np.abs(dvdx - dudy).max()))

        wall_ylim = (T_H - C - 0.05, T_H + C + 0.05)

        print(f"  T: [{T_vmin:.3f}, {T_vmax:.3f}]  |  vort_lim: {vort_lim:.3f}")
        print(f"  wall T range: [{wall_ylim[0]:.2f}, {wall_ylim[1]:.2f}]")
        print(f"Rendering {len(records)} frames...")

        frames = []
        for r in records:
            frame = render_frame(
                r['u'], r['v'], r['T'], r['seg_temps_nx'],
                r['Nu'], r['step'], dt_action, config,
                T_vmin, T_vmax, vort_lim, wall_ylim,
            )
            frames.append(frame)

        try:
            import imageio
            imageio.mimwrite(video_path, frames, fps=fps, macro_block_size=1)
            print(f"Video saved → {video_path}")
        except ImportError:
            print("imageio not found — trying matplotlib + ffmpeg...")
            import matplotlib.animation as animation
            fig, ax = plt.subplots()
            im = ax.imshow(frames[0])
            ax.axis('off')
            plt.tight_layout(pad=0)
            def _update(i):
                im.set_data(frames[i])
                return [im]
            ani = animation.FuncAnimation(fig, _update, frames=len(frames), blit=True)
            ani.save(video_path, writer='ffmpeg', fps=fps)
            plt.close(fig)
            print(f"Video saved → {video_path}")

    env.close()
    return Nu_history, reward_total


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate trained RBC policy')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to checkpoint .pth file')
    parser.add_argument('--config', type=str, default='config_rbc.yaml')
    parser.add_argument('--video', type=str, default=None,
                        help='Output video path (e.g. eval.mp4). Omit to skip.')
    parser.add_argument('--steps', type=int, default=None,
                        help='Number of DRL steps (default: episode_length from config)')
    parser.add_argument('--fps', type=int, default=10)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--no-warmup', action='store_true',
                        help='Skip warm-up to steady state')
    args = parser.parse_args()

    evaluate(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        video_path=args.video,
        n_steps=args.steps,
        fps=args.fps,
        device=args.device,
        no_warmup=args.no_warmup,
    )

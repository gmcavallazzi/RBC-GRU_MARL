"""
evaluate_dd.py — Evaluate a trained DD MADDPG policy.

Usage:
    python evaluate_dd.py --checkpoint checkpoints_dd_multi/best_checkpoint.pth
    python evaluate_dd.py --checkpoint checkpoints_dd_multi/best_checkpoint.pth --video out.mp4
"""
import argparse
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_config(path='config_dd.yaml'):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Frame renderer
# ---------------------------------------------------------------------------

def _build_figure(config, T_vmin, T_vmax, S_vmin, S_vmax, vort_lim):
    """Create the reusable figure, axes, colorbars, and mesh handles (once)."""
    sc  = config['solver']
    Lx  = sc.get('Lx', 2 * np.pi)
    Ly  = 2.0
    T_H = sc.get('T_H', 2.0)

    ny = sc.get('ny', 64)
    nx = sc.get('nx', 96)
    x = np.linspace(0, Lx, nx)
    y = np.linspace(-1, 1, ny)

    # ---- figure dimensions (inches) ----
    aspect  = Lx / Ly
    H_cbar  = 0.14;  pad_cb = 0.38;  H_wall = 0.80
    lm = 0.72;  col_gap = 1.00;  rm = 0.25
    top_m = 1.00;  bot_m = 0.42;  row_gap = 0.75

    W_col   = 5.2
    H_field = W_col / aspect
    if H_field > 5.0:
        W_col = max(2.5, 5.0 * aspect)
        H_field = 5.0

    H_bot_row = max(H_wall, H_field + pad_cb + H_cbar)
    fig_w = lm + W_col + col_gap + W_col + rm
    fig_h = top_m + H_field + pad_cb + H_cbar + row_gap + H_bot_row + bot_m

    dpi = 100
    fig_w = (round(fig_w * dpi) + round(fig_w * dpi) % 2) / dpi
    fig_h = (round(fig_h * dpi) + round(fig_h * dpi) % 2) / dpi

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)

    def make_ax(l, b, w, h):
        return fig.add_axes([l / fig_w, b / fig_h, w / fig_w, h / fig_h])

    y_bot   = bot_m
    y_vcbar = y_bot;                  y_vort = y_vcbar + H_cbar + pad_cb
    y_top   = y_bot + H_bot_row + row_gap
    y_Tcbar = y_top;                  y_Tfield = y_Tcbar + H_cbar + pad_cb
    # Wall profile: top-aligned below the T colorbar, with clearance for its title
    y_wall  = y_Tcbar - 0.55 - H_wall
    x_L = lm;                        x_R = lm + W_col + col_gap

    ax0   = make_ax(x_L, y_Tfield, W_col, H_field)
    ax_c0 = make_ax(x_L, y_Tcbar,  W_col, H_cbar)
    ax1   = make_ax(x_R, y_Tfield, W_col, H_field)
    ax_c1 = make_ax(x_R, y_Tcbar,  W_col, H_cbar)
    ax2   = make_ax(x_L, y_wall,   W_col, H_wall)
    ax3   = make_ax(x_R, y_vort,   W_col, H_field)
    ax_c3 = make_ax(x_R, y_vcbar,  W_col, H_cbar)

    # pcolormesh (fast raster — no isocontour computation)
    dummy = np.zeros((ny, nx))
    mesh0 = ax0.pcolormesh(x, y, dummy, cmap='RdBu_r', vmin=T_vmin, vmax=T_vmax, shading='gouraud')
    mesh1 = ax1.pcolormesh(x, y, dummy, cmap='YlGnBu', vmin=S_vmin, vmax=S_vmax, shading='gouraud')
    mesh3 = ax3.pcolormesh(x, y, dummy, cmap='RdBu_r', vmin=-vort_lim, vmax=vort_lim, shading='gouraud')

    for ax, mesh, lbl, ttl in [
        (ax0, mesh0, r'$T$',       r'Temperature $T$'),
        (ax1, mesh1, r'$S$',       r'Salinity $S$'),
        (ax3, mesh3, r'$\omega$',  r'Vorticity $\omega$'),
    ]:
        ax.set_title(ttl, pad=4)
        ax.set_xlabel(r'$x$');  ax.set_ylabel(r'$y$')

    cb0 = fig.colorbar(mesh0, cax=ax_c0, orientation='horizontal'); cb0.set_label(r'$T$', fontsize=8); cb0.ax.tick_params(labelsize=7)
    cb1 = fig.colorbar(mesh1, cax=ax_c1, orientation='horizontal'); cb1.set_label(r'$S$', fontsize=8); cb1.ax.tick_params(labelsize=7)
    cb3 = fig.colorbar(mesh3, cax=ax_c3, orientation='horizontal'); cb3.set_label(r'$\omega$', fontsize=8); cb3.ax.tick_params(labelsize=7)

    # wall profile (line + fill — we'll replace the fill each frame)
    ax2.axhline(T_H, color='gray', linestyle='--', linewidth=0.8, label=r'$T_H = %.1f$' % T_H)
    line_wall, = ax2.plot(x, np.full_like(x, T_H), color='firebrick', linewidth=1.5)
    fill_wall = ax2.fill_between(x, T_H, np.full_like(x, T_H), alpha=0.25, color='firebrick')
    ax2.set_xlim(0, Lx);  ax2.set_ylim(0.45, 1.55)
    ax2.set_xlabel(r'$x$');  ax2.set_ylabel(r'$T_\mathrm{wall}$')
    ax2.set_title(r'Bottom wall temperature', pad=4)
    ax2.legend(fontsize=7, loc='upper right', framealpha=0.5)

    y_title = (y_Tfield + H_field + 0.45) / fig_h
    title_obj = fig.suptitle('', fontsize=11, y=y_title)

    return dict(fig=fig, mesh0=mesh0, mesh1=mesh1, mesh3=mesh3,
                ax2=ax2, line_wall=line_wall, fill_wall=fill_wall,
                title=title_obj, x=x, T_H=T_H, Lx=Lx, Ly=Ly)


def render_frame(handles, u_np, v_np, T_np, S_np, step, dt_frame, Nu, Sh):
    """Update existing figure handles with new data and return RGB frame."""
    Lx = handles['Lx'];  Ly = handles['Ly']
    ny, nx = T_np.shape

    handles['mesh0'].set_array(T_np.ravel())
    handles['mesh1'].set_array(S_np.ravel())

    dvdx = np.gradient(v_np, Lx / nx, axis=1)
    dudy = np.gradient(u_np, Ly / ny, axis=0)
    vort = dvdx - dudy
    handles['mesh3'].set_array(vort.ravel())

    # wall profile
    T_wall = T_np[0, :]
    handles['line_wall'].set_ydata(T_wall)
    handles['fill_wall'].remove()
    handles['fill_wall'] = handles['ax2'].fill_between(
        handles['x'], handles['T_H'], T_wall, alpha=0.25, color='firebrick')

    t_sim = step * dt_frame
    S_min, S_max = float(S_np.min()), float(S_np.max())
    handles['title'].set_text(
        r'$t = {:.3f}$  $|$  $Nu = {:.4f}$  $|$  '
        r'$Sh = {:.4f}$  $|$  $S \in [{:.4f},\;{:.4f}]$'.format(
            t_sim, Nu, Sh, S_min, S_max))

    fig = handles['fig']
    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    return frame


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def _run_episode(env, policy, config, episode_length, device,
                 no_control=False, subframes=1):
    import torch
    n_agents = env.n_segments
    n_substeps = env.n_substeps
    observations, _ = env.reset()
    recurrent = policy.recurrent if not no_control else False
    hidden = policy.reset_hidden() if recurrent else None

    records = []
    frame_idx = 0
    for step in range(1, episode_length + 1):
        if no_control:
            actions_arr = np.zeros((n_agents, 1), dtype=np.float32)
        else:
            obs_arr = np.stack([observations[f"agent_{i}"] for i in range(n_agents)])
            obs_tensor = torch.FloatTensor(obs_arr).to(device)
            with torch.no_grad():
                if recurrent:
                    actions_arr, hidden = policy.select_actions(obs_tensor, hidden)
                else:
                    actions_arr = policy.select_actions(obs_tensor)

        action_flat = actions_arr.squeeze(-1)
        perturbations = env.solver.process_actions(
            torch.tensor(action_flat, device=env.solver.device, dtype=env.solver.dtype))
        seg_salts_nx = perturbations.cpu().numpy() if isinstance(perturbations, torch.Tensor) else perturbations

        if subframes <= 1:
            actions_dict = {f"agent_{i}": actions_arr[i] for i in range(n_agents)}
            next_observations, rewards, terminations, truncations, infos = env.step(actions_dict)
            info = infos.get("agent_0", {})
            reward = rewards.get("agent_0", 0.0)
            terminated = terminations.get("agent_0", False)
            observations = next_observations

            u, v, T, S = env.solver.get_fields()
            frame_idx += 1
            records.append({
                'step': frame_idx, 'u': u.cpu().numpy(), 'v': v.cpu().numpy(),
                'T': T.cpu().numpy(), 'S': S.cpu().numpy(),
                'seg_salts_nx': seg_salts_nx,
                'Nu': info.get('nusselt', float('nan')),
                'Sh': info.get('sherwood', float('nan')),
                'reward': reward,
            })
        else:
            chunk_sizes = np.diff(np.round(np.linspace(0, n_substeps, subframes + 1)).astype(int))
            for sf, chunk in enumerate(chunk_sizes):
                env.solver.advance(int(chunk), perturbations)
                u, v, T, S = env.solver.get_fields()
                Nu = env.solver.compute_nusselt_instant()
                Sh = env.solver.compute_sherwood_average()
                frame_idx += 1
                records.append({
                    'step': frame_idx, 'u': u.cpu().numpy(), 'v': v.cpu().numpy(),
                    'T': T.cpu().numpy(), 'S': S.cpu().numpy(),
                    'seg_salts_nx': seg_salts_nx,
                    'Nu': Nu, 'Sh': Sh, 'reward': 0.0,
                })
            env.current_step += 1
            terminated = env.current_step >= env.episode_length
            observations = env._get_all_observations()
            env.prev_actions = action_flat.copy()

        if step % 20 == 0:
            print(f"  step {step:4d} | Nu={records[-1]['Nu']:.4f} | "
                  f"Sh={records[-1]['Sh']:.4f}")

        if terminated:
            break

    return records


def save_records(records, path):
    """Save episode records to a compressed .npz file."""
    np.savez_compressed(
        path,
        u             = np.stack([r['u']           for r in records]),
        v             = np.stack([r['v']           for r in records]),
        T             = np.stack([r['T']           for r in records]),
        S             = np.stack([r['S']           for r in records]),
        seg_salts_nx  = np.stack([r['seg_salts_nx'] for r in records]),
        Nu            = np.array([r['Nu']          for r in records]),
        Sh            = np.array([r['Sh']          for r in records]),
        step          = np.array([r['step']        for r in records]),
        reward        = np.array([r['reward']      for r in records]),
    )
    print(f"Records saved -> {path}  ({len(records)} frames)")


def load_records(path):
    """Load episode records from a .npz file saved by save_records()."""
    data = np.load(path)
    # Extract each array ONCE (NpzFile re-decompresses on every access)
    u = data['u'];  v = data['v'];  T = data['T'];  S = data['S']
    seg = data['seg_salts_nx']
    Nu = data['Nu'];  Sh = data['Sh'];  step = data['step'];  reward = data['reward']
    n = len(Nu)
    records = [
        {'u': u[i], 'v': v[i], 'T': T[i], 'S': S[i],
         'seg_salts_nx': seg[i],
         'Nu': float(Nu[i]), 'Sh': float(Sh[i]),
         'step': int(step[i]), 'reward': float(reward[i])}
        for i in range(n)
    ]
    print(f"Records loaded <- {path}  ({n} frames)", flush=True)
    return records


def evaluate(checkpoint_path, config_path='config_dd.yaml', video_path=None,
             n_steps=None, fps=10, device=None, no_warmup=False, no_control=False,
             subframes=1, save_data=None, load_data=None, match_limits=None):

    config = load_config(config_path)

    sc  = config['solver']
    cc  = config['control']
    tc  = config['training']
    control_type = cc.get('type', 'salinity')
    wall_ref = sc.get('T_H', 2.0) if control_type == 'temperature' else sc.get('S_H', 2.0)
    C   = cc.get('action_scaling', 0.75)
    episode_length = n_steps or tc['episode_length']
    dt_action = sc['dt'] * cc.get('n_substeps', 750)

    if load_data:
        print(f"Loading records from {load_data}...", flush=True)
        records = load_records(load_data)
    else:
        import torch
        from env_dd_multi import DDMultiAgentEnv
        from models import SharedPolicyMADDPG
        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Device: {device}")
        env = DDMultiAgentEnv(config)
        policy = None
        if not no_control:
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
            policy = SharedPolicyMADDPG(config, device=device)
            policy.load_state_dict(ckpt['policy'])
            policy.actor.eval()
            print(f"Loaded MADDPG checkpoint: {checkpoint_path}")
        else:
            print("No-control baseline (zero actions)")

        if not no_warmup:
            env.warm_up_to_steady_state()
            print("Warmed up to steady state.")

        print(f"Running episode ({episode_length} steps, {subframes} subframes/step) to collect fields...")
        records = _run_episode(env, policy, config, episode_length, device,
                               no_control=no_control, subframes=subframes)

        if save_data:
            save_records(records, save_data)

    Nu_history   = [r['Nu'] for r in records]
    Sh_history   = [r['Sh'] for r in records]
    reward_total = sum(r['reward'] for r in records)
    print(f"\nDone: mean Nu={np.mean(Nu_history):.4f}, "
          f"mean Sh={np.mean(Sh_history):.4f}, total reward={reward_total:.3f}", flush=True)

    if video_path and records:
        print("Computing global colorbar limits...", flush=True)

        Lx = sc.get('Lx', 2 * np.pi)
        all_T = np.stack([r['T'] for r in records])
        all_S = np.stack([r['S'] for r in records])
        T_vmin, T_vmax = float(all_T.min()), float(all_T.max())
        S_vmin, S_vmax = float(all_S.min()), float(all_S.max())

        print("Computing vorticity limits...", flush=True)
        vort_lim = 0.01
        for r in records:
            ny, nx = r['T'].shape
            dvdx = np.gradient(r['v'], Lx / nx, axis=1)
            dudy = np.gradient(r['u'], 2.0 / ny, axis=0)
            vort_lim = max(vort_lim, float(np.abs(dvdx - dudy).max()))

        # Widen limits to match another dataset (so both videos share colorbars)
        if match_limits:
            print(f"Widening limits with {match_limits}...", flush=True)
            other = np.load(match_limits)
            oT = other['T']; oS = other['S']; ou = other['u']; ov = other['v']
            T_vmin = min(T_vmin, float(oT.min()))
            T_vmax = max(T_vmax, float(oT.max()))
            S_vmin = min(S_vmin, float(oS.min()))
            S_vmax = max(S_vmax, float(oS.max()))
            for i in range(len(other['Nu'])):
                dvdx = np.gradient(ov[i], Lx / ov.shape[2], axis=1)
                dudy = np.gradient(ou[i], 2.0 / ou.shape[1], axis=0)
                vort_lim = max(vort_lim, float(np.abs(dvdx - dudy).max()))
            del oT, oS, ou, ov
            print("  done.", flush=True)

        wall_ylim = (wall_ref - C - 0.05, wall_ref + C + 0.05)

        # dt per frame: action interval divided by subframes
        dt_frame = dt_action / max(subframes, 1)
        # Scale fps so video duration = episode_length / base_fps (same as subframes=1)
        video_fps = fps * max(subframes, 1)

        print(f"  T: [{T_vmin:.3f}, {T_vmax:.3f}]  S: [{S_vmin:.3f}, {S_vmax:.3f}]", flush=True)
        print(f"  vort_lim: {vort_lim:.3f}  wall range: [{wall_ylim[0]:.2f}, {wall_ylim[1]:.2f}]", flush=True)
        print(f"Rendering {len(records)} frames (video fps={video_fps})...", flush=True)

        plt.rcParams.update({
            'text.usetex': False,
            'mathtext.fontset': 'cm',
            'font.family': 'serif',
            'axes.titlesize': 10,
            'axes.labelsize': 9,
            'xtick.labelsize': 7,
            'ytick.labelsize': 7,
        })

        print("Building figure...", flush=True)
        handles = _build_figure(config, T_vmin, T_vmax, S_vmin, S_vmax, vort_lim)

        frames = []
        n_frames = len(records)
        for i, r in enumerate(records):
            frame = render_frame(handles,
                r['u'], r['v'], r['T'], r['S'],
                r['step'], dt_frame, r['Nu'], r['Sh'])
            frames.append(frame)
            if (i + 1) % 50 == 0 or (i + 1) == n_frames:
                print(f"  rendered {i+1}/{n_frames} frames", flush=True)

        plt.close(handles['fig'])

        try:
            import imageio
            imageio.mimwrite(video_path, frames, fps=video_fps, macro_block_size=2)
            print(f"Video saved -> {video_path}")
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
            ani.save(video_path, writer='ffmpeg', fps=video_fps)
            plt.close(fig)
            print(f"Video saved -> {video_path}")

    return Nu_history, Sh_history, reward_total


if __name__ == '__main__':
    print("evaluate_dd.py starting...", flush=True)
    parser = argparse.ArgumentParser(description='Evaluate trained DD policy')
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--config', type=str, default='config_dd.yaml')
    parser.add_argument('--video', type=str, default=None)
    parser.add_argument('--steps', type=int, default=None)
    parser.add_argument('--fps', type=int, default=10)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--no-warmup', action='store_true')
    parser.add_argument('--no-control', action='store_true', help='Run with zero actions (no policy)')
    parser.add_argument('--subframes', type=int, default=1, help='Frames per action step (more = smoother video, same duration)')
    parser.add_argument('--save-data', type=str, default=None, metavar='PATH', help='Save episode records to .npz after simulation')
    parser.add_argument('--load-data', type=str, default=None, metavar='PATH', help='Load records from .npz, skip simulation entirely')
    parser.add_argument('--match-limits', type=str, default=None, metavar='PATH', help='Widen colorbar limits to also cover another .npz dataset')
    args = parser.parse_args()
    if not args.load_data and not args.no_control and args.checkpoint is None:
        parser.error('--checkpoint is required unless --no-control or --load-data is used')

    evaluate(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        video_path=args.video,
        n_steps=args.steps,
        fps=args.fps,
        device=args.device,
        no_warmup=args.no_warmup,
        no_control=args.no_control,
        subframes=args.subframes,
        save_data=args.save_data,
        load_data=args.load_data,
        match_limits=args.match_limits,
    )

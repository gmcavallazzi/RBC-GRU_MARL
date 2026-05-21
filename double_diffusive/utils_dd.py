import os
import yaml
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def load_config(path='config_dd.yaml'):
    """Load YAML configuration file."""
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def warm_up_solver(solver, n_steps=50000, verbose=True):
    """Run solver to uncontrolled steady state, with transparent disk caching."""
    cache_dir  = 'steady_state'
    Le_str = f"{solver.Le:.1f}".replace('.', 'p')
    Nrho_str = f"{solver.N_rho:.2f}".replace('.', 'p')
    cache_name = f"DD_Ra{int(solver.Ra)}_Le{Le_str}_Nrho{Nrho_str}_nx{solver.nx}_ny{solver.ny}.npz"
    cache_path = os.path.join(cache_dir, cache_name)

    if os.path.exists(cache_path):
        data = np.load(cache_path)
        state_dict = {k: torch.tensor(data[k], device=solver.device, dtype=solver.dtype)
                      for k in ['u', 'v', 'T', 'S', 'p']}
        solver.load_state_dict(state_dict)
        if verbose:
            print(f"Loaded steady state from {cache_path}  "
                  f"(Nu={solver.compute_nusselt_average():.4f}, "
                  f"Sh={solver.compute_sherwood_average():.4f})")
        return

    solver.reset(initial_condition='adverse_gradient')
    if verbose:
        print(f"Computing steady state  Ra={solver.Ra:.0e}  Le={solver.Le}  "
              f"N_rho={solver.N_rho}  nx={solver.nx}  ({n_steps} steps) ...")
    for step in range(1, n_steps + 1):
        solver.step()
        if verbose and step % 10000 == 0:
            print(f"  Step {step:6d}: Nu = {solver.compute_nusselt_average():.4f}, "
                  f"Sh = {solver.compute_sherwood_average():.4f}")

    os.makedirs(cache_dir, exist_ok=True)
    state = solver.get_state_dict()
    np.savez(cache_path, **{k: v.cpu().numpy() for k, v in state.items()})
    if verbose:
        print(f"Saved steady state -> {cache_path}  "
              f"(Nu={solver.compute_nusselt_average():.4f}, "
              f"Sh={solver.compute_sherwood_average():.4f})")


# ============================================================================
# Reward computation
# ============================================================================

def compute_reward(solver, config, action=None, prev_action=None):
    rc = config['reward']
    objective = rc['objective']
    global_weight = rc.get('global_weight', 1.0)

    if objective == 'maximize_nusselt':
        Nu = solver.compute_nusselt_average()
        baseline = rc.get('nusselt_baseline', 2.68)
        reward = (Nu - baseline) / max(abs(baseline), 1e-8)
    elif objective == 'minimize_nusselt':
        Nu = solver.compute_nusselt_average()
        baseline = rc['nusselt_baseline']
        reward = (baseline - Nu) / max(abs(baseline), 1e-8)
    else:
        raise ValueError(f"Unknown objective: {objective}")

    penalty = 0.0
    if action is not None:
        ap = rc.get('action_penalty', {})
        if ap.get('lambda_energy', 0) > 0:
            action_zm = action - np.mean(action)
            penalty += ap['lambda_energy'] * float(np.mean(action_zm ** 2))
        if ap.get('lambda_smooth', 0) > 0 and len(action) > 1:
            diffs = np.diff(action)
            penalty += ap['lambda_smooth'] * float(np.mean(diffs ** 2))
        if ap.get('lambda_temporal', 0) > 0 and prev_action is not None:
            penalty += ap['lambda_temporal'] * float(np.mean((action - prev_action) ** 2))

    return global_weight * reward - penalty


# ============================================================================
# Visualization — all return numpy HWC images for TensorBoard add_image
# ============================================================================

def _fig_to_numpy(fig):
    """Convert matplotlib figure to numpy RGB array."""
    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    image = np.asarray(buf)[:, :, :3].copy()
    plt.close(fig)
    return image


def plot_fields(solver, episode=0, step=0, save_path=None):
    """6-panel figure: temperature, salinity, velocity, vorticity, streamlines."""
    u, v, T, S = solver.get_fields()
    u_np = u.cpu().numpy()
    v_np = v.cpu().numpy()
    T_np = T.cpu().numpy()
    S_np = S.cpu().numpy()

    ny, nx = T_np.shape
    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 1, ny)
    X, Y = np.meshgrid(x, y)

    speed = np.sqrt(u_np ** 2 + v_np ** 2)
    dvdx = np.gradient(v_np, 1.0 / nx, axis=1)
    dudy = np.gradient(u_np, 1.0 / ny, axis=0)
    vort = dvdx - dudy

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    # Temperature
    im0 = axes[0, 0].contourf(X, Y, T_np, levels=20, cmap='hot')
    axes[0, 0].set_title('Temperature')
    axes[0, 0].set_aspect('equal')
    plt.colorbar(im0, ax=axes[0, 0])

    # Salinity
    im1 = axes[0, 1].contourf(X, Y, S_np, levels=20, cmap='YlGnBu')
    axes[0, 1].set_title('Salinity')
    axes[0, 1].set_aspect('equal')
    plt.colorbar(im1, ax=axes[0, 1])

    # Streamlines
    lw = 1.5 * speed / max(speed.max(), 1e-10) + 0.3
    axes[0, 2].streamplot(X, Y, u_np, v_np, color=speed, cmap='viridis',
                          linewidth=lw, density=1.5)
    axes[0, 2].set_title('Streamlines')
    axes[0, 2].set_aspect('equal')

    # Velocity magnitude
    im3 = axes[1, 0].contourf(X, Y, speed, levels=20, cmap='viridis')
    axes[1, 0].set_title('|V|')
    axes[1, 0].set_aspect('equal')
    plt.colorbar(im3, ax=axes[1, 0])

    # Vorticity
    vlim = max(np.abs(vort).max(), 0.01)
    im4 = axes[1, 1].contourf(X, Y, vort, levels=20, cmap='RdBu_r', vmin=-vlim, vmax=vlim)
    axes[1, 1].set_title('Vorticity')
    axes[1, 1].set_aspect('equal')
    plt.colorbar(im4, ax=axes[1, 1])

    # T-S difference (highlights where the fields decouple)
    diff = T_np / max(T_np.max(), 1e-10) - S_np / max(S_np.max(), 1e-10)
    dlim = max(np.abs(diff).max(), 0.01)
    im5 = axes[1, 2].contourf(X, Y, diff, levels=20, cmap='PuOr', vmin=-dlim, vmax=dlim)
    axes[1, 2].set_title('T* - S* (normalised)')
    axes[1, 2].set_aspect('equal')
    plt.colorbar(im5, ax=axes[1, 2])

    fig.suptitle(f'Episode {episode}, Step {step}', fontsize=13)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    return _fig_to_numpy(fig)


def plot_bottom_wall_salinity(segment_salts, episode=0, step=0):
    """Bar chart of bottom wall segment salinity control values."""
    n_seg = len(segment_salts)
    seg_arr = np.array(segment_salts)
    ref = float(seg_arr.mean())
    vabs = max(np.abs(seg_arr - ref).max(), 1e-6)
    ylim_lo, ylim_hi = ref - vabs * 1.3, ref + vabs * 1.3
    norm_vals = (seg_arr - ylim_lo) / (ylim_hi - ylim_lo)
    colors = plt.cm.YlGnBu(norm_vals)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(range(n_seg), seg_arr, color=colors, edgecolor='black', width=0.8)
    ax.set_xlabel('Segment')
    ax.set_ylabel('Salinity (S)')
    ax.set_title(f'Bottom wall salinity control (Ep {episode}, Step {step})')
    ax.set_ylim(ylim_lo, ylim_hi)
    tick_positions = np.linspace(0, n_seg - 1, 10).astype(int)
    ax.set_xticks(tick_positions)
    ax.axhline(y=ref, color='gray', linestyle='--', linewidth=1, label=f'S_ref={ref:.2f}')
    ax.legend(fontsize=9)
    plt.tight_layout()
    return _fig_to_numpy(fig)


def plot_action_history(action_history, episode=0):
    """Heatmap of actions over time within an episode."""
    if len(action_history) < 2:
        return None
    data = np.array(action_history)
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(data.T, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1,
                   origin='lower', interpolation='nearest')
    ax.set_xlabel('DRL step')
    ax.set_ylabel('Segment')
    ax.set_title(f'Action history (Ep {episode})')
    plt.colorbar(im, ax=ax, label='Raw action')
    plt.tight_layout()
    return _fig_to_numpy(fig)


def create_episode_snapshot_visualization(snapshots, episode=0):
    """5-row x 3-col grid: rows = (T, S, u, v, wall salinity), columns = 3 time snapshots."""
    has_action = 'segment_salts' in snapshots[0]
    n_rows = 5 if has_action else 4
    fig, axes = plt.subplots(n_rows, 3, figsize=(14, 4 * n_rows))

    field_keys = ['T', 'S', 'u', 'v']
    row_labels = ['Temperature', 'Salinity', 'u-velocity', 'v-velocity']
    cmaps = ['hot', 'YlGnBu', 'RdBu_r', 'RdBu_r']

    row_limits = []
    for key in field_keys:
        all_vals = np.concatenate([snap[key].ravel() for snap in snapshots])
        if key in ('T', 'S'):
            row_limits.append((all_vals.min(), all_vals.max()))
        else:
            vmax = max(np.abs(all_vals).max(), 0.01)
            row_limits.append((-vmax, vmax))

    for col, snap in enumerate(snapshots):
        for row, key in enumerate(field_keys):
            ax = axes[row, col]
            vmin, vmax = row_limits[row]
            im = ax.imshow(snap[key], cmap=cmaps[row], aspect='equal', origin='lower',
                           vmin=vmin, vmax=vmax)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            if row == 0:
                ax.set_title(f"step {snap['step']}", fontsize=11)
            if col == 0:
                ax.set_ylabel(row_labels[row], fontsize=11)
            ax.set_xticks([])
            ax.set_yticks([])

        # Bottom wall salinity bar
        if has_action:
            ax = axes[4, col]
            seg_s = np.array(snap['segment_salts'])
            S_ref = float(seg_s.mean())
            vabs = max(np.abs(seg_s - S_ref).max(), 1e-6)
            ylim_lo = S_ref - vabs * 1.3
            ylim_hi = S_ref + vabs * 1.3
            norm_vals = (seg_s - ylim_lo) / (ylim_hi - ylim_lo)
            colors = plt.cm.YlGnBu(norm_vals)
            ax.bar(range(len(seg_s)), seg_s, color=colors, edgecolor='black', width=0.8)
            ax.set_ylim(ylim_lo, ylim_hi)
            ax.axhline(y=S_ref, color='gray', linestyle='--', linewidth=0.8)
            if col == 0:
                ax.set_ylabel('Wall S', fontsize=11)
            ax.set_xticks([])

    fig.suptitle(f'Episode {episode}', fontsize=13, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return _fig_to_numpy(fig)


def log_episode_to_tensorboard(writer, episode_num, episode_data, config=None):
    """Centralized TensorBoard logging for one episode."""
    d = episode_data

    # -- Scalars --
    writer.add_scalar('Reward/episode', d['reward'], episode_num)
    writer.add_scalar('Physics/nusselt_avg', d['nusselt_avg'], episode_num)
    if 'nusselt_late' in d:
        writer.add_scalar('Physics/nusselt_late', d['nusselt_late'], episode_num)
    if 'sherwood_avg' in d:
        writer.add_scalar('Physics/sherwood_avg', d['sherwood_avg'], episode_num)
    writer.add_scalar('Physics/cfl_max', d.get('cfl_max', 0), episode_num)

    if d.get('train_count', 0) > 0:
        tc = d['train_count']
        writer.add_scalar('Loss/critic', d['critic_loss'] / tc, episode_num)
        writer.add_scalar('Loss/actor_total', d['actor_loss'] / tc, episode_num)
        writer.add_scalar('Loss/q_value', d.get('q_value', 0) / tc, episode_num)
        writer.add_scalar('Loss/zero_mean', d.get('z_loss', 0) / tc, episode_num)
        writer.add_scalar('Loss/smoothness', d.get('s_loss', 0) / tc, episode_num)

    writer.add_scalar('Control/physical_energy', d.get('actuation_energy', 0), episode_num)
    writer.add_scalar('Action/mean', d.get('action_mean', 0), episode_num)
    writer.add_scalar('Action/std', d.get('action_std', 0), episode_num)
    writer.add_scalar('Control/physical_rms', d.get('action_rms', 0), episode_num)
    writer.add_scalar('Action/temporal_change', d.get('temporal_change', 0), episode_num)

    if 'noise_sigma' in d:
        writer.add_scalar('Exploration/noise_sigma', d['noise_sigma'], episode_num)

    # -- Images --
    snapshots = d.get('snapshots', [])
    if len(snapshots) == 3:
        try:
            img = create_episode_snapshot_visualization(snapshots, episode_num)
            writer.add_image('Snapshots/episode_fields', img, episode_num, dataformats='HWC')
        except Exception as e:
            print(f"Warning: snapshot viz failed: {e}")

    solver = d.get('solver')
    if solver is not None:
        try:
            img = plot_fields(solver, episode=episode_num, step=d.get('episode_length', 0))
            writer.add_image('Fields/end_of_episode', img, episode_num, dataformats='HWC')
        except Exception as e:
            print(f"Warning: field plot failed: {e}")

    seg_salts = d.get('segment_salts_final')
    if seg_salts is not None:
        try:
            img = plot_bottom_wall_salinity(seg_salts, episode=episode_num,
                                            step=d.get('episode_length', 0))
            writer.add_image('Control/bottom_wall', img, episode_num, dataformats='HWC')
        except Exception as e:
            print(f"Warning: wall salinity plot failed: {e}")

    action_history = d.get('action_history')
    if action_history and len(action_history) > 2:
        try:
            img = plot_action_history(action_history, episode=episode_num)
            if img is not None:
                writer.add_image('Control/action_history', img, episode_num, dataformats='HWC')
        except Exception as e:
            print(f"Warning: action history plot failed: {e}")

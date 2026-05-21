import os
import yaml
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def load_config(path='config.yaml'):
    """Load YAML configuration file."""
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def warm_up_solver(solver, n_steps=50000, verbose=True):
    """Run solver to uncontrolled steady state, with transparent disk caching.

    Cache lives in ./steady_state/ and is keyed by Ra and grid size:
        steady_state/Ra{Ra}_nx{nx}.npz

    If the file exists it is loaded instantly; otherwise the solver is run
    for n_steps and the result is saved for future use.
    """
    cache_dir  = 'steady_state'
    cache_name = f"Ra{int(solver.Ra)}_nx{solver.nx}.npz"
    cache_path = os.path.join(cache_dir, cache_name)

    if os.path.exists(cache_path):
        data = np.load(cache_path)
        state_dict = {k: torch.tensor(data[k], device=solver.device, dtype=solver.dtype)
                      for k in ['u', 'v', 'T', 'p']}
        solver.load_state_dict(state_dict)
        if verbose:
            print(f"Loaded steady state from {cache_path}  "
                  f"(Nu={solver.compute_nusselt_average():.4f})")
        return

    # Not cached — compute from scratch
    solver.reset(initial_condition='linear')
    if verbose:
        print(f"Computing steady state  Ra={solver.Ra:.0e}  nx={solver.nx}  "
              f"({n_steps} steps) ...")
    for step in range(1, n_steps + 1):
        solver.step()
        if verbose and step % 10000 == 0:
            print(f"  Step {step:6d}: Nu = {solver.compute_nusselt_average():.4f}")

    os.makedirs(cache_dir, exist_ok=True)
    state = solver.get_state_dict()
    np.savez(cache_path, **{k: v.cpu().numpy() for k, v in state.items()})
    if verbose:
        print(f"Saved steady state → {cache_path}  "
              f"(Nu={solver.compute_nusselt_average():.4f})")


# ============================================================================
# Reward computation
# ============================================================================

_baseline_cache = {}

_sqrt_fit_cache = None

def _get_sqrt_fit(filepath='sqrt_fit_data.npz'):
    """Load cached sqrt fit coefficients (a, b) for Nu = a*sqrt(E) + b."""
    global _sqrt_fit_cache
    if _sqrt_fit_cache is None:
        data = np.load(filepath)
        _sqrt_fit_cache = (float(data['a']), float(data['b']))
    return _sqrt_fit_cache


def get_interpolated_baseline(energy, filepath):
    """Interpolate Nu from a saved parametric study npz file."""
    if filepath not in _baseline_cache:
        data = np.load(filepath)
        # np.interp requires x-coordinates to be increasingly sorted
        e = data['energies'][::-1]
        nu = data['nusselt'][::-1]
        _baseline_cache[filepath] = (e, nu)
    e, nu = _baseline_cache[filepath]
    return float(np.interp(energy, e, nu))


def compute_reward(solver, config, action=None, prev_action=None):
    rc = config['reward']
    objective = rc['objective']
    global_weight = rc.get('global_weight', 1.0)

    if objective == 'maximize_nusselt':
        Nu = solver.compute_nusselt_average()
        baseline = rc.get('nusselt_baseline', 2.243)
        reward = (Nu - baseline) / max(abs(baseline), 1e-8)
    elif objective == 'minimize_nusselt':
        Nu = solver.compute_nusselt_average()
        baseline = rc['nusselt_baseline']
        reward = (baseline - Nu) / max(abs(baseline), 1e-8)
    elif objective == 'uniform_temperature':
        _, _, T = solver.get_fields()
        ny, nx = T.shape
        region = T[ny // 4:3 * ny // 4, nx // 4:3 * nx // 4]
        reward = -region.var().item()
    else:
        raise ValueError(f"Unknown objective: {objective}")

    penalty = 0.0
    if action is not None:
        ap = rc.get('action_penalty', {})
        if ap.get('lambda_energy', 0) > 0:
            seg_vals = apply_zero_mean_constraint(action, config)
            penalty += ap['lambda_energy'] * float(np.mean(seg_vals ** 2))
        if ap.get('lambda_smooth', 0) > 0 and len(action) > 1:
            diffs = np.diff(action)
            penalty += ap['lambda_smooth'] * float(np.mean(diffs ** 2))
        if ap.get('lambda_temporal', 0) > 0 and prev_action is not None:
            penalty += ap['lambda_temporal'] * float(np.mean((action - prev_action) ** 2))

    return global_weight * reward - penalty


def apply_zero_mean_constraint(raw_action, config):
    cc = config['control']
    T_ref = cc.get('T_ref', 0.0)
    amplitude = cc.get('amplitude', 0.4)
    control_type = cc.get('type', 'temperature')
    action_zm = raw_action - np.mean(raw_action)
    if control_type == 'flux':
        # Scale by 1/dy so that amplitude stays grid-independent:
        # the solver BC is T[0] = T[1] + q*dy, so q = amplitude/dy
        # gives a wall temperature perturbation of O(amplitude).
        dy = 1.0 / config['solver']['ny']
        segment_vals = T_ref + action_zm * amplitude / dy
    else:
        segment_vals = T_ref + action_zm * amplitude
    return segment_vals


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
    """4-panel figure: temperature contours, streamlines, velocity magnitude, vorticity."""
    u, v, T = solver.get_fields()
    u_np = u.cpu().numpy()
    v_np = v.cpu().numpy()
    T_np = T.cpu().numpy()

    ny, nx = T_np.shape
    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 1, ny)
    X, Y = np.meshgrid(x, y)

    speed = np.sqrt(u_np ** 2 + v_np ** 2)

    # Vorticity: dv/dx - du/dy (central differences)
    dvdx = np.gradient(v_np, 1.0 / nx, axis=1)
    dudy = np.gradient(u_np, 1.0 / ny, axis=0)
    vort = dvdx - dudy

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Temperature
    im0 = axes[0, 0].contourf(X, Y, T_np, levels=20, cmap='hot')
    axes[0, 0].set_title('Temperature')
    axes[0, 0].set_aspect('equal')
    plt.colorbar(im0, ax=axes[0, 0])

    # Streamlines
    lw = 1.5 * speed / max(speed.max(), 1e-10) + 0.3
    axes[0, 1].streamplot(X, Y, u_np, v_np, color=speed, cmap='viridis',
                          linewidth=lw, density=1.5)
    axes[0, 1].set_title('Streamlines')
    axes[0, 1].set_aspect('equal')

    # Velocity magnitude
    im2 = axes[1, 0].contourf(X, Y, speed, levels=20, cmap='viridis')
    axes[1, 0].set_title('|V|')
    axes[1, 0].set_aspect('equal')
    plt.colorbar(im2, ax=axes[1, 0])

    # Vorticity
    vlim = max(np.abs(vort).max(), 0.01)
    im3 = axes[1, 1].contourf(X, Y, vort, levels=20, cmap='RdBu_r', vmin=-vlim, vmax=vlim)
    axes[1, 1].set_title('Vorticity')
    axes[1, 1].set_aspect('equal')
    plt.colorbar(im3, ax=axes[1, 1])

    fig.suptitle(f'Episode {episode}, Step {step}', fontsize=13)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    return _fig_to_numpy(fig)


def plot_bottom_wall_temperature(segment_temps, episode=0, step=0, control_type='temperature'):
    """Bar chart of bottom wall segment control values."""
    n_seg = len(segment_temps)
    seg_arr = np.array(segment_temps)
    ref = float(seg_arr.mean())
    vabs = max(np.abs(seg_arr - ref).max(), 1e-6)
    ylim_lo, ylim_hi = ref - vabs * 1.3, ref + vabs * 1.3
    norm_vals = (seg_arr - ylim_lo) / (ylim_hi - ylim_lo)  # [0,1] for colormap
    colors = plt.cm.coolwarm(norm_vals)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(range(n_seg), seg_arr, color=colors, edgecolor='black', width=0.8)
    ax.set_xlabel('Segment')
    if control_type == 'flux':
        ax.set_ylabel('Heat flux (q)')
        ref_label = f'q_ref={ref:.2f}'
    else:
        ax.set_ylabel('Temperature (T)')
        ref_label = f'T_ref={ref:.2f}'
    ax.set_title(f'Bottom wall control (Ep {episode}, Step {step})')
    ax.set_ylim(ylim_lo, ylim_hi)
    tick_positions = np.linspace(0, n_seg - 1, 10).astype(int)
    ax.set_xticks(tick_positions)
    ax.axhline(y=ref, color='gray', linestyle='--', linewidth=1, label=ref_label)
    ax.legend(fontsize=9)
    plt.tight_layout()
    return _fig_to_numpy(fig)



def plot_action_history(action_history, episode=0):
    """Heatmap of actions over time within an episode. action_history: list of (n_seg,) arrays."""
    if len(action_history) < 2:
        return None
    data = np.array(action_history)  # (n_steps, n_seg)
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
    """4-row x 3-col grid: rows = (T, u, v, action), columns = 3 time snapshots."""
    has_action = 'segment_temps' in snapshots[0]
    n_rows = 4 if has_action else 3
    fig, axes = plt.subplots(n_rows, 3, figsize=(14, 4 * n_rows))

    field_keys = ['T', 'u', 'v']
    row_labels = ['Temperature', 'u-velocity', 'v-velocity']
    cmaps = ['hot', 'RdBu_r', 'RdBu_r']

    row_limits = []
    for key in field_keys:
        all_vals = np.concatenate([snap[key].ravel() for snap in snapshots])
        if key == 'T':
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

        # Bottom wall temperature bar
        if has_action:
            ax = axes[3, col]
            seg_t = np.array(snap['segment_temps'])
            T_ref = float(seg_t.mean())
            vabs = max(np.abs(seg_t - T_ref).max(), 1e-6)
            ylim_lo = T_ref - vabs * 1.3
            ylim_hi = T_ref + vabs * 1.3
            norm_vals = (seg_t - ylim_lo) / (ylim_hi - ylim_lo)
            colors = plt.cm.coolwarm(norm_vals)
            ax.bar(range(len(seg_t)), seg_t, color=colors, edgecolor='black', width=0.8)
            ax.set_ylim(ylim_lo, ylim_hi)
            ax.axhline(y=T_ref, color='gray', linestyle='--', linewidth=0.8)
            if col == 0:
                ax.set_ylabel('Wall T', fontsize=11)
            ax.set_xticks([])

    fig.suptitle(f'Episode {episode}', fontsize=13, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return _fig_to_numpy(fig)


def log_episode_to_tensorboard(writer, episode_num, episode_data, config=None):
    """
    Centralized TensorBoard logging for one episode.

    episode_data: dict with keys:
        reward, nusselt_avg, episode_length, cfl_max,
        critic_loss, actor_loss, q_value, train_count,
        action_mean, action_std, action_rms,
        temporal_change, segment_temps_final,
        snapshots (list of snapshot dicts),
        action_history (list of action arrays),
        solver (CavitySolver reference for Nusselt profiles),
        fields_image (optional pre-rendered image)
    """
    d = episode_data

    # -- Scalars --
    writer.add_scalar('Reward/episode', d['reward'], episode_num)
    writer.add_scalar('Physics/nusselt_avg', d['nusselt_avg'], episode_num)
    if 'nusselt_late' in d:
        writer.add_scalar('Physics/nusselt_late', d['nusselt_late'], episode_num)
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
    # Flow field snapshots (3 time points within episode)
    snapshots = d.get('snapshots', [])
    if len(snapshots) == 3:
        try:
            img = create_episode_snapshot_visualization(snapshots, episode_num)
            writer.add_image('Snapshots/episode_fields', img, episode_num, dataformats='HWC')
        except Exception as e:
            print(f"Warning: snapshot viz failed: {e}")

    # Full 4-panel flow field at end of episode
    solver = d.get('solver')
    if solver is not None:
        try:
            img = plot_fields(solver, episode=episode_num, step=d.get('episode_length', 0))
            writer.add_image('Fields/end_of_episode', img, episode_num, dataformats='HWC')
        except Exception as e:
            print(f"Warning: field plot failed: {e}")

    # Bottom wall control
    seg_temps = d.get('segment_temps_final')
    if seg_temps is not None:
        try:
            control_type = config.get('control', {}).get('type', 'temperature') if config else 'temperature'
            img = plot_bottom_wall_temperature(seg_temps, episode=episode_num,
                                               step=d.get('episode_length', 0),
                                               control_type=control_type)
            writer.add_image('Control/bottom_wall', img, episode_num, dataformats='HWC')
        except Exception as e:
            print(f"Warning: wall temp plot failed: {e}")

    # Action history heatmap
    action_history = d.get('action_history')
    if action_history and len(action_history) > 2:
        try:
            img = plot_action_history(action_history, episode=episode_num)
            if img is not None:
                writer.add_image('Control/action_history', img, episode_num, dataformats='HWC')
        except Exception as e:
            print(f"Warning: action history plot failed: {e}")

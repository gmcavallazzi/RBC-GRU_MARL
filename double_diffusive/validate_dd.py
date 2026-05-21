"""
Validate the DD solver at various (Le, N_rho) combinations.

Expected behaviors:
  - Le=1, N_rho=0: recovers pure RBC (Nu ~ 2.68)
  - N_rho < 1: temperature dominates, vigorous convection
  - N_rho ~ 1: competition, oscillatory instabilities
  - N_rho > 1: salt stabilizes, weak convection (Nu ~ 1)
  - Le > 1: S boundary layers thinner than T

Usage:
  python validate_dd.py                               # default: Le=5, N_rho=0.8
  python validate_dd.py --le 1.0 --nrho 0.0           # pure RBC limit
  python validate_dd.py --le 1 2 5 10 --nrho 0.2 0.5 0.8 1.0 1.2  # sweep
  python validate_dd.py --plot
"""
import argparse
import time
import numpy as np
import torch
import math
from solver_dd import DDSolver


def run_baseline(nx=96, ny=64, Ra=10000, Pr=0.71, Le=5.0, N_rho=0.8,
                 dt=None, n_steps=None, t_end=800.0, device='cpu', plot=False,
                 dtype='float64', ic='adverse_gradient', bc_type='fixed', Lx=None,
                 T_H=2.0, T_C=1.0, S_H=2.0, S_C=1.0):
    """Run uncontrolled DD baseline to steady state and report diagnostics."""

    if Lx is None:
        Lx = 2 * math.pi
    Ly = 2.0
    dx = Lx / nx
    dy = Ly / ny
    nu = math.sqrt(Pr / Ra)
    alpha_t = 1.0 / math.sqrt(Ra * Pr)
    D_S = alpha_t / Le
    max_diff = max(nu, alpha_t, D_S)
    min_ds = min(dx, dy)

    if dt is None:
        dt = 0.2 * min_ds ** 2 / max_diff
        dt = round(dt, 6)

    Fo = max_diff * dt / min_ds ** 2

    if n_steps is None:
        n_steps = int(t_end / dt)

    config = {
        'solver': {
            'nx': nx, 'ny': ny, 'Ra': Ra, 'Pr': Pr, 'dt': dt,
            'Lx': Lx, 'T_H': T_H, 'T_C': T_C,
            'S_H': S_H, 'S_C': S_C,
            'Le': Le, 'N_rho': N_rho,
            'device': device, 'dtype': dtype,
            'initial_condition': ic,
            'bc_type': bc_type,
            'compile': False,
        },
        'control': {'n_segments': 10},
    }

    print(f"{'='*60}")
    print(f"DD Baseline: Le={Le}, N_rho={N_rho}, bc={bc_type}")
    print(f"{'='*60}")
    print(f"Ra = {Ra:.0e},  Pr = {Pr}")
    print(f"Grid: {nx} x {ny},  Lx = {Lx:.4f},  dt_max = {dt}  (adaptive CFL)")
    print(f"nu = {nu:.6f},  alpha = {alpha_t:.6f},  D_S = {D_S:.6f}")
    print(f"Fo(dt_max) = {Fo:.4f}  (should be < 0.25)")
    print(f"Total steps: {n_steps}  (~{n_steps * dt:.1f} time units max)")
    print(f"{'='*60}\n")

    assert Fo < 0.25, f"Fourier number too high: {Fo:.4f}. Reduce dt or grid."

    solver = DDSolver(config, device=device)
    solver.reset(initial_condition=ic)

    Nu_history = []
    Sh_history = []
    KE_history = []
    time_history = []
    t_start = time.time()
    t_sim = 0.0

    # Velocity statistics (collected every step)
    u_rms_history = []
    v_rms_history = []
    u_max_history = []
    v_max_history = []
    dt_history = []
    time_vel = []

    # Fine-grained Nu/Sh for autocorrelation (second half only)
    Nu_fine = []
    Sh_fine = []
    time_fine = []
    t_half = t_end / 2.0
    # Sample ~1000 points in the second half for good autocorrelation
    fine_interval = max(n_steps // 2000, 1)

    # Collect snapshots for plotting (IC + 6 evenly spaced frames = 7 total)
    n_snapshots = 6
    snapshot_interval = max(n_steps // n_snapshots, 1)
    snapshots = []  # list of (t, S_np)

    # Capture initial condition as first snapshot
    if plot:
        _, _, _, S0 = solver.get_fields()
        snapshots.append((0.0, S0.cpu().numpy()))

    report_interval = max(n_steps // 20, 1)
    # Velocity sampling: ~200 points total (lighter than Nu which needs wall gradients)
    vel_interval = max(n_steps // 200, 1)

    for step in range(1, n_steps + 1):
        solver.step()
        t_sim += solver.dt

        # Velocity statistics (lightweight — just reads existing fields)
        if step % vel_interval == 0:
            u_int = solver._u[1:-1, 1:-1]
            v_int = solver._v[1:-1, 1:-1]
            u_rms_history.append(torch.sqrt((u_int ** 2).mean()).item())
            v_rms_history.append(torch.sqrt((v_int ** 2).mean()).item())
            u_max_history.append(u_int.abs().max().item())
            v_max_history.append(v_int.abs().max().item())
            dt_history.append(solver.dt)
            time_vel.append(t_sim)

        # Fine-grained Nu/Sh in the second half for autocorrelation
        if t_sim >= t_half and step % fine_interval == 0:
            Nu_fine.append(solver.compute_nusselt_instant())
            Sh_fine.append(solver.compute_sherwood_average())
            time_fine.append(t_sim)

        if plot and (step % snapshot_interval == 0 or step == n_steps):
            _, _, _, S = solver.get_fields()
            snapshots.append((t_sim, S.cpu().numpy()))

        if step % report_interval == 0 or step == n_steps:
            Nu = solver.compute_nusselt_instant()
            Sh = solver.compute_sherwood_average()
            KE = solver.compute_kinetic_energy()
            cfl = solver.compute_cfl()
            elapsed = time.time() - t_start
            steps_per_sec = step / elapsed

            Nu_history.append(Nu)
            Sh_history.append(Sh)
            KE_history.append(KE)
            time_history.append(t_sim)

            print(f"  t={t_sim:7.1f}  step={step:8d}  Nu={Nu:7.4f}  Sh={Sh:7.4f}  "
                  f"KE={KE:8.2f}  CFL={cfl:.4f}  dt={solver.dt:.2e}  ({steps_per_sec:.0f} steps/s)")

    elapsed = time.time() - t_start
    Nu_final = solver.compute_nusselt_instant()
    Sh_final = solver.compute_sherwood_average()
    KE_final = solver.compute_kinetic_energy()

    print(f"\n{'='*60}")
    print(f"FINAL RESULTS  (Le={Le}, N_rho={N_rho})")
    print(f"{'='*60}")
    print(f"Nu (avg of walls): {Nu_final:.4f}")
    print(f"Sh (avg of walls): {Sh_final:.4f}")
    print(f"Kinetic energy:    {KE_final:.2f}")
    print(f"Wall time:         {elapsed:.1f} s")
    print(f"{'='*60}")

    # ------------------------------------------------------------------
    # Control design diagnostics
    # ------------------------------------------------------------------
    diag = _print_control_diagnostics(
        u_rms_history, v_rms_history, u_max_history, v_max_history,
        dt_history, time_vel, Nu_fine, Sh_fine, time_fine,
        Lx, Ly, nu, alpha_t, D_S, Le, dx, dy)

    # Save steady state
    import os
    cache_dir = 'steady_state'
    os.makedirs(cache_dir, exist_ok=True)
    Le_str = f"{Le:.1f}".replace('.', 'p')
    Nrho_str = f"{N_rho:.2f}".replace('.', 'p')
    bc_tag = f"_{bc_type}" if bc_type != 'fixed' else ''
    cache_path = os.path.join(cache_dir,
                              f"DD_Ra{int(Ra)}_Le{Le_str}_Nrho{Nrho_str}_nx{nx}_ny{ny}{bc_tag}.npz")
    state = solver.get_state_dict()
    np.savez(cache_path, **{k: v.cpu().numpy() for k, v in state.items()})
    print(f"Saved steady state -> {cache_path}")

    if plot:
        if ic == 'salt_finger':
            _plot_salt_fingers(snapshots, solver.Lx, nx, ny, Ra, Le, N_rho)
        else:
            _plot_results(solver, Nu_history, Sh_history, KE_history, time_history,
                          nx, ny, Ra, Le, N_rho)
        if diag is not None:
            diag['tau_T'] = (Ly / 2.0) ** 2 / alpha_t
            diag['tau_S'] = (Ly / 2.0) ** 2 / D_S
            _plot_control_diagnostics(diag, Lx, Ra, Le, N_rho)

    return solver, Nu_final, Sh_final, KE_final


def _compute_autocorrelation(signal, max_lag=None):
    """Normalized autocorrelation of a 1D signal (subtract mean, normalize by variance)."""
    x = np.array(signal, dtype=np.float64)
    x = x - x.mean()
    var = x.var()
    if var < 1e-30:
        return np.ones(1), 0
    n = len(x)
    if max_lag is None:
        max_lag = n // 2
    acf = np.correlate(x, x, mode='full')[n - 1:n - 1 + max_lag]
    acf = acf / (var * n)
    # Decorrelation time: first zero crossing (or integral time scale)
    zero_idx = np.where(acf < 0)[0]
    tau_idx = zero_idx[0] if len(zero_idx) > 0 else max_lag - 1
    return acf, tau_idx


def _print_control_diagnostics(u_rms_hist, v_rms_hist, u_max_hist, v_max_hist,
                                dt_hist, time_vel, Nu_fine, Sh_fine, time_fine,
                                Lx, Ly, nu, alpha_t, D_S, Le, dx, dy):
    """Print velocity statistics, time scales, and actuation dt recommendation."""
    if len(u_rms_hist) < 4:
        print("\n(Not enough data for control diagnostics — run longer)")
        return

    # Use second half of velocity data (statistically developed flow)
    n2 = len(u_rms_hist) // 2
    u_rms = np.array(u_rms_hist[n2:])
    v_rms = np.array(v_rms_hist[n2:])
    u_max = np.array(u_max_hist[n2:])
    v_max = np.array(v_max_hist[n2:])
    dt_arr = np.array(dt_hist[n2:])

    H = Ly / 2.0  # half-height (normalised to 1)

    print(f"\n{'='*60}")
    print("CONTROL DESIGN DIAGNOSTICS")
    print(f"{'='*60}")

    # --- Velocity statistics ---
    print(f"\nVelocity statistics (second-half averages):")
    print(f"  u_rms = {u_rms.mean():.6f}   (std {u_rms.std():.6f})")
    print(f"  v_rms = {v_rms.mean():.6f}   (std {v_rms.std():.6f})")
    print(f"  u_max = {u_max.mean():.6f}   (peak {u_max.max():.6f})")
    print(f"  v_max = {v_max.mean():.6f}   (peak {v_max.max():.6f})")

    # --- Adaptive dt statistics ---
    print(f"\nAdaptive dt statistics (second-half):")
    print(f"  dt_mean = {dt_arr.mean():.2e}   dt_min = {dt_arr.min():.2e}   dt_max = {dt_arr.max():.2e}")

    # --- Characteristic time scales ---
    tau_nu = H ** 2 / nu
    tau_T = H ** 2 / alpha_t
    tau_S = H ** 2 / D_S

    V_rms_avg = v_rms.mean()
    U_rms_avg = u_rms.mean()
    speed_rms = np.sqrt(u_rms ** 2 + v_rms ** 2).mean()
    tau_conv_v = H / V_rms_avg if V_rms_avg > 1e-10 else float('inf')
    tau_conv_h = Lx / U_rms_avg if U_rms_avg > 1e-10 else float('inf')
    tau_conv = H / speed_rms if speed_rms > 1e-10 else float('inf')

    print(f"\nCharacteristic time scales:")
    print(f"  tau_nu  = {tau_nu:.1f}        (viscous diffusion, H^2/nu)")
    print(f"  tau_T   = {tau_T:.1f}        (thermal diffusion, H^2/alpha)")
    print(f"  tau_S   = {tau_S:.1f}     (solutal diffusion, H^2/D_S)")
    print(f"  tau_conv_v = {tau_conv_v:.2f}     (vertical turnover, H/v_rms)")
    print(f"  tau_conv_h = {tau_conv_h:.2f}     (horizontal turnover, Lx/u_rms)")
    print(f"  tau_conv   = {tau_conv:.2f}     (isotropic turnover, H/speed_rms)")

    # --- Nu / Sh autocorrelation ---
    tau_Nu_time = None
    tau_Sh_time = None
    if len(Nu_fine) >= 20:
        dt_fine = np.diff(np.array(time_fine)).mean() if len(time_fine) > 1 else 1.0
        acf_Nu, tau_Nu_idx = _compute_autocorrelation(Nu_fine)
        acf_Sh, tau_Sh_idx = _compute_autocorrelation(Sh_fine)
        tau_Nu_time = tau_Nu_idx * dt_fine
        tau_Sh_time = tau_Sh_idx * dt_fine

        print(f"\nAutocorrelation (second-half, {len(Nu_fine)} samples, dt_sample={dt_fine:.4f}):")
        print(f"  Nu decorrelation time = {tau_Nu_time:.2f}   ({tau_Nu_idx} samples)")
        print(f"  Sh decorrelation time = {tau_Sh_time:.2f}   ({tau_Sh_idx} samples)")
    else:
        acf_Nu, acf_Sh, dt_fine = None, None, None
        print(f"\nAutocorrelation: not enough fine samples ({len(Nu_fine)}), need >= 20")

    # --- Actuation dt recommendation ---
    print(f"\n{'='*60}")
    print("ACTUATION DT RECOMMENDATION")
    print(f"{'='*60}")

    # Primary: 0.5-1.5x vertical convective turnover
    dt_low = 0.5 * tau_conv_v
    dt_high = 1.5 * tau_conv_v
    dt_rec = tau_conv_v  # start at 1x turnover

    # Refine with autocorrelation if available:
    # actuation should be >= decorrelation time (no point acting faster
    # than the flow forgets the previous action)
    if tau_Nu_time is not None and tau_Nu_time > 0:
        dt_low = max(dt_low, tau_Nu_time)
        dt_rec = max(dt_rec, 1.5 * tau_Nu_time)

    # Use mean adaptive dt for substep calculation
    dt_solver = dt_arr.mean()

    substeps_low = max(1, int(round(dt_low / dt_solver)))
    substeps_rec = max(1, int(round(dt_rec / dt_solver)))
    substeps_high = max(1, int(round(dt_high / dt_solver)))

    print(f"\n  Based on tau_conv_v = {tau_conv_v:.2f} (vertical turnover):")
    print(f"    Range:       action_dt = {dt_low:.2f} — {dt_high:.2f}")
    print(f"    Recommended: action_dt = {dt_rec:.2f}")
    print(f"")
    print(f"  At dt_solver ~ {dt_solver:.2e}:")
    print(f"    Range:       n_substeps = {substeps_low} — {substeps_high}")
    print(f"    Recommended: n_substeps = {substeps_rec}")
    print(f"")
    print(f"  Episode sanity check (200 actions):")
    print(f"    Total sim time = {200 * dt_rec:.1f} time units")
    print(f"    Total solver steps = {200 * substeps_rec:,}")
    print(f"    = {200 * dt_rec / tau_conv_v:.1f} vertical turnovers")
    if tau_Nu_time is not None:
        print(f"    = {200 * dt_rec / tau_Nu_time:.1f} Nu decorrelation times")
    print(f"{'='*60}")

    return {
        'u_rms': u_rms.mean(), 'v_rms': V_rms_avg,
        'u_max': u_max.max(), 'v_max': v_max.max(),
        'dt_solver_mean': dt_solver,
        'tau_conv_v': tau_conv_v, 'tau_conv_h': tau_conv_h,
        'tau_Nu': tau_Nu_time, 'tau_Sh': tau_Sh_time,
        'dt_rec': dt_rec, 'substeps_rec': substeps_rec,
        'acf_Nu': acf_Nu, 'acf_Sh': acf_Sh, 'dt_fine': dt_fine,
        'time_vel': np.array(time_vel[n2:]),
        'u_rms_hist': u_rms, 'v_rms_hist': v_rms,
    }


def _plot_control_diagnostics(diag, Lx, Ra, Le, N_rho):
    """Plot velocity evolution, autocorrelation, and annotated actuation dt."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # Panel 1: velocity rms evolution (second half)
    ax = axes[0]
    t = diag['time_vel']
    ax.plot(t, diag['u_rms_hist'], label='$u_{rms}$', linewidth=1)
    ax.plot(t, diag['v_rms_hist'], label='$v_{rms}$', linewidth=1)
    ax.axhline(diag['u_rms'], color='C0', ls='--', alpha=0.5)
    ax.axhline(diag['v_rms'], color='C1', ls='--', alpha=0.5)
    ax.set_xlabel('Time')
    ax.set_ylabel('RMS velocity')
    ax.set_title('Velocity statistics (2nd half)')
    ax.legend(fontsize=9)

    # Panel 2: Nu and Sh autocorrelation
    ax = axes[1]
    if diag['acf_Nu'] is not None:
        dt_f = diag['dt_fine']
        lags_t = np.arange(len(diag['acf_Nu'])) * dt_f
        ax.plot(lags_t, diag['acf_Nu'], label='Nu', linewidth=1.2)
        ax.plot(lags_t, diag['acf_Sh'], label='Sh', linewidth=1.2)
        if diag['tau_Nu'] is not None:
            ax.axvline(diag['tau_Nu'], color='C0', ls=':', alpha=0.7, label=f"$\\tau_{{Nu}}$={diag['tau_Nu']:.1f}")
        if diag['tau_Sh'] is not None:
            ax.axvline(diag['tau_Sh'], color='C1', ls=':', alpha=0.7, label=f"$\\tau_{{Sh}}$={diag['tau_Sh']:.1f}")
        ax.axhline(0, color='gray', ls='-', alpha=0.3)
        ax.set_xlabel('Lag (time units)')
        ax.set_ylabel('Autocorrelation')
        ax.set_title('Nu / Sh autocorrelation')
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, 'Not enough samples', ha='center', va='center',
                transform=ax.transAxes, fontsize=12)
        ax.set_title('Nu / Sh autocorrelation')

    # Panel 3: time scale summary bar chart
    ax = axes[2]
    labels = ['$\\tau_T$', '$\\tau_S$',
              '$\\tau_{conv,v}$', '$\\tau_{conv,h}$']
    vals = [diag.get('tau_T', 7000), diag.get('tau_S', 700000),
            diag['tau_conv_v'], diag['tau_conv_h']]
    colors = ['#c44', '#44c', '#2a2', '#2a2']
    ax.barh(labels, vals, color=colors, alpha=0.7)
    ax.set_xscale('log')
    ax.axvline(diag['dt_rec'], color='k', ls='--', lw=2,
               label=f"Rec. action_dt = {diag['dt_rec']:.1f}")
    ax.set_xlabel('Time (non-dim)')
    ax.set_title('Time scales & recommended action_dt')
    ax.legend(fontsize=9, loc='lower right')

    fig.suptitle(f'Control diagnostics: Ra={Ra:.2e}, Le={Le}, $N_\\rho$={N_rho}', fontsize=12)
    plt.tight_layout()
    fname = f'control_diagnostics_Ra{Ra:.0e}_Le{Le}_Nrho{N_rho}.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f"Saved {fname}")
    plt.close(fig)


def _plot_salt_fingers(snapshots, Lx, nx, ny, Ra, Le, N_rho):
    """Plot a single row of salinity snapshots with one shared colorbar."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n = len(snapshots)
    x = np.linspace(0, Lx, nx)
    y = np.linspace(-1, 1, ny)
    X, Y = np.meshgrid(x, y)

    # Global min/max across all snapshots for consistent colorbar
    vmin = min(s.min() for _, s in snapshots)
    vmax = max(s.max() for _, s in snapshots)

    aspect_ratio = 2.0 / Lx  # domain height / width
    panel_width = 2.0
    panel_height = panel_width * aspect_ratio
    fig, axes = plt.subplots(1, n, figsize=(panel_width * n + 0.8, panel_height + 0.8))
    if n == 1:
        axes = [axes]

    for i, (t, S_np) in enumerate(snapshots):
        im = axes[i].pcolormesh(X, Y, S_np, cmap='YlGnBu', shading='auto',
                                vmin=vmin, vmax=vmax)
        axes[i].set_title(f't = {t:.2f}', fontsize=10)
        axes[i].set_aspect('equal')
        axes[i].set_xlim(0, Lx)
        axes[i].set_ylim(-1, 1)
        if i == 0:
            axes[i].set_ylabel('y')
        else:
            axes[i].set_yticks([])
        axes[i].set_xlabel('x')

    fig.subplots_adjust(right=0.92, wspace=0.05)
    cbar_ax = fig.add_axes([0.93, 0.15, 0.015, 0.7])
    fig.colorbar(im, cax=cbar_ax, label='Salinity')
    fig.suptitle(f'Salt fingers: Ra={Ra:.2e}, Le={Le}, $N_\\rho$={N_rho}', fontsize=12)

    fname = f'salt_fingers_Ra{Ra:.0e}_Le{Le}_Nrho{N_rho}.png'
    fig.savefig(fname, dpi=200, bbox_inches='tight')
    print(f"Saved {fname}")
    plt.close(fig)


def _plot_results(solver, Nu_history, Sh_history, KE_history, time_history,
                  nx, ny, Ra, Le, N_rho):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    u, v, T, S = solver.get_fields()
    u_np = u.cpu().numpy()
    v_np = v.cpu().numpy()
    T_np = T.cpu().numpy()
    S_np = S.cpu().numpy()

    x = np.linspace(0, solver.Lx, nx)
    y = np.linspace(-1, 1, ny)
    X, Y = np.meshgrid(x, y)

    # Temperature and Salinity side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 4))

    im1 = ax1.pcolormesh(X, Y, T_np, cmap='RdBu_r', shading='auto')
    plt.colorbar(im1, ax=ax1, label='Temperature')
    skip_x = max(1, nx // 32)
    skip_y = max(1, ny // 8)
    ax1.quiver(X[::skip_y, ::skip_x], Y[::skip_y, ::skip_x],
               u_np[::skip_y, ::skip_x], v_np[::skip_y, ::skip_x],
               color='white', alpha=0.7)
    ax1.set_xlabel('x'); ax1.set_ylabel('y')
    ax1.set_title(f'Temperature (Nu={solver.compute_nusselt_instant():.3f})')
    ax1.set_aspect('equal')

    im2 = ax2.pcolormesh(X, Y, S_np, cmap='YlGnBu', shading='auto')
    plt.colorbar(im2, ax=ax2, label='Salinity')
    ax2.quiver(X[::skip_y, ::skip_x], Y[::skip_y, ::skip_x],
               u_np[::skip_y, ::skip_x], v_np[::skip_y, ::skip_x],
               color='white', alpha=0.7)
    ax2.set_xlabel('x'); ax2.set_ylabel('y')
    ax2.set_title(f'Salinity (Sh={solver.compute_sherwood_average():.3f})')
    ax2.set_aspect('equal')

    fig.suptitle(f'DD Baseline: Ra={Ra:.0e}, Le={Le}, N_rho={N_rho}', fontsize=13)
    plt.tight_layout()
    fname = f'dd_baseline_Le{Le}_Nrho{N_rho}_fields.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f"Saved {fname}")
    plt.close(fig)

    # Nu, Sh, KE evolution
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(time_history, Nu_history, 'b-', linewidth=1.5, label='Nusselt')
    ax1.plot(time_history, Sh_history, 'g--', linewidth=1.5, label='Sherwood')
    ax1.set_xlabel('Time')
    ax1.set_ylabel('Nu / Sh')
    ax1.legend(loc='upper left')

    ax2 = ax1.twinx()
    ax2.plot(time_history, KE_history, 'r-', linewidth=1.5, label='KE')
    ax2.set_ylabel('Kinetic Energy', color='r')
    ax2.tick_params(axis='y', labelcolor='r')
    ax2.legend(loc='upper right')

    plt.title(f'DD Evolution: Le={Le}, N_rho={N_rho}')
    plt.tight_layout()
    fname = f'dd_baseline_Le{Le}_Nrho{N_rho}_evolution.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f"Saved {fname}")
    plt.close(fig)

    # Streamlines
    fig, ax = plt.subplots(1, 1, figsize=(14, 4))
    speed = np.sqrt(u_np ** 2 + v_np ** 2)
    lw = 1.5 * speed / max(speed.max(), 1e-10) + 0.3
    ax.streamplot(X, Y, u_np, v_np, color=speed, cmap='viridis',
                  linewidth=lw, density=2)
    ax.set_xlabel('x'); ax.set_ylabel('y')
    ax.set_title(f'DD Streamlines: Le={Le}, N_rho={N_rho}')
    ax.set_aspect('equal')
    plt.tight_layout()
    fname = f'dd_baseline_Le{Le}_Nrho{N_rho}_streamlines.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f"Saved {fname}")
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Validate DD solver')
    parser.add_argument('--nx', type=int, default=96)
    parser.add_argument('--ny', type=int, default=64)
    parser.add_argument('--ra', type=float, default=10000)
    parser.add_argument('--pr', type=float, default=0.71)
    parser.add_argument('--le', type=float, nargs='*', default=[5.0])
    parser.add_argument('--nrho', type=float, nargs='*', default=[0.8])
    parser.add_argument('--dt', type=float, default=None)
    parser.add_argument('--steps', type=int, default=None)
    parser.add_argument('--time', type=float, default=800.0, help='Final simulation time')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--dtype', type=str, default='float64',
                        choices=['float32', 'float64'])
    parser.add_argument('--ic', type=str, default='adverse_gradient',
                        choices=['adverse_gradient', 'random', 'zero', 'salt_finger'],
                        help='Initial condition: adverse_gradient (weak modes), '
                             'random (broadband noise, fast plume onset), '
                             'salt_finger (step at mid-height for finger convection), zero')
    parser.add_argument('--bc', type=str, default='fixed',
                        choices=['fixed', 'no_flux'],
                        help='BC type: fixed (Dirichlet T/S on walls), '
                             'no_flux (adiabatic/impermeable walls for salt fingers)')
    parser.add_argument('--lx', type=float, default=None,
                        help='Domain width (default: 2*pi)')
    parser.add_argument('--th', type=float, default=2.0, help='T hot value')
    parser.add_argument('--tc', type=float, default=1.0, help='T cold value')
    parser.add_argument('--sh', type=float, default=2.0, help='S concentrated value')
    parser.add_argument('--sc', type=float, default=1.0, help='S dilute value')
    args = parser.parse_args()

    results = {}
    for Le in args.le:
        for N_rho in args.nrho:
            _, Nu, Sh, KE = run_baseline(
                nx=args.nx, ny=args.ny, Ra=args.ra, Pr=args.pr,
                Le=Le, N_rho=N_rho,
                dt=args.dt, n_steps=args.steps, t_end=args.time,
                device=args.device,
                plot=args.plot, dtype=args.dtype, ic=args.ic,
                bc_type=args.bc, Lx=args.lx, T_H=args.th, T_C=args.tc,
                S_H=args.sh, S_C=args.sc)
            results[(Le, N_rho)] = (Nu, Sh, KE)
            print()

    if len(results) > 1:
        print(f"\n{'='*70}")
        print(f"{'Le':>6}  {'N_rho':>6}  {'Nu':>8}  {'Sh':>8}  {'KE':>10}")
        print(f"{'-'*70}")
        for (Le, N_rho), (Nu, Sh, KE) in sorted(results.items()):
            print(f"{Le:>6.1f}  {N_rho:>6.2f}  {Nu:>8.4f}  {Sh:>8.4f}  {KE:>10.2f}")
        print(f"{'='*70}")

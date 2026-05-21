"""
Validate the RBC solver against Vignon et al. (2023) baseline results.

Expected results at Ra=10^4, Pr=0.71:
  - Two convection cells (steady state)
  - Nu ~ 2.68
  - Kinetic energy ~ 35

Usage:
  python validate_rbc.py                      # default: Ra=10000, 96x64
  python validate_rbc.py --nx 64 --ny 32      # coarser grid (faster)
  python validate_rbc.py --plot                # save flow field plots
"""
import argparse
import time
import numpy as np
import torch
import math
from solver_rbc import RBCSolver


def run_baseline(nx=96, ny=64, Ra=10000, Pr=0.71, dt=None, n_steps=None,
                 device='cpu', plot=False, dtype='float64'):
    """Run uncontrolled baseline to steady state and report diagnostics."""

    # Auto-determine dt for stability
    Lx = 2 * math.pi
    Ly = 2.0
    dx = Lx / nx
    dy = Ly / ny
    nu = math.sqrt(Pr / Ra)
    alpha_t = 1.0 / math.sqrt(Ra * Pr)
    max_diff = max(nu, alpha_t)
    min_ds = min(dx, dy)

    if dt is None:
        # Fo < 0.2 for safety
        dt = 0.2 * min_ds ** 2 / max_diff
        dt = round(dt, 6)

    Fo = max_diff * dt / min_ds ** 2

    if n_steps is None:
        # Run for 800 time units (paper converges at ~400)
        n_steps = int(800.0 / dt)

    config = {
        'solver': {
            'nx': nx, 'ny': ny, 'Ra': Ra, 'Pr': Pr, 'dt': dt,
            'Lx': Lx, 'T_H': 2.0, 'T_C': 1.0,
            'device': device, 'dtype': dtype,
            'initial_condition': 'adverse_gradient',
            'compile': False,
        },
        'control': {'n_segments': 10},
    }

    print(f"{'='*60}")
    print(f"RBC Baseline Validation")
    print(f"{'='*60}")
    print(f"Ra = {Ra:.0e},  Pr = {Pr}")
    print(f"Grid: {nx} x {ny},  dt = {dt}")
    print(f"Domain: {Lx:.4f} x {Ly}")
    print(f"dx = {dx:.6f},  dy = {dy:.6f}")
    print(f"nu = {nu:.6f},  alpha = {alpha_t:.6f}")
    print(f"Fo = {Fo:.4f}  (should be < 0.25)")
    print(f"Total steps: {n_steps}  ({n_steps * dt:.1f} time units)")
    print(f"{'='*60}\n")

    assert Fo < 0.25, f"Fourier number too high: {Fo:.4f}. Reduce dt or grid."

    solver = RBCSolver(config, device=device)
    solver.reset(initial_condition='adverse_gradient')

    Nu_history = []
    KE_history = []
    time_history = []
    t_start = time.time()

    report_interval = max(n_steps // 20, 1)

    for step in range(1, n_steps + 1):
        solver.step()

        if step % report_interval == 0 or step == n_steps:
            Nu = solver.compute_nusselt_instant()
            KE = solver.compute_kinetic_energy()
            cfl = solver.compute_cfl()
            t_sim = step * dt
            elapsed = time.time() - t_start
            steps_per_sec = step / elapsed

            Nu_history.append(Nu)
            KE_history.append(KE)
            time_history.append(t_sim)

            print(f"  t={t_sim:7.1f}  step={step:8d}  Nu={Nu:7.4f}  "
                  f"KE={KE:8.2f}  CFL={cfl:.4f}  ({steps_per_sec:.0f} steps/s)")

    elapsed = time.time() - t_start
    Nu_final = solver.compute_nusselt_instant()
    Nu_bot, _ = solver.compute_nusselt_bottom()
    Nu_top, _ = solver.compute_nusselt_top()
    KE_final = solver.compute_kinetic_energy()

    print(f"\n{'='*60}")
    print(f"FINAL RESULTS")
    print(f"{'='*60}")
    print(f"Nu (avg of walls): {Nu_final:.4f}  (paper: ~2.68)")
    print(f"Nu (bottom):       {Nu_bot:.4f}")
    print(f"Nu (top):          {Nu_top:.4f}")
    print(f"Kinetic energy:    {KE_final:.2f}  (paper: ~35)")
    print(f"Wall time:         {elapsed:.1f} s")
    print(f"{'='*60}")

    # Save steady state for DRL training
    import os
    cache_dir = 'steady_state'
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"RBC_Ra{int(Ra)}_nx{nx}_ny{ny}.npz")
    state = solver.get_state_dict()
    np.savez(cache_path, **{k: v.cpu().numpy() for k, v in state.items()})
    print(f"Saved steady state -> {cache_path}")

    # Verify results
    if abs(Nu_final - 2.68) < 0.3:
        print("Nu is within expected range.")
    else:
        print(f"WARNING: Nu = {Nu_final:.4f} deviates from expected ~2.68")

    if plot:
        _plot_results(solver, Nu_history, KE_history, time_history, nx, ny, Ra)

    return solver, Nu_final, KE_final


def _plot_results(solver, Nu_history, KE_history, time_history, nx, ny, Ra):
    """Generate plots matching paper Figs. 5 and 6."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    u, v, T = solver.get_fields()
    u_np = u.cpu().numpy()
    v_np = v.cpu().numpy()
    T_np = T.cpu().numpy()

    x = np.linspace(0, solver.Lx, nx)
    y = np.linspace(-1, 1, ny)
    X, Y = np.meshgrid(x, y)

    # Fig 5: Temperature + velocity arrows (paper style)
    fig, ax = plt.subplots(1, 1, figsize=(14, 4))
    im = ax.pcolormesh(X, Y, T_np, cmap='RdBu_r', shading='auto')
    plt.colorbar(im, ax=ax, label='Temperature')

    # Subsample arrows
    skip_x = max(1, nx // 32)
    skip_y = max(1, ny // 8)
    ax.quiver(X[::skip_y, ::skip_x], Y[::skip_y, ::skip_x],
              u_np[::skip_y, ::skip_x], v_np[::skip_y, ::skip_x],
              color='white', alpha=0.7, scale=None)

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(f'RBC Baseline: Ra={Ra:.0e}, Nu={solver.compute_nusselt_instant():.3f}')
    ax.set_aspect('equal')
    plt.tight_layout()
    fig.savefig(f'rbc_baseline_Ra{int(Ra)}_fields.png', dpi=150, bbox_inches='tight')
    print(f"Saved rbc_baseline_Ra{int(Ra)}_fields.png")
    plt.close(fig)

    # Fig 6: Nu and KE evolution
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(time_history, Nu_history, 'b-', linewidth=1.5, label='Nusselt Number')
    ax1.set_xlabel('Time')
    ax1.set_ylabel('Nusselt Number', color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.axhline(y=2.68, color='b', linestyle='--', alpha=0.5, label='Paper baseline (2.68)')
    ax1.legend(loc='upper left')

    ax2 = ax1.twinx()
    ax2.plot(time_history, KE_history, 'r-', linewidth=1.5, label='Kinetic Energy')
    ax2.set_ylabel('Kinetic Energy', color='r')
    ax2.tick_params(axis='y', labelcolor='r')
    ax2.legend(loc='upper right')

    plt.title(f'RBC Baseline Evolution: Ra={Ra:.0e}')
    plt.tight_layout()
    fig.savefig(f'rbc_baseline_Ra{int(Ra)}_evolution.png', dpi=150, bbox_inches='tight')
    print(f"Saved rbc_baseline_Ra{int(Ra)}_evolution.png")
    plt.close(fig)

    # Streamlines
    fig, ax = plt.subplots(1, 1, figsize=(14, 4))
    speed = np.sqrt(u_np ** 2 + v_np ** 2)
    lw = 1.5 * speed / max(speed.max(), 1e-10) + 0.3
    ax.streamplot(X, Y, u_np, v_np, color=speed, cmap='viridis',
                  linewidth=lw, density=2)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(f'RBC Baseline Streamlines: Ra={Ra:.0e}')
    ax.set_aspect('equal')
    plt.tight_layout()
    fig.savefig(f'rbc_baseline_Ra{int(Ra)}_streamlines.png', dpi=150, bbox_inches='tight')
    print(f"Saved rbc_baseline_Ra{int(Ra)}_streamlines.png")
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Validate RBC solver')
    parser.add_argument('--nx', type=int, default=96)
    parser.add_argument('--ny', type=int, default=64)
    parser.add_argument('--ra', type=float, default=10000)
    parser.add_argument('--pr', type=float, default=0.71)
    parser.add_argument('--dt', type=float, default=None)
    parser.add_argument('--steps', type=int, default=None)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--dtype', type=str, default='float64',
                        choices=['float32', 'float64'])
    args = parser.parse_args()

    run_baseline(nx=args.nx, ny=args.ny, Ra=args.ra, Pr=args.pr,
                 dt=args.dt, n_steps=args.steps, device=args.device,
                 plot=args.plot, dtype=args.dtype)

"""
baseline_sine.py — Run the RBC solver with simple fixed bottom-wall temperature
profiles and measure the resulting Nusselt number.

Profiles available:
  Sine (default):
      T_wall(x) = T_H + A * sin(2*pi*k*x / Lx)
      A chosen so that mean(perturbation²) = E.

  Uniform cooling (--uniform):
      T_wall(x) = T_H - delta  (uniform, non-zero mean)
      delta = sqrt(E), so mean(perturbation²) = E.
      This lowers T_H globally, reducing the driving temperature difference.

Usage:
    python baseline_sine.py --energy 0.09
    python baseline_sine.py --energy 0.09 --wavenumbers 1 2 3 4 5
    python baseline_sine.py --energy 0.09 --wavenumbers 1 --steps 400
    python baseline_sine.py --energy 0.09 --uniform
    python baseline_sine.py --energy 0.09 --uniform --wavenumbers 1 2 3
"""
import argparse
import numpy as np
import torch
from utils import load_config
from env_rbc_single import RBCSingleAgentEnv


def run_sine(env, energy, wavenumber, n_substeps, n_steps):
    """
    Run the solver with a fixed sine perturbation for n_steps action steps.
    Returns (Nu_history, mean_Nu, late_Nu).
    """
    sc = env.solver
    n_seg = sc.n_segments
    Lx    = sc.Lx

    # Sine evaluated at segment centres
    x_centres = (np.arange(n_seg) + 0.5) * Lx / n_seg
    pert_raw  = np.sin(2.0 * np.pi * wavenumber * x_centres / Lx)

    # Scale amplitude so that mean(pert²) = energy
    raw_energy = float(np.mean(pert_raw ** 2))
    if raw_energy < 1e-12:
        # wavenumber 0 or other degenerate case → zero perturbation
        A = 0.0
    else:
        A = np.sqrt(energy / raw_energy)
    pert = A * pert_raw

    actual_energy = float(np.mean(pert ** 2))
    print(f"  k={wavenumber:2d}  A={A:.4f}  "
          f"energy={actual_energy:.6f}  "
          f"pert: min={pert.min():.4f}  max={pert.max():.4f}  "
          f"mean={pert.mean():.2e}")

    pert_tensor = torch.tensor(pert, device=sc.device, dtype=sc.dtype)

    # Reset to steady state
    env.reset()

    Nu_history = []
    for step in range(1, n_steps + 1):
        sc.advance(n_substeps, pert_tensor)
        Nu = sc.compute_nusselt_instant()
        Nu_history.append(Nu)

    mean_nu  = float(np.mean(Nu_history))
    late_nu  = float(np.mean(Nu_history[int(0.8 * len(Nu_history)):]))
    return Nu_history, mean_nu, late_nu


def run_uniform_cooling(env, energy, n_substeps, n_steps):
    """
    Run the solver with a uniform negative perturbation δ = -sqrt(E) on all
    segments, uniformly lowering T_H. Non-zero mean: this is NOT zero-mean control.
    Returns (Nu_history, mean_Nu, late_Nu).
    """
    sc    = env.solver
    n_seg = sc.n_segments

    delta = -np.sqrt(energy)          # uniform cooling, mean(pert²) = delta² = E
    pert  = np.full(n_seg, delta)

    actual_energy = float(np.mean(pert ** 2))
    print(f"  uniform cooling  delta={delta:.4f}  "
          f"energy={actual_energy:.6f}  "
          f"T_wall = {sc.T_H + delta:.4f} (was {sc.T_H:.4f})")

    pert_tensor = torch.tensor(pert, device=sc.device, dtype=sc.dtype)

    env.reset()

    Nu_history = []
    for step in range(1, n_steps + 1):
        sc.advance(n_substeps, pert_tensor)
        Nu = sc.compute_nusselt_instant()
        Nu_history.append(Nu)

    mean_nu = float(np.mean(Nu_history))
    late_nu = float(np.mean(Nu_history[int(0.8 * len(Nu_history)):]))
    return Nu_history, mean_nu, late_nu


def main():
    parser = argparse.ArgumentParser(
        description='Simple baselines for RBC control energy comparison')
    parser.add_argument('--energy', type=float, required=True,
                        help='Actuation energy E = mean(perturbation²) to match')
    parser.add_argument('--wavenumbers', type=int, nargs='*', default=[1, 2, 3, 4, 5],
                        help='Sine wavenumbers to test (default: 1 2 3 4 5). Pass none to skip.')
    parser.add_argument('--uniform', action='store_true',
                        help='Also run uniform cooling baseline (delta = -sqrt(E))')
    parser.add_argument('--steps', type=int, default=200,
                        help='Number of action steps per run (default: episode_length)')
    parser.add_argument('--config', type=str, default='config_rbc.yaml')
    args = parser.parse_args()

    config     = load_config(args.config)
    n_substeps = config['control'].get('n_substeps', 750)
    n_steps    = args.steps

    print(f"Target energy E = {args.energy}")
    print(f"Steps per run: {n_steps}  ({n_steps * n_substeps * config['solver']['dt']:.1f} time units)")
    print()

    env = RBCSingleAgentEnv(config)
    env.warm_up_to_steady_state()
    print(f"Baseline Nu (no control): {env.solver.compute_nusselt_instant():.4f}\n")

    results = {}

    if args.uniform:
        print("--- Uniform cooling ---")
        _, mean_nu, late_nu = run_uniform_cooling(env, args.energy, n_substeps, n_steps)
        results['uniform'] = (mean_nu, late_nu)
        print(f"    → Nu_avg={mean_nu:.4f}  Nu_late={late_nu:.4f}\n")

    print(f"--- Sine wavenumbers: {args.wavenumbers} ---")
    for k in args.wavenumbers:
        _, mean_nu, late_nu = run_sine(env, args.energy, k, n_substeps, n_steps)
        results[k] = (mean_nu, late_nu)
        print(f"    → Nu_avg={mean_nu:.4f}  Nu_late={late_nu:.4f}\n")

    print("=" * 52)
    print(f"{'case':>10}  {'Nu_avg':>8}  {'Nu_late':>8}")
    print("-" * 52)
    for key, (mean_nu, late_nu) in results.items():
        label = f'uniform' if key == 'uniform' else f'sine k={key}'
        print(f"{label:>10}  {mean_nu:>8.4f}  {late_nu:>8.4f}")
    print("=" * 52)
    print("(Compare Nu_late against your policy's Nu ≈ 0.73 at same energy)")


if __name__ == '__main__':
    main()

"""
baseline_sine.py — Run the DD solver with simple fixed bottom-wall salinity
profiles and measure the resulting Nusselt and Sherwood numbers.

Profiles available:
  Sine (default):
      S_wall(x) = S_H + A * sin(2*pi*k*x / Lx)
      A chosen so that mean(perturbation^2) = E.

  Uniform dilution (--uniform):
      S_wall(x) = S_H - delta  (uniform, non-zero mean)
      delta = sqrt(E), so mean(perturbation^2) = E.

Usage:
    python baseline_sine.py --energy 0.09
    python baseline_sine.py --energy 0.09 --wavenumbers 1 2 3 4 5
    python baseline_sine.py --energy 0.09 --uniform
"""
import argparse
import numpy as np
import torch
from utils_dd import load_config
from env_dd_multi import DDMultiAgentEnv


def run_sine(env, energy, wavenumber, n_substeps, n_steps):
    """Run the solver with a fixed sine salinity perturbation."""
    sc = env.solver
    n_seg = sc.n_segments
    Lx    = sc.Lx

    x_centres = (np.arange(n_seg) + 0.5) * Lx / n_seg
    pert_raw  = np.sin(2.0 * np.pi * wavenumber * x_centres / Lx)

    raw_energy = float(np.mean(pert_raw ** 2))
    if raw_energy < 1e-12:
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

    env.reset()

    Nu_history = []
    Sh_history = []
    for step in range(1, n_steps + 1):
        sc.advance(n_substeps, pert_tensor)
        Nu = sc.compute_nusselt_instant()
        Sh = sc.compute_sherwood_average()
        Nu_history.append(Nu)
        Sh_history.append(Sh)

    mean_nu  = float(np.mean(Nu_history))
    late_nu  = float(np.mean(Nu_history[int(0.8 * len(Nu_history)):]))
    mean_sh  = float(np.mean(Sh_history))
    late_sh  = float(np.mean(Sh_history[int(0.8 * len(Sh_history)):]))
    return Nu_history, mean_nu, late_nu, mean_sh, late_sh


def run_uniform_dilution(env, energy, n_substeps, n_steps):
    """Run the solver with a uniform negative salinity perturbation."""
    sc    = env.solver
    n_seg = sc.n_segments

    delta = -np.sqrt(energy)
    pert  = np.full(n_seg, delta)

    actual_energy = float(np.mean(pert ** 2))
    print(f"  uniform dilution  delta={delta:.4f}  "
          f"energy={actual_energy:.6f}  "
          f"S_wall = {sc.S_H + delta:.4f} (was {sc.S_H:.4f})")

    pert_tensor = torch.tensor(pert, device=sc.device, dtype=sc.dtype)

    env.reset()

    Nu_history = []
    Sh_history = []
    for step in range(1, n_steps + 1):
        sc.advance(n_substeps, pert_tensor)
        Nu = sc.compute_nusselt_instant()
        Sh = sc.compute_sherwood_average()
        Nu_history.append(Nu)
        Sh_history.append(Sh)

    mean_nu = float(np.mean(Nu_history))
    late_nu = float(np.mean(Nu_history[int(0.8 * len(Nu_history)):]))
    mean_sh = float(np.mean(Sh_history))
    late_sh = float(np.mean(Sh_history[int(0.8 * len(Sh_history)):]))
    return Nu_history, mean_nu, late_nu, mean_sh, late_sh


def main():
    parser = argparse.ArgumentParser(
        description='Simple baselines for DD control energy comparison')
    parser.add_argument('--energy', type=float, required=True,
                        help='Actuation energy E = mean(perturbation^2) to match')
    parser.add_argument('--wavenumbers', type=int, nargs='*', default=[1, 2, 3, 4, 5])
    parser.add_argument('--uniform', action='store_true',
                        help='Also run uniform dilution baseline')
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--config', type=str, default='config_dd.yaml')
    args = parser.parse_args()

    config     = load_config(args.config)
    n_substeps = config['control'].get('n_substeps', 750)
    n_steps    = args.steps

    print(f"Target energy E = {args.energy}")
    print(f"Steps per run: {n_steps}  ({n_steps * n_substeps * config['solver']['dt']:.1f} time units)")
    print()

    env = DDMultiAgentEnv(config)
    env.warm_up_to_steady_state()
    print(f"Baseline Nu (no control): {env.solver.compute_nusselt_instant():.4f}")
    print(f"Baseline Sh (no control): {env.solver.compute_sherwood_average():.4f}\n")

    results = {}

    if args.uniform:
        print("--- Uniform dilution ---")
        _, mean_nu, late_nu, mean_sh, late_sh = run_uniform_dilution(
            env, args.energy, n_substeps, n_steps)
        results['uniform'] = (mean_nu, late_nu, mean_sh, late_sh)
        print(f"    -> Nu_avg={mean_nu:.4f}  Nu_late={late_nu:.4f}  "
              f"Sh_avg={mean_sh:.4f}  Sh_late={late_sh:.4f}\n")

    print(f"--- Sine wavenumbers: {args.wavenumbers} ---")
    for k in args.wavenumbers:
        _, mean_nu, late_nu, mean_sh, late_sh = run_sine(
            env, args.energy, k, n_substeps, n_steps)
        results[k] = (mean_nu, late_nu, mean_sh, late_sh)
        print(f"    -> Nu_avg={mean_nu:.4f}  Nu_late={late_nu:.4f}  "
              f"Sh_avg={mean_sh:.4f}  Sh_late={late_sh:.4f}\n")

    print("=" * 66)
    print(f"{'case':>10}  {'Nu_avg':>8}  {'Nu_late':>8}  {'Sh_avg':>8}  {'Sh_late':>8}")
    print("-" * 66)
    for key, (mean_nu, late_nu, mean_sh, late_sh) in results.items():
        label = f'uniform' if key == 'uniform' else f'sine k={key}'
        print(f"{label:>10}  {mean_nu:>8.4f}  {late_nu:>8.4f}  {mean_sh:>8.4f}  {late_sh:>8.4f}")
    print("=" * 66)


if __name__ == '__main__':
    main()

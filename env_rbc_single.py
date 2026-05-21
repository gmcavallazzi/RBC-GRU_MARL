import numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch
from solver_rbc import RBCSolver


class RBCSingleAgentEnv(gym.Env):
    """
    Single-agent (SARL) environment for Rayleigh-Benard convection control.
    Reproduces the SARL setup from Vignon et al. (2023).
    The agent outputs N actions (one per segment), controlling the bottom
    wall temperature perturbation.
    """
    metadata = {"render_modes": ["human", "rgb_array"], "name": "rbc_single_v0"}

    def __init__(self, config, render_mode=None):
        super().__init__()
        self.config = config
        self.render_mode = render_mode

        sc = config['solver']
        cc = config.get('control', {})
        oc = config.get('observation', {})

        self.ny = sc['ny']
        self.nx = sc['nx']
        self.n_segments = cc.get('n_segments', 10)
        self.n_substeps = cc.get('n_substeps', 750)
        self.include_prev_action = oc.get('include_prev_action', False)
        self.normalize_obs = oc.get('normalize', True)
        self.downsample = oc.get('downsample_factor', 2)
        self.obs_ny = self.ny // self.downsample
        self.obs_nx = self.nx // self.downsample

        device = sc.get('device', 'cpu')
        self.solver = RBCSolver(config, device=device)

        n_channels = 4 if self.include_prev_action else 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(n_channels, self.obs_ny, self.obs_nx), dtype=np.float32
        )

        self.action_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(self.n_segments,), dtype=np.float32
        )

        self.episode_length = config['training']['episode_length']
        self.current_step = 0
        self.prev_action = np.zeros(self.n_segments, dtype=np.float32)
        self._steady_state = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        ic = self.config['solver'].get('initial_condition', 'adverse_gradient')
        self.solver.reset(initial_condition=ic)

        if self._steady_state is not None:
            self.solver.load_state_dict(self._steady_state)

        self.current_step = 0
        self.prev_action = np.zeros(self.n_segments, dtype=np.float32)
        return self._get_observation(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)

        # Process actions through Vignon et al. Eqs (8)-(9)
        perturbations = self.solver.process_actions(
            torch.tensor(action, device=self.solver.device, dtype=self.solver.dtype)
        )

        self.solver.advance(self.n_substeps, perturbations)

        reward = self._compute_reward(action)
        self.prev_action = action.copy()
        self.current_step += 1

        obs = self._get_observation()
        terminated = self.current_step >= self.episode_length

        info = {
            'nusselt': self.solver.compute_nusselt_instant(),
            'nusselt_bottom': self.solver.compute_nusselt_bottom()[0],
            'kinetic_energy': self.solver.compute_kinetic_energy(),
            'cfl': self.solver.compute_cfl(),
            'segment_temps': perturbations.cpu().numpy().tolist()
                             if isinstance(perturbations, torch.Tensor)
                             else perturbations.tolist(),
            'step': self.current_step,
        }

        return obs, reward, terminated, False, info

    def _compute_reward(self, action):
        """
        Reward from Vignon et al. Eq. (7):
            r = m * (n - Nu_inst)
        with n = 2.67, m = 1.
        """
        rc = self.config['reward']
        Nu_inst = self.solver.compute_nusselt_instant()
        n = rc.get('n_shift', 2.67)
        m = rc.get('m_scale', 1.0)
        return m * (n - Nu_inst)

    def _get_observation(self):
        u, v, T = self.solver.get_fields()
        ds = self.downsample
        u_np = u.cpu().numpy()[::ds, ::ds].astype(np.float32)
        v_np = v.cpu().numpy()[::ds, ::ds].astype(np.float32)
        T_np = T.cpu().numpy()[::ds, ::ds].astype(np.float32)

        if self.normalize_obs:
            for field in [u_np, v_np]:
                std = field.std()
                if std > 1e-8:
                    field[:] = (field - field.mean()) / std
            T_mean = (self.solver.T_H + self.solver.T_C) / 2.0
            T_np = T_np - T_mean

        fields = [T_np, u_np, v_np]
        if self.include_prev_action:
            fields.append(self._action_to_field(self.prev_action))

        return np.stack(fields, axis=0)

    def _action_to_field(self, action):
        field = np.zeros((self.obs_ny, self.obs_nx), dtype=np.float32)
        seg_width = self.obs_nx // self.n_segments
        for i in range(self.n_segments):
            field[:, i * seg_width:(i + 1) * seg_width] = action[i]
        return field

    def warm_up_to_steady_state(self, n_steps=None, verbose=True):
        """Run solver without control to baseline steady state, then cache."""
        if n_steps is None:
            time_units = self.config['training'].get('warmup_time_units', 400)
            n_steps = int(time_units / self.solver.dt)

        cache_dir = 'steady_state'
        cache_name = f"RBC_Ra{int(self.solver.Ra)}_nx{self.solver.nx}_ny{self.solver.ny}.npz"
        import os
        cache_path = os.path.join(cache_dir, cache_name)

        if os.path.exists(cache_path):
            data = np.load(cache_path)
            state_dict = {k: torch.tensor(data[k], device=self.solver.device,
                          dtype=self.solver.dtype) for k in ['u', 'v', 'T', 'p']}
            self.solver.load_state_dict(state_dict)
            if verbose:
                print(f"Loaded RBC steady state from {cache_path} "
                      f"(Nu={self.solver.compute_nusselt_instant():.4f})")
            self._steady_state = self.solver.get_state_dict()
            return

        self.solver.reset(initial_condition='adverse_gradient')
        if verbose:
            print(f"Computing RBC baseline  Ra={self.solver.Ra:.0e}  "
                  f"{self.solver.nx}x{self.solver.ny}  ({n_steps} steps)...")
        for step in range(1, n_steps + 1):
            self.solver.step()
            if verbose and step % (n_steps // 10) == 0:
                Nu = self.solver.compute_nusselt_instant()
                KE = self.solver.compute_kinetic_energy()
                print(f"  Step {step:7d}: Nu = {Nu:.4f}, KE = {KE:.2f}")

        os.makedirs(cache_dir, exist_ok=True)
        state = self.solver.get_state_dict()
        np.savez(cache_path, **{k: v.cpu().numpy() for k, v in state.items()})
        if verbose:
            print(f"Saved RBC steady state -> {cache_path} "
                  f"(Nu={self.solver.compute_nusselt_instant():.4f})")
        self._steady_state = self.solver.get_state_dict()

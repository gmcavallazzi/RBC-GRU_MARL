import numpy as np
import torch
from pettingzoo import ParallelEnv
from gymnasium import spaces
from solver_dd import DDSolver


class DDMultiAgentEnv(ParallelEnv):
    """
    Multi-agent (MARL) environment for double-diffusive convection control.

    Each of N agents controls one bottom-wall salinity segment.
    Temperature BCs are fixed (hot bottom, cold top).
    All agents share the same policy (invariant MARL).
    Observations are "recentered" so each agent's segment is in the middle.

    Reward: maximize Nusselt number (heat transfer) by redistributing salt.
    r_j = m * ((1-beta)*Nu_inst + beta*Nu_loc_j - n_shift)
    """
    metadata = {"render_modes": ["human", "rgb_array"], "name": "dd_multi_v0"}

    def __init__(self, config, render_mode=None):
        self.config = config
        self.render_mode = render_mode

        sc = config['solver']
        cc = config.get('control', {})
        oc = config.get('observation', {})

        self.ny = sc['ny']
        self.nx = sc['nx']
        self.n_segments = cc.get('n_segments', 10)
        self.n_substeps = cc.get('n_substeps', 750)
        self.halo = cc.get('halo_cells', 2)
        self.include_prev_action = oc.get('include_prev_action', False)
        self.normalize_obs = oc.get('normalize', True)
        self.downsample = oc.get('downsample_factor', 2)

        self.obs_ny = self.ny // self.downsample
        self.obs_nx = self.nx // self.downsample
        self.seg_width_ds = self.obs_nx // self.n_segments
        self.obs_width = 3 * self.seg_width_ds   # left segment + own + right segment

        device = sc.get('device', 'cpu')
        self.solver = DDSolver(config, device=device)

        # Agent setup
        self.possible_agents = [f"agent_{i}" for i in range(self.n_segments)]
        self.agents = self.possible_agents[:]

        # Observation: T, S, u, v  (+prev_action optional) = 4 or 5 channels
        n_channels = 5 if self.include_prev_action else 4
        self.observation_spaces = {
            agent: spaces.Box(-np.inf, np.inf,
                              (n_channels, self.obs_ny, self.obs_width), np.float32)
            for agent in self.possible_agents
        }
        self.action_spaces = {
            agent: spaces.Box(-1.0, 1.0, (1,), np.float32)
            for agent in self.possible_agents
        }

        self.episode_length = config['training']['episode_length']
        self.current_step = 0
        self.prev_actions = np.zeros(self.n_segments, dtype=np.float32)
        self._steady_state = None

        # MARL reward parameters (maximize Nusselt)
        rc = config.get('reward', {})
        self.beta = float(rc.get('beta', 0.0015))
        self.n_shift = float(rc.get('n_shift', 2.0))
        self.m_scale = float(rc.get('m_scale', 1.0))

    def reset(self, seed=None, options=None):
        self.agents = self.possible_agents[:]
        ic = self.config['solver'].get('initial_condition', 'adverse_gradient')
        self.solver.reset(initial_condition=ic)

        if self._steady_state is not None:
            self.solver.load_state_dict(self._steady_state)

        self.current_step = 0
        self.prev_actions = np.zeros(self.n_segments, dtype=np.float32)
        observations = self._get_all_observations()
        infos = {agent: {} for agent in self.agents}
        return observations, infos

    def step(self, actions):
        # Collect raw actions
        raw_actions = np.array([
            actions[f"agent_{i}"][0] if isinstance(actions[f"agent_{i}"], np.ndarray)
            else actions[f"agent_{i}"]
            for i in range(self.n_segments)
        ], dtype=np.float32)

        # Process actions → salinity perturbations (Eqs 8-9)
        perturbations = self.solver.process_actions(
            torch.tensor(raw_actions, device=self.solver.device, dtype=self.solver.dtype)
        )

        self.solver.advance(self.n_substeps, perturbations)

        # Compute MARL rewards: maximize Nusselt
        Nu_inst = self.solver.compute_nusselt_instant()
        Sh_inst = self.solver.compute_sherwood_average()
        rewards = {}
        for i, agent in enumerate(self.possible_agents):
            Nu_loc = self.solver.compute_nusselt_local_column(i)
            r = self.m_scale * ((1.0 - self.beta) * Nu_inst
                                + self.beta * Nu_loc
                                - self.n_shift)
            rewards[agent] = r

        self.prev_actions = raw_actions.copy()
        self.current_step += 1

        terminated = self.current_step >= self.episode_length
        observations = self._get_all_observations()
        terminations = {agent: terminated for agent in self.agents}
        truncations = {agent: False for agent in self.agents}

        seg_salts = (perturbations.cpu().numpy().tolist()
                     if isinstance(perturbations, torch.Tensor)
                     else perturbations.tolist())
        infos = {agent: {
            'nusselt': Nu_inst,
            'sherwood': Sh_inst,
            'kinetic_energy': self.solver.compute_kinetic_energy(),
            'cfl': self.solver.compute_cfl(),
            'segment_salts': seg_salts,
            'step': self.current_step,
        } for agent in self.agents}

        if terminated:
            self.agents = []

        return observations, rewards, terminations, truncations, infos

    def _get_all_observations(self):
        """
        Get recentered observations for all agents.
        Each agent sees fields cyclically shifted so that
        its control segment is at the centre of the observation.
        """
        u, v, T, S = self.solver.get_fields()
        ds = self.downsample
        u_np = u.cpu().numpy()[::ds, ::ds].astype(np.float32)
        v_np = v.cpu().numpy()[::ds, ::ds].astype(np.float32)
        T_np = T.cpu().numpy()[::ds, ::ds].astype(np.float32)
        S_np = S.cpu().numpy()[::ds, ::ds].astype(np.float32)

        if self.normalize_obs:
            for field in [u_np, v_np]:
                std = field.std()
                if std > 1e-8:
                    field[:] = (field - field.mean()) / std
            T_mean = (self.solver.T_H + self.solver.T_C) / 2.0
            T_np = T_np - T_mean
            S_mean = (self.solver.S_H + self.solver.S_C) / 2.0
            S_np = S_np - S_mean

        observations = {}
        for i, agent in enumerate(self.possible_agents):
            obs = self._get_agent_observation(u_np, v_np, T_np, S_np, i)
            observations[agent] = obs
        return observations

    def _get_agent_observation(self, u_np, v_np, T_np, S_np, agent_idx):
        """
        Extract local observation for one agent.
        Uses periodic wrapping (the domain is periodic in x).
        The observation is centred on the agent's control segment.
        """
        x_start = (agent_idx - 1) * self.seg_width_ds
        x_end   = x_start + 3 * self.seg_width_ds

        fields = []
        for field in [T_np, S_np, u_np, v_np]:
            cols = np.arange(x_start, x_end) % self.obs_nx
            patch = field[:, cols]
            fields.append(patch)

        if self.include_prev_action:
            action_field = np.full((self.obs_ny, self.obs_width),
                                   self.prev_actions[agent_idx], dtype=np.float32)
            fields.append(action_field)

        return np.stack(fields, axis=0)

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def warm_up_to_steady_state(self, n_steps=None, verbose=True):
        """Run solver to baseline steady state, then cache."""
        if n_steps is None:
            time_units = self.config['training'].get('warmup_time_units', 400)
            n_steps = int(time_units / self.solver.dt)

        cache_dir = 'steady_state'
        Le_str = f"{self.solver.Le:.1f}".replace('.', 'p')
        Nrho_str = f"{self.solver.N_rho:.2f}".replace('.', 'p')
        Lx_str = f"{self.solver.Lx:.4f}".replace('.', 'p')
        bc_tags = []
        if self.solver.bc_type_T != 'fixed':
            bc_tags.append(f"bcT_{self.solver.bc_type_T}")
        if self.solver.bc_type_S != 'fixed':
            bc_tags.append(f"bcS_{self.solver.bc_type_S}")
        bc_tag = ('_' + '_'.join(bc_tags)) if bc_tags else ''
        ic = self.config['solver'].get('initial_condition', 'adverse_gradient')
        ic_tag = f"_ic_{ic}" if ic != 'adverse_gradient' else ''
        cache_name = (f"DD_Ra{int(self.solver.Ra)}_Le{Le_str}_Nrho{Nrho_str}"
                      f"_nx{self.solver.nx}_ny{self.solver.ny}_Lx{Lx_str}{bc_tag}{ic_tag}.npz")
        import os
        cache_path = os.path.join(cache_dir, cache_name)

        if os.path.exists(cache_path):
            data = np.load(cache_path)
            state_dict = {k: torch.tensor(data[k], device=self.solver.device,
                          dtype=self.solver.dtype) for k in ['u', 'v', 'T', 'S', 'p']}
            self.solver.load_state_dict(state_dict)
            if verbose:
                Nu = self.solver.compute_nusselt_instant()
                Sh = self.solver.compute_sherwood_average()
                print(f"Loaded DD steady state from {cache_path} "
                      f"(Nu={Nu:.4f}, Sh={Sh:.4f})")
            self._steady_state = self.solver.get_state_dict()
            return

        self.solver.reset(initial_condition=ic)
        if verbose:
            print(f"Computing DD baseline  Ra={self.solver.Ra:.0e}  "
                  f"Le={self.solver.Le}  N_rho={self.solver.N_rho}  "
                  f"bc_T={self.solver.bc_type_T}  bc_S={self.solver.bc_type_S}  "
                  f"IC={ic}  {self.solver.nx}x{self.solver.ny}  ({n_steps} steps)...")
        for step in range(1, n_steps + 1):
            self.solver.step()
            if verbose and step % (n_steps // 10) == 0:
                Nu = self.solver.compute_nusselt_instant()
                Sh = self.solver.compute_sherwood_average()
                KE = self.solver.compute_kinetic_energy()
                print(f"  Step {step:7d}: Nu = {Nu:.4f}, Sh = {Sh:.4f}, KE = {KE:.2f}")

        os.makedirs(cache_dir, exist_ok=True)
        state = self.solver.get_state_dict()
        np.savez(cache_path, **{k: v.cpu().numpy() for k, v in state.items()})
        if verbose:
            Nu = self.solver.compute_nusselt_instant()
            Sh = self.solver.compute_sherwood_average()
            print(f"Saved DD steady state -> {cache_path} "
                  f"(Nu={Nu:.4f}, Sh={Sh:.4f})")
        self._steady_state = self.solver.get_state_dict()

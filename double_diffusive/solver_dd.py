import torch
import torch.nn.functional as F
import math


class DDSolver:
    """
    2D Double-Diffusive Convection Solver using PyTorch.

    Solves the incompressible Navier-Stokes equations with Boussinesq
    approximation for a fluid with two buoyancy-driving scalars:
    temperature (T) and salinity (S).

    Domain: x in [0, L], y in [-H, H]  (L = 2*pi*H, H normalised to 1)
    BCs:    periodic in x, no-slip walls at y = -1 and y = +1
            T = T_H at bottom wall, T = T_C at top wall  (fixed)
            S = S_H at bottom wall, S = S_C at top wall  (controlled)

    Non-dimensional equations (extending Vignon et al. 2023):
        div(u) = 0
        du/dt + (u.grad)u = -grad(p) + sqrt(Pr/Ra) Lap(u) + (T - N_rho * S) j
        dT/dt + (u.grad)T = 1/sqrt(Ra*Pr) Lap(T)
        dS/dt + (u.grad)S = 1/(Le*sqrt(Ra*Pr)) Lap(S)

    New parameters vs RBC:
        Le    — Lewis number (kappa_T / kappa_S), controls how slowly S diffuses
        N_rho — buoyancy ratio (Ra_S / Ra_T), how strongly S opposes T buoyancy
    """

    def __init__(self, config, device='cpu'):
        self.config = config
        sc = config['solver']
        self.nx = sc['nx']
        self.ny = sc['ny']
        self.Ra = float(sc['Ra'])
        self.Pr = float(sc['Pr'])
        self.dt_max = float(sc['dt'])
        self.dt = self.dt_max
        self.device = torch.device(device)
        self.dtype = torch.float64 if sc.get('dtype', 'float32') == 'float64' else torch.float32
        self.cfl_target = float(sc.get('cfl_target', 0.5))

        # Domain dimensions (normalised by half-height H=1)
        self.Lx = float(sc.get('Lx', 2.0 * math.pi))  # domain width
        self.Ly = 2.0                                     # domain height (2H)

        # Derived parameters (Vignon et al. non-dimensionalisation)
        self.nu = math.sqrt(self.Pr / self.Ra)            # kinematic viscosity
        self.alpha = 1.0 / math.sqrt(self.Ra * self.Pr)   # thermal diffusivity

        # Double-diffusive parameters
        self.Le = float(sc.get('Le', 5.0))                # Lewis number
        self.N_rho = float(sc.get('N_rho', 0.8))          # buoyancy ratio
        self.D_S = self.alpha / self.Le                    # solutal diffusivity

        # Boundary condition types: 'fixed' (Dirichlet) or 'no_flux' (Neumann)
        # Per-scalar BCs allow e.g. Dirichlet T walls + no-flux S walls (salt fingers)
        bc_default = sc.get('bc_type', 'fixed')
        self.bc_type_T = sc.get('bc_type_T', bc_default)
        self.bc_type_S = sc.get('bc_type_S', bc_default)

        # Wall temperatures (used as Dirichlet values or IC reference)
        self.T_H = float(sc.get('T_H', 2.0))  # hot
        self.T_C = float(sc.get('T_C', 1.0))  # cold

        # Wall salinities
        self.S_H = float(sc.get('S_H', 2.0))  # concentrated (salty)
        self.S_C = float(sc.get('S_C', 1.0))  # dilute (fresh)

        # Grid spacing
        self.dx = self.Lx / self.nx
        self.dy = self.Ly / self.ny

        # Control parameters
        cc = config.get('control', {})
        self.control_type = cc.get('type', 'salinity')  # 'salinity' or 'temperature'
        self.n_segments = cc.get('n_segments', 10)
        self.action_scaling = float(cc.get('action_scaling', 0.75))  # C in paper
        self.smooth_frac = float(cc.get('smooth_fraction', 0.1))     # cubic smoothing

        # State fields (with ghost cells: ny+2 x nx+2)
        self._u = torch.zeros(self.ny + 2, self.nx + 2, device=self.device, dtype=self.dtype)
        self._v = torch.zeros(self.ny + 2, self.nx + 2, device=self.device, dtype=self.dtype)
        self._T = torch.zeros(self.ny + 2, self.nx + 2, device=self.device, dtype=self.dtype)
        self._S = torch.zeros(self.ny + 2, self.nx + 2, device=self.device, dtype=self.dtype)
        self._p = torch.zeros(self.ny + 2, self.nx + 2, device=self.device, dtype=self.dtype)

        # Precompute conductive reference profiles
        self._T_ref = torch.zeros(self.ny + 2, 1, device=self.device, dtype=self.dtype)
        self._S_ref = torch.zeros(self.ny + 2, 1, device=self.device, dtype=self.dtype)
        for j in range(self.ny + 2):
            y = -1.0 + (j - 0.5) * self.dy
            self._T_ref[j, 0] = self.T_H + (self.T_C - self.T_H) * (y + 1.0) / 2.0
            self._S_ref[j, 0] = self.S_H + (self.S_C - self.S_H) * (y + 1.0) / 2.0

        # Precompute pressure Poisson eigenvalues
        self._precompute_poisson_eigenvalues()

        # Apply initial BCs
        self._segment_salts = None
        self._apply_velocity_bcs()
        self._apply_temperature_bcs()
        self._apply_salinity_bcs()

        # torch.compile if requested
        if sc.get('compile', False):
            try:
                self._step_inner = torch.compile(self._step_inner)
                print("Solver: torch.compile enabled")
            except Exception as e:
                print(f"Solver: torch.compile failed ({e}), using eager mode")

    # ------------------------------------------------------------------
    # Pressure Poisson solver (periodic x + Neumann y via mirrored FFT)
    # ------------------------------------------------------------------

    def _precompute_poisson_eigenvalues(self):
        ny2 = 2 * self.ny
        ky = torch.arange(ny2, device=self.device, dtype=self.dtype)
        lam_y = (2.0 * torch.cos(2.0 * math.pi * ky / ny2) - 2.0) / (self.dy ** 2)
        kx = torch.arange(self.nx // 2 + 1, device=self.device, dtype=self.dtype)
        lam_x = (2.0 * torch.cos(2.0 * math.pi * kx / self.nx) - 2.0) / (self.dx ** 2)
        eig = lam_y.unsqueeze(1) + lam_x.unsqueeze(0)
        eig[0, 0] = 1.0
        self._poisson_eig = eig

    def _pressure_solve(self, rhs):
        rhs_ext = torch.cat([rhs, rhs.flip(0)], dim=0)
        rhs_hat = torch.fft.rfft2(rhs_ext)
        p_hat = rhs_hat / self._poisson_eig
        p_hat[0, 0] = 0.0
        p_ext = torch.fft.irfft2(p_hat, s=(2 * self.ny, self.nx))
        return p_ext[:self.ny, :]

    # ------------------------------------------------------------------
    # Boundary conditions
    # ------------------------------------------------------------------

    def _apply_velocity_bcs(self):
        """No-slip walls at y = -1, +1; periodic in x."""
        u, v = self._u, self._v
        u[0, :] = -u[1, :]
        v[0, :] = -v[1, :]
        u[self.ny + 1, :] = -u[self.ny, :]
        v[self.ny + 1, :] = -v[self.ny, :]
        u[:, 0] = u[:, self.nx]
        u[:, self.nx + 1] = u[:, 1]
        v[:, 0] = v[:, self.nx]
        v[:, self.nx + 1] = v[:, 1]

    def _apply_temperature_bcs(self, segment_perturbations=None):
        """Temperature BCs: fixed or no-flux on walls, periodic x.
        When control_type='temperature', bottom wall accepts segment perturbations."""
        T = self._T
        if self.bc_type_T == 'no_flux':
            T[0, :] = T[1, :]
            T[self.ny + 1, :] = T[self.ny, :]
        else:
            # Top wall: Dirichlet T = T_C (always fixed)
            T[self.ny + 1, :] = 2.0 * self.T_C - T[self.ny, :]
            # Bottom wall: T = T_H + perturbation (if temperature control)
            if segment_perturbations is not None:
                self._segment_salts = segment_perturbations  # reuse field for logging
                if segment_perturbations.shape[0] == self.nx:
                    T[0, 1:self.nx + 1] = 2.0 * (self.T_H + segment_perturbations) - T[1, 1:self.nx + 1]
                else:
                    seg_width = self.nx // self.n_segments
                    for k in range(self.n_segments):
                        x_start = 1 + k * seg_width
                        x_end = (1 + (k + 1) * seg_width) if k < self.n_segments - 1 else self.nx + 1
                        T[0, x_start:x_end] = 2.0 * (self.T_H + segment_perturbations[k]) - T[1, x_start:x_end]
            else:
                T[0, :] = 2.0 * self.T_H - T[1, :]
        T[:, 0] = T[:, self.nx]
        T[:, self.nx + 1] = T[:, 1]

    def _apply_salinity_bcs(self, segment_perturbations=None):
        """
        Salinity BCs:
          bc_type='fixed':   Dirichlet S_H (bottom), S_C (top) with optional control
          bc_type='no_flux': Neumann dS/dy=0 on both walls (salt finger mode)
          Lateral:           periodic in x
        """
        S = self._S
        if self.bc_type_S == 'no_flux':
            S[0, :] = S[1, :]
            S[self.ny + 1, :] = S[self.ny, :]
        else:
            # Top wall: Dirichlet S = S_C
            S[self.ny + 1, :] = 2.0 * self.S_C - S[self.ny, :]
            # Bottom wall: S = S_H + perturbation
            if segment_perturbations is not None:
                self._segment_salts = segment_perturbations
                if segment_perturbations.shape[0] == self.nx:
                    S[0, 1:self.nx + 1] = 2.0 * (self.S_H + segment_perturbations) - S[1, 1:self.nx + 1]
                else:
                    seg_width = self.nx // self.n_segments
                    for k in range(self.n_segments):
                        x_start = 1 + k * seg_width
                        x_end = (1 + (k + 1) * seg_width) if k < self.n_segments - 1 else self.nx + 1
                        S[0, x_start:x_end] = 2.0 * (self.S_H + segment_perturbations[k]) - S[1, x_start:x_end]
            else:
                S[0, :] = 2.0 * self.S_H - S[1, :]
        # Periodic in x
        S[:, 0] = S[:, self.nx]
        S[:, self.nx + 1] = S[:, 1]

    # ------------------------------------------------------------------
    # Spatial operators (interior nodes: [1:-1, 1:-1])
    # ------------------------------------------------------------------

    def _laplacian(self, phi):
        return ((phi[1:-1, 2:] + phi[1:-1, :-2] - 2.0 * phi[1:-1, 1:-1]) / (self.dx ** 2) +
                (phi[2:, 1:-1] + phi[:-2, 1:-1] - 2.0 * phi[1:-1, 1:-1]) / (self.dy ** 2))

    def _convection(self, u_full, v_full, phi):
        """First-order upwind advection — stable at any cell Peclet number."""
        u_int = u_full[1:-1, 1:-1]
        v_int = v_full[1:-1, 1:-1]
        # Forward / backward differences
        dphi_dx_fwd = (phi[1:-1, 2:]  - phi[1:-1, 1:-1]) / self.dx
        dphi_dx_bwd = (phi[1:-1, 1:-1] - phi[1:-1, :-2]) / self.dx
        dphi_dy_fwd = (phi[2:, 1:-1]  - phi[1:-1, 1:-1]) / self.dy
        dphi_dy_bwd = (phi[1:-1, 1:-1] - phi[:-2, 1:-1]) / self.dy
        # Upwind selection: use backward when velocity > 0, forward when < 0
        conv_x = torch.where(u_int > 0, u_int * dphi_dx_bwd, u_int * dphi_dx_fwd)
        conv_y = torch.where(v_int > 0, v_int * dphi_dy_bwd, v_int * dphi_dy_fwd)
        return conv_x + conv_y

    def _divergence(self, u_full, v_full):
        du_dx = (u_full[1:-1, 2:] - u_full[1:-1, :-2]) / (2.0 * self.dx)
        dv_dy = (v_full[2:, 1:-1] - v_full[:-2, 1:-1]) / (2.0 * self.dy)
        return du_dx + dv_dy

    def _grad_x(self, phi):
        return (phi[1:-1, 2:] - phi[1:-1, :-2]) / (2.0 * self.dx)

    def _grad_y(self, phi):
        return (phi[2:, 1:-1] - phi[:-2, 1:-1]) / (2.0 * self.dy)

    # ------------------------------------------------------------------
    # Time stepping
    # ------------------------------------------------------------------

    def step(self, segment_perturbations=None):
        self._step_inner(segment_perturbations)

    def _step_inner(self, segment_perturbations=None):
        u, v, T, S, p = self._u, self._v, self._T, self._S, self._p
        # Adaptive dt: enforce CFL constraint
        u_max = u[1:-1, 1:-1].abs().max().item()
        v_max = v[1:-1, 1:-1].abs().max().item()
        max_vel = u_max / self.dx + v_max / self.dy
        if max_vel > 1e-10:
            dt = min(self.dt_max, self.cfl_target / max_vel)
        else:
            dt = self.dt_max
        self.dt = dt

        # 1. Predictor: u*, v*
        conv_u = self._convection(u, v, u)
        conv_v = self._convection(u, v, v)
        lap_u = self._laplacian(u)
        lap_v = self._laplacian(v)
        # Buoyancy: subtract horizontal mean (hydrostatic part) for Dirichlet walls;
        # use full field for no-flux walls (salt finger / interface-driven).
        if self.bc_type_T == 'no_flux':
            T_buoy = T[1:-1, 1:-1]
        else:
            T_buoy = T[1:-1, 1:-1] - T[1:-1, 1:-1].mean(dim=1, keepdim=True)
        if self.bc_type_S == 'no_flux':
            S_buoy = S[1:-1, 1:-1]
        else:
            S_buoy = S[1:-1, 1:-1] - S[1:-1, 1:-1].mean(dim=1, keepdim=True)

        u[1:-1, 1:-1] += dt * (-conv_u + self.nu * lap_u)
        v[1:-1, 1:-1] += dt * (-conv_v + self.nu * lap_v + T_buoy - self.N_rho * S_buoy)
        self._apply_velocity_bcs()

        # 2. Pressure Poisson
        div_ustar = self._divergence(u, v)
        rhs = div_ustar / dt
        p_corr = self._pressure_solve(rhs)

        # 3. Velocity correction
        p[1:-1, 1:-1] = p_corr
        p[0, :] = p[1, :]
        p[self.ny + 1, :] = p[self.ny, :]
        p[:, 0] = p[:, self.nx]
        p[:, self.nx + 1] = p[:, 1]

        u[1:-1, 1:-1] -= dt * self._grad_x(p)
        v[1:-1, 1:-1] -= dt * self._grad_y(p)
        self._apply_velocity_bcs()

        # 4. Temperature transport
        conv_T = self._convection(u, v, T)
        lap_T = self._laplacian(T)
        T[1:-1, 1:-1] += dt * (-conv_T + self.alpha * lap_T)
        T_pert = segment_perturbations if self.control_type == 'temperature' else None
        self._apply_temperature_bcs(T_pert)

        # 5. Salinity transport
        conv_S = self._convection(u, v, S)
        lap_S = self._laplacian(S)
        S[1:-1, 1:-1] += dt * (-conv_S + self.D_S * lap_S)
        S_pert = segment_perturbations if self.control_type == 'salinity' else None
        self._apply_salinity_bcs(S_pert)

    def advance(self, n_substeps, segment_perturbations=None):
        for _ in range(n_substeps):
            self.step(segment_perturbations)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def get_fields(self):
        """Return interior fields (u, v, T, S) as (ny, nx) tensors."""
        return (self._u[1:-1, 1:-1].clone(),
                self._v[1:-1, 1:-1].clone(),
                self._T[1:-1, 1:-1].clone(),
                self._S[1:-1, 1:-1].clone())

    # --- Nusselt number (heat flux) ---

    def compute_nusselt_bottom(self):
        T = self._T
        dTdy = (T[1, 1:-1] - T[0, 1:-1]) / self.dy
        Nu_local = -dTdy * (self.Ly / 2.0) / (self.T_H - self.T_C)
        return Nu_local.mean().item(), Nu_local

    def compute_nusselt_top(self):
        T = self._T
        dTdy = (self.T_C - T[1:-1, 1:-1][-1, :]) / (self.dy / 2.0)
        Nu_local = -dTdy * (self.Ly / 2.0) / (self.T_H - self.T_C)
        return Nu_local.mean().item(), Nu_local

    def compute_nusselt_average(self):
        Nu_bot, _ = self.compute_nusselt_bottom()
        Nu_top, _ = self.compute_nusselt_top()
        return (Nu_bot + Nu_top) / 2.0

    def compute_nusselt_instant(self):
        return self.compute_nusselt_average()

    def compute_nusselt_local_column(self, agent_idx):
        seg_width = self.nx // self.n_segments
        x_start = agent_idx * seg_width
        x_end = x_start + seg_width
        T = self._T
        dTdy_bot = (T[1, 1 + x_start:1 + x_end] - self.T_H) / (self.dy / 2.0)
        Nu_local = -dTdy_bot.mean().item() * self.Ly / (self.T_H - self.T_C)
        return Nu_local

    # --- Sherwood number (salt flux) ---

    def compute_sherwood_bottom(self):
        S = self._S
        dSdy = (S[1, 1:-1] - S[0, 1:-1]) / self.dy
        Sh_local = -dSdy * (self.Ly / 2.0) / (self.S_H - self.S_C)
        return Sh_local.mean().item(), Sh_local

    def compute_sherwood_top(self):
        S = self._S
        dSdy = (self.S_C - S[1:-1, 1:-1][-1, :]) / (self.dy / 2.0)
        Sh_local = -dSdy * (self.Ly / 2.0) / (self.S_H - self.S_C)
        return Sh_local.mean().item(), Sh_local

    def compute_sherwood_average(self):
        Sh_bot, _ = self.compute_sherwood_bottom()
        Sh_top, _ = self.compute_sherwood_top()
        return (Sh_bot + Sh_top) / 2.0

    def compute_sherwood_local_column(self, agent_idx):
        seg_width = self.nx // self.n_segments
        x_start = agent_idx * seg_width
        x_end = x_start + seg_width
        S = self._S
        dSdy_bot = (S[1, 1 + x_start:1 + x_end] - self.S_H) / (self.dy / 2.0)
        Sh_local = -dSdy_bot.mean().item() * self.Ly / (self.S_H - self.S_C)
        return Sh_local

    # --- Other diagnostics ---

    def compute_kinetic_energy(self):
        u_int = self._u[1:-1, 1:-1]
        v_int = self._v[1:-1, 1:-1]
        ke = 0.5 * (u_int ** 2 + v_int ** 2).sum() * self.dx * self.dy
        return ke.item()

    def compute_cfl(self):
        u_max = self._u[1:-1, 1:-1].abs().max().item()
        v_max = self._v[1:-1, 1:-1].abs().max().item()
        return u_max * self.dt / self.dx + v_max * self.dt / self.dy

    def compute_fourier(self):
        max_diff = max(self.nu, self.alpha, self.D_S)
        min_ds = min(self.dx, self.dy)
        return max_diff * self.dt / (min_ds ** 2)

    # ------------------------------------------------------------------
    # Action processing (Vignon et al. Eqs. 8-9)
    # ------------------------------------------------------------------

    def process_actions(self, raw_actions):
        """
        Convert raw actions in [-1, 1] to wall perturbations (T or S).
          1. Zero-mean subtraction
          2. Normalisation to [-C, C]
          3. Cubic smoothing at segment boundaries
        Returns tensor of perturbations (one per interior column).
        """
        a = raw_actions.clone() if isinstance(raw_actions, torch.Tensor) else torch.tensor(
            raw_actions, device=self.device, dtype=self.dtype)

        S_prime = a - a.mean()

        C = self.action_scaling
        max_abs = S_prime.abs().max()
        if max_abs > C:
            S_prime = S_prime * C / max_abs

        if self.smooth_frac > 0:
            S_prime = self._smooth_segments(S_prime)

        return S_prime

    def _smooth_segments(self, S_seg):
        seg_width = self.nx // self.n_segments
        overlap = max(1, int(seg_width * self.smooth_frac))
        result = torch.zeros(self.nx, device=self.device, dtype=self.dtype)

        for k in range(self.n_segments):
            x_start = k * seg_width
            x_end = x_start + seg_width
            result[x_start:x_end] = S_seg[k]

        for k in range(self.n_segments):
            k_next = (k + 1) % self.n_segments
            x_boundary = ((k + 1) * seg_width) % self.nx
            val_left = S_seg[k]
            val_right = S_seg[k_next]

            for i in range(overlap):
                t = (i + 0.5) / overlap
                s = 3 * t ** 2 - 2 * t ** 3
                idx_l = (x_boundary - overlap + i) % self.nx
                result[idx_l] = val_left * (1 - s) + val_right * s
                idx_r = (x_boundary + i) % self.nx
                result[idx_r] = val_left * (1 - s) + val_right * s

        return result

    # ------------------------------------------------------------------
    # Reset / checkpointing
    # ------------------------------------------------------------------

    def reset(self, initial_condition='adverse_gradient'):
        """
        Reset fields.

        initial_condition:
          'adverse_gradient' — linear T,S profiles + weak sinusoidal perturbation (5 modes).
                               Good for low-Ra validation where you want controlled onset.
          'random'           — linear T,S profiles + broadband random noise with boundary-
                               layer-concentrated envelope.  Much faster transition to
                               turbulent plumes at high Ra (>50 000).
          'salt_finger'      — step profiles at mid-height (hot+salty above, cold+fresh below)
                               with small random perturbation at the interface.  Reproduces
                               Singh & Srinivasan (2014) setup.  Use with bc_type_S='no_flux'.
          'zero'             — uniform mid-value T and S (rarely useful).
        """
        self._u.zero_()
        self._v.zero_()
        self._p.zero_()

        ny, nx = self.ny, self.nx

        if initial_condition in ('adverse_gradient', 'random'):
            for j in range(self.ny + 2):
                y = -1.0 + (j - 0.5) * self.dy
                t = (y + 1.0) / 2.0
                self._T[j, :] = self.T_H * (1.0 - t) + self.T_C * t
                self._S[j, :] = self.S_H * (1.0 - t) + self.S_C * t
        elif initial_condition == 'salt_finger':
            # Step profile: hot+salty above mid-height, cold+fresh below
            # T_H and S_H are the "hot/salty" values (upper layer)
            # T_C and S_C are the "cold/fresh" values (lower layer)
            for j in range(self.ny + 2):
                y = -1.0 + (j - 0.5) * self.dy
                if y >= 0.0:
                    self._T[j, :] = self.T_H
                    self._S[j, :] = self.S_H
                else:
                    self._T[j, :] = self.T_C
                    self._S[j, :] = self.S_C
            # Small random perturbation at the interface to seed fingers
            torch.manual_seed(42)
            amp_T = 0.01 * abs(self.T_H - self.T_C)
            amp_S = 0.01 * abs(self.S_H - self.S_C)
            interface_width = max(1, ny // 10)  # ~10% of domain around y=0
            j_mid = ny // 2
            j_lo = max(1, j_mid - interface_width // 2)
            j_hi = min(ny, j_mid + interface_width // 2)
            noise_T = amp_T * (2.0 * torch.rand(j_hi - j_lo, nx, device=self.device, dtype=self.dtype) - 1.0)
            noise_S = amp_S * (2.0 * torch.rand(j_hi - j_lo, nx, device=self.device, dtype=self.dtype) - 1.0)
            self._T[j_lo + 1:j_hi + 1, 1:nx + 1] += noise_T
            self._S[j_lo + 1:j_hi + 1, 1:nx + 1] += noise_S
        elif initial_condition == 'zero':
            self._T.fill_((self.T_H + self.T_C) / 2.0)
            self._S.fill_((self.S_H + self.S_C) / 2.0)
        else:
            raise ValueError(f"Unknown initial condition: {initial_condition}")

        if initial_condition == 'adverse_gradient':
            # Weak sinusoidal perturbation (modes 1-5)
            for j in range(1, ny + 1):
                for i in range(1, nx + 1):
                    x = (i - 0.5) * self.dx
                    y = -1.0 + (j - 0.5) * self.dy
                    y_env = math.sin(math.pi * (y + 1.0) / 2.0)
                    pert = 0.0
                    for k in range(1, 6):
                        pert += 0.01 * math.sin(2.0 * math.pi * k * x / self.Lx + 0.3 * k)
                    self._T[j, i] += pert * y_env
                    self._S[j, i] += pert * y_env * 0.5

        elif initial_condition == 'random':
            # Broadband random noise concentrated near the walls where
            # plumes originate.  Amplitude 5% of (T_H-T_C) — large enough
            # to skip the slow linear-instability phase at high Ra.
            torch.manual_seed(42)  # reproducible
            amp_T = 0.05 * (self.T_H - self.T_C)
            amp_S = 0.05 * (self.S_H - self.S_C)
            noise_T = amp_T * (2.0 * torch.rand(ny, nx, device=self.device, dtype=self.dtype) - 1.0)
            noise_S = amp_S * (2.0 * torch.rand(ny, nx, device=self.device, dtype=self.dtype) - 1.0)
            # Envelope: strong near walls (y=-1, y=+1), weak in bulk
            y_centres = torch.linspace(-1.0 + 0.5 * self.dy, 1.0 - 0.5 * self.dy, ny,
                                       device=self.device, dtype=self.dtype)
            # cosh envelope peaks at walls: cosh(3y)/cosh(3)
            envelope = (torch.cosh(3.0 * y_centres) / math.cosh(3.0)).unsqueeze(1)
            self._T[1:ny + 1, 1:nx + 1] += noise_T * envelope
            self._S[1:ny + 1, 1:nx + 1] += noise_S * envelope

        self._segment_salts = None
        self._apply_velocity_bcs()
        self._apply_temperature_bcs()
        self._apply_salinity_bcs()

    def get_state_dict(self):
        return {
            'u': self._u.clone(),
            'v': self._v.clone(),
            'T': self._T.clone(),
            'S': self._S.clone(),
            'p': self._p.clone(),
        }

    def load_state_dict(self, state_dict):
        self._u.copy_(state_dict['u'])
        self._v.copy_(state_dict['v'])
        self._T.copy_(state_dict['T'])
        self._S.copy_(state_dict['S'])
        self._p.copy_(state_dict['p'])

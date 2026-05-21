import torch
import torch.nn.functional as F
import math


class RBCSolver:
    """
    2D Rayleigh-Benard Convection Solver using PyTorch.

    Solves the incompressible Navier-Stokes equations with Boussinesq
    approximation for a fluid heated from below and cooled from above.

    Domain: x in [0, L], y in [-H, H]  (L = 2*pi*H, H normalised to 1)
    BCs:    periodic in x, no-slip walls at y = -1 and y = +1
            T = T_H at bottom wall, T = T_C at top wall

    Non-dimensional equations (same as Vignon et al. 2023):
        div(u) = 0
        du/dt + (u.grad)u = -grad(p) + sqrt(Pr/Ra) Lap(u) + T j
        dT/dt + (u.grad)T = 1/sqrt(Ra*Pr) Lap(T)

    Reference: Vignon et al., Phys. Fluids (2023), arXiv:2304.02370
    """

    def __init__(self, config, device='cpu'):
        self.config = config
        sc = config['solver']
        self.nx = sc['nx']
        self.ny = sc['ny']
        self.Ra = float(sc['Ra'])
        self.Pr = float(sc['Pr'])
        self.dt = float(sc['dt'])
        self.device = torch.device(device)
        self.dtype = torch.float64 if sc.get('dtype', 'float32') == 'float64' else torch.float32

        # Domain dimensions (normalised by half-height H=1)
        self.Lx = float(sc.get('Lx', 2.0 * math.pi))  # domain width
        self.Ly = 2.0                                     # domain height (2H)

        # Derived parameters (Vignon et al. non-dimensionalisation)
        self.nu = math.sqrt(self.Pr / self.Ra)            # kinematic viscosity
        self.alpha = 1.0 / math.sqrt(self.Ra * self.Pr)   # thermal diffusivity

        # Wall temperatures
        self.T_H = float(sc.get('T_H', 2.0))  # bottom (hot)
        self.T_C = float(sc.get('T_C', 1.0))  # top (cold)

        # Grid spacing
        self.dx = self.Lx / self.nx
        self.dy = self.Ly / self.ny

        # Control parameters
        cc = config.get('control', {})
        self.n_segments = cc.get('n_segments', 10)
        self.action_scaling = float(cc.get('action_scaling', 0.75))  # C in paper
        self.smooth_frac = float(cc.get('smooth_fraction', 0.1))     # cubic smoothing

        # State fields (with ghost cells: ny+2 x nx+2)
        self._u = torch.zeros(self.ny + 2, self.nx + 2, device=self.device, dtype=self.dtype)
        self._v = torch.zeros(self.ny + 2, self.nx + 2, device=self.device, dtype=self.dtype)
        self._T = torch.zeros(self.ny + 2, self.nx + 2, device=self.device, dtype=self.dtype)
        self._p = torch.zeros(self.ny + 2, self.nx + 2, device=self.device, dtype=self.dtype)

        # Precompute conductive reference profile T_ref(y) for buoyancy.
        # In a projection method the Poisson solver (Neumann walls) cannot
        # produce the mean hydrostatic pressure gradient dp/dy = <T>_x.
        # Subtracting T_ref = T_H + (T_C-T_H)*(y+1)/2 removes the mean
        # buoyancy so only the convective perturbation drives the flow.
        self._T_ref = torch.zeros(self.ny + 2, 1, device=self.device, dtype=self.dtype)
        for j in range(self.ny + 2):
            y = -1.0 + (j - 0.5) * self.dy
            self._T_ref[j, 0] = self.T_H + (self.T_C - self.T_H) * (y + 1.0) / 2.0

        # Precompute pressure Poisson eigenvalues
        self._precompute_poisson_eigenvalues()

        # Apply initial BCs
        self._segment_temps = None
        self._apply_velocity_bcs()
        self._apply_temperature_bcs()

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
        """
        Eigenvalues for the Poisson solver.
        x: periodic (nx modes), y: Neumann via mirroring (2*ny modes).
        Uses rfft2: real FFT on last dimension (x), full FFT on first (y).
        Output shape: (2*ny, nx//2 + 1).
        """
        ny2 = 2 * self.ny
        # y-direction: mirrored (2*ny periodic)
        ky = torch.arange(ny2, device=self.device, dtype=self.dtype)
        lam_y = (2.0 * torch.cos(2.0 * math.pi * ky / ny2) - 2.0) / (self.dy ** 2)
        # x-direction: periodic (nx modes, rfft gives nx//2+1)
        kx = torch.arange(self.nx // 2 + 1, device=self.device, dtype=self.dtype)
        lam_x = (2.0 * torch.cos(2.0 * math.pi * kx / self.nx) - 2.0) / (self.dx ** 2)
        eig = lam_y.unsqueeze(1) + lam_x.unsqueeze(0)  # (2*ny, nx//2+1)
        eig[0, 0] = 1.0  # avoid div by zero (mean mode)
        self._poisson_eig = eig

    def _pressure_solve(self, rhs):
        """
        Solve Lap(p) = rhs with periodic x + Neumann y.
        Mirror rhs in y (even extension), use rfft2 on (2*ny, nx) domain.
        """
        # Even extension in y only
        rhs_ext = torch.cat([rhs, rhs.flip(0)], dim=0)  # (2*ny, nx)

        # Solve in Fourier space
        rhs_hat = torch.fft.rfft2(rhs_ext)               # (2*ny, nx//2+1)
        p_hat = rhs_hat / self._poisson_eig
        p_hat[0, 0] = 0.0  # fix mean pressure

        # Back to physical space, extract original domain
        p_ext = torch.fft.irfft2(p_hat, s=(2 * self.ny, self.nx))
        return p_ext[:self.ny, :]

    # ------------------------------------------------------------------
    # Boundary conditions
    # ------------------------------------------------------------------

    def _apply_velocity_bcs(self):
        """No-slip walls at y = -1, +1; periodic in x."""
        u, v = self._u, self._v
        # Bottom wall (row 0 is ghost for y = -1)
        u[0, :] = -u[1, :]
        v[0, :] = -v[1, :]
        # Top wall (row ny+1 is ghost for y = +1)
        u[self.ny + 1, :] = -u[self.ny, :]
        v[self.ny + 1, :] = -v[self.ny, :]
        # Periodic in x
        u[:, 0] = u[:, self.nx]
        u[:, self.nx + 1] = u[:, 1]
        v[:, 0] = v[:, self.nx]
        v[:, self.nx + 1] = v[:, 1]

    def _apply_temperature_bcs(self, segment_perturbations=None):
        """
        Temperature BCs:
          Top wall:    T = T_C (cold)
          Bottom wall: T = T_H + perturbation (hot, with optional control)
          Lateral:     periodic in x
        """
        T = self._T
        # Top wall: Dirichlet T = T_C
        T[self.ny + 1, :] = 2.0 * self.T_C - T[self.ny, :]
        # Periodic in x
        T[:, 0] = T[:, self.nx]
        T[:, self.nx + 1] = T[:, 1]

        # Bottom wall: T = T_H + perturbation
        if segment_perturbations is not None:
            self._segment_temps = segment_perturbations
            if segment_perturbations.shape[0] == self.nx:
                # Per-column perturbations (returned by process_actions after smoothing)
                T[0, 1:self.nx + 1] = 2.0 * (self.T_H + segment_perturbations) - T[1, 1:self.nx + 1]
            else:
                # Per-segment perturbations — expand evenly across all nx columns
                seg_width = self.nx // self.n_segments
                for k in range(self.n_segments):
                    x_start = 1 + k * seg_width
                    x_end = (1 + (k + 1) * seg_width) if k < self.n_segments - 1 else self.nx + 1
                    T[0, x_start:x_end] = 2.0 * (self.T_H + segment_perturbations[k]) - T[1, x_start:x_end]
        else:
            # Uniform hot wall
            T[0, :] = 2.0 * self.T_H - T[1, :]

    # ------------------------------------------------------------------
    # Spatial operators (interior nodes: [1:-1, 1:-1])
    # ------------------------------------------------------------------

    def _laplacian(self, phi):
        return ((phi[1:-1, 2:] + phi[1:-1, :-2] - 2.0 * phi[1:-1, 1:-1]) / (self.dx ** 2) +
                (phi[2:, 1:-1] + phi[:-2, 1:-1] - 2.0 * phi[1:-1, 1:-1]) / (self.dy ** 2))

    def _convection(self, u_full, v_full, phi):
        dphi_dx = (phi[1:-1, 2:] - phi[1:-1, :-2]) / (2.0 * self.dx)
        dphi_dy = (phi[2:, 1:-1] - phi[:-2, 1:-1]) / (2.0 * self.dy)
        return u_full[1:-1, 1:-1] * dphi_dx + v_full[1:-1, 1:-1] * dphi_dy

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
        dt = self.dt
        u, v, T, p = self._u, self._v, self._T, self._p

        # 1. Predictor: u*, v*
        conv_u = self._convection(u, v, u)
        conv_v = self._convection(u, v, v)
        lap_u = self._laplacian(u)
        lap_v = self._laplacian(v)
        # Buoyancy: subtract instantaneous horizontal mean <T>_x(y,t) so the
        # Neumann-BC Poisson solver stays compatible (zero mean of div u*).
        # Using the fixed conductive T_ref diverges from the true mean once
        # convection develops, weakening the buoyancy force incorrectly.
        T_buoy = T[1:-1, 1:-1] - T[1:-1, 1:-1].mean(dim=1, keepdim=True)

        u[1:-1, 1:-1] += dt * (-conv_u + self.nu * lap_u)
        v[1:-1, 1:-1] += dt * (-conv_v + self.nu * lap_v + T_buoy)
        self._apply_velocity_bcs()

        # 2. Pressure Poisson
        div_ustar = self._divergence(u, v)
        rhs = div_ustar / dt
        p_corr = self._pressure_solve(rhs)

        # 3. Velocity correction
        p[1:-1, 1:-1] = p_corr
        # Pressure BCs: Neumann y, periodic x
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
        self._apply_temperature_bcs(segment_perturbations)

    def advance(self, n_substeps, segment_perturbations=None):
        for _ in range(n_substeps):
            self.step(segment_perturbations)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def get_fields(self):
        """Return interior fields (u, v, T) as (ny, nx) tensors."""
        return (self._u[1:-1, 1:-1].clone(),
                self._v[1:-1, 1:-1].clone(),
                self._T[1:-1, 1:-1].clone())

    def compute_nusselt_bottom(self):
        """
        Nusselt number at the bottom wall (y = -1).
        Nu = -dT/dy at bottom wall, averaged over x.
        (With T_H - T_C = 1 and H = 1.)
        """
        T = self._T
        # Use ghost cell to account for actual wall temperature including perturbations.
        # Ghost cell: T[0] = 2*T_wall - T[1]  =>  dT/dy = (T[1] - T[0]) / dy = (T[1] - T_wall) / (dy/2)
        dTdy = (T[1, 1:-1] - T[0, 1:-1]) / self.dy
        Nu_local = -dTdy * (self.Ly / 2.0) / (self.T_H - self.T_C)
        return Nu_local.mean().item(), Nu_local

    def compute_nusselt_top(self):
        """Nusselt number at the top wall (y = +1)."""
        T = self._T
        dTdy = (self.T_C - T[1:-1, 1:-1][-1, :]) / (self.dy / 2.0)
        Nu_local = -dTdy * (self.Ly / 2.0) / (self.T_H - self.T_C)
        return Nu_local.mean().item(), Nu_local

    def compute_nusselt_average(self):
        """Average of bottom and top wall Nusselt numbers."""
        Nu_bot, _ = self.compute_nusselt_bottom()
        Nu_top, _ = self.compute_nusselt_top()
        return (Nu_bot + Nu_top) / 2.0

    def compute_nusselt_volume(self):
        """
        Volume-averaged Nusselt number following KTH-FlowAI / Vignon et al. Eq. (6):
            Nu = mean_xy( v*T  -  alpha * dT/dy )  /  ( alpha * (T_H - T_C) / 2 )

        Equivalent to the wall-gradient formula in steady state, but includes the
        convective flux v*T explicitly over the full interior domain.
        """
        v = self._v[1:-1, 1:-1]   # (ny, nx) vertical velocity, interior
        T = self._T[1:-1, 1:-1]   # (ny, nx) temperature, interior

        # Central difference for dT/dy using full (ghost-cell-padded) array
        dTdy = (self._T[2:, 1:-1] - self._T[:-2, 1:-1]) / (2.0 * self.dy)

        flux = (v * T - self.alpha * dTdy).mean()
        return (flux / (self.alpha * (self.T_H - self.T_C) / 2.0)).item()

    def compute_nusselt_instant(self):
        """
        Instantaneous Nusselt number as in Vignon et al. Eq. (6):
        Nu_inst = q(t) / (kappa * (T_H - T_C) / H)

        q(t) = <vT>_x - 1/sqrt(RaPr) * d<T>_x/dy

        Evaluated as average of bottom and top wall values.
        """
        # At walls, v=0, so q = -alpha * dT/dy
        # Nu_inst = -dT/dy (same as compute_nusselt_bottom with our normalisation)
        return self.compute_nusselt_average()

    def compute_nusselt_local_column(self, agent_idx):
        """
        Local Nusselt number for a specific control segment (column of probes).
        Used for MARL local reward (Nu_loc in Eq. 10 of Vignon et al.).
        """
        seg_width = self.nx // self.n_segments
        x_start = agent_idx * seg_width
        x_end = x_start + seg_width
        T = self._T
        dTdy_bot = (T[1, 1 + x_start:1 + x_end] - self.T_H) / (self.dy / 2.0)
        Nu_local = -dTdy_bot.mean().item() * self.Ly / (self.T_H - self.T_C)
        return Nu_local

    def compute_kinetic_energy(self):
        """Total kinetic energy: integral of 0.5*(u^2 + v^2) over domain."""
        u_int = self._u[1:-1, 1:-1]
        v_int = self._v[1:-1, 1:-1]
        ke = 0.5 * (u_int ** 2 + v_int ** 2).sum() * self.dx * self.dy
        return ke.item()

    def compute_cfl(self):
        u_max = self._u[1:-1, 1:-1].abs().max().item()
        v_max = self._v[1:-1, 1:-1].abs().max().item()
        return u_max * self.dt / self.dx + v_max * self.dt / self.dy

    def compute_fourier(self):
        max_diff = max(self.nu, self.alpha)
        min_ds = min(self.dx, self.dy)
        return max_diff * self.dt / (min_ds ** 2)

    # ------------------------------------------------------------------
    # Action processing (Vignon et al. Eqs. 8-9)
    # ------------------------------------------------------------------

    def process_actions(self, raw_actions):
        """
        Convert raw actions in [-1, 1] to wall temperature perturbations.
        Follows Vignon et al. Eqs. (8) and (9):
          1. Zero-mean subtraction: T'(j) = a(j) - mean(a)
          2. Normalisation: T(j) = T'(j) / max(1, max|T'|/C) with C = 0.75
          3. Cubic smoothing at segment boundaries (optional)

        Returns tensor of perturbations (one per interior column).
        """
        a = raw_actions.clone() if isinstance(raw_actions, torch.Tensor) else torch.tensor(
            raw_actions, device=self.device, dtype=self.dtype)

        # Step 1: zero-mean (Eq. 8)
        T_prime = a - a.mean()

        # Step 2: normalise to [-C, C] (Eq. 9)
        C = self.action_scaling
        max_abs = T_prime.abs().max()
        if max_abs > C:
            T_prime = T_prime * C / max_abs

        # Step 3: cubic smoothing at segment boundaries
        if self.smooth_frac > 0:
            T_prime = self._smooth_segments(T_prime)

        return T_prime

    def _smooth_segments(self, T_seg):
        """
        Apply cubic transition at segment boundaries (10% overlap each side).
        Returns per-column perturbation tensor of shape (nx,).
        """
        n = self.n_segments
        base_width = self.nx // n
        remainder = self.nx % n
        # Build segment boundaries: first `remainder` segments get one extra column
        boundaries = []
        pos = 0
        for k in range(n):
            w = base_width + (1 if k < remainder else 0)
            boundaries.append((pos, pos + w))
            pos += w

        overlap = max(1, int(base_width * self.smooth_frac))
        result = torch.zeros(self.nx, device=self.device, dtype=self.dtype)

        # Fill each segment
        for k in range(n):
            x_start, x_end = boundaries[k]
            result[x_start:x_end] = T_seg[k]

        # Smooth transitions between adjacent segments
        for k in range(n):
            k_next = (k + 1) % n
            x_boundary = boundaries[k_next][0] if k_next > 0 else self.nx
            x_boundary = x_boundary % self.nx
            val_left = T_seg[k]
            val_right = T_seg[k_next]

            for i in range(overlap):
                # Cubic interpolation: t goes from 0 to 1
                t = (i + 0.5) / overlap
                s = 3 * t ** 2 - 2 * t ** 3  # smooth step
                # Left side of boundary
                idx_l = (x_boundary - overlap + i) % self.nx
                result[idx_l] = val_left * (1 - s) + val_right * s
                # Right side of boundary
                idx_r = (x_boundary + i) % self.nx
                result[idx_r] = val_left * (1 - s) + val_right * s

        return result

    # ------------------------------------------------------------------
    # Reset / checkpointing
    # ------------------------------------------------------------------

    def reset(self, initial_condition='adverse_gradient'):
        """Reset fields. Default: adverse temperature gradient (paper's IC)."""
        self._u.zero_()
        self._v.zero_()
        self._p.zero_()

        if initial_condition == 'adverse_gradient':
            # Linear temperature profile from T_H (bottom) to T_C (top)
            # y goes from -1 (bottom, row 1) to +1 (top, row ny)
            for j in range(self.ny + 2):
                y = -1.0 + (j - 0.5) * self.dy  # cell-centre y
                t = (y + 1.0) / 2.0  # 0 at bottom, 1 at top
                self._T[j, :] = self.T_H * (1.0 - t) + self.T_C * t
        elif initial_condition == 'zero':
            self._T.fill_((self.T_H + self.T_C) / 2.0)
        else:
            raise ValueError(f"Unknown initial condition: {initial_condition}")

        # Add small perturbation to trigger instability.
        # Seed multiple modes so the most unstable one (k=2, two cells)
        # can develop naturally, matching Vignon et al. baseline.
        ny, nx = self.ny, self.nx
        for j in range(1, ny + 1):
            for i in range(1, nx + 1):
                x = (i - 0.5) * self.dx
                y = -1.0 + (j - 0.5) * self.dy
                y_env = math.sin(math.pi * (y + 1.0) / 2.0)
                pert = 0.0
                for k in range(1, 6):  # modes k=1..5
                    pert += 0.01 * math.sin(2.0 * math.pi * k * x / self.Lx + 0.3 * k)
                self._T[j, i] += pert * y_env

        self._segment_temps = None
        self._apply_velocity_bcs()
        self._apply_temperature_bcs()

    def get_state_dict(self):
        return {
            'u': self._u.clone(),
            'v': self._v.clone(),
            'T': self._T.clone(),
            'p': self._p.clone(),
        }

    def load_state_dict(self, state_dict):
        self._u.copy_(state_dict['u'])
        self._v.copy_(state_dict['v'])
        self._T.copy_(state_dict['T'])
        self._p.copy_(state_dict['p'])

"""Plot spatial-mean salinity vs time for baseline and controlled cases."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'text.usetex': False,
    'mathtext.fontset': 'cm',
    'font.family': 'serif',
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 10,
})

# ---- Config ----
dt_solver   = 0.003
n_substeps  = 500
subframes   = 4
dt_frame    = dt_solver * n_substeps / subframes   # 0.375 t.u.

# ---- Load data (extract arrays once to avoid repeated decompression) ----
print("Loading baseline...", flush=True)
db = np.load('plot_data/baseline.npz')
Sb = db['S']; stepb = db['step']
print("Loading controlled...", flush=True)
dc = np.load('plot_data/controlled.npz')
Sc = dc['S']; stepc = dc['step']

# ---- Compute statistics (spatial mean, min, max per frame) ----
print("Computing statistics...", flush=True)
tb = stepb * dt_frame
tc = stepc * dt_frame

Sb_mean = Sb.mean(axis=(1, 2))
Sb_min  = Sb.min(axis=(1, 2))
Sb_max  = Sb.max(axis=(1, 2))

Sc_mean = Sc.mean(axis=(1, 2))
Sc_min  = Sc.min(axis=(1, 2))
Sc_max  = Sc.max(axis=(1, 2))

# Spatial standard deviation (homogenisation metric)
Sb_std = Sb.std(axis=(1, 2))
Sc_std = Sc.std(axis=(1, 2))

# Mixing time: first frame where std drops below threshold
sigma_thresh = 0.01
idx_b = np.where(Sb_std < sigma_thresh)[0]
idx_c = np.where(Sc_std < sigma_thresh)[0]
t_mix_b = tb[idx_b[0]] if len(idx_b) else None
t_mix_c = tc[idx_c[0]] if len(idx_c) else None

# ---- Plot ----
print("Plotting...", flush=True)
fig, axes = plt.subplots(2, 1, figsize=(8, 6), dpi=150, sharex=True,
                         gridspec_kw={'height_ratios': [1, 1], 'hspace': 0.12})

# --- Top panel: spatial mean with min/max envelope ---
ax0 = axes[0]
ax0.plot(tb, Sb_mean, color='#1f77b4', linewidth=1.2, label=r'Baseline')
ax0.fill_between(tb, Sb_min, Sb_max, color='#1f77b4', alpha=0.15)

ax0.plot(tc, Sc_mean, color='#d62728', linewidth=1.2, label=r'Controlled')
ax0.fill_between(tc, Sc_min, Sc_max, color='#d62728', alpha=0.15)

ax0.set_ylabel(r'$S$')
ax0.set_title(r'Spatial mean $\langle S \rangle$ with min/max envelope')
ax0.legend(loc='best', framealpha=0.7)

# --- Bottom panel: spatial std ---
ax1 = axes[1]
ax1.plot(tb, Sb_std, color='#1f77b4', linewidth=1.2, label=r'Baseline')
ax1.plot(tc, Sc_std, color='#d62728', linewidth=1.2, label=r'Controlled')
ax1.axhline(sigma_thresh, color='gray', linestyle='--', linewidth=0.8,
            label=r'$\sigma_S = %.2f$' % sigma_thresh)

if t_mix_b is not None:
    ax1.axvline(t_mix_b, color='#1f77b4', linestyle=':', linewidth=0.9)
    ax1.annotate(r'$t_{\mathrm{mix}}^{\mathrm{base}} = %.1f$' % t_mix_b,
                 xy=(t_mix_b, sigma_thresh), xytext=(t_mix_b + 8, sigma_thresh + 0.04),
                 fontsize=9, color='#1f77b4',
                 arrowprops=dict(arrowstyle='->', color='#1f77b4', lw=0.8))
if t_mix_c is not None:
    ax1.axvline(t_mix_c, color='#d62728', linestyle=':', linewidth=0.9)
    ax1.annotate(r'$t_{\mathrm{mix}}^{\mathrm{ctrl}} = %.1f$' % t_mix_c,
                 xy=(t_mix_c, sigma_thresh), xytext=(t_mix_c + 8, sigma_thresh + 0.08),
                 fontsize=9, color='#d62728',
                 arrowprops=dict(arrowstyle='->', color='#d62728', lw=0.8))

ax1.set_xlabel(r'$t$')
ax1.set_ylabel(r'$\sigma_S$')
ax1.set_title(r'Spatial standard deviation $\sigma_S(t)$')
ax1.legend(loc='upper right', framealpha=0.7)
ax1.set_xlim(tb[0], tb[-1])

fig.tight_layout()
out = 'salinity_timeseries.png'
fig.savefig(out)
plt.close(fig)

print(f"Mixing time (sigma_S < {sigma_thresh}):", flush=True)
print(f"  Baseline:   {t_mix_b}" if t_mix_b else "  Baseline:   not reached", flush=True)
print(f"  Controlled: {t_mix_c}" if t_mix_c else "  Controlled: not reached", flush=True)
print(f"Saved -> {out}", flush=True)

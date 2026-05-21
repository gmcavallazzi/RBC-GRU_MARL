"""Plot auxiliary losses and action diagnostics for the 4 RBC configurations."""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('aux_losses_data.json') as f:
    data = json.load(f)

# --- Style ---
RUNS = ['single_nogru', 'single_gru', 'multi_nogru', 'multi_gru']
LABELS = {
    'single_nogru': 'Single, no GRU',
    'single_gru':   'Single, GRU',
    'multi_nogru':  'Multi, no GRU',
    'multi_gru':    'Multi, GRU',
}
COLORS = {
    'single_nogru': '#7FABE6',
    'single_gru':   '#1F4EA1',
    'multi_nogru':  '#F0B06E',
    'multi_gru':    '#D2691E',
}
LS = {
    'single_nogru': '--',
    'single_gru':   '-',
    'multi_nogru':  '--',
    'multi_gru':    '-',
}

def smooth(y, window=15):
    """Running mean with edge handling."""
    y = np.array(y)
    out = np.empty_like(y)
    for i in range(len(y)):
        lo = max(0, i - window // 2)
        hi = min(len(y), i + window // 2 + 1)
        out[i] = y[lo:hi].mean()
    return out

# --- Figure: 2x2 grid ---
fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)

panels = [
    ('Loss/zero_mean',          r'$\mathcal{L}_{\mathrm{zero}}$'),
    ('Loss/smoothness',         r'$\mathcal{L}_{\mathrm{smooth}}$'),
    ('Action/temporal_change',  r'Temporal change $\langle|a^t - a^{t-1}|\rangle$'),
    ('Control/physical_energy', r'Action energy $\langle a^2 \rangle$'),
]

for ax, (tag, ylabel) in zip(axes.flat, panels):
    for run in RUNS:
        if tag not in data[run]:
            continue
        steps = np.array(data[run][tag]['step'])
        vals  = np.array(data[run][tag]['value'])
        ax.plot(steps, smooth(vals), color=COLORS[run], ls=LS[run],
                lw=1.5, label=LABELS[run])
        ax.plot(steps, vals, color=COLORS[run], alpha=0.15, lw=0.5)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.tick_params(labelsize=9)
    ax.set_xlim(0, 350)

axes[1, 0].set_xlabel('Episode', fontsize=10)
axes[1, 1].set_xlabel('Episode', fontsize=10)
axes[0, 0].legend(fontsize=8, loc='best', framealpha=0.8)

fig.tight_layout()
fig.savefig('aux_losses_rbc.pdf', bbox_inches='tight')
fig.savefig('aux_losses_rbc.png', dpi=200, bbox_inches='tight')
print('Saved aux_losses_rbc.pdf and aux_losses_rbc.png')

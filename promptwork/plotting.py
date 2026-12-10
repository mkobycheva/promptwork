"""Numeric axis comparisons without rule-based labels or thresholds."""
from .reporting import rank_correlation


def _panel(ax, frame, x, y, xlabel, ylabel):
    points = frame[[x, y]].dropna()
    ax.scatter(points[x], points[y], s=45, alpha=.8)
    for column, line in ((x, ax.axvline), (y, ax.axhline)):
        if column in ('forward_bits_per_token','hindsight_bits_per_token'):
            line(0, color='grey', lw=.7, ls='--')
    rho = rank_correlation(points[x], points[y])
    correlation = f'{rho:.3f}' if rho is not None else 'undefined'
    ax.set(xlabel=xlabel, ylabel=ylabel,
           title=f'n={len(points)}, Spearman={correlation}')
    ax.grid(alpha=.3)


def _figure(frame, pairs, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(pairs), figsize=(6 * len(pairs), 5.5), squeeze=False)
    for ax, (x, y, xlabel, ylabel) in zip(axes[0], pairs):
        _panel(ax, frame, x, y, xlabel, ylabel)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


PAIR = ('information_gain_bits', 'forward_bits_per_token', 'Information Gain (bits)', 'Forward Influence: mean A (bits/token)')


def plot(frame, out_dir):
    _figure(frame, [PAIR], out_dir / 'axes.png')


def plot_three_axes(frame, out_dir):
    _figure(frame, [PAIR,
        ('information_gain_bits', 'hindsight_bits_per_token', 'Information Gain (bits)',
         'Hindsight Influence: mean A (bits/token)'),
        ('forward_bits_per_token', 'hindsight_bits_per_token', 'Forward Influence: mean A (bits/token)',
         'Hindsight Influence: mean A (bits/token)')], out_dir / 'three_axes.png')

"""Render experiment figures; no model loading or scoring."""
import pandas as pd
from .observer import INFO_BITS
from .reporting import rank_correlation

COMBINED_LABELS = tuple(sorted(('TASK','REPAIR','CORRUPTION','INFORMATIVE','RESTATEMENT',
                               'MISLEADING','NEW_BUT_NO_EFFECT','FILLER','REPETITION')))


def _scatter_groups(ax, d, x, y, colors=None):
    for lab, g in d.groupby("combined_label"):
        if colors is None:
            ax.scatter(g[x], g[y], label=lab, s=45, alpha=.8)
        else:
            color = (*colors[lab][:3], .8)
            faces = [(0.,0.,0.,0.) if pd.notna(v) and bool(v) else color for v in g['hs_truncated']]
            ax.scatter(g[x], g[y], label=lab, s=45, facecolors=faces, edgecolors=[color]*len(g))


def _quadrant_panel(ax, d, sem_low, colors=None):
    _scatter_groups(ax,d,'sem_bits','UIG_bits',colors)
    ax.axhline(INFO_BITS, color="grey", lw=.7, ls="--")
    ax.axhline(-INFO_BITS, color="grey", lw=.7, ls="--")
    ax.axvline(sem_low, color="grey", lw=.7, ls="--")
    ax.set_xlabel("semantic gain per user turn (bits)  - Mariia: how much is new")
    ax.set_ylabel("UIG (bits)  - Andrii: does it move toward the answer")
    ax.set_title("User turns: amount of new content x direction")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)


def plot(df, sem_low, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df[df["combined_label"] != "TASK"]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    _quadrant_panel(ax,d,sem_low)
    fig.tight_layout()
    fig.savefig(out_dir / "quadrants.png", dpi=140)
    plt.close(fig)


def plot_three_axes(df, sem_low, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors = {label:plt.get_cmap('tab10')(i) for i,label in enumerate(COMBINED_LABELS)}
    d = df[df['combined_label']!='TASK']
    fig,axes = plt.subplots(1,3,figsize=(18,5.5))
    _quadrant_panel(axes[0],d,sem_low,colors)
    pairs = [('sem_bits','UIG_bits','Gaussian / UIG'),
             ('sem_bits','hs_mean_abs_A_bits','Gaussian / hindsight'),
             ('UIG_bits','hs_mean_abs_A_bits','UIG / hindsight')]
    for i,(x,y,title) in enumerate(pairs):
        points = d[d[x].notna() & d[y].notna()]
        if i:
            _scatter_groups(axes[i],points,x,y,colors)
            axes[i].set_xlabel('semantic gain per user turn (bits)' if i==1 else 'UIG (bits)')
            axes[i].set_ylabel('hindsight mean absolute advantage (bits)')
            axes[i].grid(alpha=.3)
            for line in ([sem_low] if i==1 else [-INFO_BITS,INFO_BITS]):
                axes[i].axvline(line,color='grey',lw=.7,ls='--')
        rho = rank_correlation(points[x],points[y])
        correlation = f'{rho:.3f}' if rho is not None else 'undefined'
        axes[i].set_title(f'{title}: n={len(points)}, Spearman={correlation}')
        handles = [Line2D([],[],linestyle='',marker='o',color=colors[label],label=label)
                   for label in COMBINED_LABELS]
        axes[i].legend(handles=handles,fontsize=7,ncol=2)
    missing = int(df['hs_mean_abs_A_bits'].isna().sum())
    fig.text(.5,.01,f'User turns without hindsight: {missing}. Hollow markers: truncated interactions.',ha='center')
    fig.tight_layout(rect=(0,.04,1,1))
    fig.savefig(out_dir/'three_axes.png',dpi=140)
    plt.close(fig)


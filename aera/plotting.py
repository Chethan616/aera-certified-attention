"""Shared matplotlib style for notebooks and report figures.

Colours follow a fixed categorical order (validated for colour-vision deficiency on adjacent
pairs); each method keeps its colour in every figure. Text stays in neutral inks.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

SLOTS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'

# entity -> colour (never by rank)
C = {
    'aeraT': SLOTS[0], 'aeraM': SLOTS[1], 'zero_order': SLOTS[2], 'topk_drop': SLOTS[3],
    'taylor': SLOTS[4], 'aeraT_questsel': SLOTS[5],
    'T0': SLOTS[0], 'T1': SLOTS[1], 'T1_l002': SLOTS[2],
    'global': SLOTS[0], 'uniform': SLOTS[1],
    'clustered': SLOTS[0], 'smooth': SLOTS[1], 'gaussian': SLOTS[2],
    'layer0': SLOTS[0], 'layer1': SLOTS[1],
}
LABEL = {
    'aeraT': 'AERA-T', 'aeraM': 'AERA-M', 'zero_order': 'zero-order comp.', 'topk_drop': 'top-k drop',
    'taylor': 'Taylor-remainder cert.', 'aeraT_questsel': 'AERA-T, score selection',
    'T0': 'T0 (exact training)', 'T1': 'T1 (cert-aware, lam=0.1)', 'T1_l002': 'T1 (cert-aware, lam=0.02)',
    'global': 'global allocation', 'uniform': 'uniform tolerance',
}


def style():
    mpl.rcParams.update({
        'figure.dpi': 110, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
        'font.size': 9.5, 'axes.titlesize': 10, 'axes.labelsize': 9.5,
        'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'axes.titlecolor': TEXT,
        'xtick.color': TEXT2, 'ytick.color': TEXT2, 'text.color': TEXT,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
        'lines.linewidth': 2.0, 'lines.markersize': 5.5,
        'legend.frameon': False, 'legend.fontsize': 8.5,
        'axes.prop_cycle': mpl.cycler(color=SLOTS),
        'pdf.fonttype': 42,
    })


def label_end(ax, x, y, text, color, dx=4, dy=0):
    """Direct label at the end of a line, in the text ink with a colour swatch line."""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords='offset points', va='center',
                fontsize=8.5, color=TEXT)

"""Group colour style for plots and notebook headings (pink first, mint as the accent).

Usage, once at the top of a notebook (after the other imports):

    from style import PALETTE, PINK, MINT, apply_style
    apply_style()

Then every matplotlib/seaborn plot uses the palette below. Colours for the two classes:
class 1 (repeat purchase, the focus) = PINK, class 0 = MINT.
"""

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

# Base colours. Contrast on the ivory background is noted; marks that carry meaning use >= 3:1.
IVORY = "#FAFAF8"        # background
TEXT = "#3B2A33"         # dark plum, body text and axes (12.8:1)
GRID = "#EADCE3"         # very light pink grid lines

PINK_LIGHT = "#E5B8CC"   # the soft pink of the reference palette: fills, bands, highlights
PINK = "#C47396"         # main pink for lines, bars and points (3.2:1)
PINK_DEEP = "#A84E78"    # headings and emphasis (5.0:1)
PLUM = "#7A3357"         # darkest pink, third series

MINT_LIGHT = "#BFE3D2"   # soft mint: fills, bands
MINT = "#3E8E70"         # accent mint for contrast marks (3.8:1)
SAGE = "#CFDFC4"         # sage of the reference palette, background blocks only
EVERGREEN = "#27391D"    # reference palette's dark green, reserved for reference lines

# Series order for several lines or bars (e.g. four models).
PALETTE = [PINK, MINT, PLUM, "#8C9A6B", PINK_LIGHT, MINT_LIGHT]

# Gradients
PINK_SEQUENTIAL = LinearSegmentedColormap.from_list("pink_seq", [IVORY, PINK_LIGHT, PINK, PLUM])
PINK_MINT_DIVERGING = LinearSegmentedColormap.from_list(
    "pink_mint", [MINT, MINT_LIGHT, IVORY, PINK_LIGHT, PINK_DEEP])
CLASS_COLOURS = {0: MINT, 1: PINK}

# Notebook headings: <font color='#A84E78'>...</font>
HEADING_COLOUR = PINK_DEEP


def apply_style():
    """Set matplotlib (and seaborn, which reads the same settings) to the group style."""
    mpl.rcParams.update({
        "figure.facecolor": IVORY, "axes.facecolor": IVORY, "savefig.facecolor": IVORY,
        "axes.edgecolor": TEXT, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
        "xtick.color": TEXT, "ytick.color": TEXT, "text.color": TEXT,
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.titleweight": "bold", "axes.titlesize": 12, "axes.labelsize": 10,
        "legend.frameon": False, "image.cmap": "pink_seq",
        "lines.linewidth": 2, "patch.edgecolor": IVORY,
    })
    for cmap in (PINK_SEQUENTIAL, PINK_MINT_DIVERGING):
        if cmap.name not in mpl.colormaps:
            mpl.colormaps.register(cmap)

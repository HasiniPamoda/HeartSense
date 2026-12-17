"""One look for every figure, matching the app's colours."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, PAPER = "#1F3350", "#5C6B7F", "#E3E1DA", "#FFFFFF"
TEAL, CORAL = "#2A8C89", "#D4574C"
# Fixed colour per heartbeat class, used in every chart and in the app.
CLASS_COLOURS = {"N": "#2A8C89", "S": "#D98A00", "V": "#D4574C", "F": "#7A5BC7", "Q": "#3F7FC4"}


def use_style():
    plt.rcParams.update({
        "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
        "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 10, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#C9CDD2", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 1.8, "savefig.dpi": 160,
        "savefig.bbox": "tight",
    })
    return plt

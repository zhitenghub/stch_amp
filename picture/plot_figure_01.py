"""Draw a clean two-level schematic of the STCH-AMP workflow."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import fontManager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "F"
NAVY, BLUE, RED = "#17365D", "#4C9BE8", "#D86967"
ORANGE, PURPLE = "#E99B32", "#7067A8"


def arrow(ax, start, end, color=NAVY, width=1.8, dashed=False, curve=0):
    """Draw a standardized arrow."""
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=14, linewidth=width,
        color=color, connectionstyle=f"arc3,rad={curve}",
        linestyle=(0, (5, 3)) if dashed else "solid", zorder=9))


def box(ax, x, y, w, h, label, face="white", edge=NAVY, size=10.5):
    """Draw a rounded module box."""
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.025,rounding_size=0.06",
        facecolor=face, edgecolor=edge, linewidth=1.8, zorder=5))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=size, color=NAVY, weight="bold", zorder=7)


def transformer(ax, x, y, decoder=False):
    """Draw an encoder or decoder trapezoid."""
    w, h = 1.28, 1.24
    if decoder:
        vertices = [(x, y), (x+w, y+.24), (x+w, y+h-.24), (x, y+h)]
    else:
        vertices = [(x, y+.24), (x+w, y), (x+w, y+h), (x, y+h-.24)]
    ax.add_patch(Polygon(vertices, closed=True, edgecolor=NAVY, linewidth=1.9,
                         facecolor="#FFF4CF" if decoder else "#EAF4FC", zorder=5))
    ax.text(x+w/2, y+h/2, f"Transformer\n{'Decoder' if decoder else 'Encoder'}",
            ha="center", va="center", fontsize=10.7, color=NAVY,
            weight="bold", zorder=7)


def latent(ax):
    """Draw the latent landscape and one STCH-guided trajectory."""
    x0, y0, w, h = 3.45, 3.86, 3.58, 2.62
    xs, ys = np.linspace(x0, x0+w, 180), np.linspace(y0, y0+h, 150)
    gx, gy = np.meshgrid(xs, ys)
    field = (1.25*np.exp(-((gx-4.15)**2/.25+(gy-5.70)**2/.42))
             + 1.05*np.exp(-((gx-6.28)**2/.38+(gy-4.55)**2/.34))
             - .50*np.exp(-((gx-5.55)**2/.55+(gy-5.65)**2/.40)))
    ax.contourf(gx, gy, field, levels=14, cmap="YlGnBu", alpha=.94, zorder=1)
    ax.add_patch(FancyBboxPatch((x0, y0), w, h,
                 boxstyle="round,pad=0.025,rounding_size=0.04",
                 facecolor="none", edgecolor=NAVY, linewidth=1.9, zorder=5))
    ax.text(x0+w/2, y0+h-.20, "Latent space", ha="center", fontsize=11.2,
            color=NAVY, weight="bold", zorder=7)
    points = [(4.02,5.70),(4.58,5.31),(5.15,4.96),(5.74,4.64),(6.30,4.36)]
    for start, end in zip(points[:-1], points[1:]):
        arrow(ax, start, end, ORANGE, 2.0)
    for i, point in enumerate(points):
        face = "#FFF4E2" if i == 0 else ("#F4C65A" if i < 4 else ORANGE)
        ax.scatter(*point, s=92, facecolor=face, edgecolor=NAVY,
                   linewidth=1.6, zorder=10)
    ax.text(3.82,5.95,r"$z_0$",fontsize=10,color=NAVY,weight="bold")
    ax.text(6.37,4.20,r"$z^*$",fontsize=10,color=NAVY,weight="bold")


def predictor(ax, x, label, color):
    """Draw a predictor box with a small bar glyph."""
    box(ax, x, 5.40, 1.32, .78, label, edge=color, size=9.6)
    for dx, height in ((.35,.16),(.58,.27),(.81,.38)):
        ax.add_patch(plt.Rectangle((x+dx,5.52),.13,height,
                                   facecolor=color,edgecolor="none",zorder=6))


def main():
    """Render PDF, SVG, PNG, and TIFF outputs."""
    font = ROOT / "Arial.ttf"
    if font.exists():
        fontManager.addfont(str(font))
    plt.rcParams.update({"font.family":"Arial", "font.sans-serif":["Arial","DejaVu Sans"],
                         "pdf.fonttype":42, "svg.fonttype":"none"})
    fig, ax = plt.subplots(figsize=(15.2,7.3))
    ax.set(xlim=(0,15.2), ylim=(0,7.3)); ax.axis("off")
    ax.add_patch(FancyBboxPatch((.28,.30),14.64,6.65,
                 boxstyle="round,pad=0.04,rounding_size=0.08",
                 facecolor="#FCFDFE",edgecolor=NAVY,linewidth=1.6,
                 linestyle=(0,(6,4)),zorder=0))
    ax.text(.58,6.68,r"Outer cycle  $t$",fontsize=13.2,color=NAVY,weight="bold")
    ax.text(14.62,6.68,r"$t+1$",fontsize=13.2,color=PURPLE,weight="bold",ha="right")

    box(ax,.66,4.55,1.18,.92,"Input\npeptides")
    transformer(ax,2.10,4.39)
    latent(ax)
    transformer(ax,7.33,4.39,True)
    box(ax,8.88,4.55,1.24,.92,"Decoded\npeptides")
    ax.text(9.50,4.20,"AKVLR…   RKIVG…",fontsize=8.8,color=NAVY,ha="center")
    predictor(ax,10.58,"MIC predictor",BLUE)
    predictor(ax,12.20,"HC50 predictor",RED)
    box(ax,11.16,4.18,2.24,.78,"STCH objective",face="#FFF4E2",edge=ORANGE,size=10.8)
    ax.text(12.28,3.96,"joint MIC–HC50 property loss",fontsize=8.8,color=NAVY,ha="center")

    for start,end in [((1.84,5.01),(2.08,5.01)),((3.38,5.01),(3.43,5.01)),
                      ((7.04,5.01),(7.31,5.01)),((8.61,5.01),(8.86,5.01))]:
        arrow(ax,start,end)
    arrow(ax,(10.12,5.01),(10.56,5.76),curve=.12)
    arrow(ax,(10.12,5.01),(12.18,5.76),curve=.24)
    arrow(ax,(11.24,5.40),(11.72,4.97),BLUE,1.6)
    arrow(ax,(12.86,5.40),(12.82,4.97),RED,1.6)

    # Inner update returns to z without crossing the forward path.
    ax.plot([12.28,12.28,5.25],[4.18,3.24,3.24],color=ORANGE,linewidth=2,zorder=3)
    arrow(ax,(5.25,3.24),(5.25,3.84),ORANGE,2)
    ax.text(8.74,3.36,"Inner loop: STCH-guided latent update",
            fontsize=10,color=ORANGE,weight="bold",ha="center")

    # Outer update uses the same loss to retrain both VAE components.
    ax.plot([12.28,12.28,1.48],[4.18,1.66,1.66],color=PURPLE,
            linewidth=1.9,linestyle=(0,(5,3)),zorder=2)
    arrow(ax,(2.74,1.66),(2.74,4.36),PURPLE,1.9,True)
    arrow(ax,(7.97,1.66),(7.97,4.36),PURPLE,1.9,True)
    ax.text(6.85,1.90,"Outer update: STCH property loss updates VAE parameters",
            fontsize=10,color=PURPLE,weight="bold",ha="center")
    arrow(ax,(1.48,1.66),(.86,2.16),PURPLE,1.9,True)
    ax.text(.65,2.38,"next cycle",fontsize=9.5,color=PURPLE,weight="bold")
    ax.text(7.60,.72,"The same STCH objective couples latent optimization with iterative model updating",
            ha="center",fontsize=10.4,color=NAVY)

    fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.02)
    OUT.mkdir(parents=True,exist_ok=True)
    stem=OUT/"figure_01_stch_amp_schematic"
    fig.savefig(stem.with_suffix(".pdf"),facecolor="white",bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"),facecolor="white",bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"),dpi=250,facecolor="white",bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"),dpi=500,facecolor="white",bbox_inches="tight",
                pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    main()

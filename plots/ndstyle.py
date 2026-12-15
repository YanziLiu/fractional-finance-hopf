"""Shared font, curve colours, panel labelling and vector export."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results'
FIGURES = ROOT / 'figures'
BLACK, BLUE, RED, GREY = '#111111', '#1646AB', '#C21F2C', '#656565'
plt.rcParams.update({
    'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':8.5,
    'text.color':BLACK,'axes.edgecolor':BLACK,'axes.labelcolor':BLACK,
    'axes.labelsize':9.5,'axes.linewidth':.62,'axes.labelpad':2.2,
    'axes.grid':False,'axes.spines.top':True,'axes.spines.right':True,
    'axes.formatter.useoffset':False,'axes.unicode_minus':True,
    'xtick.top':True,'ytick.right':True,'xtick.direction':'in','ytick.direction':'in',
    'xtick.color':BLACK,'ytick.color':BLACK,'xtick.labelsize':8.6,'ytick.labelsize':8.6,
    'xtick.major.size':2.7,'ytick.major.size':2.7,'xtick.major.width':.55,
    'ytick.major.width':.55,'xtick.minor.width':.45,'ytick.minor.width':.45,
    'xtick.major.pad':2.7,'ytick.major.pad':2.7,
    'legend.fontsize':8,'legend.frameon':False,'legend.borderaxespad':.35,
    'legend.labelspacing':.28,'legend.handlelength':2.45,'legend.handletextpad':.45,
    'legend.columnspacing':1.25,'lines.linewidth':1.,'lines.markersize':3.6,
    'lines.markeredgewidth':.75,'lines.solid_capstyle':'round',
    'lines.dash_capstyle':'butt','pdf.fonttype':42,'ps.fonttype':42,
    'savefig.facecolor':'white','savefig.dpi':440, 'figure.facecolor':'white',
    'path.simplify_threshold':.02,
})

def letter(ax, label, x=0, y=1.03):
    text = getattr(ax,'text2D',ax.text)
    return text(x,y,'('+label+')',va='bottom',ha='left',fontsize=9.,
                fontweight='bold',transform=ax.transAxes,clip_on=False)

# Optical offsets in points, accounting for left axis labels and right colour bars.
# The second value reserves extra bleed on each side when the original label
# is close to the left edge. The data, aspect ratios and type sizes are unchanged.
HORIZONTAL = {
    'hopf_family': (5, 8), 'stability': (10, 1), 'peaks': (11, 1),
    'orbits': (10, 1), 'direction': (6, 6), 'initial': (11, 8),
    'locus': (10, 7), 'wedge': (3, 0), 'profiles': (7, 5),
    'window': (6, 6), 'transition': (11, 5), 'ctrl_response': (-1, 0),
    'feedback': (12, 5)
}

def save(fig,base):
    FIGURES.mkdir(exist_ok=True)
    shift,extra=HORIZONTAL[base]
    w,h=fig.get_size_inches()
    crop=mpl.transforms.Bbox.from_extents((shift-extra)/72,0,w+(shift+extra)/72,h)
    fig.savefig(FIGURES/(base+'.pdf'),dpi=680,bbox_inches=crop,metadata={'Creator':'Matplotlib'})
    fig.savefig(FIGURES/(base+'.png'),bbox_inches=crop)
    plt.close(fig)

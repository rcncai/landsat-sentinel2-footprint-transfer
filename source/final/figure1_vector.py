"""Replace the missing-version illustrative raster in panel a with vector geometry."""
import sys
from pathlib import Path
from unittest.mock import patch

from matplotlib.patches import Polygon
from matplotlib.transforms import Affine2D

F=Path(__file__).resolve().parent
sys.path.insert(0,str(F.parent/'JAG_Work/code'))
import figure_one as baseline

def craft(ax,x,y,tilt,color):
    tr=Affine2D().rotate_deg(tilt).translate(x,y)+ax.transData
    def shape(vertices,face,edge=color,width=.6):
        ax.add_patch(Polygon(vertices,closed=True,facecolor=face,edgecolor=edge,lw=width,transform=tr,zorder=8))
    for direction in (-1,1):
        def panel(u1,u2,v1,v2,face):
            shape([(direction*u1,v1),(direction*u2,v1),(direction*u2,v2),(direction*u1,v2)],face)
        panel(.7,1.4,.35,.62,'#a5b8bb')
        panel(1.4,4.4,-.30,1.32,'#9bb4bf')
        for xx in (2.4,3.4):
            ax.plot([direction*xx,direction*xx],[-.30,1.32],color='white',lw=.40,transform=tr,zorder=8.5)
        ax.plot([direction*1.4,direction*4.4],[.52,.52],color='white',lw=.40,transform=tr,zorder=8.5)
    shape([(-.96,0),(-.82,1.65),(.77,1.89),(1.03,.15),(.46,-.40),(-.5,-.46)],'#e0e6e4')
    shape([(-.50,-.33),(.48,-.28),(.32,-1.01),(-.21,-1.09)],color)

def render(output):
    old=baseline.original.fig1
    def vector(stats):
        fig=old(stats);ax=fig.axes[0];assert not ax.images
        for t in ax.texts:
            if t.get_text()=='Concept illustration':
                t.set_text('Schematic ground footprints. Dimensions are nominal.');t.set_fontsize(7.2)
        original=baseline.original
        corn='#c0d2ab';soil='#e6d2ad';edge='#a6b39c'
        original.polygon(ax,[(3.8,17.5),(13.3,26.5),(43.8,25.0),(35.5,16.0)],soil,edge,.52,z=2)
        original.polygon(ax,[(3.8,17.5),(13.3,26.5),(27.1,25.82),(23.4,16.58)],corn,edge,.48,z=2.4)
        for f in (.20,.40,.60,.80):
            a=(3.8+9.5*f,17.5+9*f);b=(23.4+3.7*f,16.58+9.24*f)
            original.line(ax,[a,b],color='#a8bd97',width=.45,z=3)
        craft(ax,18.0,33.5,-14,original.L30);craft(ax,31.1,33.0,12,original.MSI)
        save=fig.savefig
        def publication_save(*args,**kwargs):
            kwargs['metadata']={'Title':'How two sensors sample a field edge','Subject':'Vector explanatory diagram and observed external NIRv errors.','CreationDate':None}
            return save(*args,**kwargs)
        fig.savefig=publication_save
        return fig
    with patch.object(baseline.original,'fig1',vector):
        baseline.render(Path(output))

if __name__=='__main__':render(sys.argv[1])

"""Regenerate the eight numbered figures. Reuse the source artwork, layout and palette."""
import json,sys,subprocess,tempfile,shutil
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from preregister import F,ROOT,WORK
sys.path.insert(0,str(WORK/'code'))
import figure1_vector
import new_figures as plate
import matplotlib.pyplot as plt
import figures as original

def main(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    daily=pd.read_csv(F/'stage_results/date_scores.csv')
    ct=pd.read_csv(F/'stage_results/paired_contrasts.csv')
    ct=ct[ct.stage=='combined'].set_index('control')
    entries={k:dict(pct_gain=r.date_percent,dates=int(r.dates),regions=int(r.regions)) for k,r in ct.iterrows()}
    b=figure1_vector.baseline;oldlabel=b.original.label
    def label(ax,x,y,s,*args,**kw):
        if x>50:
            if s=='B':s=''
            s={'Matched transfer':'Selected transfer','B vs official HLS':'vs official HLS','B vs A\nsame donors':'vs A\nsame donors'}.get(s,s)
            if s.startswith('28 dates in 5 regions.'):
                s='28 dates in 5 regions  ·  32 donors per quadrant\n17 earlier dates: full B  ·  11 holdout dates: reduced'
        return oldlabel(ax,x,y,s,*args,**kw)
    with patch.object(b,'external_comparisons',lambda:entries),patch.object(b.original,'label',label):
        figure1_vector.render(out/'Figure_1.pdf')
    data=WORK/'baseline/repro/plotting/data';stats=json.loads((data/'REPLAY.json').read_bytes())
    def store(fig,num):fig.savefig(out/f'Figure_{num}.pdf',dpi=600,metadata={'CreationDate':None});plt.close(fig)
    fig2=original.fig2()
    ax=fig2.axes[0]
    replacements={'Scale-matched registration for B':'Receiving-scale registration',
                  'Enhanced footprint transfer':'Matched footprint transfer',
                  'Two native ratio inputs':'Full B: conserved + direct',
                  'Product checks for A and B':'Product comparisons'}
    for element in ax.texts:
        s=element.get_text()
        if s in replacements:
            element.set_text(replacements[s])
            if s=='Two native ratio inputs':
                element.set_fontsize(7.05)
                x,y=element.get_position()
                original_label=b.original.label
                original_label(ax,x,y-2.32,'Reduced: conserved only',7.15,color=b.original.L30,weight='semibold')
        elif s=='B' and element.get_position()[0]>55:
            element.set_text('')
    store(fig2,2)
    for idx,func in [(4,lambda:original.fig4(data,stats)),(5,lambda:original.fig5(data,stats)),(6,lambda:original.fig6(data)),(7,lambda:original.fig7(data))]:store(func(),idx)
    # Keep the representative images selected in the earlier frozen panel.
    known=set(daily[daily.stage=='earlier'].area+'_'+daily[daily.stage=='earlier'].day)
    oldglob=Path.glob
    def representative(p,pattern):
        files=oldglob(p,pattern)
        return (f for f in files if f.stem in known) if p.name=='cases' and pattern=='*.json' else files
    def save_sites(fig,num):
        fig.subplots_adjust(bottom=.14)
        fig.axes[-1].set_position([.335,.044,.32,.018])
        for label in fig.texts:
            if label.get_text()=='NDVI':label.set_y(.049)
        store(fig,num)
    with patch.object(Path,'glob',representative),patch.object(plate,'save',save_sites),plt.rc_context({'savefig.dpi':600}):plate.sites()
    d=daily.pivot(index=['area','day','stage'],columns='method',values='nirv_mae')
    regions=['riverina','central_sands','great_hungarian_plain','lethbridge_plain','rosario_frontera']
    fig,axes=plt.subplots(1,2,figsize=(7.3,3.05),gridspec_kw={'width_ratios':[1.1,1]})
    fig.subplots_adjust(left=.21,right=.98,wspace=.42,bottom=.20,top=.84)
    a=axes[0];a.axvline(0,color=plate.INK,lw=.75)
    for i,site in enumerate(regions):
        v=(d.A-d.selected).xs(site)*1000;yy=4-i;y=yy+np.linspace(-.14,.14,len(v))
        exposed=v.index.get_level_values('stage')=='earlier'
        a.scatter(v[exposed],y[exposed],s=15,color='#9eb7c9',edgecolor='white',linewidth=.25)
        a.scatter(v[~exposed],y[~exposed],s=18,facecolors='none',edgecolors=plate.TEAL,marker='^',linewidth=.7)
        a.scatter(v.mean(),yy,marker='D',color=plate.BLUE,s=24,zorder=4)
    a.set_yticks(range(5),[plate.LABEL[r] for r in regions[::-1]],fontsize=7)
    plate.title(a,'a','Dates and regional means');a.set_xlabel(r'Base minus selected-transfer MAE ($\times 10^{-3}$)',fontsize=7.4)
    a=axes[1];s=ct.loc[['A','G15','G1','G2','R']];y=np.arange(len(s))[::-1];a.axvline(0,color=plate.INK,lw=.75)
    a.errorbar(s.gain*1000,y,xerr=np.vstack((s.gain-s.lo,s.hi-s.gain))*1000,color=plate.TEAL,fmt='o',ms=4,capsize=3,lw=1.2)
    a.set_yticks(y,list(s.index));a.set_xlabel(r'Comparator minus selected MAE ($\times 10^{-3}$)',fontsize=7.4);plate.title(a,'b','Equal-region contrasts');store(fig,8)
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        subprocess.run([sys.executable,'-B',str(data.parent/'figure_s1.py'),str(data),scratch],check=True)
        shutil.copyfile(Path(scratch)/'pdf/Figure_S1.pdf',out/'Figure_S1.pdf')
if __name__=='__main__':main(sys.argv[1])

"""Generate the three revised figures from numerical records and actual receiver windows."""
import sys,json
import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from recover import ROOT,WORK
from summarize import LABEL
from matplotlib.colors import ListedColormap
P=WORK/'new/analysis'; OUT=WORK/'figures/pdf'; OUT.mkdir(parents=True,exist_ok=True)
BLUE,TEAL,GOLD,INK,PURPLE='#537fa9','#438579','#a66d32','#233541','#776797'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':'#aabdc7','xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def save(fig,n):
    fig.savefig(OUT/f'Figure_{n}.pdf',metadata={'CreationDate':None});plt.close(fig)
def title(ax,letter,s):ax.set_title(f'{letter}   {s}',loc='left',fontsize=10,weight='bold',pad=7)
def concept():
    from figure_one import render
    render(OUT / 'Figure_1.pdf')
def sites():
    from freeze import SITES
    from extension import EXTRA
    figures=WORK/'new/external_satellite'; old=json.loads((ROOT/'results/hls_v6/landsat8_c1_external/HLS_NATIVE_INPUTS.json').read_bytes()); records={}
    pairs=[r for r in old['dates'] if r.get('status')=='ok']; pairs+= [json.loads(p.read_bytes())['case'] for p in sorted((figures/'cases').glob('*.json')) if (figures/'scored'/(p.stem+'.npz')).exists()]
    for r in sorted(pairs,key=lambda r:r['day']):records.setdefault(r['area'],r)
    aorder=['central_uruguay','middle_ebro','riverina','central_sands','great_hungarian_plain','lethbridge_plain','rosario_frontera']
    f,axes=plt.subplots(2,4,figsize=(7.3,4.25));f.subplots_adjust(left=.025,right=.99,top=.94,bottom=.09,wspace=.19,hspace=.48)
    for idx,(a,area) in enumerate(zip(axes.flat,aorder)):
        r=records[area];layers={(x['side'],x['band']):x for x in r['layers'] if x.get('status')=='ok'}
        with rasterio.open(ROOT/layers['s','B04']['path']) as src:red=src.read(1).astype(float)
        with rasterio.open(ROOT/layers['s','B8A']['path']) as src:nir=src.read(1).astype(float)
        with np.errstate(invalid='ignore',divide='ignore'):ndvi=(nir-red)/(nir+red)
        ndvi[(nir<=0)|(red<=0)]=np.nan
        im=a.imshow(ndvi,cmap='YlGn',vmin=.1,vmax=.9);a.set_title(LABEL[area],fontsize=8,loc='left',weight='bold',pad=3);a.set(xticks=[],yticks=[])
        a.set_xlabel(r['day']+'  |  '+('Original' if idx<2 else 'External'),fontsize=6.9,labelpad=3);a.plot([7,40],[149,149],lw=2,color='black')
    a=axes.flat[-1];a.set(xlim=(0,160),ylim=(160,0),aspect='equal',xticks=[],yticks=[]);a.add_patch(Rectangle((0,0),80,80,color='#acc8df'));a.add_patch(Rectangle((0,80),80,20,color='#f2e3c9'));a.add_patch(Rectangle((80,0),20,80,color='#f2e3c9'));a.plot([80,80],[0,160],color=INK,lw=.5);a.plot([0,160],[80,80],color=INK,lw=.5);a.text(40,40,'held',ha='center');a.text(118,122,'donor\npool',ha='center');a.set_title('Receiver holdout',fontsize=8,weight='bold',loc='left');a.set_xlabel('32 donors  |  ≥600 m buffer',fontsize=6.9)
    bar=f.add_axes([.335,.022,.32,.018]);f.colorbar(im,cax=bar,orientation='horizontal',ticks=[.1,.5,.9]);bar.tick_params(labelsize=6,pad=1);f.text(.30,.027,'NDVI',fontsize=7,ha='right');save(f,3)
def external():
    daily=pd.read_csv(P/'external_date_scores.csv').pivot(index=['area','day'],columns='method',values='nirv_mae'); regions=['riverina','central_sands','great_hungarian_plain','lethbridge_plain','rosario_frontera']
    f,axes=plt.subplots(1,2,figsize=(7.3,3.05),gridspec_kw={'width_ratios':[1.1,1]});f.subplots_adjust(left=.21,right=.98,wspace=.42,bottom=.20,top=.84)
    a=axes[0];a.axvline(0,color=INK,lw=.75)
    for i,area in enumerate(regions):
        d=(daily.A-daily.B).xs(area)*1000;yy=len(regions)-1-i;a.scatter(d,yy+np.linspace(-.14,.14,len(d)),s=14,color='#9eb7c9',edgecolor='white',linewidth=.25);a.scatter(d.mean(),yy,marker='D',color=BLUE,s=24,zorder=4)
    a.set_yticks(range(5),[LABEL[r] for r in regions[::-1]],fontsize=7);title(a,'a','Dates and regional means');a.set_xlabel(r'A minus B NIRv MAE ($\times 10^{-3}$)')
    a=axes[1];df=pd.read_csv(P/'external_paired_contrasts.csv');d=df[df.metric=='nirv_mae'].set_index('control').loc[['A','G15','G1','G2','R']];yy=np.arange(len(d))[::-1];a.axvline(0,color=INK,lw=.75)
    a.errorbar(d.gain*1000,yy,xerr=np.vstack((d.gain-d.lo,d.hi-d.gain))*1000,color=TEAL,fmt='o',ms=4,capsize=3,lw=1.2);a.set_yticks(yy,list(d.index));a.set_xlabel(r'Comparator minus B ($\times 10^{-3}$)');title(a,'b','Paired date contrasts');save(f,8)
if __name__=='__main__':concept();sites();external()

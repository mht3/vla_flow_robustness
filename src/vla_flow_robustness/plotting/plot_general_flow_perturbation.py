#!/usr/bin/env python3
"""Minimal serif teaser: known context change, uncertain state displacement.

Illustrative geometry, not experimental data or a numerical certificate.
Run: python robustness_teaser.py --out-dir .
Dependencies: numpy, matplotlib. No LaTeX installation required.
"""
from pathlib import Path
from io import BytesIO
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerBase
import matplotlib.patheffects as pe

C = dict(ink='#333333', gray='#646464', clean='#777777', true='#C87578',
         pink='#F3D4D5', pred='#C99F29', tube='#579788', fill='#ECF4EF')
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix',
    'font.size':15,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
    'lines.solid_capstyle':'round','lines.dash_capstyle':'round',
    'savefig.facecolor':'white'})

def text(ax,x,y,s,size=16,color='ink',**kw):
    return ax.text(x,y,s,fontsize=size,color=C.get(color,color),**kw)

def arrow(ax,a,b,color='gray',lw=1,style='-|>',scale=10,**kw):
    p=FancyArrowPatch(a,b,arrowstyle=style,mutation_scale=scale,
        color=C.get(color,color),lw=lw,shrinkA=0,shrinkB=0,**kw)
    ax.add_patch(p)
    return p

def node(ax,x,y,color,ms=7,marker='o'):
    ax.plot(x,y,marker=marker,ms=ms,mfc=C[color],mec='white',mew=1.2,
            ls='none',zorder=12)

def line(ax,x,y,color,lw=2.2,ls='-',z=6):
    l,=ax.plot(x,y,color=C[color],lw=lw,ls=ls,zorder=z)
    l.set_path_effects([pe.Stroke(linewidth=lw+1.3,foreground='white'),pe.Normal()])
    return l

def trajectories(t):
    t=np.asarray(t)
    x=.70+6.8*t
    clean=1.84-.75*t-.12*np.sin(np.pi*t)
    pred=1.84+.94*t+.08*np.sin(np.pi*t)
    radius=.78*t**1.13
    true=pred+.43*t**1.16+.015*np.sin(3*np.pi*t)*t
    return x,clean,pred,true,radius

def paired_flow(ax,curvature=True):
    t=np.linspace(0,1,700)
    x,clean,pred,true,r=trajectories(t)
    if curvature:
        # Projected discrete state balls, connected by a visual guide. A growing
        # radius illustrates accumulation, not a theorem of monotonic radius growth.
        ax.fill_between(x,pred-r,pred+r,color=C['fill'],zorder=0)
        for y in [pred-r,pred+r]:
            ax.plot(x,y,color=C['tube'],lw=.9,alpha=.54,zorder=1)
        for u in [.24,.57,1.]:
            xx,cc,pp,tt,rr=trajectories(u)
            if u==1.:
                # Close the complete end cap, including the half beyond the ribbon.
                ax.add_patch(Ellipse((xx,pp),.69*rr,2*rr,facecolor=C['fill'],
                    edgecolor='none',zorder=.5))
            ax.add_patch(Ellipse((xx,pp),.69*rr,2*rr,facecolor='none',
                edgecolor=C['tube'],alpha=.68,lw=.9,zorder=2))
        # Sparse interior curves make the tube a set, not another trajectory.
        for phase in [.6,2.7,4.4]:
            ax.plot(x,pred+.65*r*np.sin(1.5*t+phase),color=C['tube'],
                alpha=.12,lw=.85,zorder=1)
    line(ax,x,clean,'clean',2.2)
    if curvature:
        line(ax,x,pred,'pred',2.1,(0,(5,3)),7)
    line(ax,x,true,'true',2.3,z=8)
    for u in [.24,.57,1.]:
        xx,cc,pp,tt,rr=trajectories(u)
        marks=[(cc,'clean','o'),(pp,'pred','D'),(tt,'true','o')]
        for y,col,mark in (marks if curvature else [marks[0],marks[2]]):
            node(ax,xx,y,col,6.8 if u==.57 else 5.5,mark)
    # One paired comparison. No displacement equations, leaving space to annotate.
    xx,cc,pp,tt,rr=trajectories(.57)
    arrow(ax,(xx,cc+.08),(xx,tt-.10),'gray',.9,scale=8,zorder=4)
    text(ax,xx-.15,cc-.30,r'$z_k$',21,'gray',ha='center')
    text(ax,xx-.03,tt+.33,r"$z_k^{\prime}$",21,'true',ha='center')
    node(ax,x[0],clean[0],'gray',8)
    text(ax,x[0]-.08,clean[0]+.49,'Noise',24,'gray',ha='center')
    text(ax,x[0]-.07,clean[0]-.41,r'$\varepsilon$',23,'gray',ha='center')
    # The next paired step is explicit, without adding another dense callout.
    xx,cc,pp,tt,rr=trajectories(1.)
    text(ax,xx-.02,cc-.30,r'$z_{k+1}$',21,'gray',ha='center')
    text(ax,xx+.42,tt+.10,r"$z_{k+1}^{\prime}$",21,'true',ha='left')
    if curvature:
        arrow(ax,(xx,pp-.07),(xx,pp-rr),'tube',1.05,style='<->',scale=8,zorder=9)
        text(ax,xx+.24,pp-.55*rr,r'$r_{k+1}$',20,'tube',va='center')
    # The tube grows over flow steps, rather than along a plotted state axis.
    arrow(ax,(1.14,.59),(7.40,.59),'gray',.8,scale=8)
    text(ax,4.25,.20,'Flow steps',16,'gray',ha='center')

def state_fan(ax,curvature=True):
    # Oblique projection of the joint state-context segment family at ONE step.
    # The endpoint ellipse lies in a fixed-context state slice. Its horizontal
    # projection is depth in state space, not variation in context.
    O=np.array([10.32,1.30]); P=np.array([12.87,2.37]); Q=P+np.array([-.06,.40])
    rx,ry=.42,.78
    assert np.sum(((Q-P)/np.array([rx,ry]))**2)<1
    if curvature:
        theta=np.linspace(0,2*np.pi,301)
        ring=P+np.c_[rx*np.cos(theta),ry*np.sin(theta)]
        angles=np.arctan2(ring[:,1]-O[1],ring[:,0]-O[0])
        lo,hi=np.argmin(angles),np.argmax(angles)
        ix=np.arange(hi,lo+1) if hi<lo else np.r_[np.arange(hi,len(ring)),np.arange(lo+1)]
        ax.add_patch(Polygon(np.vstack([O,ring[ix],O]),facecolor=C['fill'],ec='none',zorder=0))
        for theta_i in np.linspace(0,2*np.pi,11,endpoint=False):
            end=P+np.array([rx*np.cos(theta_i),ry*np.sin(theta_i)])
            ax.plot([O[0],end[0]],[O[1],end[1]],color=C['tube'],alpha=.21,lw=.8,zorder=1)
        for end in [ring[lo],ring[hi]]:
            ax.plot([O[0],end[0]],[O[1],end[1]],color=C['tube'],alpha=.65,lw=.9,zorder=2)
        ax.add_patch(Ellipse(P,2*rx,2*ry,facecolor=C['fill'],edgecolor=C['tube'],lw=1,alpha=.82,zorder=2))
        # Uncertainty stays in the state slice at known c + Delta c.
        for theta_i in [.4,1.5,2.7,3.65,4.75,5.7]:
            end=P+.88*np.array([rx*np.cos(theta_i),ry*np.sin(theta_i)])
            arrow(ax,P,end,'tube',.75,scale=6,alpha=.42,zorder=3)
        line(ax,[O[0],P[0]],[O[1],P[1]],'pred',1.9,(0,(4,3)),6)
    line(ax,[O[0],Q[0]],[O[1],Q[1]],'true',1.9,z=7)
    node(ax,*O,'clean',6.8)
    if curvature:
        node(ax,*P,'pred',6.8,'D')
    node(ax,*Q,'true',6.8)
    text(ax,O[0]-.06,O[1]-.32,r'$z_k$',21,'gray',ha='center')
    text(ax,Q[0]-.22,Q[1]+.18,r"$z_k^{\prime}$",21,'true',ha='right')
    text(ax,11.77,4.04,r'Known $\Delta c$',23,'gray',ha='center')
    # A compact context cue: no uncertain context endpoints are shown.
    text(ax,10.42,3.58,r'$c$',19,'gray',ha='center',va='center')
    arrow(ax,(10.66,3.58),(12.66,3.58),'gray',.9,scale=9)
    text(ax,13.07,3.58,r'$c+\Delta c$',19,'gray',ha='center',va='center')
    if curvature:
        text(ax,11.98,.43,'Admissible state directions',19,'tube',ha='center')
        text(ax,11.98,.05,'Context fixed; only state varies',16,'gray',ha='center')
        arrow(ax,(12.53,.72),(13.12,1.68),'tube',.8,style='-',zorder=3)
    else:
        text(ax,11.98,.43,'State displacement unknown',19,'true',ha='center')
        text(ax,11.98,.05,'Context change known',16,'gray',ha='center')
    text(ax,11.79,4.66,r'At step $k$',17,'gray',ha='center')

class RadiusLegend(HandlerBase):
    """Draw an actual green cross-section and radius in the legend."""
    def create_artists(self,legend,orig_handle,xdescent,ydescent,width,height,fontsize,trans):
        cx=-xdescent+width/2; cy=-ydescent+height/2
        disk=Ellipse((cx,cy),.96*width,1.1*height,facecolor=C['fill'],
            edgecolor=C['tube'],lw=.9,transform=trans)
        radius=FancyArrowPatch((cx,cy),(cx+.44*width,cy),arrowstyle='-|>',
            mutation_scale=7,lw=.9,color=C['tube'],shrinkA=0,shrinkB=0,transform=trans)
        return [disk,radius]

def add_legend(fig,curvature=True):
    radius=Ellipse((0,0),1,1)
    handles=[
        Line2D([],[],color=C['clean'],lw=2.2,marker='o',ms=5),
        Line2D([],[],color=C['true'],lw=2.2,marker='o',ms=5),
        radius,
        Line2D([],[],color=C['pred'],lw=2,ls=(0,(5,3)),marker='D',ms=5)]
    labels=['Clean','Perturbed',r'Nonlinear curvature bound radius $r_k$',
            r'First-order prediction $\widehat{\delta}_k$']
    if not curvature:
        handles,labels=handles[:2],labels[:2]
    fig.legend(handles,labels,handler_map={radius:RadiusLegend()},
        loc='upper left',bbox_to_anchor=(.135,.948),ncol=2,frameon=False,
        fontsize=16,handlelength=2.4,handletextpad=.8,columnspacing=2.4,
        labelspacing=.85,borderaxespad=0,labelcolor=C['gray'])

def make(outdir,stem='robustness_teaser',curvature=True):
    """Render the teaser; curvature=False drops the tube, radius and first-order
    prediction, leaving only the clean/perturbed intuition."""
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    fig=plt.figure(figsize=(14.6,5.45),facecolor='white')
    ax=fig.add_axes([.02,.07,.96,.87]);ax.axis('off')
    ax.set(xlim=(0,14.15),ylim=(-.05,5.05))
    paired_flow(ax,curvature);state_fan(ax,curvature);add_legend(fig,curvature)
    # Quiet visual break without cards, headers, or a formal panel grid.
    ax.plot([9.85,9.85],[.72,4.48],color='#E0E0E0',lw=.8,zorder=-2)
    for ext in ['pdf','svg','png']:
        buffer=BytesIO()
        fig.savefig(buffer,format=ext,dpi=320)
        temporary=outdir/f'{stem}.{ext}.tmp'
        temporary.write_bytes(buffer.getvalue())
        temporary.replace(outdir/f'{stem}.{ext}')
    plt.close(fig)
    _,c,p,q,r=trajectories(np.linspace(0,1,1201))
    assert np.all(c<=p+1e-12) and np.all(p<=q+1e-12)
    assert np.all(np.abs(q-p)<=r+1e-12)
    print(f'Rendered {stem} as PDF, SVG and PNG; illustrative ordering and containment checked.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--stem',default='robustness_teaser')
    args=parser.parse_args()
    make(args.out_dir,args.stem)
    make(args.out_dir,f'{args.stem}_no_curvature',curvature=False)
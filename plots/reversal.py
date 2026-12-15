"""Hopf direction, parameter section and projected second-harmonic response."""
from ndstyle import plt,np,DATA,save,letter,BLACK
from critical import hues
from matplotlib.ticker import AutoMinorLocator,NullFormatter
from matplotlib.colors import TwoSlopeNorm
import csv

def signal(alpha,b):
    t=np.pi*alpha/2
    c=.995
    d=np.sqrt(1-c*c*np.sin(t)**2)
    w=b/(b+2**alpha*(d-c*np.cos(t))*np.exp(1j*t))
    return w.real,-c*np.sin(t)*w.imag/d

def direction():
    with open(DATA/'direction_points.csv') as fh:
        events=list(csv.DictReader(fh))
    switch=np.array([float(v['alpha']) for v in events if v['event']=='p2_zero'])
    high=np.array([[float(v['alpha']),float(v['b'])] for v in events if v['event']=='p4_zero_on_upper'])
    al,bm,bp=np.loadtxt(DATA/'direction_branches.csv',skiprows=1,delimiter=',',usecols=(0,1,2)).T
    fig=plt.figure(figsize=(6.5,2.52))
    a=fig.add_axes([.064,.174,.371,.714])
    cb=fig.add_axes([.449,.174,.013,.714])
    b=fig.add_axes([.586,.174,.389,.714])
    a.set_yscale('log')
    order=np.linspace(.89,1,421)
    cost=np.geomspace(.015,.82,350)
    w,v=signal(order[None,:],cost[:,None])
    levels=np.arange(-2.6,2.71,.1)
    norm=TwoSlopeNorm(vmin=-2.6,vcenter=0,vmax=2.7)
    val=2+w-v
    cf=a.contourf(order,cost,val,levels=levels,norm=norm,cmap=hues)
    cf.set_edgecolor('face');cf.set_linewidth(.34)
    for lines,style in [(np.arange(-2.4,-.1,.2),'dashed'),(np.arange(.2,2.7,.2),'solid')]:
        a.contour(order,cost,val,levels=lines,colors=BLACK,alpha=.55,linestyles=style,linewidths=.36)
    fig.colorbar(cf,cax=cb,ticks=[-2,-1,0,1,2])
    cb.tick_params(labelsize=8.55,pad=1.7,length=1.7)
    cb.set_title('$bp_2$',fontsize=8.55,pad=4)
    a.plot(al,bm,color=BLACK,lw=1.25)
    a.plot(al,bp,color=BLACK,lw=1.25)
    a.axhline(.03,color=BLACK,ls=(0,(4,2)),lw=.81)
    a.set(xlim=(.89,1),ylim=(.015,.82),xticks=[.9,.92,.94,.96,.98,1.],yticks=[.02,.05,.1,.2,.5],
          yticklabels=['0.02','0.05','0.1','0.2','0.5'],xlabel=r'$\alpha$',ylabel='$b$')
    a.yaxis.set_minor_formatter(NullFormatter())
    a.plot(*high.T,'D',ms=3.7,mew=.6,mec=BLACK,mfc='#CD2035')
    label_bg=dict(facecolor='white',edgecolor='none',pad=.35)
    for px,py,txt in [(.921,.30,'$p_2>0$'),(.944,.22,'$b_+$'),(.978,.021,'$b_-$')]:
        a.text(px,py,txt,ha='center',va='center',fontsize=8.6,bbox=label_bg)
    a.text(.965,.121,'$p_2<0$',ha='center',color=BLACK,bbox=label_bg,size=9.2)
    a.text(.895,.021,'$b=0.03$',size=8.55,bbox=label_bg)
    a.plot(switch,[.03,.03],'o',mec=BLACK,mfc='#ffed6e',ms=4.0,mew=.7)
    # The normalized harmonic response is swept in alpha at constant b.
    b.set(xlim=(0,.32),ylim=(1.62,2.535),xticks=[0,.08,.16,.24,.32],yticks=[1.7,1.9,2.1,2.3,2.5],
          xlabel=r'$b\,\mathrm{Re}\,B_2$',ylabel=r'$-(bc\sin\theta/d)\,\mathrm{Im}\,B_2$')
    for cost0 in np.arange(.025,.0351,.001):
        r,i=signal(order,cost0)
        b.plot(r,i,c='#287AB1',lw=.56)
    for al0 in np.arange(.90,.991,.01):
        b.plot(*signal(al0,np.linspace(.025,.035,151)),lw=.44,ls=(0,(2,2)),c='#7296A5')
    b.plot([0,.32],[2,2.32],c=BLACK,ls=(0,(5,2.5)),lw=.93)
    b.plot(*signal(order,.03),c='#c92234',lw=1.38)
    for par in [.916,.979]:
        b.annotate('',xy=signal(par+.001,.03),xytext=signal(par-.0025,.03),
                arrowprops=dict(arrowstyle='-|>',lw=.8,color='#c92234',mutation_scale=9))
    b.plot(*signal(switch,.03),'o',mec=BLACK,mfc='#ffed6e',ms=4.3,mew=.7)
    b.text(.013,2.408,r'$p_2<0$',fontsize=9.1)
    b.text(.122,1.695,r'$p_2>0$',fontsize=9.1)
    b.annotate(r'$b=0.03$',xy=signal(.95,.03),xytext=(.126,2.454),ha='center',fontsize=8.8,
            arrowprops=dict(arrowstyle='->',lw=.6,shrinkB=2.25),bbox=label_bg)
    for ax,l in zip([a,b],'ab'):
        ax.xaxis.set_minor_locator(AutoMinorLocator(4))
        ax.tick_params(which='minor',length=1.4)
        letter(ax,l)
    save(fig,'direction')

if __name__=='__main__':
    direction()

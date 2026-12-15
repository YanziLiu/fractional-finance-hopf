"""Stability boundary and initial-value simulations, Fig. 1."""
from ndstyle import plt, np, DATA, save, letter, BLACK, BLUE, RED, GREY


colours = (BLUE, RED, BLACK)
markers = ('o','s','^')

def table(name):
    return np.loadtxt(DATA/(name+'.csv'), skiprows=1, delimiter=',')

def stability():
    t,x0,_,z0,x1,_,z1 = table('stability').T
    p,re,im = table('stability_roots').T
    i0,i1,ih = 80,160,120
    fig,axs=plt.subplots(2,3,figsize=(6.4,3.72),
                       gridspec_kw={'width_ratios':[1.05,1.31,1]})
    fig.subplots_adjust(left=.085,right=.976,bottom=.108,top=.925,wspace=.42,hspace=.54)
    for a,s in zip(axs.flat,'abcdef'): letter(a,s)
    a=axs[0,0]
    order=np.linspace(.70,1.,501)
    v=np.cos(order*np.pi/2)
    a.plot(order,.6+2*v*(np.sqrt(1-.6**2*(1-v*v))-.6*v),c=BLACK)
    a.set(xlim=(.7,1),ylim=(.5,1.22),xticks=[.7,.8,.9,1],yticks=[.6,.8,1,1.2],xlabel=r'$\alpha$',ylabel=r'$p$')
    a.text(.738,.68,'Stable')
    a.text(.855,1.075,'Unstable')
    a.text(.764,1.048,r'$p_H$')
    d=axs[1,0]
    d.axvline(0,color=GREY,linestyle='--',lw=.65)
    d.plot(re,im,c=BLACK)
    d.plot(0,im[ih],'D',mfc='white',mec=BLACK,zorder=4)
    d.text(.005,.750,r'$\mathrm{i}\omega_H$')
    d.annotate(r'$p$',xy=(.011,.702),xytext=(-.039,.722),
               arrowprops=dict(arrowstyle='->',lw=.75,color=BLACK),va='center')
    d.set(xlim=(-.07,.07),ylim=(.682,.792),xticks=[-.05,0,.05],yticks=[.7,.72,.74,.76,.78],
          xlabel=r'$\mathrm{Re}\,\xi$',ylabel=r'$\mathrm{Im}\,\xi$')
    for j,(x,z,k,s,tag) in enumerate([(x0,z0,i0,1000,r'$p=p_H-0.04$'),(x1,z1,i1,1,r'$p=p_H+0.04$')]):
        co=colours[j]
        for axis,xp,yp in [(a,.95,p[k]),(d,re[k],im[k])]:
            axis.plot(xp,yp,marker=markers[j],mec=co,mfc='white',mew=.9,ms=4.4,zorder=5)
        tr,ph=axs[j,1:]
        tr.plot(t,x*s,color=co,lw=.56)
        sc=r'10^3' if j==0 else ''
        tr.set(xlim=(0,360),xticks=[0,90,180,270,360],xlabel='$t$',ylabel='$'+sc+'x$')
        tr.set_ylim((-14.7,16.5) if j==0 else (-.23,.285))
        tr.set_yticks([-10,0,10] if j==0 else [-.2,0,.2])
        tr.text(.96,.955,tag,ha='right',va='top',transform=tr.transAxes)
        ph.plot(x*s,z*s,c=co,lw=.62)
        ph.plot(x[0]*s,z[0]*s,markers[j],mfc='white',mec=co,zorder=5)
        lim=14.65 if j==0 else .224
        ticks=[-10,0,10] if j==0 else [-.2,0,.2]
        ph.set(xlabel='$'+sc+'x$',ylabel='$'+sc+'z$',xticks=ticks,yticks=ticks,
               xlim=(-lim,lim),ylim=(-lim,lim))
    save(fig,'stability')

if __name__=='__main__':
    stability()

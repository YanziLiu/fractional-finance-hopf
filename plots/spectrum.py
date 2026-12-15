"""The characteristic equation in the complex exponent plane, Fig. 11."""
from ndstyle import plt, np, save, letter, BLACK
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import AutoMinorLocator
from matplotlib import patheffects as pe

def transition():
    alpha = .986280832922673400621408
    zr = alpha**(1/(1-alpha))
    tr = zr*(1-alpha)/alpha
    ti = np.cos(np.pi*alpha/2)*np.sin(np.pi*alpha/2)**(alpha/(1-alpha))
    # Analytic parametrisation on both sides of the positive real axis.
    angle = np.linspace(0,np.pi/2,2401)
    radius=(alpha*np.sinc(alpha*angle/np.pi)/np.sinc(angle/np.pi))**(1/(1-alpha))
    pair=radius*np.exp(1j*angle)
    # The conjugate pair reaches half the imaginary-crossing level.
    tc=.5*ti
    lo,hi=0,np.pi/2
    for _ in range(56):
        psi=(lo+hi)/2
        root=(np.sin(alpha*psi)/np.sin(psi))**(1/(1-alpha))*np.exp(1j*psi)
        if (root**alpha-root).real<tc:
            lo=psi
        else:
            hi=psi
    t0=.5*tr
    def realroot(left,right):
        sign=np.sign(t0+left-left**alpha)
        for _ in range(58):
            mid=(left+right)/2
            if sign*(t0+mid-mid**alpha)>0: left=mid
            else: right=mid
        return mid
    cases=[(t0,[realroot(0,zr),realroot(zr,1)],r'$0.5\,\tau_{\rm r}$'),
           (tr,[zr],r'$\tau_{\rm r}$'),
           (tc,[root,root.conjugate()],r'$%.1f\,\tau_{\rm i}$'%(tc/ti))]
    for tau, roots, _ in cases:
        zz=np.array(roots)
        if np.max(np.abs(tau+zz-zz**alpha))>1e-13:
            raise ArithmeticError("Root does not satisfy the limiting equation")
    # Evaluate the characteristic function in the complex plane.
    x=np.linspace(-.64,1.36,501)
    y=np.linspace(-1.15,1.15,606)
    z=x[None,:]+1j*y[:,None]
    F=z-z**alpha
    fig,axs=plt.subplots(1,3,figsize=(6.5,2.75))
    fig.subplots_adjust(left=.078,bottom=.155,right=.987,top=.898,wspace=.126)
    col=LinearSegmentedColormap.from_list('field',['#130971','#143BAE','#164FC9','#086CD0','#0490BA','#2CABBB','#9BDBD4'])
    levels=2.**(np.arange(-10.,2.,.4))
    red='#BC142A'
    root_style=dict(lw=1.08,c=red,zorder=3,path_effects=[pe.withStroke(linewidth=1.95,foreground='white')])
    for idx,(ax,(tau,roots,label)) in enumerate(zip(axs,cases)):
        letter(ax,'abc'[idx],y=1.024)
        ax.text(.53,1.022,r'$\tau=$'+label,ha='center',va='bottom',transform=ax.transAxes,fontsize=9)
        ax.set_xlim(x[0],x[-1]); ax.set_ylim(y[0],y[-1])
        ax.set_aspect('equal')
        ax.set_xlabel(r'$\mathrm{Re}\,z$')
        ax.set_xticks([-.5,0,.5,1])
        ax.set_yticks([-1,-.5,0,.5,1])
        ax.tick_params(which='minor',length=1.5)
        ax.xaxis.set_minor_locator(AutoMinorLocator(5))
        ax.yaxis.set_minor_locator(AutoMinorLocator(5))
        if idx==0:
            ax.set_ylabel(r'$\mathrm{Im}\, z$')
        else: ax.tick_params(labelleft=False)
        val=np.abs(F+tau)/ti
        ax.contour(x,y,val,levels=levels,colors=col(np.linspace(0,1,len(levels))),linewidths=.54)
        ax.axvline(0,ls='--',color='#5a5e64',lw=.6,zorder=2)
        ax.axhline(0,ls=':',color='#5a5e64',lw=.6,zorder=2)
        ax.plot([0,1],[0,0],**root_style)
        for sign in [-1,1]:
            ax.plot(pair.real,sign*pair.imag,c=red,lw=1.05,zorder=3)
            k=1260
            ax.annotate('',xy=(pair[k+65].real,sign*pair[k+65].imag),xytext=(pair[k-95].real,sign*pair[k-95].imag),
                arrowprops=dict(color=red,arrowstyle='-|>',lw=1.1,shrinkA=0,shrinkB=0),zorder=4)
        for start,end in [(.15,.26),(.75,.63)]:
            ax.annotate('',xy=(end,0),xytext=(start,0),
                arrowprops=dict(color=red,arrowstyle='-|>',lw=1.15,shrinkA=0,shrinkB=0),zorder=4)
        ax.plot([0,0],[pair[-1].imag,-pair[-1].imag],'o',mec=red,mfc='white',ms=4.1,zorder=5)
        ax.plot(np.real(roots),np.imag(roots),'o',mfc=BLACK,ms=5,mec='white',mew=.67,zorder=5)
    save(fig,'transition')

if __name__=='__main__':
    transition()

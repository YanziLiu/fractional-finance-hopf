"""Integer-order extrema, QR rates, time traces and projected orbits."""
from ndstyle import np,plt,DATA,letter,BLACK,RED,BLUE,GREY,save
from matplotlib.ticker import AutoMinorLocator

def rows(name):
    return np.loadtxt(DATA/(name+'.csv'),skiprows=1,delimiter=',').T

def peaks():
    fig,axes=plt.subplots(2,2,figsize=(6.45,3.86),gridspec_kw={'height_ratios':[1.50,1]})
    fig.subplots_adjust(left=.079,right=.977,bottom=.115,top=.935,hspace=.59,wspace=.25)
    a,b,c,d=axes.ravel()
    for ax,lab in zip(axes.ravel(),'abcd'):
        letter(ax,lab).set_fontsize(9.2)
        ax.xaxis.set_minor_locator(AutoMinorLocator(5))
        ax.tick_params(which='major',labelsize=9.2)
        ax.tick_params(which='minor',length=1.45)
    p,m=rows('qr_max')
    a.scatter(p,m,s=.10,marker='o',c=RED,linewidths=0,rasterized=True)
    a.set(ylim=(-.32,1.88),ylabel=r'Local maxima of $x$',yticks=[0,.5,1.,1.5])
    for pos,label in ((2.114,'c'),(2.156,'d')):
        a.annotate('('+label+')',xy=(pos,1.40 if label=='c' else 1.59),
                   xytext=(pos,1.748),fontsize=9.2,ha='center',va='center',
                   arrowprops=dict(arrowstyle='-|>',lw=.52,shrinkA=.7,shrinkB=.55,color=BLACK))
    p,l1,l2,l3,div=rows('qr_lyap')
    b.axhline(0,c='#A5A5A5',ls=':',lw=.55)
    for z,k,col in [(l3,3,'#02794e'),(l2,2,BLUE),(l1,1,RED)]:
        b.plot(p,z,lw=.58,c=col,ls={1:'-',2:(0,(5,2)),3:'-.'}[k])
        b.text(2.064,{3:-.369,2:-.031,1:.025}[k],r'$L_%d$'%k,ha='center',va='center',color=col,fontsize=9.3)
    b.set(ylim=(-.435,.099),ylabel=r'Lyapunov exponents',yticks=[-.4,-.3,-.2,-.1,0])
    for ax in (a,b):
        ax.set(xlim=(2.048,2.272),xlabel=r'$p$',xticks=[2.05,2.10,2.15,2.20,2.25])
    for ax,p in zip((c,d),(2.114,2.156)):
        _,t,x,y,z=rows(f'sel{p}_trace')
        k=(t>=6900)
        t,x=t[k],x[k]
        mx=np.where((x[1:-1]>x[2:]) & (x[1:-1]>x[:-2]))[0]+1
        ax.plot(t,x,lw=.77,c=BLUE)
        ax.plot(t[mx],x[mx],marker='o',mfc=RED,mec=RED,mew=.36,ls='',ms=2.95)
        ax.set(xlim=(6900,7000),xticks=np.arange(6900,7001,25),ylim=(-1.68,1.68),yticks=[-1,0,1],xlabel=r'$t$',ylabel=r'$x$')
        ax.text(.50,1.04,r'$p=%.3f$'%p,ha='center',va='bottom',fontsize=9.2,transform=ax.transAxes)
    save(fig,'peaks')

def orbits():
    fig,axes=plt.subplots(2,3,figsize=(6.45,3.72))
    fig.subplots_adjust(left=.074,right=.986,bottom=.112,top=.936,hspace=.535,wspace=.245)
    for i,(ax,p) in enumerate(zip(axes.ravel(),(2.05,2.114,2.138,2.14,2.156,2.24))):
        letter(ax,'abcdef'[i]).set_fontsize(9.2)
        ax.tick_params(which='major',labelsize=9.2)
        ax.text(.52,1.035,r'$p=%.3f$'%p,ha='center',va='bottom',transform=ax.transAxes,fontsize=9.2)
        _,t,x,y,z=rows(f'sel{p}_trace')
        xx=np.linspace(-.79,.79,500)
        ax.plot(xx,5-5*xx**2,c=GREY,ls=(0,(4,2.4)),lw=.6)
        mask=t>=(6150 if i==4 else 6810)
        ax.plot(x[mask],y[mask],color=RED if i==4 else BLUE,lw=.36 if i==4 else .57)
        xe=np.sqrt(.2*(p-1/.995))
        ax.plot([-xe,xe],[5-p+1/.995]*2,'o',mec=BLACK,mew=.75,ms=3.05,mfc='white')
        ax.set(xlim=(-1.61,1.61),ylim=(2.38,4.86),xticks=[-1,0,1],yticks=[2.5,3.,3.5,4.,4.5],xlabel=r'$x$')
        if i==0:
            for sign in [-1,1]:
                ax.annotate(r'$E_'+('-' if sign<0 else '+')+'$',xy=(sign*xe,5-p+1/.995),
                            xytext=(sign*.99,4.37),ha='center',va='center',fontsize=9.2,
                            arrowprops=dict(arrowstyle='->',lw=.55,shrinkA=1,shrinkB=2.1,color=BLACK))
        if i%3==0:ax.set_ylabel(r'$y$')
    save(fig,'orbits')

if __name__=='__main__':
    peaks()
    orbits()

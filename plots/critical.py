"""Double-zero locus of the Hopf coefficients on the b+ sheet.

The contour map and the wire surface use the regularized coefficient W+
defined in the proof of the critical elasticity theorem. The zero curve
is from the independent d,eta continuation in scripts/locus.py.
"""
from ndstyle import plt, np, DATA, save, letter, BLACK
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.collections import LineCollection
from matplotlib.ticker import AutoMinorLocator
from matplotlib import patheffects as pe
from scipy.optimize import brentq

BLUE, RED, TEAL = '#1658B5', '#CF2535', '#008476'
a_min, c_min = .89, .984
# Scale from the sign change, with more detail around W = 0.
hues = LinearSegmentedColormap.from_list('W', [
    (0., '#102670'),(.18,'#125db2'),(.34,'#2ca8cb'),(.5,'#f6fcf9'),
    (.64,'#ffdb76'),(.83,'#ed6436'),(1.,'#a10a30')])
norm = Normalize(-1.25,1.25,clip=True)
label_bg=dict(facecolor='white',edgecolor='none',pad=.35)


def edge(alpha):
    """Minimum elasticity for a real b+, obtained from M = sqrt(24)."""
    t=np.cos(np.pi*alpha/2)
    s=np.sin(np.pi*alpha/2)
    r=np.sqrt(24)+5*t
    return r/(s*np.sqrt(s*s+r*r))


def upper(alpha,c):
    """Evaluate the regularization in the arc proof on M >= sqrt(24)."""
    t=np.cos(alpha*np.pi/2)
    s=np.sin(alpha*np.pi/2)
    k=c*s
    d=np.sqrt(1-k*k)
    eta=t/d
    r=1-c*eta
    R=k*s-5*d*t
    L=(R+np.sqrt(np.maximum(R*R-24*d*d,0)))/6
    b=2**alpha*r*L
    X=L+d*t
    n=3**alpha
    A=1+(n-1)*r
    Y=d*d*A-k*k
    J=k*(1+A)
    D=(n-1)*((n-1)**2*t*t+(n+1)**2*s*s)
    e=((n-1)*eta*Y-(n+1)*s*J)/D
    f=(-(n-1)*d*t*J-(n+1)*s*Y)/D
    correction=((c+d*r*t)*(X*X-d*d*s*s)+2*d*d*r*s*s*X)/(X*X+d*d*s*s)
    W=eta*(2*d*d-1)+2*k*s-4*((3*X*X-d*d*s*s)*e+4*X*s*f)-2*correction
    return b,W


def cut(c):
    left=brentq(lambda a:edge(a)-c, a_min,1)
    alpha=left+(1-left)*np.sin(np.linspace(0,np.pi/2,201))**2
    return alpha,np.full_like(alpha,c),*upper(alpha,c)


def locus():
    alpha,c,b=np.loadtxt(DATA/'locus_arc.csv',delimiter=',',skiprows=1,usecols=(2,3,4)).T
    ia=np.argmin(c)
    iR,iL=np.flatnonzero(abs(c-.995)<1e-12)
    fig=plt.figure(figsize=(6.50,2.54))
    def box(x,y,w,h):
        return fig.add_axes([x/6.50,y/2.54,w/6.50,h/2.54])
    ax=box(.502,.417,2.43,1.864)
    cb=box(3.011,.417,.078,1.864)
    bx=box(3.427,.006,3.07,2.31)
    letter(ax,'a')
    letter(bx,'b',x=.106,y=1.009)
    # Orthographic grid field on the exact curved domain, no extrapolation.
    aa=np.linspace(brentq(lambda a:edge(a)-.9999999,a_min,1),1,482)
    lo=np.maximum(edge(aa),c_min)
    cc=lo[None,:]+(.9999999-lo)[None,:]*np.linspace(0,1,362)[:,None]
    aa=np.broadcast_to(aa,cc.shape)
    _,W=upper(aa,cc)
    levels=np.linspace(-1.25,1.25,51)
    fills=ax.contourf(aa,cc,W,levels=levels,cmap=hues,norm=norm,antialiased=False)
    # Prevent aliasing seams between adjacent filled contours in PDF viewers.
    fills.set_edgecolor('face')
    fills.set_linewidth(.34)
    for linelevels,style in [(np.arange(-1,-.01,.1),'dashed'),(np.arange(.1,1.26,.1),'solid')]:
        ax.contour(aa,cc,W,levels=linelevels,colors=BLACK,linewidths=.36,alpha=.58,linestyles=style)
    fig.colorbar(fills,cax=cb,ticks=[-1,-.5,0,.5,1])
    cb.tick_params(labelsize=8.55,length=1.7,pad=1.7)
    cb.text(.5,1.034,'$W_+$',ha='center',va='bottom',transform=cb.transAxes)
    ax.plot(aa[0],lo,color=BLACK,lw=.57)
    ax.set(xlim=(a_min,1),ylim=(c_min,1),xticks=[.90,.92,.94,.96,.98,1.],yticks=[.984,.988,.992,.996,1],xlabel=r'$\alpha$',ylabel='$c$')
    for a in (ax.xaxis,ax.yaxis):
        a.set_minor_locator(AutoMinorLocator(4))
    ax.tick_params(which='minor',length=1.5)
    ax.text(.910,.987,r'$M<2\sqrt{6}$',ha='center',fontsize=8.55)
    ax.text(.954,.99753,'$p_4<0$',ha='center',fontsize=9,color=BLACK,bbox=label_bg)
    ax.text(.970,.98828,'$p_4>0$',ha='center',fontsize=9,bbox=label_bg)
    ax.text(.8919,.99401,r'$0.995$',ha='left',fontsize=8.55)
    ax.plot([a_min,1],[.995,.995],color=BLACK,ls=(0,(4,2)),lw=.75)
    ax.plot(alpha,c,color=BLACK,lw=1.3)
    ax.annotate(r'$c_{\mathrm{cr}}$',xy=(alpha[ia],c[ia]),xytext=(.9415,.9909),fontsize=8.7,
                arrowprops=dict(arrowstyle='->',shrinkA=.4,shrinkB=3,lw=.6),bbox=label_bg)

    # Draw true (alpha,c,b+) coordinates, with W constant on each coloured
    # contour of the left panel and controlling hue on the wire surface.
    bx.set(xlim=(0,3.07),ylim=(0,2.31))
    bx.axis('off')
    def uv(a,c,b):
        x=(a-a_min)/(1-a_min)
        y=(c-c_min)/(1-c_min)
        return np.stack([1.200+1.790*x-.876*y,.411+.517*y+1.9243*b],axis=-1)
    def line(p,q,front=False):
        bx.plot(*np.array([uv(*p),uv(*q)]).T,color=BLACK if front else '#c7ccd0',lw=.48 if front else .36,zorder=0)
    def note(p,label,dx,dy,size=8.55):
        x,y=uv(*p)
        bx.text(x+dx,y+dy,label,ha='center',va='center',fontsize=size)
    for a in (a_min,.90,.925,.95,.975,1):
        line((a,c_min,0),(a,1,0),a==a_min)
        line((a,1,0),(a,1,.7),a==a_min)
        if a in [.90,.95,1]: note((a,c_min,0),f'{a:.2f}',-.044 if a==1 else 0,-.082)
    for ce in (.984,.988,.992,.996,1.):
        line((a_min,ce,0),(1,ce,0),ce==c_min)
        line((1,ce,0),(1,ce,.7))
        if ce in [.984,.992,1]: note((a_min,ce,0),str(int(1000*ce)),-.095,-.123 if ce==1 else -.078)
    for z in (0,.2,.4,.6,.7):
        line((a_min,1,z),(1,1,z))
        line((1,c_min,z),(1,1,z))
        if z<.7: note((a_min,1,z),f'{z:g}',-.102,0)
    note((.95,c_min,0),r'$\alpha$',0,-.221,9.8)
    note((a_min,.992,0),r'$10^3 c$',-.295,-.208,9)
    note((a_min,1,.322),r'$b_+$',-.229,0,9.4)
    # Darker mesh contrast on a white background.
    def wire(a,ce,b,w):
        xy=uv(a,ce,b)
        edges=np.stack([xy[:-1],xy[1:]],axis=1)
        colors=hues(norm((w[:-1]+w[1:])/2))
        colors[:,:3]*=.88
        bx.add_collection(LineCollection(edges,colors=colors,lw=.385,capstyle='round',zorder=1))
    for ce in np.linspace(.984,.99995,26):
        wire(*cut(ce))
    for a in np.linspace(.892,1,40):
        low=max(edge(a),c_min)
        ce=low+(.99995-low)*np.sin(np.linspace(0,np.pi/2,104))**2
        wire(a,ce,*upper(a,ce))
    aa=np.linspace(brentq(lambda x:edge(x)-.99995,.89,1),brentq(lambda x:edge(x)-c_min,.89,1),310)
    cc=edge(aa)
    wire(aa,cc,*upper(aa,cc))
    aa,cc,bb,_=cut(.995)
    bx.plot(*uv(aa,cc,bb).T,color=BLACK,lw=.85,ls=(0,(3.3,1.9)),zorder=3)
    bx.plot(*uv(alpha,c,b).T,color=BLACK,lw=1.25,zorder=4,path_effects=[pe.withStroke(foreground='white',linewidth=1.93)])
    for panel,xy in [(ax,np.stack([alpha,c],axis=1)),(bx,uv(alpha,c,b))]:
        for i in (iL,iR):
            panel.plot(*xy[i],'s',mfc='#ffed6e',mec=BLACK,ms=4.35,mew=.74,zorder=6)
        panel.plot(*xy[ia],'D',mfc=RED,mec=BLACK,ms=4.25,mew=.6,zorder=6)
        for i in (0,-1):
            panel.plot(*xy[i],'o',mfc='white',mec=BLACK,ms=3.55,mew=.8,zorder=6,clip_on=False)
    save(fig,'locus')


if __name__=='__main__':
    locus()

"""Cusp surface and the middle solution on the quintic control plane."""
from ndstyle import plt, np, DATA, save, letter, BLACK
from numpy.polynomial import chebyshev as ch
from scipy.optimize import root
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.collections import PolyCollection
from matplotlib import patheffects as pe
from matplotlib.cm import ScalarMappable

CM = LinearSegmentedColormap.from_list('amplitude', [
    '#241759','#214091','#185DA9','#137BA7','#0F979E',
    '#47AE8B','#8EBE60','#D8C84C','#FFE371'],N=256)
norm=Normalize(5,12)
def amp(u):
    return 2*np.sqrt(10*u)

def read():
    u,k,f=np.loadtxt(DATA/'ctrl_samples.csv',delimiter=',',skiprows=1).T
    c=np.linalg.solve(ch.chebvander2d(u/1.75-1,k/.03-1,[16,8]),f).reshape(17,9)
    def fun(u,k):
        x,y=np.broadcast_arrays(u/1.75-1,k/.03-1)
        return ch.chebval2d(x,y,c)
    dc=ch.chebder(c)/1.75
    ddc=ch.chebder(dc)/1.75
    def der(u,k,order=1):
        x,y=np.broadcast_arrays(u/1.75-1,k/.03-1)
        return ch.chebval2d(x,y,dc if order==1 else ddc)
    # Locate the cusp and the lower fold at the reference saving rate.
    def d0(u,k):
        return der(u,k),der(u,k,2)
    uc,kc=root(lambda z:d0(*z),[1.94,.049],tol=1.e-13).x
    uf,kf=root(lambda z:(der(*z),fun(*z)-6),[2.54,.016],tol=1.e-13).x
    def solve(k,level):
        coef=ch.chebval(k/.03-1,c.T)
        coef[0]-=level
        return 1.75*(1+np.array([r.real for r in ch.chebroots(coef)
                       if abs(r.imag)<1.e-5 and abs(r.real)<1]))
    def fold(k):
        # Locate the inflection first, then bracket a fold on either side.
        lo=np.zeros_like(k)
        hi=lo+3.5
        for j in range(45):
            x=(lo+hi)/2
            ok=der(x,k,2)>0
            hi=np.where(ok,x,hi)
            lo=np.where(ok,lo,x)
        lo=np.stack([k*0,x])
        hi=np.stack([x,k*0+3.5])
        for j in range(45):
            u=(lo+hi)/2
            ok=der(u,k)*np.array([[-1],[1]])>0
            hi=np.where(ok,u,hi)
            lo=np.where(ok,lo,u)
        return u
    return fun,solve,fold,(uc,kc,uf,kf)

def sheet(ax,F,solve,fold,events):
    uc,kc,uf,kf=events
    ax.set(xlim=(0,3.53),ylim=(0,2.93))
    ax.set_axis_off()
    def xy(f,k,a):
        x=1.26+2.11*(f-5)/2.5-.87*k/.06
        y=.458+.733*k/.06+1.467*(a-5)/7
        return np.stack(np.broadcast_arrays(x,y),axis=-1)
    def pt(u,k): return xy(F(u,k),k,amp(u))
    def guide(l,r,col='#B8C4CD',lw=.36,ls='-',z=0):
        ax.plot(*np.stack([xy(*l),xy(*r)]).T,c=col,lw=lw,ls=ls,zorder=z)
    def text(lab,f,k,a,dx,dy,sz=8.4,**kw):
        x,y=xy(f,k,a)
        ax.text(x+dx,y+dy,lab,fontsize=sz,ha='center',va='center',**kw)
    for f in np.arange(5,7.6,.5):
        guide((f,0,5),(f,.06,5))
        guide((f,.06,5),(f,.06,12))
        text('%g'%f,f,0,5,.035,-.097)
    for k in [0,.02,.04,.06]:
        guide((5,k,5),(7.5,k,5))
        guide((7.5,k,5),(7.5,k,12))
        text('%g'%k,5,k,5,-.107,-.132)
    for a in np.arange(5,12.01,1):
        guide((7.5,0,a),(7.5,.06,a))
        guide((5,.06,a),(7.5,.06,a))
        text('%g'%a,5,.06,a,-.09,0)
    for (l,r) in [((5,0,5),(7.5,0,5)),((5,.06,5),(5,.06,12)),((5,0,5),(5,.06,5))]:
        guide(l,r,BLACK,.61)
    text(r'$10^3 A_1$',5,.06,8.5,-.26,0,9.6,rotation=90)
    text(r'$L_{\rm c}(a)$',6.25,0,5,0,-.25,9.6)
    text(r'$\kappa$',5,.031,5,-.21,-.335,10)
    # The graph is clipped to the level interval [5,7.5] inside 0 < u <= 3.5.
    nk=37
    kk=np.linspace(.06,0,nk)
    u0=np.array([solve(k,5)[0] for k in kk])
    u1=np.array([np.r_[solve(k,7.5),3.5][0] for k in kk])
    uu=np.linspace(u0,u1,110)
    pos=pt(uu,kk)
    quads=np.stack([pos[:-1,:-1],pos[:-1,1:],pos[1:,1:],pos[1:,:-1]],axis=2)
    col=CM(norm(amp((uu[:-1,:-1]+uu[1:,1:])*.5)))
    polys=PolyCollection(quads.transpose(1,0,2,3).reshape(-1,4,2),
        facecolors=col.transpose(1,0,2).reshape(-1,4),edgecolors='face',lw=.34,zorder=2)
    ax.add_collection(polys)
    for i in range(nk):
        ax.plot(*pos[:,i].T,c='#182135',alpha=.56,lw=.34,zorder=3)
    for u in np.linspace(.67,3.5,32):
        use=(F(u,kk)>=5)&(F(u,kk)<=7.5)
        ax.plot(*pt(u,kk[use]).T,c='#182135',alpha=.40,lw=.34,zorder=3)
    def overlay(pts,color,lw=1.15,ls='-',halo='white'):
        ax.plot(*pts.T,c=color,lw=lw,ls=ls,zorder=5,
                path_effects=[pe.withStroke(linewidth=lw+1.0,foreground=halo)])
    ks=np.linspace(0,kc,230)
    uv=fold(ks)
    overlay(pt(uv[0],ks),BLACK)
    overlay(pt(uv[1],ks),BLACK)
    u1,u2,u3=solve(0,6)
    for a,b in [(solve(.06,6)[0],u1),(u2,u3)]:
        u=np.linspace(a,b,150)
        lo=u*0
        hi=lo+.06
        for j in range(40):
            k=(lo+hi)/2
            good=F(u,k)>6
            hi=np.where(good,k,hi)
            lo=np.where(good,lo,k)
        overlay(pt(u,k),'white',lw=1.32,ls=(0,(3.25,1.25)),halo='#342C48')
    ax.plot(*pt(np.array([u1,u2,u3]),0).T,'o',ms=3.25,mfc='white',mec=BLACK,mew=.7,zorder=6)
    ax.plot(*pt(uc,kc),'D',ms=4.4,mfc=BLACK,mec='white',mew=.66,zorder=6)
    ax.plot(*pt(uf,kf),'o',ms=5,mfc='#D02031',mec='white',mew=.72,zorder=6)

def projection(ax,F,solve,fold,events):
    uc,kc,uf,kf=events
    k=kc*(1-np.linspace(1,0,361)**2)
    v=fold(k)
    u=np.linspace(v[0],v[1],180)
    y=F(u,k)
    f=F(uc,kc)
    ax.pcolormesh(np.broadcast_to(k,u.shape),y,amp(u),norm=norm,cmap=CM,
                  shading='gouraud',rasterized=True)
    ax.plot(k,y[0],c=BLACK,lw=1.15)
    ax.plot(k,y[-1],c=BLACK,lw=1.15)
    ax.axhline(6,ls='--',lw=.9,c=BLACK)
    bound=F(fold(np.array([.03])).ravel(),.03)
    ax.plot([.03,.03],bound,color='white',lw=1.0,
            path_effects=[pe.withStroke(linewidth=2.15,foreground=BLACK)])
    ax.plot([.03,.03],bound,'o',mew=.7,ms=3.65,mfc='white',mec=BLACK)
    ax.plot(kc,f,'D',ms=4.5,mfc=BLACK,mec='white',mew=.6,zorder=5)
    ax.plot(kf,6,'o',ms=5.6,mfc='#D02031',mec='white',mew=.75,zorder=5)
    ax.set(xlim=(0,.06),ylim=(5.1,7.45),xlabel=r'$\kappa$',ylabel=r'$L_{\rm c}(a)$',
           xticks=[0,.01,.02,.03,.04,.05,.06],yticks=[5.5,6,6.5,7])
    ax.text(.036,5.83,r'$a=a_0$',fontsize=9)
    ax.text(.006,6.88,'1',fontsize=11)
    ax.text(.009,6.17,'3',fontsize=11,bbox=dict(fc='white',ec='none',pad=.28))
    ax.text(.043,6.42,'1',fontsize=11)
    for p,q,t,col in [(kf,6,r'$\kappa_{\rm f}$','#CF2535'),(kc,f,r'$\kappa_{\rm c}$',BLACK)]:
        ax.annotate(t,xy=(p,q),xytext=(p+.008,q-.39) if p==kf else (p-.013,q+.14),
                    ha='center',va='center',fontsize=10,color=col,
                    arrowprops=dict(arrowstyle='->',color=col,shrinkB=3.5,shrinkA=.8,lw=.75))

def control():
    fig=plt.figure(figsize=(6.5,2.94))
    def box(x,y,w,h):
        return fig.add_axes([x/6.50,y/2.94,w/6.50,h/2.94])
    a=box(0,0,3.53,2.93)
    b=box(3.96,.458,2.025,2.2)
    cb=box(6.088,.458,.112,2.2)
    args=read()
    sheet(a,*args)
    projection(b,*args)
    letter(a,'a',x=.11,y=.922)
    letter(b,'b',y=1.02)
    bar=fig.colorbar(ScalarMappable(norm=norm,cmap=CM),cax=cb,ticks=np.arange(5,12.1,1))
    cb.tick_params(labelsize=8.4,pad=2)
    cb.set_title(r'$10^3A_1$',pad=5,fontsize=8.4)
    save(fig,'ctrl_response')

if __name__=='__main__':
    control()

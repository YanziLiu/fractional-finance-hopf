"""Periodic Weyl branches in the (x,z+cx) projection and phase sections."""
from ndstyle import np,plt,save,DATA,BLACK,letter
from matplotlib import patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import AutoMinorLocator

BLUE,RED,TEAL='#1658B5','#CF2535','#007568'
cols=BLUE,RED,TEAL
branch_styles=('-', (0,(4,2.4)), (0,(5.2,2.1,1,2.1)))
B=.4774861840746389807
C=.995
def load_family():
    with np.load(DATA/'hopf_family.npz') as d:
        phi=d['phi']
        u,L,A1,omega,mx,err=d['stats'].T
        x,D,z=d['field'].transpose(1,0,2)
    # Three section levels and extrema come from the high-precision corrector.
    roots=np.where(abs(L)<1.e-10)[0]
    folds=np.where(np.diff(np.sign(np.diff(L)))!=0)[0]+1
    return phi,u,L,x*1.e3,(z+C*x)*1.e4,1.e4*D,roots,folds
def arrow(ax,xx,yy,j,color,step=4,ms=8,width=.9):
    ax.annotate('',(xx[j+step],yy[j+step]),(xx[j-step],yy[j-step]),
        arrowprops=dict(arrowstyle='-|>',fc=color,ec=color,lw=width,shrinkA=0,shrinkB=0,
        mutation_scale=ms),zorder=20)

def hopf_family():
    phi,u,L,X,V,D,ix,(p1,p2)=load_family()
    fig=plt.figure(figsize=(6.5,2.46))
    ax=fig.add_axes([0,0,4.31/6.5,1])
    ax.set(xlim=(0,4.31),ylim=(0,2.46))
    ax.set_axis_off()
    def proj(l,x,v):
        return np.broadcast_arrays(.82+2.89*(l+13)/15.2+v*.049,
                                   1.300+.062*x+.021*v)
    def guide(a,b,col='#b9c5d1',lw=.38,ls='-',z=0):
        ax.plot(*proj(*np.array([a,b]).T),color=col,lw=lw,ls=ls,zorder=z)
    def mark(a,label,dx=0,dy=0,fs=8.6,**kwargs):
        h,v=proj(*a)
        ax.text(h+dx,v+dy,label,ha='center',va='center',fontsize=fs,**kwargs)
    for x in (-12,0,12):
        guide([-13,x,10],[2.2,x,10])
        guide([-13,x,-10],[-13,x,10])
        mark((-13,x,-10),str(x).replace('-','−'),dx=-.108)
    for v in [-10,0,10]:
        guide([-13,-12,v],[2.2,-12,v])
        guide([-13,-12,v],[-13,12,v])
        mark((2.2,-12,v),str(v).replace('-','−'),.065,-.082)
    for l in (-12,-8,-4,0):
        guide([l,-12,-10],[l,-12,10])
        guide([l,-12,10],[l,12,10])
        mark((l,-12,-10),str(l).replace('-','−'),0,-.092)
    for a in ([2.2,-12,-10],[-13,12,-10]):
        guide([-13,-12,-10],a,BLACK,.62)
    guide([2.2,-12,-10],[2.2,-12,10],BLACK,.62)
    mark((-13,0,-10),r'$10^3 x$',-.242,0,9.7,rotation=90)
    mark((-5.4,-12,-10),r'$10^{10}(a_0-a)$',0,-.226,9.5)
    mark((2.2,-12,0),r'$10^4(z+cx)$',.085,-.24,9.0,rotation=23.2)
    guide([-13,0,0],[2.2,0,0],'#313842',.68,(0,(4,2)),1)
    for j,(lo,hi,n) in enumerate(((0,p1,33),(p1,p2,20),(p2,len(L)-1,19))):
        ids=np.arange(lo,hi+1)
        pick=np.argmin(abs(L[ids,None]-np.linspace(L[lo],L[hi],n)),axis=0)+lo
        for i in np.unique(pick):
            ax.plot(*proj(L[i],X[i],V[i]),color=cols[j],lw=.39,alpha=.81)
        for k in range(0,360,24):
            ax.plot(*proj(L[ids],X[ids,k],V[ids,k]),color=cols[j],lw=.34,alpha=.63)
    for i,co,ls in zip(ix,cols,branch_styles):
        section=proj(0,X[i],V[i])
        ax.plot(*section,c='white',lw=1.75,zorder=4)
        ax.plot(*section,c=co,lw=1.12,ls=ls,zorder=5)
    ax.plot(*proj(L[0],0,0),'o',c=BLACK,ms=3.4,zorder=5)
    ax.annotate('Hopf point',xy=proj(L[0],0,0),xytext=(1.28,1.787),fontsize=9.1,ha='center',
                arrowprops=dict(arrowstyle='->',lw=.7,color=BLACK,shrinkB=3))
    ax.annotate(r'$a=a_0$',xy=proj(0,X[ix[-1],336],V[ix[-1],336]),xytext=(2.57,2.137),fontsize=9.2,ha='center',zorder=7,
                arrowprops=dict(arrowstyle='->',lw=.64,color=BLACK,shrinkB=1.4))
    ax2=fig.add_axes([.732,.187,.253,.672])
    ax2.set(xlim=(-13,13),ylim=(-10.9,10.9),xticks=[-10,0,10],yticks=[-10,-5,0,5,10],
        xlabel=r'$10^3x$',ylabel=r'$10^4(z+cx)$')
    letter(ax,'a',x=.33/4.31,y=.898)
    letter(ax2,'b',y=(.898-.187)/.672)
    ax2.text(.5,1.06,r'$a=a_0$',fontsize=10,ha='center',transform=ax2.transAxes)
    for i,co,k,ls in zip(ix,cols,[112,54,147],branch_styles):
        ax2.plot(X[i],V[i],lw=1.12,c=co,ls=ls)
        arrow(ax2,X[i],V[i],k,co,7,8)
        arrow(ax2,X[i],V[i],k+180,co,7,8)
    ax2.plot(0,0,'o',ms=2.25,c=BLACK)
    ax2.text(1,.05,r'$E_0$',va='center',size=8.6)
    save(fig,'hopf_family')

def wedge():
    phi,u,L,X,V,D,ix,(p1,p2)=load_family()
    fig=plt.figure(figsize=(6.5,2.73))
    a,b,c=[fig.add_axes([left,.171,width,.711]) for left,width in
           [(0.068,.267),(.378,.235),(.708,.235)]]
    for ax,t in zip((a,b,c),'abc'):
        letter(ax,t,y=1.036)
        ax.set(ylim=(.55,3.5),yticks=[1,1.5,2,2.5,3,3.5])
        ax.tick_params(which='minor',length=1.5)
        ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    a.set(ylabel=r'$u=q/h$',xlim=(-2.22,2.22),xticks=[-2,-1,0,1,2],
          xlabel=r'$L=10^{10}(p-p_*)$')
    a.axvspan(-.7,.7,color='#f0f1f5',lw=0)
    a.axvline(0,lw=.7,ls=(0,(4,2)),color=BLACK)
    approx=L[0]+2.0942126685649724*(u**3-6*u**2+11*u)
    a.plot(approx,u,c='#696969',ls=(0,(4,2)),lw=.84)
    for lo,hi,col in zip([0,p1,p2],[p1,p2,len(L)-1],cols):
        a.plot(L[lo:hi+1],u[lo:hi+1],c=col,lw=1.33)
    for i,lab,ds in ((p1,'max',(17,-13)),(p2,'min',(-7,-20))):
        a.plot(L[i],u[i],'D',mec=BLACK,mfc='white',ms=3.65)
        a.annotate(r'$L_{\rm '+lab+'}$',xy=(L[i],u[i]),xytext=ds,
            textcoords='offset points',ha='center',fontsize=8.6,
            arrowprops=dict(arrowstyle='-',lw=.51,color=BLACK,shrinkB=2.2,shrinkA=1.3))
    for i,col,m in zip(ix,cols,'os^'):
        a.plot(L[i],u[i],marker=m,ms=4.2,mew=.44,mec='white',mfc=col,zorder=5)
    a.text(.49,1.051,r'$a=a_0$',ha='center',transform=a.transAxes,fontsize=8.6)
    t=phi/np.pi
    bi=LinearSegmentedColormap.from_list('rates',[
        '#1C3288','#1965B5','#43ACD0','#BAE0E7','#FAFCF6','#FFE8A5','#F79448','#DA372C','#90193F'])
    mono=LinearSegmentedColormap.from_list('demand',[
        '#FBFCEB','#D1F1DF','#83D8C6','#35B0AF','#1286A0','#1761A4','#24397E'])
    for ax,Z,cm,lim,ttl,ticks in (
         (b,X,bi,(-12,12),r'$10^3x$',[-12,-6,0,6,12]),
         (c,D,mono,(0,3),r'$10^4D$',[0,1,2,3])):
        ax.set(xlim=(0,2),xticks=[0,.5,1,1.5,2],xticklabels=['0','0.5','1','1.5','2'],
            xlabel=r'$\varphi/\pi$')
        ax.set_yticklabels([])
        ax.text(.55,1.052,ttl,ha='center',transform=ax.transAxes,fontsize=8.9)
        levels=np.linspace(*lim,49)
        cf=ax.contourf(t,u,Z,levels=levels,cmap=cm)
        cf.set_edgecolor('face');cf.set_linewidth(.34)
        contour_styles=['dotted' if z<0 else 'solid' for z in levels[::3]]
        ax.contour(t,u,Z,levels=levels[::3],colors='#13212F',linewidths=.44,linestyles=contour_styles,alpha=.68)
        for j,i in enumerate(ix):
            path=ax.axhline(u[i],color=BLACK,lw=.64,ls=(0,(3,2)))
            path.set_path_effects([pe.withStroke(linewidth=1.3,foreground='white')])
        pos=ax.get_position()
        cb=fig.colorbar(cf,cax=fig.add_axes([pos.x1+.009,pos.y0,.011,pos.height]),ticks=ticks)
        cb.ax.tick_params(labelsize=8.6,pad=1.5,length=1.6)
    save(fig,'wedge')


def profiles():
    phi,u,L,X,V,D,ix,_=load_family()
    fig=plt.figure(figsize=(6.5,2.83))
    a=fig.add_axes([0,0,3.49/6.5,1])
    a.set(xlim=(0,3.49),ylim=(0,2.83))
    a.set_axis_off()
    letter(a,'a',x=.114,y=.9366)
    def proj(x,v,d):
        return np.broadcast_arrays(1.865+.086*x+.043*v,.704+.024*v+.550*d)
    def g(p,q,co='#bdc6d1',lw=.39):
        a.plot(*proj(*np.asarray([p,q]).T),color=co,lw=lw,zorder=0)
    def label(p,s,dx=0,dy=0,sz=8.6,**kw):
        x,y=proj(*p)
        a.text(x+dx,y+dy,s,fontsize=sz,ha='center',va='center',**kw)
    for x in (-12,-6,0,6,12):
        g([x,-10,0],[x,10,0])
        g([x,10,0],[x,10,3])
        label([x,-10,0],str(x).replace('-','−'),dy=-.082)
    for v in (-10,0,10):
        g([-12,v,0],[12,v,0]);g([-12,v,0],[-12,v,3])
        if v==-10: continue
        label([12,v,0],str(v).replace('-','−'),dx=.072,dy=-.071)
    for d in (0,1,2,3):
        g([-12,-10,d],[-12,10,d]);g([-12,10,d],[12,10,d])
        label([-12,-10,d],str(d),dx=-.088)
    g([-12,-10,0],[-12,-10,3],BLACK,.63)
    g([-12,-10,0],[12,-10,0],BLACK,.63)
    g([12,-10,0],[12,10,0],BLACK,.63)
    label([-12,-10,1.5],r'$10^4D$',dx=-.254,sz=9.45,rotation=90)
    label([0,-10,0],r'$10^3x$',dy=-.243,sz=9.5)
    label([12,0,0],r'$10^4(z+cx)$',dx=.074,dy=-.247,sz=9.2,rotation=29.17)
    # Investment deficit against its instantaneous equilibrium value.
    b=fig.add_axes([.614,.164,.368,.753])
    letter(b,'b',y=1.026)
    b.set(xlim=(-.12,2.95),ylim=(-.12,2.95),xticks=[0,.5,1,1.5,2,2.5],
          yticks=[0,.5,1,1.5,2,2.5],ylabel=r'$10^4D$',xlabel=r'$10^4x^2/b$')
    b.plot([0,2.95],[0,2.95],c='#60656a',ls=':',lw=.9)

    for j in range(2,-1,-1):
        i=ix[j];col=cols[j]
        x,v,d=X[i],V[i],D[i]
        xf,yf=proj(x,v,0)
        a.plot(xf,yf,color=col,lw=.51,alpha=.47,ls=(0,(2.6,1.6)))
        xa,ya=proj(x,v,d)
        a.plot(xa,ya,c=col,lw=1.18,ls=branch_styles[j],zorder=6,
            path_effects=[pe.withStroke(foreground='white',linewidth=1.82)])
        for k in (52,229):
            arrow(a,xa,ya,k,col,4,7.8,.7)
        rel=.01*x*x/B
        b.plot(rel[:181],d[:181],lw=1.19,c=col,ls=branch_styles[j])
        for k in (53,140):
            arrow(b,rel,d,k,col,step=4,ms=7.9)
        b.plot(rel[0],d[0],marker='os^'[j],c=col,mec='white',mew=.51,ms=4.1,zorder=10)
    from matplotlib.lines import Line2D
    handles=[Line2D([0],[0],color=co,lw=1.1,marker=m,mec='white',mew=.35,ls=ls,label=name)
             for co,m,ls,name in zip(cols,'os^',branch_styles,['Inner','Middle','Outer'])]
    b.legend(handles=handles,loc='upper left',borderpad=.12,handlelength=2.55,fontsize=8.6)
    b.text(2.12,.585,r'$D=x^2/b$',fontsize=8.6,ha='left')
    b.plot([1.65,2.06],[.68,.68],c='#60656a',ls=':',lw=.9)
    save(fig,'profiles')
if __name__=='__main__':
    hopf_family()
    wedge()
    profiles()

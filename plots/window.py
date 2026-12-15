"""Three views of the same numerical response sheet. The mesh retains the
original 24 x 72 sample nodes and is projected orthographically as vector paths.
"""
from ndstyle import np,plt,DATA,letter,BLACK,RED,BLUE,save
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import LineCollection
from matplotlib.ticker import AutoMinorLocator

def read(name):
    return np.loadtxt(DATA/('window_'+name+'.csv'),skiprows=1,delimiter=',')

def response(ax,folds,section):
    # Axis lengths and projected directions in inches at final size. Keep
    # linear coordinates throughout so that the section and folds use the
    # same projection as every point of the original surface.
    mesh = read('surface')
    mesh = mesh.reshape(len(np.unique(mesh[:,0])),-1,mesh.shape[-1])
    ax.set(xlim=(0,2.49),ylim=(0,2.04))
    ax.set_axis_off()
    def xy(x,b,z):
        sx=x/3.33
        sy=(b-267.3)/2.7
        sz=(z+1)/13
        return np.stack((1.015+sx*1.33-.665*sy, .393+.445*sy+1.145*sz),axis=-1)
    def line(p,q,edge=False):
        ax.plot(*np.array([xy(*p),xy(*q)]).T,lw=.47 if edge else .36,zorder=0,
                color=BLACK if edge else '#c7c7c7')
    def text(p,s,dx=0,dy=0,**kwargs):
        x,y=xy(*p)
        ax.text(x+dx,y+dy,s,fontsize=kwargs.pop('size',8.55),ha=kwargs.pop('ha','center'),
                va=kwargs.pop('va','center'),**kwargs)
    for x in [0,1,2,3,3.33]:
        line([x,267.3,-1],[x,270,-1],x==0)
        line([x,270,-1],[x,270,12],x==0)
        if x<3.3:
            text([x,267.3,-1],str(x),.013,-.075)
    for b in [267.3,268,269,270]:
        line([0,b,-1],[3.33,b,-1],b==267.3)
        line([3.33,b,-1],[3.33,b,12])
        if b>267.3:
            text([0,b,-1],str(b),-.017,-.065,ha='right')
    for z in [0,4,8,12]:
        line([0,270,z],[3.33,270,z])
        line([3.33,267.3,z],[3.33,270,z])
        text([0,270,z],str(z),-.049,0,ha='right')
    text([0,270,5.5],r'$10^6(a_H-a)$',-.249,0,size=9.,rotation=90)
    text([1.67,267.3,-1],r'$10^4q$',.03,-.24,size=9)
    text([0,268.5,-1],r'$10^3b$',-.256,-.189,size=9)

    p=xy(1e4*mesh[:,:,2],1e3*mesh[:,:,0],mesh[:,:,-1])
    colors=LinearSegmentedColormap.from_list('mesh',
        ['#3637AF','#1563D5','#008EC0','#009E9B','#77B95C','#F2CB33','#EF8B14'])
    z=mesh[:,:,-1]
    for P,H in [(p,z),(p.transpose(1,0,2),z.T)]:
        edges=np.stack([P[:,1:,:],P[:,:-1,:]],axis=2).reshape(-1,2,2)
        level=(.5*(H[:,1:]+H[:,:-1])).ravel()
        ax.add_collection(LineCollection(edges,colors=colors((level+1)/13),
                                        linewidths=.35,capstyle='round'))
    for d,color,lw,ls in [(folds[folds[:,0]>=mesh[0,0,0]],RED,1.1,'-'),(section,BLACK,1.05,(0,(4,2.4)))]:
        points=xy(1e4*d[:,2],1e3*d[:,0],d[:,8])
        ax.plot(*points.T,color='white',lw=lw+.65,zorder=3)
        ax.plot(*points.T,color=color,lw=lw,ls=ls,zorder=4)

def window():
    fig=plt.figure(figsize=(6.50,2.36))
    def box(x,y,w,h):
        return fig.add_axes([x/6.50,y/2.36,w/6.50,h/2.36])
    a=box(0,.055,2.49,2.04)
    b=box(2.81,.448,1.55,1.59)
    c=box(4.853,.448,1.55,1.59)
    letter(a,'a',x=.141,y=.9955)
    for ax,name in zip([b,c],'bc'):
        letter(ax,name)
        ax.set(ylim=(0,11),yticks=[0,2,4,6,8,10],ylabel=r'$10^6(a_H-a)$')
        ax.xaxis.set_minor_locator(AutoMinorLocator(4))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(which='minor',length=1.5)
    folds=read('folds')
    section=read('slice')
    roots=read('roots')
    roots=roots[roots[:,0]==17]
    cost=section[0,0]
    response(a,folds,section)
    x,y=folds[:,0]*1e3,folds[:,-1]
    b.fill(x,y,color='#f1f1f1',lw=0)
    b.plot(x,y,c=RED,lw=1.0)
    b.axvline(1e3*cost,ymax=.823,color=BLACK,lw=.85,ls=(0,(5,2.4)))
    b.text(1e3*cost,9.82,r'$b=0.2678$',ha='center',va='center',fontsize=8.55)
    b.plot(1e3*cost,4,'o',ms=3.85,mew=.42,mec='white',mfc=BLACK)
    markers=read('map_markers')
    for b0 in np.unique(markers[:,0]):
        mm=markers[markers[:,0]==b0]
        b.text(1e3*b0,mm[0,-1],str(len(mm)),ha='center',va='center',fontsize=10)
    b.set(xlim=(266.8,270.06),xticks=[267,268,269,270],xlabel=r'$10^3b$')
    c.axhline(4,ls=(0,(4,2)),lw=.75,c=BLACK)
    c.plot(section[:,2]*1e4,section[:,-2],color=BLACK,lw=1.1,label='Fourier')
    c.plot(section[:,2]*1e4,section[:,-1],color=BLUE,lw=.98,ls=(0,(4,2.5)),label='Taylor')
    c.plot(roots[:,3]*1e4,roots[:,-1],'o',ms=4.0,mew=.4,mec='white',color=RED,zorder=5)
    c.set(xlim=(0,3.06),xticks=[0,1,2,3],xlabel=r'$10^4q$')
    c.legend(bbox_to_anchor=(.961,1),loc='upper right',handlelength=1.24,handletextpad=.4,
             fontsize=8.55,frameon=False,borderaxespad=.26)
    save(fig,'window')

if __name__=='__main__':
    window()

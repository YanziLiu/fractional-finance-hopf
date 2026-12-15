"""Time series and phase projections with a finite lower terminal."""
from ndstyle import plt,np,DATA,save,BLUE,RED
def initial():
    M=np.loadtxt(DATA/'initial_caputo.csv',skiprows=1,delimiter=',')
    t=M[:,0]; x,y,z=M[:,1:].reshape(-1,5,3).transpose(2,0,1)
    fig,ax=plt.subplots(2,3,figsize=(6.4,3.55))
    fig.subplots_adjust(left=.085,right=.98,bottom=.128,top=.925,hspace=.55,wspace=.30)
    blue,red=BLUE,RED
    for j,k in enumerate((1,2,4)):
        p,q=ax[:,j]
        p.plot(t,x[:,k],lw=.375,c=blue)
        p.plot(t[t>=4500],x[t>=4500,k],lw=.80,c=red)
        p.axvline(4500,c='black',lw=.6,ls=':')
        p.set(xlim=(0,5000),ylim=(-.135,.135),xticks=[0,1250,2500,3750,5000],yticks=[-.1,0,.1],xlabel='$t$')
        p.text(.5,1.05,r'$x(0)=%.4f$'%x[0,k],ha='center',va='bottom',transform=p.transAxes)
        xx=np.linspace(-.15,.15,600)
        q.plot(xx,4*xx**2,c='black',ls='--',lw=.63,zorder=1)
        q.plot(x[:,k],4-y[:,k],lw=.35,c=blue,zorder=2)
        q.plot(x[t>=4500,k],4-y[t>=4500,k],lw=.88,c=red,zorder=3)
        tail=np.where(t>=4500)[0]
        jmax=tail[x[tail,k].argmax()]
        if j>0: q.plot(x[jmax,k],4-y[jmax,k],marker='s',ms=2.9,mfc='white',mec='black',mew=.65,zorder=5)
        q.plot(x[0,k],0,'o',ms=2.7,mec='black',mfc='white',mew=.6,zorder=4)
        mx=[.055,.097,.140][j];my=[.008,.025,.045][j]
        q.set(xlim=(-mx,mx),ylim=(-.04*my,my),xlabel='$x$')
        if j==0:
            q.set_xticks([-.04,0,.04])
            q.set_yticks([0,.002,.004,.006,.008])
            p.set_ylabel('$x$');q.set_ylabel('$1/b-y$')
            ia=q.inset_axes([.325,.64,.35,.32])
            ia.plot(1000*x[t>=4500,k],1e5*(4-y[t>=4500,k]),lw=.80,c=red)
            ia.plot(1000*x[jmax,k],1e5*(4-y[jmax,k]),marker='s',ms=2.75,mfc='white',mec='black',mew=.62)
            ia.set(xlim=(-3.25,3.25),ylim=(-.1,3.3),xticks=[-3,0,3],yticks=[0,3])
            ia.tick_params(labelsize=8.5,pad=.65,length=1.4,width=.4)
            ia.grid(False)
            for line in ia.spines.values(): line.set_linewidth(.42)
        for axis,letter in zip((p,q),('abc'[j],'def'[j])):
            axis.text(0,1.048,f'({letter})',ha='left',va='bottom',fontsize=9,fontweight='bold',transform=axis.transAxes)
    save(fig,'initial')

if __name__=='__main__':
    initial()

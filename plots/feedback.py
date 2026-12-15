"""Hysteresis loops and actuation for two saving rates, projected Weyl histories."""
import csv
from ndstyle import np,plt,DATA,save,letter,BLACK
from family import arrow,cols,C,branch_styles
from matplotlib.ticker import AutoMinorLocator
def level_sets():
    with open(DATA/'gain_profiles.csv') as fp:
        rows=list(csv.DictReader(fp))
    alpha=.986280832922673400621408
    H=1j**alpha
    rho=np.sqrt(1-C**2*H.imag**2)-C*H.real
    v=10*rho*H/(1+10*rho*H)
    coeff=-6*209421.26685649724*1.e-5/(10*abs(v)**4*(v.real+C*H.imag/(rho+C*H.real)*v.imag))
    phi=np.linspace(0,2*np.pi,721)
    def signal(rows,name):
        return sum((2 if n else 1)*(complex(float(r['real']),float(r['imag']))*np.exp(1j*n*phi)).real
            for r in rows if r['component']==name for n in [int(r['n'])])
    def panel(k,hi):
        cases=[r for r in rows if (float(r['level'])>6.1)==hi and float(r['kappa'])==k]
        for idx in sorted({r['root'] for r in cases},reverse=True):
            coeffs=[r for r in cases if r['root']==idx]
            x,w,d=map(lambda n:signal(coeffs,n),('x','w','y_minus_1_over_b'))
            feed=k*coeff*(x-w)**5
            yield int(idx)-1,1.e3*x,1.e3*(x-w),-1.e4*d,1.e13*feed
    return [list(panel(*pars)) for pars in ((.03,False),(.03,True),(.06,True))]
def controlportraits():
    fig,ax=plt.subplots(2,3,figsize=(6.5,3.77))
    fig.subplots_adjust(left=.087,right=.985,bottom=.119,top=.93,hspace=.591,wspace=.236)
    data=level_sets()
    for j,runs in enumerate(data):
        a,b=ax[:,j]
        letter(a,'abc'[j],y=1.04)
        letter(b,'def'[j],y=1.036)
        a.text(.57,1.056,(r'$\kappa=0.03,\ a=a_0$',r'$\kappa=0.03,\ L_{\rm c}=6.64$',r'$\kappa=0.06,\ L_{\rm c}=6.64$')[j],ha='center',transform=a.transAxes,fontsize=8.6)
        for z in a,b:
            z.axhline(0,lw=.5,ls=(0,(3,2)),c='#abb1b5')
            z.axvline(0,lw=.5,ls=(0,(3,2)),c='#abb1b5')
            z.xaxis.set_minor_locator(AutoMinorLocator(5))
            z.tick_params(which='minor',length=1.35)
            z.set(xlim=(-11.4,11.4),xticks=[-10,-5,0,5,10])
        a.set(ylim=(-.12,2.36),yticks=[0,1,2],xlim=(-7,7),xticks=[-6,-3,0,3,6],xlabel=r'$10^3(x-w)$')
        m=[.49,6.4,1.58][j]
        r=[.2,3,.75][j]
        b.set(xlabel=r'$10^3x$',ylim=(-m,m),yticks=np.arange(-2,3)*r)
        if not j:
            a.set_ylabel(r'$10^4 D$')
            b.set_ylabel(r'$10^{13}U_{\rm f}$')
        for i,x,v,d,f in runs:
            col=cols[i]
            a.plot(v,d,c=col,lw=.98,ls=branch_styles[i])
            b.plot(x,f,c=col,lw=.98,ls=branch_styles[i])
            for k in (273,633):
                arrow(a,v,d,k,col,7,7.5,.7)
            for k in (237,597):
                arrow(b,x,f,k,col,8,7.4,.7)
    save(fig,'feedback')
if __name__=='__main__':
    controlportraits()

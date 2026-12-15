"""Numerical Schur calculation on the Weyl branch and the limiting root diagram.
Run after profiles.py. The finite-fold bounds use proof/fold separately.
"""
import profiles as pf
from profiles import mp, solve, symbol, h, alpha, b, c, data, np
import csv

def background(u,N):
    p,s,Y,R,_=solve(u,N)
    q=h*u
    modes=list(Y)
    tail=[j for j in modes if abs(j)>1]
    even=list(R)
    w=s**(1/alpha)
    # Phase u_n = i n Y_n. Form the divided second column by applying the
    # divided operator difference to phase, then solving the tail.
    def schur(lam,mean=True):
        eta=lam**alpha if mean else 0
        shifts={};diff={}
        for j in modes+even:
            if j==0:continue
            s0=s*symbol(j)
            cond=lam/mp.mpc(0,w*j)
            d=s0*mp.expm1(alpha*mp.log1p(cond))/lam if lam else s0*alpha/mp.mpc(0,w*j)
            shifts[j]=s0+lam*d
            diff[j]=d
        H={j:shifts[j]+1/(c+shifts[j])-p for j in modes}
        Ri={j:1/(b+shifts[j]) if j else 1/(b+eta) for j in even}
        # (Y*v)_j = i j (Y^2)_j / 2, so there is exactly no mean contribution here.
        phaseR={j:-mp.mpc(0,j)*R[j]*diff[j]*Ri[j] for j in even if j}
        yr={j:{k:2*q*Y[j-k]*Ri[k] for k in even if j-k in Y} for j in modes}
        def entry(j,l):
            return ((H[j] if j==l else 0)+q*R[j-l]+
                       sum(v*Y[k-l] for k,v in yr[j].items() if k-l in Y))
        idx=tail+[1]
        rhs={}
        for j in idx:
            dh=diff[j]*(1-1/((c+shifts[j])*(c+s*symbol(j))))
            rhs[j]=(entry(j,1)+entry(j,-1),
                dh*mp.mpc(0,j)*Y[j]+q*sum(Y[j-k]*v for k,v in phaseR.items() if j-k in Y))
        A=mp.matrix([[entry(j,l) for l in tail] for j in idx])
        D=A[:-1,:]
        v=[]
        for k in range(2):
            corr=mp.lu_solve(D,mp.matrix([rhs[j][k] for j in tail]))
            v.append(rhs[1][k]-(A[len(tail):,:]*corr)[0])
        return (v[0].conjugate()*v[1]).imag
    return schur

def events(N):
    with (data/'profiles_events.csv').open() as f:
        return [mp.mpf(d['u']) for d in csv.DictReader(f) if int(d['N'])==N]

def sample(N):
    u1,um,u3,v1,v2=events(N)
    scan=[];curve=[]
    for u in [u1,u3]:
        E=background(u,N)
        for j in range(-32,-3):
            lam=mp.mpf(10)**(mp.mpf(j)/2)
            scan.append([N,u,lam,E(lam),E(lam,False)])
    for u in sorted([v1+(v2-v1)*mp.mpf(k)/32 for k in range(1,32)]+[um]):
        E=background(u,N)
        roots=[]
        for mean in (True,False):
            lam=mp.findroot(lambda t:E(t,mean),(mp.mpf(0),mp.mpf('1e-9')),tol=mp.mpf('1e-23'),solver='secant')
            roots.append(lam)
        curve.append([N,u,(solve(u,N)[0]-pf.pstar)*10**10,*roots])
    print('N',N,'middle', [mp.nstr(t,12) for t in min(curve,key=lambda r:abs(r[1]-um))],
            'smallest E samples on inner/outer',mp.nstr(min(min(t[3:]) for t in scan),12), flush=True)
    return curve,scan

def record(name,cols,rows):
    with (data/('transition_'+name+'.csv')).open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(cols.split())
        writer.writerows([[mp.nstr(v,22) if not isinstance(v,int) else v for v in row] for row in rows])

def limit_table():
    curve=np.loadtxt(data/'transition_middle.csv',skiprows=1,delimiter=',')
    N,_,level,lam,fr=curve[curve[:,0]==15].T
    with (data/'transition_middle.csv').open() as f:
        rows=list(csv.DictReader(f))
    pairs=zip([row for row in rows if row['N']=='9'],[row for row in rows if row['N']=='15'])
    differences=[[abs(mp.mpf(left[k])-mp.mpf(right[k])) for k in ['lambda_full','lambda_frozen']]
                 for left,right in pairs]
    print('largest shift at stored precision, N=9 vs 15', [mp.nstr(max(t),8) for t in zip(*differences)])
    print('percent higher',np.min(100*(lam/fr-1)),np.max(100*(lam/fr-1)))
    a=float(alpha)
    zc=a**(1/(1-a))
    tc=zc*(1-a)/a
    ti=np.cos(np.pi*a/2)*np.sin(np.pi*a/2)**(a/(1-a))
    phi=np.linspace(1.e-5,np.pi/2,401)
    rr=(np.sin(a*phi)/np.sin(phi))**(1/(1-a))
    tau=rr**a*np.sin((1-a)*phi)/np.sin(phi)
    print('real, imaginary thresholds',tc,ti)
    x=np.linspace(0,1,1001)
    record('limit','tau Re_z Im_z',[[float(t),float(xx),0] for xx,t in zip(x,x**a-x)]+
        [[float(t),float(xx),float(yy)] for t,xx,yy in zip(tau,rr*np.cos(phi),rr*np.sin(phi))])

if __name__=='__main__':
    r1,s1=sample(9)
    r2,s2=sample(15)
    record('middle','N u L lambda_full lambda_frozen',r1+r2)
    record('outer','N u lambda E_full E_frozen',s1+s2)
    limit_table()

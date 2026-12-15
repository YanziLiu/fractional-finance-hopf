"""Uniform validation of the quintic-feedback family and its two events.
Run from the repository root with python proof/control/ctrl_cert.py (python-flint 0.6.0).
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'count'))
import count
from certify_roots import (R,acb,confirm,constants,mid,b,c,alpha,Z,pH,rho,J,
                           y_scale,sig_scale,lo,hi,p_target)
from flint import acb_poly
from functools import lru_cache
N=23

h=R('1e-5')
C=R('209421.266856497242811539')
scale=C*h**3
target=(p_target-pH)/scale
V=10*rho*Z/(1+10*rho*Z)
K5=10*abs(V)**4*(V.real+c*Z.imag/(rho+c*Z.real)*V.imag)
M5=6*C*h/K5
M,L=300,12
D,E=R('1.75'),R('0.03')
powers=[R(j)**alpha*Z if j else acb(0) for j in range(5*N+1)]
def estimates():
    constants()
    count.complex_bounds()
    confirm(R("1.6649")<M5<R("1.665"),"unit gain")
    print("M5",M5.str(16),"target",target.str(20))
    # The real and complex estimates of the open loop are reused with
    # F replaced by F+q*M5*kappa*(GY)^5.
    for u,eps,Q,K,lim in [('.005','0','35e-6','.06',(17,108,'4.33')),
                          ('.006','.005','39e-6','4',(18,110,'4.4'))]:
        u,eps,Q,K=map(R,(u,eps,Q,K))
        y=2+u
        Rb,Rs=1/(b*(1-eps)), 1/(2*b*lo*(1-eps)**2)
        G,Gs=(1+eps)/(1-eps),1/(2*lo*(1-eps)**2)
        W=(G*y)**5
        confirm(W<35 and 5*W/y<87 and 5*W*Gs/G<1100,"quintic bounds")
        r=Q*K*M5
        confirm(y**3*Rb+r*35<lim[0] and 3*y*y*Rb+r*87<26 and
                y**3*Rs+r*1100<lim[1] and 2*Rb+26*u+r*35<R(lim[2]),"combined bounds")
        if eps==0:
            confirm(R('.69')+13*u+r*35/2<R('.756') and R('-.6')+13*u+r*35/2<0,
                    "first projection")
            confirm(rho+R('.00023')+Q*R('.756')/J<hi,"frequency")
        else:
            dQ=R("4e-6")
            t=Q*r*35
            ds=(dQ*R('.755')+t/2)/(J*sig_scale)
            dy=(dQ*(R('4.33')+y_scale*R('8.5'))+t*(1+y_scale/2))/(R('.035')*y_scale)
            confirm(ds<R('.105') and dy<R('.105') and R('.105')+R('.45')*R('.2')<R('.2'),
                    "displacement")
            print('center displacement',ds.str(10),dy.str(10))
    confirm(E*(1+(200+R(1)/200)/2)<4,"gain ellipse")
    print('closed-loop bounds passed')

def hermitian(pos):
    """Encode signed modes as ordinary polynomials with stride two."""
    return acb_poly([z.conjugate() for z in reversed(pos)]+pos)
def step(q,m,s,X,stop):
    # X_1=1, remaining positive odd modes through N.
    x=hermitian(X)
    xx=x*x
    z=[xx[N+j]/(b+powers[2*j]*s) for j in range(N+1)]
    F=x*acb_poly([v.conjugate() for v in z[:0:-1]]+z)
    W=hermitian([v*(1-1/(1+10*s*powers[2*i+1])) for i,v in enumerate(X)])**5
    def A(n):
        t=s*powers[n]
        return t+1/(c+t)
    def non(n):
        return q*(F[(3*N+n)//2]+q*m*W[(5*N+n)//2])
    f=A(1)+non(1)
    Y=[acb(1)]+[-non(n)/(A(n)-f.real) for n in range(3,stop+1,2)]
    return s-f.imag/J,Y,f.real

def enclose(u,k):
    q=h*u
    m=M5*k
    s,X=rho.mid(),[acb(1)]+[acb(0)]*((N-1)//2)
    for _ in range(24):
        t,Y,_=step(q,m,s,X,N)
        s,X=t.mid(),list(map(mid,Y))
    confirm(lo<s<hi and 2*sum(abs(z) for z in X[1:])<y_scale,"trial in box")
    t,Y,p=step(q,m,s,X,5*N)
    ds=abs(t-s)/sig_scale
    dy=2*sum(abs(y-x) for x,y in zip(X+[acb(0)]*(2*N),Y))/y_scale
    err=max(ds.upper(),dy.upper())/R('.66')
    return ((p-pH)+R(0,(R('.00035')*err).upper()))/scale

@lru_cache(None)
def nodes(n):
    return [(R.pi()*j/(2*n)).cos() for j in range(4*n)]
def transform(values):
    n=len(values)
    cs=nodes(n)
    return [sum(values[j]*cs[((2*j+1)*i)%(4*n)] for j in range(n))*(1 if i==0 else 2)/n
            for i in range(n)]
def sample(ij):
    i,j=ij
    return enclose(D*(1+nodes(M)[2*i+1]),E*(1+nodes(L)[2*j+1]))
def coefficients():
    tmp=[transform([sample((i,j)) for i in range(M)]) for j in range(L)]
    return [transform(row) for row in zip(*tmp)]

@lru_cache(None)
def W(i,a):
    return (1,i**2,i**2*(i*i-1)//3,count.weight(i))[a]
@lru_cache(None)
def sums(m,b,a):
    g=R(b)
    r=(1+R(1)/(m-a+1))**(2*a)/g
    confirm(r<1,'series ratio')
    tail=g**(-m)*W(m,a)/(1-r)
    total=tail+sum(g**(-i)*W(i,a) for i in range(m))
    return tail,total
@lru_cache(None)
def trunc(a,b):
    tu,su=sums(M,'1.25',a)
    tk,sk=sums(L,'200',b)
    e=8*R('.001')*(tu*sk+su*tk)/(scale*D**a*E**b)
    print('truncation',a,b,e.str(5))
    return e

def uniform(B,a,b):
    # Lowest nonzero modes of the derivative contribute a constant.
    z=B[a][b]*W(a,a)*W(b,b)
    e=sum(abs(B[i][j])*W(i,a)*W(j,b) for i in range(a,M)
          for j in range(b,L) if (i,j)!=(a,b))
    return z/(D**a*E**b)+R(0,(e/(D**a*E**b)+trunc(a,b)).upper())

def T(n,x,a):
    # T_i and its derivatives via the differentiated recurrence.
    y=[[R(0)]*n for _ in range(a+1)]
    y[0][0],y[0][1]=R(1),x
    if a:y[1][1]=R(1)
    for i in range(2,n):
        for j in range(a+1):
            v=2*x*y[j][i-1]-y[j][i-2]
            if j:v+=2*j*y[j-1][i-1]
            y[j][i]=v
    return y[a]

def value(B,a,b,u,k):
    m=35
    U,K=T(m,u/D-1,a),T(L,k/E-1,b)
    z=sum(U[i]*sum(K[j]*B[i][j] for j in range(L)) for i in range(m))
    e=sum(abs(B[i][j])*W(i,a)*W(j,b) for i in range(m,M) for j in range(L))
    return z/(D**a*E**b)+R(0,(e/(D**a*E**b)+trunc(a,b)).upper())

def event(B,a,u0,k0,delta=R(0)):
    # a=0 for fixed-level fold, a=1 for the minimum branch derivative.
    eps=R('1e-6')
    for sign in (-1,1):
        k=k0+sign*R('1e-10')
        for side in (-1,1):
            v=value(B,a+1,0,u0+side*eps,k)
            confirm(side*v>0,'minimum not bracketed')
        level=value(B,a,0,u0,k)-(target+delta if a==0 else 0)
        print('event',a,k.str(13),'gap at center',level.str(7))
        confirm(sign*level>R('1e-11'),'event level inconclusive')

def verify(B):
    for a,b,lb,ub in [(3,0,5,7),(2,1,11,13),(2,0,-13,13)]:
        enclosure=uniform(B,a,b)
        print('global',a,b,enclosure.lower().str(10),enclosure.upper().str(10))
        confirm(lb<enclosure<ub,'derivative sign or size')
    confirm(value(B,1,0,R(0),R(0))>10 and value(B,2,0,R(0),R('.06'))< -11,'left')
    for a,bound in enumerate(['6.98','4.7','8']):
        confirm(value(B,a,0,R('3.5'),R(0))>R(bound),'right')
    confirm(R('5.66') < target-R('7e-11')/scale < target+R('7e-11')/scale < R('6.34'),
            'perturbed target')
    event(B,0,R('2.54457977'),R('0.01598371434'))
    event(B,1,R('1.94284756'),R('0.04892551982'))
    event(B,0,R('2.44791577'),R('0.02475759758'), R('7e-11')/scale)
    event(B,0,R('2.62636009'),R('0.00780700521'),-R('7e-11')/scale)
    levels=[]
    for us,sign in [('1.58597442',-1),('2.38362101',1)]:
        u=R(us)
        for side in [-1,1]:
            confirm(sign*side*value(B,1,0,u+side*R('1e-6'),R('.03'))>0,'turn')
        levels.append(value(B,0,0,u,R('.03'))+R(0,R('7e-12').upper()))
    width=(levels[0]-levels[1])*scale
    print('levels at 0.03',*levels,'width',width)
    confirm(abs(levels[0]-R('6.76329701'))<R('1e-8') and
            abs(levels[1]-R('6.52112129'))<R('1e-8') and
            R('5.071e-11')<width<R('5.073e-11'),'fold width')
    for k,A in [('.03','0.00610248937'),('.06','0.00594087553')]:
        for side in [-1,1]:
            u=(R(A)+side*R('1e-11'))**2/(4*h)
            gap=enclose(u,R(k))-target
            print('amplitude',k,A,side,gap.str(10))
            confirm(side*gap>0,'amplitude')
    print('PASS: cusp, three fixed-level events, residual width and two amplitudes.')

if __name__=='__main__':
    estimates()
    verify(coefficients())

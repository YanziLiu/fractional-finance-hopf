"""Select the finite example by solving the amplitude coefficient equations.

This is a numerical design calculation. The certification scripts separately
analyze the exact finite decimals stated in the paper. No selected coefficient
or formal expansion is used as a bound in the finite-amplitude proof.
"""
import mpmath as mp
mp.mp.dps=43
def params(alpha,c):
    """Upper b root on p2=0, at given order and c."""
    t=mp.cos(alpha*mp.pi/2); d=mp.sqrt(1-c*c*(1-t*t)); rho=d-c*t; M=c*(1-t*t)/d-5*t
    p=c+2*rho*t
    b=2**alpha*rho*(M+mp.sqrt(M*M-24))/6
    return b,1/b-p, rho, p
def amp(alpha,c,b=None,K=3):
    """Formal expansion of p=1/b-a in q=r^2 at E0. Fix x_1=r real.
    Y=x/r, g=omega^alpha/rho. The eliminated Fourier system for Y is
      [s_n + 1/(c+s_n) - p] Y_n + q [Y R_b(Y^2)]_n = 0,
    s_n=rho*g*(i*n)^alpha, R_b(n)=1/(b+s_n). At coefficient k, the
    nonlinear term only involves earlier coefficients. The n=1 equation
    determines p[k],g[k]. Invert the remaining odd modes separately.
    """
    if b is None:b=params(alpha,c)[0]
    t=mp.cos(alpha*mp.pi/2); d=mp.sqrt(1-c*c*(1-t*t)); rho=d-c*t; p0=c+2*rho*t
    def lamb(n):
        return rho*mp.mpc(0,n)**alpha if n else mp.mpc(0)
    def muli(A,B,s):
        return sum(A[i]*B[s-i] for i in range(s+1))
    def inverse(v,k):
        m=[1/v[0]]
        for j in range(1,k+1):m.append(-sum(v[i]*m[j-i] for i in range(1,j+1))/v[0])
        return m
    Y={j:[mp.mpf(int(abs(j)==1))]+[0]*K for j in range(-1-2*K,2+2*K,2)}
    g=[mp.mpf('1')]+[0]*K; p=[p0]+[0]*K
    def H(n,k):
        L=[lamb(n)*u for u in g]
        inv=inverse([c+L[0]]+L[1:],k)
        return [L[i]+inv[i]-p[i] for i in range(k+1)]
    P=lamb(1)*(1-(c+lamb(1))**-2)
    for k in range(1,K+1):
        def residual(n):
            V=muli(H(n,k),Y[n],k)
            for i in Y:
                L=[lamb(n-i)*u for u in g]; inv=inverse([b+L[0]]+L[1:],k)
                for j in Y:
                    l=n-i-j
                    if l not in Y:continue
                    V+=muli([muli(Y[i],inv,r) for r in range(k)],[muli(Y[j],Y[l],r) for r in range(k)],k-1)
            return V
        R=residual(1);g[k]=-R.imag/P.imag;p[k]=mp.re(R+P*g[k])
        for n in range(3,2*k+2,2):
            Y[n][k]=-residual(n)/H(n,k)[0];Y[-n][k]=mp.conj(Y[n][k])
    return p
c=mp.mpf('.995')
alpha=mp.findroot(lambda al:amp(al,c,K=2)[2],(mp.mpf('.98'),mp.mpf('.99')))

b,a,rho,p=params(alpha,c)
print('at simultaneous zero',mp.nstr([a,b,c,alpha],19),mp.nstr(amp(alpha,c),15))
D=mp.det(mp.matrix([[mp.diff(lambda q:amp(alpha,c,q,K=2)[j],b),mp.diff(lambda q:amp(q,c,b,K=2)[j],alpha)] for j in (1,2)]))
print('det =',D)
def pert(alpha,b):
    _,f,g,h=amp(alpha,c,b,K=3)
    return f-11*h*tau*tau,g+6*h*tau
tau=mp.mpf('.00001')
at,bt=mp.findroot(pert,(alpha,b),tol=mp.mpf("1e-32"))
pt,f,g,h=amp(at,c,bt,K=3)
target=pt+6*h*tau**3
print("nearby alpha,b,a,pH,target,p2,p4,p6",mp.nstr([at,bt,1/bt-target,pt,target,f,g,h],24))


fixed = [mp.mpf(text) for text in (
    "0.986280832922673400621408", "0.477486184074638980674727",
    "1.0958231080594167764389")]
alpha0,b0,a0=fixed
p0,p2,p4,p6=amp(alpha0,c,b0)
print('exact-decimal tuple, path errors in p2, p4, and target p')
print(mp.nstr([p2-11*p6*tau**2,p4+6*p6*tau,1/b0-a0-p0-6*p6*tau**3],12))
print('C at the chosen finite parameters',mp.nstr(p6,22))

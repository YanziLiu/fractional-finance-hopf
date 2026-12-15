"""Real growth exponents at the two finite folds, conditional on the count
in ../count/count.py and the analytical bidisc and difference estimates.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'growth'))
from certify_growth import (R, Q, acb, b, c, alpha, confirm, roots,
                            projected_map, mid, rho, L, sig_scale, y_scale,
                            convolution, qmax)

N = 33
roots.N = N
roots.powers = {j:R(j)**alpha * roots.Z for j in range(1,3*N+1)}
gap = R(".028")
nu = R(".033")
radius = R(".004")
bound = R(".001")
h = R("1e-5")
width = Q("1e-22")
cutoff = R("1e-8")
convex = R("1e-16")
tail = 5*bound/radius**3

def constants():
    roots.constants()
    m = R("2.005")
    confirm(roots.lo**(1/alpha)-radius > R(".07"),"nonzero frequencies")
    confirm(alpha*R(".07")**(alpha-1)<R("1.1"),"symbol derivative")
    ds = R("1.1")*radius
    dh = (1+1/(c-ds)**2)*ds
    confirm(b-ds > R(".47") and R(".038")-dh>gap,"shifted gap")
    confirm(3*m*m/R(".47")<26 and 6*m/R(".47")<26,"linear and Lipschitz norms")
    confirm(26*qmax/gap < nu and 2/(1-nu)<R("2.1"),"linearized tail contraction")
    entry = 9*qmax+dh+13*qmax*R("2.1")
    confirm(entry<R(".012") and 2*R(".012")**2<bound,"holomorphic determinant")
    factor = 1-26*qmax/R(".038")
    yp = y_scale/R(".038")/factor
    ys = (y_scale*160+108*qmax/R(".038"))/factor
    confirm(yp<R(".135") and ys<R(".924"),"profile derivatives")
    gp = 13*qmax*yp
    gs = qmax*(108+26*ys)/2
    confirm(gp<R(".00007") and gs<R(".0024"),"reduced derivatives")
    confirm(R(".017")*R(".9")-gs-gp*(R(".17")+gs)>R(".012"),"orientation")
    confirm((1+gp)*(R(".17")+gs)*R("1.1")<R(".2"),"upper orientation")
    confirm(alpha*roots.hi**((alpha-1)/alpha)>1,"frequency derivative")
    confirm((1+1/c**2)*cutoff**alpha < R("1e-6") and 26*qmax<R(".004"),"even sector")
    confirm(cutoff**alpha/radius < R(".1") and 3/R(".9")**2 < 5,"remainder range")

def profile(center,halfwidth=Q(0)):
    confirm(0<center-halfwidth<=center+halfwidth<roots.QMAX,"branch interval")
    q0 = R(str(center))
    s, X = rho.mid(), {n:acb(0) for n in range(3,N+1,2)}
    for _ in range(50):
        ns,nX,_=projected_map(q0,s,X,N)
        s, X = ns.mid(), {k:mid(z) for k,z in nX.items()}
    confirm(roots.lo<s<roots.hi and 2*sum(abs(z) for z in X.values())<y_scale,'trial profile')
    q = R(str(center-halfwidth)).union(R(str(center+halfwidth)))
    ns,nX,p = projected_map(q,s,X,3*N)
    dy=2*sum(abs(z-X.get(k,acb(0))) for k,z in nX.items())/y_scale
    ds=abs(ns-s)/sig_scale
    e=max(dy.upper(),ds.upper())/(1-L)
    sigma=s+sig_scale*R(0,e.upper())
    p+=R(".00035")*R(0,e.upper())
    Y={1:acb(1),**X}
    Y.update({-n:z.conjugate() for n,z in list(Y.items())})
    return p,q,sigma,y_scale*e,Y

def fold(center,sgn):
    p0 = profile(center)[0]
    step = width/2
    diff = R(0)
    for endpoint in (center-step,center+step):
        delta = p0-profile(endpoint)[0]
        print('P(center) - P(endpoint)',delta.str(7))
        confirm(sgn*delta>0,'local extremum in bracket')
        diff -= delta
    # The contraction estimate gives a complex 4e-6 neighborhood with |P-p_H|<.001.
    variation = 6*R(".001")/R("4e-6")**3 * R(str(width+step))
    curvature = diff/R(str(step))**2 + R(0,variation.upper())
    print("P''",curvature.str(9))
    confirm(7 < -sgn*curvature < 8,"second derivative on entire bracket")
    data = profile(center,width)
    confirm(data[1]>R("1e-5") and data[3]<R("1.5e-20"),"background profile")
    print("q",data[1].str(24),"sigma",data[2].str(24),"epsilon",data[3].str(7))
    return data

def determinant(data,lam,eta):
    p,q,sigma,eps,Y = data
    omega=sigma**(1/alpha)
    confirm(abs(lam)<radius and abs(eta)<radius,"bidisc")
    shift={n:acb(lam,n*omega)**alpha for n in range(1,3*N+1)}
    shift.update({-n:z.conjugate() for n,z in list(shift.items())})
    shift[0]=acb(eta)
    diagonal={n:shift[n]+1/(c+shift[n])-p for n in range(1,3*N+1,2)}
    V={n:z/(b+sigma*(acb(0,n)**alpha if n else 0)) for n,z in convolution(Y,Y).items()}
    W={n:1/(b+shift[n]) for n in range(-2*N,2*N+1,2)}
    def tail(u):
        Z=convolution(u,V)
        vu=convolution(Y,u)
        U=convolution(Y,{n:z*W[n] for n,z in vu.items()})
        G={n:Z[n]+2*U[n] for n in Z}
        return {n:-q*G[n]/diagonal[n] for n in range(3,3*N+1,2)},G[1]
    def column(v):
        u={n:acb(0) for n in range(-N,N+1,2)}
        u[1],u[-1]=v,v.conjugate()
        for _ in range(14):
            raw,_=tail(u)
            for n in range(3,N+1,2):
                u[n]=mid(raw[n])
                u[-n]=u[n].conjugate()
        raw,g1=tail(u)
        defect=2*sum(abs(z-u.get(n,acb(0))) for n,z in raw.items())
        profile_err=eps*sum(abs(z) for z in u.values())
        rad=(defect+26*q*profile_err/gap)/(1-nu)
        first=diagonal[1]*v+q*g1
        bounds=R(0,(13*q*(rad+profile_err)).upper())
        return first+acb(bounds,bounds)
    z,w=column(acb(1)),column(acb(0,1))
    return z.real*w.imag-z.imag*w.real

def estimate(data):
    A,B=R(0),R(0)
    for j,numerator in enumerate((1,-20,64)):
        s=h/2**j
        d=lambda x,y:determinant(data,s*x,s*y)
        a=(d(1,0)+d(-1,0))/(2*s**2)
        bmix=(d(1,1)+d(-1,-1)-d(1,-1)-d(-1,1))/(4*s**2)
        A+=numerator*a/45
        B+=numerator*bmix/45
    t=(h/radius)**2
    err=2*bound/radius**2*t**3*(4-3*t)/(1-t)**2
    print("Cauchy remainder for coefficients",err.str(6))
    A+=R(0,err.upper())
    B+=R(0,err.upper())
    print('A',A.str(14),'D',(-B).str(14))
    confirm(R(".027")<A<R(".029") and R("-9e-6")<B<R("-4e-6"),"coefficients")
    print("log10 scale",((-B/A).log()/R(10).log()/(1-alpha)).str(12))
    return A,B

def real_roots(A,B,left,right,lower,upper,outer):
    # Test shifted signs after division by positive lambda. The degree >=2
    # terms of E are bounded independently of E(q,0,0)=2qJP'.
    conv_bound = 6*bound/radius**3/R(".9")**4
    confirm(conv_bound*convex**alpha < -B*alpha*(1-alpha),"strict convexity")
    confirm(A+B*convex**(alpha-1)-tail*cutoff**(2*alpha-1)>0,"large real lambda")
    confirm(A-tail*cutoff>0,"frozen mean")
    def reduced(loglam):
        lam=R(10)**R(loglam)
        confirm(0<lam<convex,"positive test point")
        val = A+B*lam**(alpha-1)+R(0,(tail*lam**(2*alpha-1)).upper())
        print('log10 lambda',loglam,'(E - E0)/lambda',val.str(9))
        return val
    confirm(reduced(left)<0 and reduced(right)>0,"fold rates")
    confirm(R(10)**R(lower) < R(str(width/2)),"amplitude offset")
    confirm(reduced(lower)+2*qmax*R(".2")*8<0 and reduced(upper)>0,"two real zeros")
    # E >= E0 + a lambda - D lambda^alpha. Minimize the last two terms.
    dist = R(10)**R(outer)
    a = A-tail*convex**(2*alpha-1)
    loss = (-B)*(1-alpha)*(-alpha*B/a)**(alpha/(1-alpha))
    floor = 2*R("1e-5")*R(".012")*7*dist
    print('outer offset',dist.str(5),'E0 lower bound',floor.str(6),'maximal loss',loss.str(7))
    confirm(R(10)**R(lower)<dist<R(str(width/2)) and floor>loss,"positive minimum")

if __name__=="__main__":
    constants()
    for q0,direction,tests in [
            ("0.0000140391070270192053538575571952",1,("-278.3934","-278.3932",-279,-278,-276)),
            ("0.0000269920932754808591947667756873",-1,("-257.8943","-257.8941",-259,-257,-255))]:
        data=fold(Q(q0),direction)
        A,B=estimate(data)
        real_roots(A,B,*tests)
    print("PASS: one small positive real zero at each fold, two on the adjacent stated")
    print("positive-slope intervals, an intervening double zero before the outer offset")
    print("and none with the investment perturbation mean frozen.")

"""Positive real characteristic exponent at the middle periodic Weyl profile.
Uses the uniform contraction and exact inputs in ../roots/certify_roots.py.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'roots'))
import certify_roots as roots
from certify_roots import (R,Q,acb,b,c,alpha,p_target as p,confirm,
                           projected_map,mid,N,rho,L,sig_scale,y_scale)
left = Q('0.00001918721528523236569')
right = Q('0.00001918721528523236572')
gap = R('0.037')
qmax = R(str(roots.QMAX))

def profile():
    roots.constants()
    confirm(Q('0.00876064273')**2/4<left<right<Q('0.00876064275')**2/4,'middle bracket')
    for point, sign in [(left,1),(right,-1)]:
        d = roots.enclose(point)[0]
        print("P(q)-p* at bracket endpoint",d.str(8))
        confirm(sign*d>0,'crossing')
    q = R(str(left)).union(R(str(right)))
    s, X = rho.mid(), {n:acb(0) for n in range(3,N+1,2)}
    for _ in range(24):
        ns,nX,_=projected_map(q.mid(),s,X,N)
        s, X = ns.mid(), {k:mid(z) for k,z in nX.items()}
    confirm(roots.lo<s<roots.hi and 2*sum(abs(z) for z in X.values())<y_scale,'trial profile')
    ns,nX,_=projected_map(q,s,X,3*N)
    dy=2*sum(abs(z-X.get(k,acb(0))) for k,z in nX.items())/y_scale
    ds=abs(ns-s)/sig_scale
    e=max(dy.upper(),ds.upper())/(1-L)
    sigma=s+sig_scale*R(0,e.upper())
    eps=y_scale*e
    Y={1:acb(1),**X}
    Y.update({-n:z.conjugate() for n,z in list(Y.items())})
    print('q',q.str(25),'sigma',sigma.str(24),'epsilon',eps.str(6))
    confirm(eps < R("2.1e-21"), "background tail error")
    return q,sigma,eps,Y

def convolution(u,v):
    r={}
    for i,x in u.items():
        for j,y in v.items():
            n=i+j
            r[n] = r.get(n,acb(0))+x*y
    return r

def determinant(profile_data,lam):
    q,sigma,eps,Y = profile_data
    omega=sigma**(1/alpha)
    confirm(0 < lam < R("1e-9"),"growth interval")
    # The fixed proof gives |H(s_n)-p|>=.038 for odd n>=3. Integrate
    # the derivative in lambda to bound the shift, uniformly in n.
    confirm(omega > R("0.07") and alpha*R("0.07")**(alpha-1)<2, "shift slope")
    confirm(R("0.038")-2*(1+1/c**2)*lam > gap, "shifted tail gap")
    confirm(26*qmax/gap < R("0.025") and 6*R("2.005")/b < 26, "linear estimates")
    shift={n:acb(lam,n*omega)**alpha for n in range(3*N+1)}
    shift.update({-n:z.conjugate() for n,z in list(shift.items())})
    diagonal={n:shift[n]+1/(c+shift[n])-p for n in range(1,3*N+1,2)}
    # V is the unshifted background term. W includes the shifted mean.
    V={n:z/(b+sigma*(acb(0,n)**alpha if n else 0)) for n,z in convolution(Y,Y).items()}
    W={n:1/(b+shift[n]) for n in range(-2*N,2*N+1,2)}
    def B(u):
        Z=convolution(u,V)
        vu=convolution(Y,u)
        U=convolution(Y,{n:z*W[n] for n,z in vu.items()})
        return {n:Z[n]+2*U[n] for n in Z}
    def tail(u):
        G=B(u)
        return {n:-q*G[n]/diagonal[n] for n in range(3,3*N+1,2)}, G[1]
    def column(v):
        u={n:acb(0) for n in range(-N,N+1,2)}
        u[1],u[-1]=v,v.conjugate()
        for _ in range(14):
            raw,_=tail(u)
            for n in range(3,N+1,2):
                u[n]=mid(raw[n])
                u[-n]=u[n].conjugate()
        # Compute the full residual with the degree-17 background.
        # Bound the difference between that and the true background by
        # the operator Lipschitz estimate, then use the Neumann bound.
        raw,g1=tail(u)
        defect=2*sum(abs(z-u.get(n,acb(0))) for n,z in raw.items())
        profile_err=eps*sum(abs(z) for z in u.values())
        rad=(defect+26*q*profile_err/gap)/(1-R('0.025'))
        first=diagonal[1]*v+q*g1
        bounds=R(0,(13*q*(rad+profile_err)).upper())
        return first+acb(bounds,bounds)
    z,w=column(acb(1)),column(acb(0,1))
    return z.real*w.imag-z.imag*w.real,z,w

if __name__=='__main__':
    data=profile()
    for ls,lower,upper in [("5.66e-10","-12","-10"),("5.67e-10","4","6")]:
        det,_,_=determinant(data,R(ls))
        print("lambda",ls,"1e24 times determinant",(10**24*det).str(9))
        confirm(R(lower)<10**24*det<R(upper),"determinant sign enclosure")
    print("PASS: the exact Weyl linearization has a real exponent in (5.66e-10,5.67e-10).")

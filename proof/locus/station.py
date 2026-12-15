"""Rational outer brackets on the two critical d values."""
from arc import A, S, W, diff, interval, sixth


def bracket(fun, lo, hi, steps=76):
    if not (fun(lo)<0 and fun(hi)>0):
        raise ArithmeticError("end signs")
    for _ in range(steps):
        m = (lo+hi)/2
        v = fun(m)
        if v>0:
            hi = m
        elif v<0:
            lo = m
        else:
            raise ArithmeticError("unresolved bisection")
    return interval(lo,hi)


def stationary(d, output=False):
    z = bracket(lambda y:-W(d,y),A(0),A(1),100 if not output else 68)
    fd, fz = diff(W,d,z)
    slope = -fd[1]/fz[1]
    T = z*z-1+d*z*(1-d*d)*slope
    if not output:
        return T
    curv = -2*W(S([d,1]), S([z,slope]))[2]/fz[1]
    Tp = (1-d*d)*(3*z*slope+d*(slope*slope+z*curv))
    t = d*z
    k,s = (1-d*d).sqrt(),(1-t*t).sqrt()
    c = k/s
    alpha = 2*t.acos()/A.pi()
    ap = -2*(z+d*slope)/(A.pi()*s)
    cpp = d*c*Tp/(k*k*s*s*ap*ap)
    R = k*s-5*d*t
    r = 1-c*z
    b = r*(alpha*A(2).log()).exp()*(R+(R*R-24*d*d).sqrt())/6
    for key,x in zip(["d","z","alpha","c","b","p6","C''","sqrt(2/C'')"],
                     [d,z,alpha,c,b,sixth(d,z)/(d**4*r**7),cpp,(2/cpp).sqrt()]):
        print(key,x.str(16,more=True))


if __name__ == "__main__":
    end = bracket(lambda x:W(x,A(1)),A("0.15"),A("0.16"))
    print("exit d",end.str(16))
    print("limiting alpha",(2*end.acos()/A.pi()).str(16))
    stationary(bracket(stationary,A("0.13"),A("0.14")),True)

"""Interval proof for the entire locus. Run python arc.py with python-flint."""
from flint import arb as A, arb_series as S, ctx
from collections import Counter
from p6 import sixth

ctx.prec = 152
ctx.cap = 3
stats = Counter()


def interval(lo, hi):
    return A(lo).union(A(hi))


def W(d, z, minus=False, edge=False):
    """F = 4 d^2 rho^4 m^2 V^2 p4 where V=(b/v+t)^2+s^2."""
    t = d*z
    s, k = (1-t*t).sqrt(), (1-d*d).sqrt()
    c = k/s
    n = (t.acos()*(2*A(3).log()/A.pi())).exp()
    R = k*s-5*d*t
    disc = R*R-24*d*d
    if edge:
        if disc < 0:
            return None
        h = disc.sqrt() if disc > 0 else interval(0, abs(disc.upper()).sqrt())
    else:
        h = disc.sqrt()
    r = 1-c*z
    u = 1+(n-1)*r
    y = d*d*u-k*k
    g = k*(1+u)
    D = (n-1)*((n-1)**2*t*t+(n+1)**2*s*s)
    e = ((n-1)*z*y-(n+1)*s*g)/D
    f = (-(n-1)*d*t*g-(n+1)*s*y)/D
    if minus:
        x = d*(4/(R+h)+z)
        X = d*x
        last = ((c+d*r*t)*(x*x-s*s)+2*d*r*s*s*x)/(x*x+s*s)
    else:
        X = (R+h)/6+d*t
        last = ((c+d*r*t)*(X*X-d*d*s*s)+2*d*d*r*s*s*X)/(X*X+d*d*s*s)
    return z*(2*d*d-1)+2*k*s-4*((3*X*X-d*d*s*s)*e+4*X*s*f)-2*last


def diff(fun, d, z):
    return fun(S([d, 1]), S([z])), fun(S([d]), S([z, 1]))


def test(tag, d, z):
    if tag in ("minus", "right"):
        f = W(d, z, minus=tag=="minus", edge=True)
        return f is None or f > 0
    if tag == "exit":
        return W(d,z) < 0 or W(S([d,1]),S([z]))[1] > 0
    if tag == "orientation":
        # Exclude the origin analytically using W_d(0,0)=0.
        fd, fz = diff(W, d, z)
        if not fz[1] < 0:
            return False
        if fd[0] > 0 or fd[0] < 0:
            return True
        if d*fd[1]-z*fz[1] > 0:
            return True
        d,z = interval(0,d),interval(0,z)
        fd, fz = diff(W,d,z)
        blend = W(S([d,1]), S([z,1]))
        return fd[2] > 0 and d*(blend[2]-fd[2]-fz[2])-fz[1] > 0
    if tag == "turn":
        if W(d,z) > 0 or W(d,z) < 0:
            return True
        fd, fz = diff(W, d, z)
        if not fz[1] < 0:
            return False
        slope = -fd[1]/fz[1]
        T = z*z-1+d*z*(1-d*d)*slope
        if T > 0 or T < 0:
            return True
        curv = -2*W(S([d,1]), S([z,slope]))[2]/fz[1]
        return (1-d*d)*(3*z*slope+d*(slope*slope+z*curv)) > 0
    if tag == "sixth":
        f = W(d,z)
        if f > 0 or f < 0:
            return True
        if sixth(d,z) > 0:
            return True
        # Use H(0,0)=H_d(0,0)=0 and a lower bound H(d,z) >= a*d^2+b*z.
        if d < A("0.03") and z < A("0.1"):
            return (sixth(S([interval(0,d),1]), S([0]))[2] > 0 and
                    sixth(S([d]), S([interval(0,z),1]))[1] > 0)
        return False
    raise ValueError(tag)


def cover(tag, dl, dh, zl, zh, depth=0):
    d, z = interval(dl,dh), interval(zl,zh)
    try:
        passed = test(tag, d, z)
    except ValueError:
        passed = False
    if passed:
        stats[tag] += 1
        return
    if depth >= 60:
        raise ArithmeticError(tag, d, z)
    if (dh-dl)*8 >= zh-zl:
        m = (dh+dl)/2
        cover(tag, dl, m, zl, zh, depth+1)
        cover(tag, m, dh, zl, zh, depth+1)
    else:
        m = (zh+zl)/2
        cover(tag, dl, dh, zl, m, depth+1)
        cover(tag, dl, dh, m, zh, depth+1)


def main():
    for tag,dl,dh,zl,zh in [
        ("minus",0,20,0,1), ("right",16,20,0,1), ("exit",0,16,1,1),
        ("orientation",0,16,0,1), ("turn",0,16,0,1), ("sixth",0,16,0,1)]:
        cover(tag,A(dl)/100,A(dh)/100,A(zl),A(zh))
        print(tag,stats[tag],flush=True)


if __name__ == "__main__":
    main()

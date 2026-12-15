"""Interval certificates for the Ma--Chen periodic Weyl branch at E0.

Run with python-flint. Decimal strings specify exact rationals to enclose.
In a first-order series the independent variable is the change in alpha.
The coefficients of q = |x_1|^2 are computed by finite, explicit formulas
separately from this automatic differentiation. See coeff_notes.md.
"""
from fractions import Fraction
import flint
from flint import arb, acb, arb_series, acb_series

flint.ctx.prec = 192
flint.ctx.cap = 2
C = arb(199) / 200
ROOTS = [("0.92498839855651838", "0.92498839855651839", -1),
         ("0.98687944367840258", "0.98687944367840259", 1)]
REVERSALS = [("0.93261093009371449", "0.93261093009371450", -1),
             ("0.96358836713547290", "0.96358836713547291", 1)]


def real(z):
    return acb_series([z[0].real, z[1].real])


def imag(z):
    return acb_series([z[0].imag, z[1].imag])


def bar(z):
    return acb_series([z[0].conjugate(), z[1].conjugate()])


def require(test, name):
    if not test:
        raise ArithmeticError("Unresolved enclosure: " + name)


def geometry(alpha):
    theta = alpha * arb.pi() / 2
    t, s = theta.cos(), theta.sin()
    d = (1 - C*C*(1-t*t)).sqrt()
    rho = (1-C*C)/(d+C*t)
    M = C*(1-t*t)/d - 5*t
    v = rho * (alpha * arb(2).log()).exp()
    return t, s, d, rho, M, v


def reversal(alpha):
    """Quadratic numerator of p2 at b=3/100."""
    t, s, d, rho, M, v = geometry(alpha)
    b = arb(3)/100
    return 3*b*b-M*v*b+2*v*v


def coefficients(alpha, branch, sixth=False):
    t, s, d, rho, M, v = geometry(alpha)
    disc = M*M-24
    if disc[0] < 0:
        return None  # no real b branch in this interval
    if disc[0] > 0:
        root = disc.sqrt()
    else:
        # Restricted to the part where disc >= 0. Only the value is valid.
        require(not sixth, "separated b roots")
        root = arb_series([arb(0).union(abs(disc[0].upper()).sqrt())])
    b = v*(M+root)/6 if branch == "upper" else 4*v/(M+root)
    L = acb_series(rho*t) + acb_series(rho*s)*acb(0, 1)
    L2 = acb_series(v*t) + acb_series(v*s)*acb(0, 1)
    L3 = L*acb_series((alpha*arb(3).log()).exp())
    B = acb_series(b)
    D3 = (L3-L)*(L3-bar(L))/(C+L3)
    J = L**2*(C+bar(L))**3
    R = 1/(B+L2)
    T = -L2*R**2
    # x/r has fundamental 1 and third harmonic h*q + k*q^2 + O(q^3).
    g1 = acb_series(v/(2*rho*rho*d*(b*b+2*b*v*t+v*v)))
    h = -R/D3
    Q2 = J*g1**2+h*(2*R+bar(R))+T*g1
    ratio = acb_series(C*s/d)
    p4 = real(Q2)+imag(Q2)*ratio
    if not sixth:
        return p4[0].real, p4[1].real if disc[0] > 0 else None

    p0 = C+2*rho*t
    a = 1/b-p0
    require(M[0] > 0 and b[0] > 0 and a[0] > 0 and rho[0] > 0,
            "positive parameters")
    p2_b = (6*b-M*v)/(b*(b*b+2*b*v*t+v*v))
    P = L*(1-1/(C+L)**2)
    P3 = L3*(1-1/(C+L3)**2)
    K = -L**3/(C+L)**4
    require(abs(D3[0]) > 0 and P[0].imag > 0, "third mode and frequency pivots")
    L4 = L*acb_series((alpha*arb(4).log()).exp())
    S = 1/(B+L4)
    U = L2**2*R**3
    # On either b branch p2 is identically zero.
    k = -(P3*g1*h+2*h*(R+S+1/B)+T*g1)/D3
    g2 = -imag(Q2)/imag(P)
    Q3 = (2*J*g1*g2+K*g1**3+T*g2+U*g1**2
          + h*(2*T+bar(T))*g1+k*(2*R+bar(R))
          + 2*h*bar(h)*(1/B+bar(R)+S))
    p6 = real(Q3)+imag(Q3)*ratio
    omega0 = (rho.log()/alpha).exp()
    return {
        "rho": rho[0], "omega_H": omega0[0], "p_H": p0[0], "a_H": a[0],
        "b_plus": b[0], "M^2-24": disc[0], "Im P": P[0].imag,
        "|D3|": abs(D3[0]), "p4": p4[0].real, "p6": p6[0].real,
        "partial_b p2": p2_b[0], "d_alpha p4_on_curve": p4[1].real,
        "det d(p2,p4)/d(b,alpha)": p2_b[0]*p4[1].real,
    }


def evaluate(interval):
    return coefficients(arb_series([interval, 1]), "upper", sixth=True)


def cover(path, lo, hi, sign, derivative):
    """Count the terminal cells in a finite rational subdivision."""
    if hi-lo <= Fraction("0.002"):
        alpha = arb_series([arb(str(lo)).union(arb(str(hi))), 1])
        if path == "reversal":
            values = reversal(alpha)
        else:
            values = coefficients(alpha, path)
        if values is None:
            require(not derivative, "missing branch on derivative interval")
            return 1
        value = values[int(derivative)]
        if value is not None and sign*value > 0:
            return 1
    require(hi-lo > Fraction("1e-12"), "sign on "+path+" near "+str(lo))
    mid = (lo+hi)/2
    return (cover(path, lo, mid, sign, derivative)
            + cover(path, mid, hi, sign, derivative))


def full_range():
    M = geometry(arb_series([arb("0.9"), 1]))[4][0]
    require(M < arb(24).sqrt(), "no roots below 0.9")
    print("M(0.9) =", M.str(15), "< sqrt(24). M increases with alpha.")
    paths = {"upper": ["0.9", "0.92498", "0.925", "0.98687", "0.98689", "1"],
             "lower": ["0.9", "1"],
             "reversal": ["0.9", "0.9326", "0.93262", "0.96358", "0.9636", "1"]}
    print("path, interval, quantity, sign, number of terminal cells")
    for path, points in paths.items():
        for j, (lo, hi) in enumerate(zip(points, points[1:])):
            sign = (1, -1, -1, 1, 1)[j]
            derivative = (j % 2 == 1)
            count = cover(path, Fraction(lo), Fraction(hi), sign, derivative)
            print(path, lo, hi, "derivative" if derivative else "value", sign, count)


def main():
    print("python-flint", flint.__version__, "precision", flint.ctx.prec, "bits")
    print("c = 199/200")
    full_range()
    for left, right, direction in REVERSALS:
        print("b = 3/100, alpha in ["+left+", "+right+"]")
        fl, fr = [reversal(arb_series([arb(z), 1]))[0] for z in (left, right)]
        require(direction*fl < 0 and direction*fr > 0, "reversal endpoint signs")
        print("p2 numerator at endpoints =", fl.str(12), fr.str(12))
    for left, right, direction in ROOTS:
        print("alpha in ["+left+", "+right+"]")
        lo, hi = arb(left), arb(right)
        fl, fr = evaluate(lo)["p4"], evaluate(hi)["p4"]
        box = evaluate(lo.union(hi))
        print("p4(left)  =", fl.str(16, more=True))
        print("p4(right) =", fr.str(16, more=True))
        require(direction*fl < 0 and direction*fr > 0, "p4 endpoint signs")
        print("Enclosures along b_plus on this alpha interval")
        for label, val in box.items():
            print(label, "=", val.str(18, more=True))
            require(val.is_finite(), label)
            if label in ("d_alpha p4_on_curve", "det d(p2,p4)/d(b,alpha)"):
                require(direction*val > 0, label)
            elif label != "p4":
                require(val > 0, label)
    print("PASS: exactly two b_plus zeros of p4, none on b_minus, p6 positive at each.")
    print("PASS: exactly two direction reversals for b=3/100.")


if __name__ == "__main__":
    main()

"""Closed right half-strip Hill counts at the three center profiles and folds.

Uses the rigorous trial-profile and real Schur determinant
enclosures of ../fold/certify_fold.py; no complex root search is needed.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fold"))
import certify_fold as fold
from certify_fold import R, Q, alpha, b, c, qmax, roots, rho, confirm

lo, hi = R(".078"), R(".0792")
radius, cutoff, mean = R(".05"), R(".009"), R(".02")
M, Z, K = R("2.005"), R(".0142"), R(".0017")
target_err = R("2e-9")
d = R("1e-8")


def away():
    # |H(s)-p_H|=|s-ell| |s-conj(ell)| / |s+c|.
    omega_h = rho**(1/alpha)
    confirm(abs(roots.p_target-roots.pH) < target_err, "p target")
    confirm(rho < R(".081") and rho*roots.Z.imag > R(".08"), "Hopf pair")
    confirm(3*M**2/b < 26, "nonlinear operator")
    T, distance = R(".1"), R(".0077")
    large = (T-R(".081"))*R(".08")/(c+T)-target_err
    confirm(large > 26*qmax, "large symbols")
    confirm(T**(1/alpha-1)/alpha < 1, "inverse power Lipschitz bound")
    confirm(omega_h-hi/2 > distance and 3*lo/2-omega_h > distance,
            "zeroth and higher harmonics")
    confirm(cutoff-abs(lo.union(hi)-omega_h) > distance, "first harmonics")
    small = distance*(R(".16")-distance)/(c+T)-target_err
    confirm(small > 26*qmax, "small symbols outside the central disk")
    print("Diagonal lower bounds (large/small symbols)", large.str(8),
          small.str(8), "vs", (26*qmax).str(5))


def schur():
    # Analytic continuation on |lambda|<=radius, |eta|<=mean.
    ds = R(".055")
    confirm(alpha*(lo-radius)**(alpha-1)*radius < ds, "nonzero symbol shift")
    confirm(mean < ds and cutoff**alpha < mean, "mean range")
    t = (3*lo-radius)**alpha
    gap = (t-rho)**2/(c+t)-target_err
    U = 3*M**2/(b-ds)
    mu = qmax*U/gap
    confirm(gap > R(".0097") and U < 29 and mu < R(".103"), "tail contraction")
    confirm(2*(2/b-26*roots.y_scale) > 26*(2*mu/(1-mu)+roots.y_scale),
            "nonzero radial column at zero shift")
    # First diagonal at zero by the exact unshifted first equation.
    confirm(M**3/(2*b) < 9, "first harmonic")
    I = roots.lo.union(roots.hi)
    confirm(abs(1-1/(c+I*roots.Z)**2) < R(".17"), "unshifted H derivative")
    diagonal = 9*qmax+R(".17")*ds+ds**2/(c**2*(c-ds))
    matrix = diagonal+qmax*U/(1-mu)
    lipschitz = 2*qmax*M**2/(b*(b-mean)*(1-mu)**2)
    confirm(matrix < Z and lipschitz < K, "Schur matrix bounds")
    print("Odd tail gap and contraction",gap.str(8),mu.str(8))
    print("Matrix norm and mean Lipschitz bound",matrix.str(8),lipschitz.str(8))


def coefficients():
    t = (d/radius)**2
    err0, err1 = (Z**2/radius**n*t/(1-t) for n in (1,2))
    print("Cauchy errors for E0 and A",err0.str(7),err1.str(7))
    width = Q("1e-21")
    for value, sign, lower, upper in [
            ("1.0030365550273450",  1, "1.39", "1.41"),
            ("1.9187215285232366", -1, "-1.59", "-1.57"),
            ("3.2354879761845729",  1, "6.51", "6.54")]:
        center = Q(value)*Q("1e-5")
        left, right = (fold.profile(center+j*width)[0]-roots.p_target
                       for j in (-1,1))
        confirm(sign*left < 0 and sign*right > 0, "profile crossing")
        data = fold.profile(center,width)
        omega = data[2]**(1/alpha)
        confirm(lo < omega < hi, "frequency")
        plus, minus = (fold.determinant(data,k*d,R(0)) for k in (1,-1))
        e0 = (plus-minus)/(2*d)+R(0,err0.upper())
        A = (plus+minus)/(2*d**2)+R(0,err1.upper())
        confirm(R(lower) < 10**11*e0 < R(upper), "constant term")
        confirm(R("1e-11") < sign*e0 < R("7e-11") and
                R(".027") < A < R(".029"), "linear comparison")
        print("u center", value,"endpoint signs",left.str(7),right.str(7))
        print("omega",omega.str(13),"1e11 E0",(10**11*e0).str(9),"A",A.str(9))


def rouche():
    small = R("1e-12")
    t = cutoff/radius
    remainder = Z**2/radius**2*t/(1-t)+2*Z*K/radius*small**(alpha-1)
    confirm(remainder < R(".020"), "error ratio")
    confirm((R(".027")-remainder)*cutoff > R("7e-11"), "outer semicircle")
    confirm((R(".029")+remainder)*small < R("1e-11"), "inner half-disk")
    confirm(R("1e-11")/R(".029") > small and R("7e-11")/R(".027") < cutoff,
            "linear zero modulus")
    print("Uniform remainder / |lambda| on half-annulus",remainder.str(10))


def folds():
    # Use the two q enclosures computed in ../fold/certify_fold.py. A is enclosed again
    # by the same two-sample bound as for the center profiles.
    t = (d/radius)**2
    err = Z**2/radius**2*t/(1-t)
    for center in ("0.0000140391070270192053538575571952",
                   "0.0000269920932754808591947667756873"):
        data = fold.profile(Q(center),fold.width)
        omega = data[2]**(1/alpha)
        confirm(lo < omega < hi and abs(data[0]-roots.pH) < target_err,
                "fold exterior gap hypotheses")
        plus,minus = (fold.determinant(data,k*d,R(0)) for k in (1,-1))
        A = (plus+minus)/(2*d**2)+R(0,err.upper())
        confirm(R(".027") < A < R(".029"), "fold linear coefficient")
        print("Fold omega",omega.str(12),"p-pH",(data[0]-roots.pH).str(8),
              "A",A.str(9))
    small = R("1e-12")
    confirm(2*alpha > 1 and small**alpha/mean < R(".1"), "angular series")
    remainder = 6*Z**2*small**(2*alpha-1)/(mean**3*R(".9")**4)
    lead = 2*R(".027")*(1-alpha)/R.pi()
    confirm(remainder < lead, "imaginary part at folds")
    print("Fold scaled angular remainder",remainder.str(8),"vs",lead.str(8))


if __name__ == "__main__":
    fold.constants()
    away()
    schur()
    coefficients()
    rouche()
    folds()
    print("PASS: 0, 1, 0 growing Hill exponents at the center, one at each fold")
    print("using fold:finite. Only the phase mode remains on the imaginary axis.")

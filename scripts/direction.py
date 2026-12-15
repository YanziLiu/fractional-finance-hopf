"""Export the branch direction and harmonic thresholds.

These curves are evaluations of the analytic formulas in the manuscript.
For certified root bounds and global sign tests run proof/certify.py.
"""
from pathlib import Path
import csv
import numpy as np
from scipy.optimize import brentq

base = Path(__file__).resolve().parents[1]
results = base / "results"
c = 0.995
b0 = 0.03
limit = 2*np.sqrt(6)


def threshold(alpha):
    """Solve M=2 sqrt(6) explicitly for c at fixed alpha."""
    t = np.cos(np.pi*alpha/2)
    w = 1-t*t
    k = limit+5*t
    return k/np.sqrt(w*(w+k*k))


def geometry(alpha):
    theta = alpha*np.pi/2
    t, s = np.cos(theta), np.sin(theta)
    d = np.sqrt(1-c*c*s*s)
    rho = (1-c*c)/(d+c*t)
    v = 2**alpha*rho
    M = c*s*s/d-5*t
    return t, s, d, rho, v, M


def p2(alpha):
    t, _, _, _, v, M = geometry(alpha)
    return (3*b0*b0-M*v*b0+2*v*v)/(b0*(b0*b0+2*b0*v*t+v*v))


def both_branches(alpha):
    t, s, d, rho, v, M = geometry(alpha)
    disc = M*M-24
    radical = np.sqrt(np.where(abs(disc)<1e-11,0,disc))  # double root at the endpoint
    upper = v*(M+radical)/6
    lower = 4*v/(M+radical)
    ell = rho*(t+1j*s)
    L2, L3 = 2**alpha*ell, 3**alpha*ell
    P = ell*(1-1/(c+ell)**2)
    D3 = L3+1/(c+L3)-c-2*rho*t
    J = ell**2/(c+ell)**3

    def p4(b):
        R = 1/(b+L2)
        g1 = -R.imag/P.imag
        beta = -R/D3
        Q2 = J*g1*g1+beta*(2*R+R.conjugate())-L2*R**2*g1
        return (Q2-P*Q2.imag/P.imag).real

    return lower, upper, p4(lower), p4(upper)


def table(name, header, rows):
    with (results/("direction_"+name+".csv")).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    results.mkdir(exist_ok=True)
    amin = 2/np.pi*np.arccos((2*np.sqrt(3)-np.sqrt(6))/6)
    ac = brentq(lambda x:threshold(x)-c, amin, 1, xtol=1e-15)
    turns = [brentq(p2, lo, hi, xtol=1e-15) for lo, hi in ((.93,.94),(.96,.97))]
    zeros = [brentq(lambda x:both_branches(x)[3], lo, hi, xtol=1e-15)
             for lo, hi in ((.92,.93), (.98,.99))]
    table("points", ["event", "alpha", "c", "b"],
          [("limiting_order", amin, 1, ""), ("double_b_root", ac, c, both_branches(ac)[1])]
          + [("p2_zero", x, c, b0) for x in turns]
          + [("p4_zero_on_upper", x, c, both_branches(x)[1]) for x in zeros])
    grid = np.linspace(amin, 1, 500)
    thresh = threshold(grid)
    table("threshold", ["alpha", "c_threshold"], zip(grid,thresh))
    sample = np.unique(np.r_[np.linspace(.89, 1, 700), turns])
    coeff = p2(sample)
    table("reversals", ["alpha", "p2_at_b_0.03_c_0.995"], zip(sample,coeff))
    # Resolve the square-root singularity where the two b branches meet.
    along = np.unique(np.r_[ac+(1-ac)*np.linspace(0,1,800)**2, zeros])
    bm, bp, qm, qp = both_branches(along)
    scaled = bp**3*qp
    table("branches", ["alpha","b_minus","b_plus","p4_minus","p4_plus","b_plus_cubed_p4_plus"],
          zip(along, bm, bp, qm, qp, scaled))


if __name__ == "__main__":
    main()

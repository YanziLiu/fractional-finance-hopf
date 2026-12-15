"""Tabulate the degeneracy arc and splitting law.
The floating-point samples below serve only for display.
For certified bounds see proof/locus/arc.py and proof/locus/station.py.
"""
from pathlib import Path
import csv
import numpy as np
from scipy.optimize import brentq

base = Path(__file__).resolve().parents[1]
results = base / "results"
critical = 0.9926132031848536
dcrit = 0.1376087785103264
split = 0.6468304666213907


def point(d, z):
    t = d*z
    s, k = np.sqrt(1-t*t), np.sqrt(1-d*d)
    c = k/s
    alpha = 2*np.arccos(t)/np.pi
    m,n = 2**alpha,3**alpha
    R = k*s-5*d*t
    r = 1-c*z
    u = 1+(n-1)*r
    y,g = d*d*u-k*k, k*(1+u)
    D = (n-1)*((n-1)**2*t*t+(n+1)**2*s*s)
    e = ((n-1)*z*y-(n+1)*s*g)/D
    f = (-(n-1)*d*t*g-(n+1)*s*y)/D
    B = (R+np.sqrt(R*R-24*d*d))/6
    X = B+d*t
    last = ((c+d*r*t)*(X*X-d*d*s*s)+2*d*d*r*s*s*X)/(X*X+d*d*s*s)
    W = z*(2*d*d-1)+2*k*s-4*((3*X*X-d*d*s*s)*e+4*X*s*f)-2*last
    return W,alpha,c,m*r*B


def solve(func, lo, hi):
    return brentq(func, lo, hi, xtol=5e-16)


end = solve(lambda d:point(d,1)[0],.15,.16)


def arc(d):
    z = 0 if d == 0 else 1 if d == end else solve(lambda z:point(d,z)[0],0,1)
    return (d,z,*point(d,z)[1:])


def crossings(c):
    f = lambda d:arc(d)[3]-c
    return arc(solve(f,dcrit,end)),arc(solve(f,0,dcrit))


def table(name, header, rows):
    with (results/("locus_"+name+".csv")).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    results.mkdir(exist_ok=True)
    cfix = 0.995
    L,R = crossings(cfix)
    _,_,ac,cc,bc = arc(dcrit)
    ds = np.unique(np.r_[np.linspace(0,end,900),dcrit,L[0],R[0]])
    vals = np.array([arc(d) for d in ds])
    table("arc",["d","z","alpha","c","b_plus","limiting_endpoint"],
          [(*row,int(row[0] in (0,end))) for row in vals])
    alpha,c,b = vals[:,2:].T
    delta = np.unique(np.r_[(1-critical)*np.linspace(0,1,280)**2,cfix-critical])
    gap = [0]
    for e in delta[1:-1]:
        lo, hi = crossings(critical+e)
        gap.append(hi[2]-lo[2])
    gap = np.r_[gap,1-alpha[-1]]
    approx = 2*split*np.sqrt(delta)
    table("split",["c_minus_critical","alpha_gap","leading_sqrt","limiting_endpoint"],
          zip(delta,gap,approx,delta==delta[-1]))


if __name__ == "__main__":
    main()

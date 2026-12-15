"""Controlled periodic profiles on two saving-rate sections, with m3=0, tau=10.
Use the Chebyshev grid to seed solves, then refine using the N=23 Fourier system.
"""
from pathlib import Path
import csv
import sys
import numpy as np
from numpy.polynomial import Chebyshev

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base / 'proof' / 'control'))
from ctrl_cert import (R, acb, N, M5, alpha, b, c, h, hermitian, mid, pH,
                       powers, rho, scale, step, target)

data = base / 'results'


def solve(u, gain):
    q = h*u
    s = rho.mid()
    y = [acb(1)] + [acb(0)]*((N-1)//2)
    for _ in range(24):
        t, v, _ = step(q, M5*gain, s, y, N)
        s, y = t.mid(), list(map(mid, v))
    _, _, p = step(q, M5*gain, s, y, N)
    return ((p-pH)/scale).mid(), s, y


def refine(seed, gain, level):
    x, u = R(str(seed+1e-5)), R(str(seed))
    f = solve(x, gain)[0]-level
    for _ in range(7):
        value, s, y = solve(u, gain)
        gap = (value-level).mid()
        if abs(gap) < R('1e-32'):
            return u, s, y, gap
        x, u, f = u, (u-gap*(u-x)/(gap-f)).mid(), gap
    raise ArithmeticError('Level crossing did not converge')


def harmonics(u, s, y):
    # D^alpha x = z+(y-a)x + m5 (x-w)^5. The constant demand is removed.
    x = [(h*u).sqrt()*v for v in y]
    xx = hermitian(x)**2
    for j in range(N+1):
        n = 2*j
        yield 'y_minus_1_over_b', n, -xx[N+j]/(b+s*powers[n])
    for j, v in enumerate(x):
        n = 2*j+1
        zeta = s*powers[n]
        yield 'x', n, v
        yield 'z', n, -v/(c+zeta)
        yield 'w', n, v/(1+10*zeta)


def fmt(a):
    return a.mid().str(36, radius=False)


def main():
    grid = np.loadtxt(data/'ctrl_samples.csv', delimiter=',', skiprows=1)
    rows = []
    for gain in (R(0), R('.03'), R('.06')):
        us, _, values = grid[grid[:,1] == float(gain)].T
        poly = Chebyshev.fit(us, values, len(us)-1, domain=[0,3.5])
        for level in (target, R('6.64')):
            seeds = sorted(v.real for v in (poly-float(level)).roots()
                           if abs(v.imag) < 1e-10 and 0 < v.real < 3.5)
            for j, seed in enumerate(seeds, 1):
                u, s, y, gap = refine(seed, gain, level)
                omega = s**(1/alpha)
                prefix = (fmt(gain), fmt(level), j, fmt(u), fmt(omega))
                print(float(gain), float(level), j, 'u', float(u),
                      'A1', float(2*(h*u).sqrt()), 'level residual', float(gap),
                      'interpolation error', poly(float(u))-float(level))
                for name, n, v in harmonics(u, s, y):
                    rows.append((*prefix, name, n, fmt(v.real), fmt(v.imag)))
    with (data/'gain_profiles.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow('kappa level root u omega component n real imag'.split())
        writer.writerows(rows)


if __name__ == '__main__':
    main()

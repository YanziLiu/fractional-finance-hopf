"""Independent nodal collocation on the three original Weyl equations.

Run after scripts/profiles.py. No Fourier-profile data enter the solves.
All computations here are approximate (224-bit, using FLINT midpoint solves).
The interval proofs in proof/ are separate.
"""
import csv
from pathlib import Path
from flint import arb as R, acb as C, arb_mat as Mat, ctx

ctx.prec = 224
base = Path(__file__).resolve().parents[1]
out = base / 'results'
a0, b, c, alpha = map(R, ('1.0958231080594167764389',
                          '0.477486184074638980674727',
                          '0.995', '0.986280832922673400621408'))
pi, h = R.pi(), R('1e-5')
grids = (17, 25, 33, 41)
labels = ('root_1', 'root_2', 'root_3', 'maximum', 'minimum')
names = ('x', 'y_minus_1_over_b', 'z')


def phase(t):
    sn, cs = t.sin_cos()
    return C(cs, sn)


def solve(jac, rhs):
    return jac.solve(Mat(len(rhs), 1, rhs), algorithm='approx').entries()


class Grid:
    def __init__(self, m):
        self.m, self.size = m, 3*m+2
        self.w = [phase(2*pi*j/m) for j in range(m)]
        self.mult = [R(n)**alpha * phase(pi*alpha/2) for n in range(1, m//2+1)]
        kernel = [(2*sum((s*self.w[n*k % m]).real
                         for n, s in enumerate(self.mult, 1))/m).mid()
                  for k in range(m)]
        self.d = [[kernel[j-k] for k in range(m)] for j in range(m)]
        self.D = Mat(self.d)

    def deriv(self, v):
        m = self.m
        return (self.D * Mat(m, 3, [v[j+k*m] for j in range(m)
                                     for k in range(3)])).tolist()

    def system(self, v, r):
        """Return F(v,r) and its analytic Jacobian J=F_v."""
        m, N = self.m, self.size
        s, a = v[-2:]
        residual, J = [R(0)]*N, Mat(N, N)
        residual[-2] = -r
        for j, (dx, dy, dz) in enumerate(self.deriv(v)):
            x, y, z = v[j], v[j+m], v[j+2*m]
            residual[j] = s*dx-z-(y-a)*x
            residual[j+m] = s*dy-1+b*y+x*x
            residual[j+2*m] = s*dz+x+c*z
            for k, d in enumerate(self.d[j]):
                J[j,k] = J[j+m,k+m] = J[j+2*m,k+2*m] = s*d
            J[j,j] += a-y
            J[j,j+m], J[j,j+2*m] = -x, -1
            J[j+m,j], J[j+m,j+m] = 2*x, J[j+m,j+m]+b
            J[j+2*m,j], J[j+2*m,j+2*m] = 1, J[j+2*m,j+2*m]+c
            J[j,N-2], J[j+m,N-2], J[j+2*m,N-2] = dx, dy, dz
            J[j,N-1] = x
            J[N-2,j], J[N-1,j] = self.w[j].real/m, self.w[j].imag/m
            residual[-2] += x*J[N-2,j]
            residual[-1] += x*J[N-1,j]
        return residual, J

    def event(self, label, u0):
        """Amplitude parametrization. Locate roots of a-a0 or a' by Newton."""
        m, N = self.m, self.size
        fold = label in ('maximum', 'minimum')
        r = (h*u0).sqrt().mid()
        x = [2*r*w.real for w in self.w]
        v = x + [1/b]*m + [-t for t in x] + [R('0.081'), a0]
        for outer in range(15):
            for inner in range(12):
                F, J = self.system(v, r)
                defect = max(abs(t).mid() for t in F)
                if defect < R('1e-55'):
                    break
                diff = solve(J, F)
                v = [(t-d).mid() for t, d in zip(v, diff)]
            else:
                raise RuntimeError('nodal Newton stalled', m, label, defect)
            vp = solve(J, [0]*(N-2)+[1,0])
            if fold:
                # J v'' = -F_vv[v',v'] since r enters linearly.
                rhs = [R(0)]*N
                for j, (dx, dy, dz) in enumerate(self.deriv(vp)):
                    xp, yp, sp, ap = vp[j], vp[j+m], vp[-2], vp[-1]
                    rhs[j] = 2*(xp*(yp-ap)-sp*dx)
                    rhs[j+m] = -2*(xp*xp+sp*dy)
                    rhs[j+2*m] = -2*sp*dz
                vpp = solve(J, rhs)
                step = -vp[-1]/vpp[-1]
            else:
                step = (a0-v[-1])/vp[-1]
            if abs(step).mid() < R('1e-40'):
                return v, dict(m=m, event=label, u=r*r/h, q=r*r, A1=2*r,
                               omega=v[-2]**(1/alpha), sigma=v[-2], a=v[-1],
                               L=(a0-v[-1])*10**10, da_dr=vp[-1],
                               d2a_dr2=vpp[-1] if fold else '', nodal=defect)
            r = (r+step).mid()
            v = [(t+step*d).mid() for t,d in zip(v,vp)]
        raise RuntimeError('event Newton stalled', m, label)

    def coeffs(self, samples):
        m = self.m
        return [sum(t*self.w[(-n*j) % m] for j,t in enumerate(samples))/m
                for n in range(m//2+1)]

    def check(self, v):
        """Direct evaluation on 4m shifted phases using interpolant coefficients."""
        m = self.m
        x, y, z = v[:m], v[m:2*m], v[2*m:3*m]
        s, a = v[-2:]
        G = [self.coeffs(t) for t in (x, [t-1/b for t in y], z)]
        W = [phase(pi*k/(4*m)) for k in range(8*m)]
        err = [R(0)]*3
        for k in range(1, 8*m, 2):
            vals, ders = [], []
            for g in G:
                terms = [t*W[n*k % (8*m)] for n,t in enumerate(g[1:], 1)]
                vals.append(g[0].real+2*sum(t.real for t in terms))
                ders.append(2*s*sum((t*d).real for t,d in zip(terms,self.mult)))
            X, Y, Z = vals
            Y += 1/b
            defects = (ders[0]-Z-(Y-a)*X, ders[1]-1+b*Y+X**2, ders[2]+X+c*Z)
            err = [max(t,abs(e).mid()) for t,e in zip(err, defects)]
        sq = self.coeffs([t*t for t in x])
        metrics = dict(offgrid=max(err), defect_x=err[0], defect_y=err[1],
                       defect_z=err[2], var_x=sq[0].real-G[0][0].real**2,
                       mean_deficit=-G[1][0].real, lag_deg=(sq[2]/(-G[1][2])).arg()*180/pi)
        return G, metrics


def read_n15(suffix):
    with (out / f'profiles_{suffix}.csv').open() as f:
        return [row for row in csv.DictReader(f) if row['N']=='15']


def compare(events, spectra):
    """Compare only after all nodal solves, using the same x_1>0 phase."""
    prev = {row['event']:row for row in read_n15('events')}
    coeff = {(f"root_{row['root']}",row['component'],int(row['n'])):
             C(R(row['real']),R(row['imag'])) for row in read_n15('fourier')}
    for row in events:
        label = row['event']
        ref = prev[label]
        for k in ('u','A1','omega'):
            row['diff_'+k] = abs(row[k]-R(ref[k]))
        row['diff_L'] = abs(row['L']-R(ref['1e10_p_minus_pstar']))
        G = spectra[row['m'],label]
        for name, g in zip(names, G):
            row['diff_'+name] = ''
            if label.startswith('root'):
                row['diff_'+name] = sum(
                    (2 if n else 1)*abs((g[n] if n<len(g) else C(0))-
                                       coeff.get((label,name,n),C(0)))
                    for n in range(max(len(g),31)))
    refgap = (R(prev['maximum']['1e10_p_minus_pstar'])-
              R(prev['minimum']['1e10_p_minus_pstar']))/10**10
    for m in grids:
        levels = {row['event']:row['L'] for row in events if row['m']==m}
        gap = (levels['maximum']-levels['minimum'])/10**10
        yield dict(m=m, gap=gap, gap_n15=refgap, diff_gap=abs(gap-refgap))


def save(suffix, rows):
    def fmt(v):
        return v.mid().str(45, radius=False) if isinstance(v, R) else v
    with (out / f'collocation_{suffix}.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:fmt(v) for k,v in row.items()})


def main():
    events, spectra, modes = [], {}, []
    for m in grids:
        grid = Grid(m)
        for label,u0 in zip(labels,(1,2,3,R('1.4'),R('2.7'))):
            v, row = grid.event(label,u0)
            # At crossings evaluate the residual at exactly the target a0.
            check_v = v[:-1]+[a0] if label.startswith('root') else v
            G, metrics = grid.check(check_v)
            row.update(metrics)
            events.append(row)
            spectra[m,label] = G
            for name,g in zip(names,G):
                modes.extend(dict(m=m,event=label,component=name,n=n,
                                  real=t.real,imag=t.imag) for n,t in enumerate(g))
    gaps = list(compare(events,spectra))
    save('events',events)
    save('gap',gaps)
    save('spectrum',modes)
    for row in events[-5:]:
        print(row['event'], {k:'%.6g'%float(v) for k,v in row.items()
                             if isinstance(v,R)})


if __name__ == '__main__':
    main()

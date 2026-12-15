"""Open-loop Fourier continuation and periodic solutions.

N denotes the largest odd harmonic of x. All products are formed without
aliasing before projection. Fixed-data parameters are read from decimal
strings. Separate interval proofs certify fold heights.
"""
from pathlib import Path
from functools import lru_cache
import csv
import mpmath as mp
import numpy as np

root = Path(__file__).resolve().parents[1]
data = root / "results"
mp.mp.dps = 50
a0 = mp.mpf("1.0958231080594167764389")
b = mp.mpf("0.477486184074638980674727")
c = mp.mpf("0.995")
alpha = mp.mpf("0.986280832922673400621408")
h = mp.mpf("1e-5")
C = mp.mpf("209421.266856497242811539")
th = mp.pi*alpha/2
rho = mp.sqrt(1-c*c*mp.sin(th)**2)-c*mp.cos(th)
pH = c+2*rho*mp.cos(th)
pstar = 1/b-a0
scale = C*h**3
modes = (9,15)


@lru_cache(None)
def symbol(j):
    return mp.mpc(0,j)**alpha if j else mp.mpc(0)


def products(Y, sigma, N):
    """Return R_b(Y^2) including its mean and all modes through 2N."""
    R = {}
    for j in range(0,2*N+1,2):
        R[j] = sum(Y[i]*Y[j-i] for i in Y if j-i in Y)/(b+sigma*symbol(j))
        if j:
            R[-j] = R[j].conjugate()
    return R


@lru_cache(None)
def solve(u,N):
    """Normalized scalar Weyl equation at q = h*u, including frequency."""
    q = h*u
    Y = {j:mp.mpc(int(abs(j)==1)) for j in range(-N,N+1,2)}
    pos = range(1,N+1,2)
    sigma, p = rho, pH
    for it in range(60):
        R = products(Y,sigma,N)
        F = {j:q*sum(Y[i]*R[j-i] for i in Y) for j in pos}
        H = {j:sigma*symbol(j)+1/(c+sigma*symbol(j)) for j in pos}
        err = max(abs((H[j]-p)*Y[j]+F[j]) for j in pos)
        if err < mp.mpf("1e-39"):
            return p,sigma,Y,R,err
        for j in range(3,N+1,2):
            Y[j] = -F[j]/(H[j]-p)
            Y[-j] = Y[j].conjugate()
        p = (H[1]+F[1]).real
        Hp = symbol(1)*(1-1/(c+sigma*symbol(1))**2)
        sigma -= (H[1]+F[1]).imag/Hp.imag
    raise ArithmeticError((u,N,err))


def levels(u,N):
    return (solve(u,N)[0]-pstar)*10**10


def slope(u,N):
    du = mp.mpf("1e-5")
    m2,m1,p1,p2 = [levels(u+k*du,N) for k in (-2,-1,1,2)]
    return (m2-8*m1+8*p1-p2)/(12*du)


def stationary_and_roots(N):
    crossings = [mp.findroot(lambda u:levels(u,N),(mp.mpf(l),mp.mpf(r)),tol=mp.mpf("1e-28"))
                 for l,r in (("0.9","1.1"),("1.8","2.0"),("3.1","3.3"))]
    turns = [mp.findroot(lambda u:slope(u,N),(mp.mpf(l),mp.mpf(r)),tol=mp.mpf("1e-22"))
             for l,r in (("1.3","1.5"),("2.5","2.8"))]
    return crossings,turns


def profiles(u,N):
    p,sigma,Y,R,err = solve(u,N)
    r = mp.sqrt(h*u)
    X = {j:r*Y[j] for j in Y}
    V = {j:-r*r*R[j] for j in R}
    Z = {j:-X[j]/(c+sigma*symbol(j)) for j in X}
    return X,V,Z


def render(profile,phi):
    return np.array([sum(complex(v)*np.exp(1j*j*phi) for j,v in D.items()).real
                     for D in profile])


def write_table(name,header,rows):
    with (data/("profiles_"+name+".csv")).open("w",newline="") as file:
        out = csv.writer(file)
        out.writerow(header.split())
        out.writerows([mp.nstr(v,30) if isinstance(v,mp.mpf) else v for v in row]
                      for row in rows)


def collect():
    events,rows,coeffs,compare = [],[],[],[]
    profiles_by_N = {}
    for N in modes:
        cross,turn = stationary_and_roots(N)
        profiles_by_N[N] = []
        for i,u in enumerate(cross+turn):
            p,sigma,Y,R,err = solve(u,N)
            omega = sigma**(1/alpha)
            event = ("root_1","root_2","root_3","maximum","minimum")[i]
            row = [N,event,u,h*u,2*mp.sqrt(h*u),omega,2*mp.pi/omega,
                   p,1/b-p,levels(u,N),err]
            print(" ".join(mp.nstr(v,16) if isinstance(v,mp.mpf) else str(v) for v in row))
            events.append(row)
            if i<3:
                profile = profiles(u,N)
                profiles_by_N[N].append(profile)
                for label,comp in zip(("x","y_minus_1_over_b","z"),profile):
                    for j in sorted(comp):
                        if j>=0:
                            coeffs.append([N,i+1,label,j,comp[j].real,comp[j].imag])
        print("Fold width",mp.nstr(solve(turn[0],N)[0]-solve(turn[1],N)[0],16))
        for k in range(121):
            u = mp.mpf("0.5")+mp.mpf(k)/40
            p,sigma,Y,R,err = solve(u,N)
            rows.append([N,u,h*u,levels(u,N),(p-pH)/scale,u**3-6*u*u+11*u,sigma**(1/alpha),err])
    for i,(small,large) in enumerate(zip(*profiles_by_N.values())):
        j = i+5
        normdiff = [sum(abs(X.get(n,0)-Y[n]) for n in Y) for X,Y in zip(small,large)]
        compare.append([i+1,abs(events[j][4]-events[i][4]),
                        abs(events[j][5]-events[i][5]),*normdiff])
    print("N=9 vs 15 maximum differences (A1, omega, Wiener x,y,z)",
          [mp.nstr(max(column),5) for column in list(zip(*compare))[1:]])
    write_table("comparison","root A1_abs omega_abs x_Wiener y_Wiener z_Wiener",compare)
    write_table("events","N event u q A1 omega period p a 1e10_p_minus_pstar projected_residual",events)
    write_table("fourier","N root component n real imag",coeffs)
    write_table("branch","N u q 1e10_p_minus_pstar scaled_level cubic omega projected_residual",rows)
    waves,ts = [],np.linspace(0,160,1601)
    for i,(profile,u) in enumerate(zip(profiles_by_N[N],cross)):
        omega = float(solve(u,N)[1]**(1/alpha))
        xt,vt,zt = render(profile,omega*ts)
        waves.extend([[i+1,t,x,v,z] for t,x,v,z in zip(ts,xt,vt,zt)])
    write_table("time","root t x y_minus_1_over_b z",waves)


if __name__ == "__main__":
    data.mkdir(exist_ok=True)
    collect()

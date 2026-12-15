"""Frequency continuation and data for the second finite region.

The curves and roots are numerical. The corresponding validation
uses the full Fourier equations in proof/window/certify_window.py.
"""
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import brentq

project = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(project/"proof"/"window"))
from jet import jet

alpha,c = .96,.995
zeta = 1j**alpha
rho = (1-c*c)/(np.sqrt(1-c*c*zeta.imag**2)+c*zeta.real)
pH = c+2*rho*zeta.real
bstar = .2678
j2,j4,j6 = jet(bstar,c,pH,*[rho*zeta*n**alpha for n in range(1,5)])
props = ["b","sigma","q","A1","omega","period","p","a","1e6_delta"]


def branch(b,sigma,N=17):
    """Evaluate q and p, removing the investment mean inside the iteration."""
    n = np.arange(-N,N+1,2)
    s = sigma*(1j*n)**alpha
    H = s+1/(c+s)
    k = np.arange(-2*N,2*N+1,2)
    R = 1/(b+sigma*(1j*k)**alpha)
    R[N] = 0
    E = np.array(abs(n)==1,dtype=complex)
    i = (N+1)//2
    Y = E
    ImH = sigma*zeta.imag*(1-1/abs(c+sigma*zeta)**2)
    if sigma==rho:
        return 0.,pH
    for _ in range(50):
        B = np.convolve(Y,Y)
        F = np.convolve(Y,B*R)[N:-N]
        q = -ImH/F[i].imag
        pi = H[i].real+q*F[i].real
        F[abs(n)==1] = 0
        new = E-q*F/np.where(abs(n)==1,1,H-pi)
        if np.sum(abs(new-Y)) < 2e-15:
            return q,pi+q*B[N].real/b
        Y = new
    raise ArithmeticError("Projected fixed point failed to converge.")


def point(b,sigma,N=17):
    q,p = branch(b,sigma,N)
    omega = sigma**(1/alpha)
    return [b,sigma,q,2*np.sqrt(q),omega,2*np.pi/omega,p,1/b-p,(p-pH)*1e6]


def level(b,sigma):
    return (branch(b,sigma)[1]-pH)*1e6


def derivative(b,s,h=2.5e-5):
    return (level(b,s-2*h)-8*level(b,s-h)+8*level(b,s+h)-level(b,s+2*h))/(12*h)


def folds():
    # Continue in sigma. The two visible fold arcs join smoothly on this path.
    lo = brentq(lambda s:derivative(.2668,s),rho+.001,.0665)
    hi = brentq(lambda s:derivative(.2668,s),.0665,.078)
    rows = []
    for sigma in np.linspace(lo,hi,161):
        b = brentq(lambda cost:derivative(cost,sigma),.265,.273,xtol=1e-10)
        rows.append(point(b,sigma))
    return np.array(rows)


def section_folds(b):
    extrema = [brentq(lambda s:derivative(b,s),lo,hi,xtol=1e-10)
               for lo,hi in [(rho+.001,.0665),(.0665,.078)]]
    return np.array([point(b,s) for s in extrema])


def map_markers():
    """Count intersections on the continued arcs at the two printed numerals."""
    rows = []
    for b,u in ((.26827,5.64),(.2693,2.3)):
        breaks = [rho,*section_folds(b)[:,1],.079]
        for left,right in zip(breaks[:-1],breaks[1:]):
            if (level(b,left)-u)*(level(b,right)-u)<0:
                s = brentq(lambda sigma:level(b,sigma)-u,left,right)
                rows.append(point(b,s))
    return np.array(rows)


def intersections():
    rows = []
    for N in (11,17):
        for left,right in ((rho,.061),(.061,.072),(.072,.079)):
            sigma = brentq(lambda s:(branch(bstar,s,N)[1]-pH)*1e6-4,left,right,xtol=1e-14)
            rows.append([N,*point(bstar,sigma,N)])
    return np.array(rows)


def csv_data(name,columns,values):
    with (project/"results"/("window_"+name+".csv")).open("w",newline="") as handle:
        w = csv.writer(handle)
        w.writerow(columns)
        w.writerows(values)


def surface():
    bs = np.linspace(.2673,.26995,24)
    rows = []
    for b in bs:
        # Crop after the last point of interest for each section.
        end = brentq(lambda s:level(b,s)-12,.0735 if b<.269 else .068,.086)
        rows.append([point(b,s) for s in np.linspace(rho,end,72)])
    rows = np.array(rows)
    csv_data("surface",props,rows.reshape(-1,len(props)))


if __name__=="__main__":
    arcs = folds()
    cut = np.array([point(bstar,s) for s in np.linspace(rho,.079,321)])
    q = cut[:,2]
    cubic = 1e6*q*(j2+q*(j4+j6*q))
    cut = np.column_stack([cut,cubic])
    roots = intersections()
    csv_data("folds",props,arcs)
    csv_data("section_folds",props,section_folds(bstar))
    csv_data("map_markers",props,map_markers())
    csv_data("slice",props+["1e6_Taylor"],cut)
    csv_data("roots",["N"]+props,roots)
    print("p2,p4,p6",j2,j4,j6)
    print("max absolute differences at float64 precision (A1,omega) for N=11 versus 17",
          abs(roots[:3,4:6]-roots[3:,4:6]).max(axis=0))
    surface()

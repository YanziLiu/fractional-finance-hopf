"""Compute controlled response and sensitivity tables from Fourier evaluations.

For inequalities and event brackets, run proof/control/ctrl_cert.py separately.
"""
import sys,csv
from pathlib import Path
import numpy as np
from numpy.polynomial import Chebyshev
from scipy.optimize import brentq
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'proof'/'control'))
from ctrl_cert import R, enclose, scale, target, h

level=float(target)
df=1.e-11/float(scale)
kf,kc=.01598371434,.04892551982
def table(tag,names,rows):
    with (base/'results'/('ctrl_'+tag+'.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(names.split())
        w.writerows(rows)
def sample():
    u=1.75*(1+np.cos(np.pi*np.arange(17)/16))
    k=.03*(1+np.cos(np.pi*np.arange(9)/8))
    rows=[]
    data=[]
    for x in u:
        y=[float(enclose(R(x),R(t)).mid()) for t in k]
        rows.extend(zip([x]*len(k),k,y))
        data.append(Chebyshev.fit(k,y,len(k)-1,domain=(0,.06)))
    table('samples','u kappa F',rows)
    def branch(t):
        return Chebyshev.fit(u,[p(t) for p in data],len(u)-1,domain=(0,3.5))
    return branch
def turns(poly):
    pair=sorted(t.real for t in poly.deriv().roots() if abs(t.imag)<1.e-8 and 0<t.real<3.5)
    top,bottom=pair
    return poly(top),poly(bottom)
def compute():
    branch=sample()
    max0,min0=turns(branch(0))
    A0=2*np.sqrt(float(h)*brentq(lambda u:branch(0)(u)-level,0.,1.35))
    a=np.linspace(-7,7,101)
    sensitivity=np.array([[s,brentq(lambda k:turns(branch(k))[1]-level+s*df,0.,.03),kc] for s in a])
    table('sensitivity','delta_a_1e11 kappa_fixed kappa_cusp',sensitivity)
    events=[]
    for k in np.unique(np.r_[np.linspace(0,.06,101),kf,.03,kc]):
        p=branch(k)
        if k<kc:
            top,bottom=turns(p)
            width=top-bottom
        elif k==kc:
            top=bottom=p(brentq(p.deriv(2),0,3.5))
            width=0
        else:
            top=bottom=np.nan
            width=0
        A=2*np.sqrt(float(h)*brentq(lambda u:p(u)-level,0,1.35))
        events.append((k,top,bottom,width*float(scale),A,100*width/(max0-min0),100*A/A0))
    table('response','kappa upper lower width_p A1_min percent_width percent_A1_min',events)
    print('fixed thresholds at -7,0,7',sensitivity[::50,1])
    print('gain, upper, lower, width, A1, percentages')
    for row in events:
        if row[0] in [0.,.03,.06]:print(row)


if __name__ == "__main__":
    compute()

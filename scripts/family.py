"""Continue the complete Hopf family from q=0 to q=3.5h, storing phase data."""
import numpy as np
import profiles as hb
import csv
from pathlib import Path
from scipy.optimize import minimize_scalar
out=Path(__file__).resolve().parents[1]/'results'
with (out/'profiles_events.csv').open() as f:
    events=[row for row in csv.DictReader(f) if row['N']=='15']
from mpmath import mp
top,bot=[mp.mpf(e['u']) for e in events[3:]]
u1,u2,u3=[mp.mpf(e['u']) for e in events[:3]]
def nodes(a,b,N):
    return [a+i*(b-a)/N for i in range(N)]
grid = nodes(0*top,u1,104)+nodes(u1,top,40)+nodes(top,u2,42)+nodes(u2,bot,66)+nodes(bot,u3,44)+nodes(u3,mp.mpf('3.5'),36)+[mp.mpf('3.5')]
phi=np.linspace(0,2*np.pi,361)
mat=np.exp(1j*np.outer(np.arange(-30,31),phi))
def wave(coeff):
    return sum(complex(v)*mat[j+30] for j,v in coeff.items()).real
field=[]
rows=[]
for u in grid:
    p,sig,Y,R,err=hb.solve(u,15)
    x,v,z=hb.profiles(u,15)
    rate=wave(x)
    price=wave(z)
    res=10**10*(p-hb.pstar)
    amp=-minimize_scalar(lambda t:-sum(complex(v)*np.exp(1j*j*t) for j,v in x.items()).real,
        method='bounded',bounds=(-.1,.1),options={'xatol':1e-12}).fun
    rows.append([float(t) for t in (u,res,2*mp.sqrt(hb.h*u),sig**(1/hb.alpha),amp,err)])
    field.append([rate,-wave(v),price])
stats=np.array(rows)
np.savez_compressed(out/'hopf_family.npz',phi=phi,stats=stats,field=np.array(field))
print('u, L, A1, omega, max x, projected residual')
print(stats[[0,104,144,186,252,296,-1]])
print('residual_max',stats[:,-1].max())


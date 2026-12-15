"""Compute two full-history Caputo trajectories and the exact E0 boundary."""
from pathlib import Path
from math import gamma
import numpy as np
from scipy.fft import rfft, irfft

root=Path(__file__).resolve().parents[1]
alpha,c,b=.95,.6,.45
def boundary(alpha):
    t=np.cos(np.pi*alpha/2)
    rho=np.sqrt(1-c*c+(c*t)**2)-c*t
    return c+2*rho*t

m=np.array([-.04,.04])
a=1/b-boundary(alpha)-m
initial=np.array([.01,1/b,0.])
def rhs(v):
    x,y,z=v.reshape(-1,3).T
    return np.array([z+(y-a)*x,1-b*y-x*x,-x-c*z]).T.ravel()

def weights(N,h):
    # Lag l=i-j with target t_i. Row 0 is the rectangular predictor, row 1
    # the linear interpolant corrector. The corrector has a special j=0 weight.
    l = np.arange(1,N+1,dtype=float)
    B = np.empty((2,N+1))
    B[:,0]=0
    B[0,1:]=l**alpha - (l-1)**alpha
    # Stable central second differences of l^(1+alpha) for distant history.
    B[1,1:] = (l+1)**(1+alpha) - 2*l**(1+alpha) + (l-1)**(1+alpha)
    u=l[15:]
    s=alpha*(alpha+1)*u**(alpha-1)
    B[1,16:]=s
    for p in (4,6,8,10,12):
        s=s*(alpha+3-p)*(alpha+2-p)/(p*(p-1)*u*u)
        B[1,16:]+=s
    init = np.empty(N)
    init[0]=alpha
    init[1:]=l[1:]**(alpha+1)*(np.expm1((alpha+1)*np.log1p(-1/l[1:]))+(alpha+1)/l[1:])
    coef = h**alpha/gamma(alpha+2)
    B[0]*=coef*(alpha+1)
    B[1]*=coef
    return B,init*coef-B[1,1:],coef

def solve(h,T,block=64):
    """Each source/target pair is summed once. FFT blocks only rearrange the
    complete convolution. There is no memory truncation or history restart."""
    n = round(T/h)
    N = 1 << n.bit_length()
    K,correction,coef=weights(N,h)
    V = np.empty((n+1,3*len(m)))
    F = np.empty_like(V)
    history = np.zeros((2,n+1,V.shape[1]))
    V[0]=np.tile(initial,len(m))
    F[0]=rhs(V[0])
    history[1,1:]=correction[:n,None]*F[0]
    kernels={}
    rev = np.ascontiguousarray(K[:,block:0:-1])
    def advance(i,j):
        if i>n: return
        size = j-i
        if size<=block:
            for t in range(max(i,1),min(j,n+1)):
                local=rev[:,block-(t-i):block] @ F[i:t]
                pred,corr=history[:,t]+local
                V[t]=V[0]+corr+coef*rhs(V[0]+pred)
                F[t]=rhs(V[t])
            return
        mid=(i+j)//2
        advance(i,mid)
        if mid>n: return
        # For targets in the upper half and sources in the lower half,
        # all lags are in [1,size-1], so circular convolution is exact here.
        if size not in kernels: kernels[size]=rfft(K[:,:size],axis=1)
        G=rfft(F[i:mid],n=size,axis=0)
        q=min(j,n+1)
        for k in (0,1):
            history[k,mid:q]+=irfft(G*kernels[size][k,:,None],axis=0)[mid-i:q-i]
        advance(mid,j)
    advance(0,N)
    return np.arange(n+1)*h,V.reshape(n+1,len(m),3)

def run():
    t,u=solve(.01,360)
    tf,uf=solve(.005,360)
    err=np.abs(u-uf[::2]).max(axis=(0,2))
    print("pH",boundary(alpha),"step comparison (max abs)",err)
    for k in range(2):
        print("last 40 time units", uf[tf>=320,k,0].min(),uf[tf>=320,k,0].max())
    np.savetxt(root/'results/stability.csv',np.column_stack([tf[::8],uf[::8].reshape(-1,6)]),
        delimiter=',',header="t,x_minus,y_minus,z_minus,x_plus,y_plus,z_plus",comments="")
    np.savetxt(root/'results/stability_error.csv',np.column_stack([m,a,err]),
        delimiter=',',header="p_minus_pH,a,max_abs_error",comments="")

    def symbol(p):
        return ((p-c)/2+1j*np.sqrt(1-(p+c)**2/4))**(1/alpha)
    p=boundary(alpha)+np.linspace(-.12,.12,241)
    root_pair=symbol(p)
    np.savetxt(root/'results/stability_roots.csv',np.column_stack((p,root_pair.real,root_pair.imag)),
               header='p,real_xi,imag_xi',delimiter=',',comments='')


if __name__=="__main__":run()

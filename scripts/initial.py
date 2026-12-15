"""Full-history Caputo initial-condition comparison for the Ma--Chen equations.
The derivative starts at 0. Adams predictor and one corrector, FFT block sums.
"""
from pathlib import Path
from math import gamma
from scipy.fft import rfft, irfft
import numpy as np
a,b,c,alpha=3.0045,0.25,0.995,0.99
x0=np.array([.004,.005,.0052,.0054,.020])
T=5000.
initial=np.array([x0,np.ones_like(x0)/b,np.zeros_like(x0)]).T.ravel()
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
    V = np.empty((n+1,3*len(x0)))
    F = np.empty_like(V)
    history = np.zeros((2,n+1,V.shape[1]))
    V[0]=initial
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
    return np.arange(n+1)*h,V.reshape(n+1,len(x0),3)


if __name__=="__main__":
    ct=np.cos(alpha*np.pi/2)
    rho=np.sqrt(1-c*c+(c*ct)**2)-c*ct
    v=2**alpha*rho
    M=c*(1-ct*ct)/(rho+c*ct)-5*ct
    p2=(3*b*b-M*v*b+2*v*v)/(b*(b*b+2*b*v*ct+v*v))
    print('p_H, p, 1/c, p2, a_H', c+2*rho*ct,1/b-a,1/c,p2,1/b-c-2*rho*ct,flush=True)
    save=Path(__file__).resolve().parents[1]/'results'
    for j,h in enumerate((.02,.01,.005)):
        t,u=solve(h,T)
        sel=t>=T-500
        vals=np.max(abs(u[sel,:,0]),axis=0)
        print("step",h,"late maxima",vals,flush=True)
        if j:
            err=np.abs(u[::2]-vold).max(axis=(0,2))
            print('trajectory pointwise max error vs double step',err,flush=True)
            print('late maxima absolute error vs double step',abs(vals-last),flush=True)
        skip=round(.2/h)
        np.savetxt(save/'initial_caputo.csv',np.column_stack((t[::skip],u[::skip].reshape(-1,len(x0)*3))),fmt=['%.1f']+['%.10g']*(len(x0)*3),delimiter=',',comments='',header='t,'+','.join('%s%d'%(key,i) for i in range(len(x0)) for key in 'xyz'))
        np.savetxt(save/'initial_stats.csv',np.column_stack((x0,vals,err if j else vals,abs(vals-last) if j else vals)),fmt='%.10g',delimiter=',',comments='',header='x0,max_abs_x_4500_5000,max_abs_error_all_fields,refinement_error_late_max')
        vold=u
        last=vals

"""An interval proof of multiplicity over a polygon in b and p-p_H.

Run with python-flint 0.6.0.
In the map the investment mean is cancelled analytically. This improves
conditioning when prescribing the frequency instead of the amplitude.
"""
from jet import jet
from flint import arb as R, acb as C, ctx, __version__

ctx.prec = 192
c, alpha = R(".995"), R(".96")
theta = R.pi()*alpha/2
zeta = C(theta.cos(),theta.sin())
rho = (1-c*c*zeta.imag**2).sqrt()-c*zeta.real
pH = c+2*rho*zeta.real
radius = R(".065")
L = R(".72")
N = 13
powers = {j:R(j)**alpha*zeta for j in range(1,3*N+1)}


def require(condition, what):
    if not condition:
        raise ArithmeticError(what)


def mesh(x,y,count):
    return [(x+(y-x)*j/count).union(x+(y-x)*(j+1)/count) for j in range(count)]


def imag_h1(sigma):
    w = c*c+2*c*sigma*zeta.real+sigma**2
    return sigma*zeta.imag*(w-1)/w


def evaluate(sigma,b,tail,cut):
    """Evaluate the tail map and p for a finite trial polynomial."""
    def H(n):
        s = powers[n]*sigma
        return s+1/(c+s)
    Y = {1:C(1),**tail}
    Y.update({-j:u.conjugate() for j,u in Y.items()})
    B = {}
    for n in range(2,2*max(Y)+1,2):
        B[n] = sum(Y[j]*Y[n-j] for j in Y if n-j in Y)/(b+sigma*powers[n])
        B[-n] = B[n].conjugate()
    def F(j):
        return sum(Y[k]*B[j-k] for k in Y if j-k in B)
    h,f = H(1),F(1)
    q = -imag_h1(sigma)/f.imag
    P = h.real+q*f.real
    mean = (2+2*sum(abs(v)**2 for v in tail.values()))/b
    return {n:-q*F(n)/(H(n)-P) for n in range(3,cut+1,2)}, P+q*mean,q


def norm_error(u,v):
    return 2*sum(abs(a-v.get(j,C(0))) for j,a in u.items())


def uniform(sigma,b):
    H1 = sigma*zeta+1/(c+sigma*zeta)
    R2 = 1/(b+sigma*powers[2])
    r,w = abs(R2),abs(1/(b+sigma*powers[4]))
    d = radius
    K = abs(2*R2+R2.conjugate())/2+(6*d+3*d*d/2)*r
    T = max((3*r+4*w).upper(),(2*r+8*w).upper())+(12*d+3*d*d)*r
    D = -R2.imag-K*d
    require(D>0, "imaginary divisor")
    A,B = 2*r+T*d,abs(R2.real)+K*d
    Q = abs(imag_h1(sigma))/D
    t = sigma*R(3)**alpha
    G = (t*t-rho*rho)*zeta.imag/abs(c+t*zeta)-abs(H1.real-pH)-Q*B
    require(t>rho and G>0, "tail divisor")
    Lq = Q*K/D
    LP = Q*K+B*Lq
    Lp = LP+(2+d*d)*Lq/b+2*d*Q/b
    LT = (Q*T+A*Lq+Q*A*LP/G)/G
    trial,_,_ = evaluate(sigma,b,{},3)
    image,_,_ = evaluate(sigma,b,trial,9)
    defect = norm_error(image,trial)
    return D,G,LT,Lp,norm_error(trial,{}),defect


def enclose(sigma,b):
    """Choose a polynomial, then include all modes of its defect on a b-cell."""
    trial = {j:C(0) for j in range(3,N+1,2)}
    for _ in range(12):
        image,_,_ = evaluate(sigma,b.mid(),trial,N)
        trial = {j:C(v.real.mid(),v.imag.mid()) for j,v in image.items()}
    require(norm_error(trial,{})<radius, "polynomial norm")
    image,p,q = evaluate(sigma,b,trial,3*N)
    error = norm_error(image,trial)/(1-L)
    level = (p-pH+R(0,(LP_MAX*error).upper()))*10**6
    return level,q+R(0,(b*LP_MAX*error/2).upper())


LP_MAX = R(".03")
b0,b1 = R(".2673"),R(".2679")
def main():
    print("python-flint",__version__,"precision",ctx.prec,"bits")
    print("rho",rho.str(16),"pH",pH.str(16))
    full = [uniform(s,b) for b in mesh(b0,b1,3) for s in mesh(rho,R(".079"),2048)]
    for j,name in enumerate(["D","G","LT","Lp","norm","defect"]):
        if j<2:
            print(name,"lower bound",min(row[j].lower() for row in full).str(8))
        else:
            print(name,"upper bound",max(row[j].upper() for row in full).str(8))
    for D,G,LT,Lp,norm,defect in full:
        require(D>R(".83") and G>R(".021"),"uniform divisors")
        require(norm<R(".045") and defect<R(".003"),"initial defect")
        require(LT<L and Lp<LP_MAX,"Lipschitz bound")
        require(norm+defect/(1-L)<radius,"local invariant ball")
    print("bounds on signed clearance from the certified polygon")
    for sigma,target in [(".061",".08"),(".072",".10"),(".079","1.90")]:
        margins = []
        for b in mesh(b0,b1,384):
            level,_ = enclose(R(sigma),b)
            high = R("4.8")+1800*(b-b0)
            low = max(R(".5"),(R(".5")+5300*(b-R(".2675"))).lower())
            margins.append(low-level if sigma==".072" else level-high)
        gap = min(v.lower() for v in margins)
        print("sigma",sigma,"minimum margin in units of 1e-6 exceeds",gap.str(8))
        require(gap>R(target),"sign test")
    print("PASS: at least three periodic Weyl profiles throughout the polygon.")
    print("b=.2678, level=4: sigma center, A1 and model period")
    for s,direction,amplitude,period in [
        (".0577731194",1,".01023","122.48"),
        (".0663241895",-1,".02240","106.07"),
        (".0756177117",1,".03165","92.53")]:
        left,right = R(s)-R("1e-9"),R(s)+R("1e-9")
        for freq,sign in [(left,-direction),(right,direction)]:
            level,_ = enclose(freq,R(".2678"))
            require(sign*(level-4)>0,"amplitude bracket")
        freq = left.union(right)
        _,q = enclose(freq,R(".2678"))
        A1 = 2*q.sqrt()
        time = 2*R.pi()/freq**(1/alpha)
        print(s,A1.str(10),time.str(10))
        require(abs(A1-R(amplitude))<R(".000005"),"amplitude rounding")
        require(abs(time-R(period))<R(".005"),"period rounding")
    discriminants = []
    for b in mesh(R(".2677"),b1,128):
        f,g,h = jet(b,c,pH,*[rho*powers[j] for j in range(1,5)])
        require(f>0 and h>0,"positive odd powers in cubic")
        discriminants.append(g*g-3*f*h)
    disc = max(v.upper() for v in discriminants)
    print("p4^2-3*p2*p6 upper bound",disc.str(10))
    require(disc<-63000,"Taylor cubic monotonicity")
    print("PASS: the Taylor cubic is strictly increasing for b in [.2677,.2679].")


if __name__=="__main__":
    main()

"""Validate three periodic Weyl solutions for exact decimal model parameters.

Run with python-flint 0.6.0. All arithmetic used for the proof uses rational
inputs and Arb/Acb ball operations. Midpoints only select trial points. Their
defects are evaluated afresh, including every nonzero projected and tail term.
Use the weighted maximum norm of the Fourier tail and frequency.
"""
from fractions import Fraction as Q
from flint import arb, acb, ctx
import flint

ctx.prec = 224
R = arb
a = R("1.0958231080594167764389")
b = R("0.477486184074638980674727")
c = R("0.995")
alpha = R("0.986280832922673400621408")
p_target = 1/b-a
theta = R.pi()*alpha/2
Z = acb(theta.cos(), theta.sin())
rho = (1-c*c*Z.imag**2).sqrt()-c*Z.real
pH = c+2*rho*Z.real

# q is the square of the positive first Fourier coefficient of x.
QMAX = Q("0.000035")
y_scale, sig_scale = R("0.005"), R("0.002")
lo, hi = R("0.080"), R("0.083")
J = R("0.017")
L = R("0.34")
N = 17
powers = {j: R(j)**alpha * Z for j in range(1,3*N+1)}

def confirm(condition, what):
    if not condition:
        raise ArithmeticError(what)

def constants():
    I = lo.union(hi)
    qmax = R(str(QMAX))
    D1 = Z*(1-1/(c+Z*I)**2)
    B = (1/(b+I*powers[2])).imag
    confirm(R("0.0807") < rho < R("0.0808"), "critical sigma")
    confirm(Z.imag > R("0.999") and powers[3].real > 0, "angular bounds")
    confirm(lo*R(3)**alpha > R("0.236"), "third harmonic")
    confirm(abs(D1) < R("0.17") and abs(1-D1.imag/J) < R("0.10"), "first-mode derivative")
    confirm(-R("0.69") < B < -R("0.60"), "base cubic term")
    M = 2+y_scale
    confirm(M**3/b < 17 and 3*M**2/b < 26 and M**3/(2*b*lo) < 108,
            "cubic and its derivatives")
    confirm(2/b+26*y_scale < R("4.33"), "tail of cubic")
    confirm(abs(I-rho) < R("0.0023"), "distance from rho")
    confirm(R("0.17")*R("0.0023")+qmax*17/2 < R("0.001"),
            "distance from pH")
    t0 = R("0.236")
    gap = R("0.038")
    confirm(R("0.999")*(t0**2-R("0.081")**2)/(c+t0)-R("0.001") > gap,
            "tail denominator")
    confirm((1+1/c**2)*t0/(lo*gap) < 160, "relative derivative")
    Yout = R("0.0041")
    confirm(qmax*R("4.33")/gap < Yout < y_scale, "tail self-map")
    S = rho+R("-0.00023").union(R("0.00023")+qmax*R("0.755")/J)
    confirm(lo < S < hi, "frequency self-map")
    Bf = 26*y_scale+108*sig_scale
    Bp = R("0.17")*sig_scale+qmax*Bf/2
    Ls = R("0.10")+qmax*Bf/(2*J*sig_scale)
    Ly = (qmax*Bf/gap+Yout*(160*sig_scale+R("0.00035")/gap))/y_scale
    confirm(Bp < R("0.00035") and Ls < L and Ly < L, "Lipschitz estimates")
    print("python-flint",flint.__version__,"precision",ctx.prec,"bits")
    print("uniform self-map and Lipschitz tests passed")
    print("sigma Lipschitz bound",Ls.str(10),"tail Lipschitz bound",Ly.str(10))
    confirm(R("1.2565e-9") < p_target-pH < R("1.2566e-9"), "distance from the linear threshold")
    print("p target =",p_target.str(25),"p target - pH =",(p_target-pH).str(16))

def mid(z):
    return acb(z.real.mid(),z.imag.mid())

def projected_map(q, sigma, X, stop):
    """Map evaluated at a polynomial X. The cubic has support in [-3N,3N]."""
    def H(n):
        s = powers[n]*sigma
        return s+1/(c+s)
    modes = range(-N,N+1,2)
    x = dict(X)
    x.update({-n:z.conjugate() for n,z in X.items()})
    x[1] = x[-1] = acb(1)
    z = {}
    for n in range(0,2*N+1,2):
        z[n] = sum(x[k]*x[n-k] for k in modes if n-k in x)/(b+sigma*powers[n] if n else b)
        if n:
            z[-n]=z[n].conjugate()
    def G(n):
        return q*sum(x[k]*z[n-k] for k in modes if n-k in z)
    first = H(1)+G(1)
    p = first.real
    Y = {n:-G(n)/(H(n)-p) for n in range(3,stop+1,2)}
    return sigma-first.imag/J,Y,p

def enclose(q_exact,q_right=None):
    confirm(0 < q_exact <= QMAX,"q outside proved range")
    q = R(str(q_exact))
    s, X = rho.mid(), {n:acb(0) for n in range(3,N+1,2)}
    for _ in range(24):
        next_s, next_X, _ = projected_map(q,s,X,N)
        s, X = next_s.mid(), {k:mid(z) for k,z in next_X.items()}
    confirm(lo < s < hi and 2*sum(abs(z) for z in X.values()) < y_scale,"trial point outside box")
    # Outside [-3N,3N] the defect of this point is identically zero.
    if q_right is not None:
        confirm(q_exact <= q_right <= QMAX, "q interval outside proof")
        q=q.union(R(str(q_right)))
    ns,nX,p = projected_map(q,s,X,3*N)
    dy = 2*sum(abs(z-X.get(k,acb(0))) for k,z in nX.items())/y_scale
    ds = abs(ns-s)/sig_scale
    err = max(dy.upper(),ds.upper())/(1-L)
    pm = R(0,err.upper())
    return p-p_target+R("0.00035")*pm, (s+sig_scale*pm)**(1/alpha), err

def main():
    constants()
    print("Uniform-band test: q, 10^10 (P(q)-p_target), normalized distance bound")
    tests = [("0.000005",-1),("0.000015",1),("0.000025",-1),("0.000035",1)]
    for x,sign in tests:
        dp,_,err = enclose(Q(x))
        print(x,(10**10*dp).str(15),err.str(5))
        confirm(sign*dp > R("7e-11"),"insufficient parameter margin")
    print("Narrow test: A1, 10^18 (P(q)-p_target), endpoint omega, normalized distance bound")
    intervals = [("0.00633415046","0.00633415048",1,"0.07830295557"),
                 ("0.00876064273","0.00876064275",-1,"0.07863930781"),
                 ("0.01137626999","0.01137627001",1,"0.07912069747")]
    for left,right,direction,w0 in intervals:
        for A,sgn in [(left,-direction),(right,direction)]:
            dp,omega,err = enclose(Q(A)**2/4)
            print(A,(10**18*dp).str(12),omega.str(17),err.str(5))
            confirm(sgn*dp > R("5e-19"),"narrow bracket inconclusive")
        _,w,_ = enclose(Q(left)**2/4,Q(right)**2/4)
        confirm(abs(w-R(w0)) < R("1e-11"),"frequency enclosure")
        print("frequency over full bracket",w.str(15))
    print("PASS: at least three solutions at the target and throughout the stated band.")
if __name__ == "__main__":
    main()

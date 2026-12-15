"""Global third derivative for the same odd Fourier branch as certify_roots.py."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'roots'))
import certify_roots as r
from certify_roots import R,Q,confirm
M = 300
d = R('0.0000175')
eta = R('1.25')
def weight(k):
    return k*k*(k*k-1)*(k*k-4)//15

def complex_bounds():
    tiny = R("0.000004")
    B = R("0.20")
    e = B*r.sig_scale
    I0 = r.lo
    G = R("0.035")
    P = R("0.001")
    q = R(str(r.QMAX))+tiny
    eta0 = e/I0
    # Complex symbol estimates about a real frequency in I.
    h2 = 2/((1-eta0)*r.c)**3
    confirm(h2 < R("2.1") and 1+1/((1-eta0)*r.c)**2 < R("2.03"),"H derivatives")
    confirm(R(".17")+e*h2 < R(".171") and R(".10")+e*h2/r.J < R(".15"),"first mode")
    U = r.y_scale*(1+B)
    Y = 2+U
    Rb = 1/(r.b*(1-eta0))
    Rs = 1/(2*r.b*I0*(1-eta0)**2)
    confirm(Y**3*Rb < 18 and 3*Y**2*Rb < 26 and Y**3*Rs < 110,"F differential")
    confirm(2*Rb+26*U < R("4.4"),"F tail")
    confirm(R(".171")*(R(".0023")+e)+q*9<P,"p enclosure")
    confirm(R(".038")-e*R("2.03")*R(".236")/I0>G,"complex gap")
    confirm(R("2.03")*R(".236")/(I0*G)<172,"tail logarithmic derivative")
    D = 26*r.y_scale+110*r.sig_scale
    E = R(".171")*r.sig_scale+q*D/2
    Uout = q*R("4.4")/G
    confirm(E<R(".00035") and Uout < R(".005"),"auxiliary estimates")
    Ls = R(".15")+q*D/(2*r.J*r.sig_scale)
    Lu = (q*D/G+Uout*(172*r.sig_scale+R(".00035")/G))/r.y_scale
    confirm(Ls<R(".45") and Lu<R(".45"),"complex contraction")
    ss = tiny*R(".755")/(r.J*r.sig_scale)
    su = tiny*(R("4.33")+r.y_scale*R("8.5"))/(G*r.y_scale)
    confirm(ss<R(".101") and su<R(".101") and R(".101")+R(".45")*B < B,"complex self-map")
    print("Complex contraction factors",Ls.str(10),Lu.str(10),"center displacement",ss.str(10),su.str(10))
    confirm(d*(eta-1/eta)/2<tiny and P/tiny<=251,"Bernstein ellipse")
    v = R(".080")*R(2)**r.alpha
    confirm(v>R(".158") and R(".999")*(R(".158")**2-R(".081")**2)/(r.c+R(".158"))-P>R(".006"),"even nonzero gap")
    confirm(r.rho**2/r.c-P>R(".005") and 26*R(str(r.QMAX))<R(".005"),"even mean gap")
    print("Complex continuation and even-mode exclusion passed")

def main():
    r.constants()
    complex_bounds()
    # Round abscissas to rational trial points, then enclose the shift using
    # the Cauchy derivative bound, valid also on each real segment.
    nodes = [(R.pi()*j/(2*M)).cos() for j in range(4*M)]
    values=[]
    for j in range(M):
        q = d*(1+nodes[2*j+1])
        point = Q(int((q*10**40).floor().mid().unique_fmpz()),10**40)
        delta = abs(q-R(str(point)))
        confirm(delta<R("2e-40"),"node perturbation")
        P = r.enclose(point)[0]+(r.p_target-r.pH)
        values.append(P+R(0, (251*delta).upper()))
    coeff = [2*sum(values[j]*nodes[((2*j+1)*k)%(4*M)] for j in range(M))/M for k in range(M)]
    leading = weight(3)*coeff[3]/d**3
    correction = sum(weight(k)*abs(coeff[k]) for k in range(4,M))/d**3
    truncation = 4*R("0.001")*eta**(-M)*weight(M)/d**3/(1-R("0.83"))
    confirm((R(1)+R(1)/(M-2))**6/eta < R(".83"),"tail ratio")
    confirm(1204500<leading<1204600 and correction<53000 and truncation < R(".002"),"Chebyshev bounds")
    confirm(leading-correction-truncation>1150000 and leading+correction+truncation<1260000,"third derivative")
    print("leading",leading,"correction",correction,"truncation",truncation)
    print("min",leading-correction-truncation)
    print("max",leading+correction+truncation)
    # The known P'' zero and P''' bound give |P''| < 45 globally.
    confirm(R(str(r.QMAX))*1260000<45,"second derivative")
    folds=[]
    for u0,sgn in [("1.40391070",1),("2.69920933",-1)]:
        q0=Q(u0)/100000
        step=Q("1e-12")
        centre=r.enclose(q0)[0]
        for q in (q0-step,q0+step):
            confirm(sgn*(centre-r.enclose(q)[0])>0,"fold bracket")
        folds.append((centre+R(0,R("22.5e-24").upper()))*10**10)
        print("fold u =",u0,"+/-1e-7  scaled displacement",folds[-1].str(15))
    print("scaled width",(folds[0]-folds[1]).str(15))
    confirm(abs(folds[0]-R("0.756240188876"))<R("1e-12") and
            abs(folds[1]+R("1.409185769835"))<R("1e-12"),"fold levels")
    print("PASS: exactly three in the normalized box throughout the certified band.")
if __name__=="__main__":
    main()

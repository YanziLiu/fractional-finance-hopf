"""Finite jet formulas from the manuscript, valid for complex and Acb input."""
def jet(b,c,pH,l1,l2,l3,l4):
    R,S = 1/(b+l2),1/(b+l4)
    D3 = l3+1/(c+l3)-pH
    L1,L3 = l1*(1-1/(c+l1)**2),l3*(1-1/(c+l3)**2)
    J,K = l1**2/(c+l1)**3,-l1**3/(c+l1)**4
    T,U = -l2*R**2,l2**2*R**3
    def project(Z):
        g = -Z.imag/L1.imag
        return g,(Z+L1*g).real
    def triple(z):
        return 2*z+z.conjugate()
    g1,p2 = project(2/b+R)
    beta = -R/D3
    gamma = -((L3*g1-p2)*beta+T*g1+2*beta*(1/b+R+S))/D3
    g2,p4 = project(J*g1**2+beta*triple(R)+T*g1)
    g3,p6 = project(2*J*g1*g2+K*g1**3+T*g2+U*g1**2+beta*triple(T)*g1
                    +gamma*triple(R)+2*abs(beta)**2*(1/b+R.conjugate()+S))
    return p2,p4,p6

"""Sixth-order coefficient with factors d and rho/d removed."""
from flint import arb as A


def sixth(d, z):
    # Complex arithmetic in the basis 1, i*d, including d=0.
    class Pair:
        def __init__(self, x, y=0):
            self.x, self.y = x, y

        def __add__(self, other):
            if isinstance(other, Pair):
                return Pair(self.x+other.x, self.y+other.y)
            return Pair(self.x+other, self.y)

        __radd__ = __add__

        def __neg__(self):
            return Pair(-self.x, -self.y)

        def __sub__(self, other):
            return self + (-other)

        def __mul__(self, other):
            if isinstance(other, Pair):
                return Pair(self.x*other.x-d*d*self.y*other.y,
                            self.x*other.y+self.y*other.x)
            return Pair(self.x*other, self.y*other)

        __rmul__ = __mul__

        def bar(self):
            return Pair(self.x, -self.y)

        def inv(self):
            return self.bar()*(1/(self.x*self.x+d*d*self.y*self.y))

    t = d*z
    s, k = (1-t*t).sqrt(), (1-d*d).sqrt()
    c = k/s
    alpha = t.acos()*(2/A.pi())
    m, n = (alpha*A(2).log()).exp(), (alpha*A(3).log()).exp()
    R = k*s-5*d*t
    r = 1-c*z
    B = (R+(R*R-24*d*d).sqrt())/6
    b = m*B
    y = Pair(d*t, s)                   # d exp(i theta)
    ix = Pair(-s, z)                   # i exp(i theta)
    w = (y*r+c).bar()                  # conjugate(c+ell)
    w3 = y*(n*r)+c
    R2 = ((y+B)*m).inv()
    R4 = (y*(m*m)+b).inv()
    invD = w3*((-ix*(n-1))*(ix*n+ix.bar())).inv()
    P3 = -ix*n*((ix*n+ix.bar())*w3+ix*(n-1)*w)*w3.inv()*w3.inv()
    J = -ix*ix*w*w*w
    K = y*r*ix*ix*w*w*w*w
    T = -y*m*R2*R2
    U = y*y*m*m*R2*R2*R2
    h = -R2*invD
    G1 = 1/(2*m*((B+d*t)**2+d*d*s*s))
    Q2 = J*(G1*G1)+h*(2*R2+R2.bar())+T*G1
    G2 = -Q2.y/(2*s)
    a3 = -(P3*G1*h+2*h*(R2+R4+1/b)+T*G1)*invD
    Q3 = (J*(2*G1*G2)+K*(G1**3)+T*G2+U*(G1*G1)
          + h*(2*T+T.bar())*G1+a3*(2*R2+R2.bar())
          + 2*h*h.bar()*(R2.bar()+R4+1/b))
    return Q3.x+k*Q3.y                  # d^4 r^7 p6

# Coeficiente de s^{2d} en N_{0d}(s) para K = sum_e [a_e (XX+YY) + c_e ZZ] en un camino de d+1 sitios.
# Comprueba: ||ad_K^d Z_0 conmutado con Z_d||^2 / 2^{d+1}  = kappa(a,c) multilineal.
import numpy as np, itertools, sympy as sp
X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1.,-1]).astype(complex);I=np.eye(2)
def op(lst,n):
    M=np.array([[1]],complex)
    for i in range(n): M=np.kron(M,lst.get(i,I))
    return M
def leading(a,c):
    d=len(a); n=d+1
    K=sum(a[e]*(op({e:X,e+1:X},n)+op({e:Y,e+1:Y},n))+c[e]*op({e:Z,e+1:Z},n) for e in range(d))
    O=op({0:Z},n)
    for _ in range(d): O=K@O-O@K
    C=O@op({d:Z},n)-op({d:Z},n)@O
    return np.vdot(C,C).real/2**n
rng=np.random.default_rng(1)
for d in (1,2,3,4,5):
    a=rng.uniform(.3,2,d); c=rng.uniform(.3,2,d)
    v=leading(a,c)
    # hipótesis: producto de a_1^2 * prod_{e>=2} (a_e^2 + c_e^2)?  probar
    g = 4**d*a[0]**2*np.prod(a[1:]**2+c[1:]**2) if d>1 else 4*a[0]**2
    print(d, v, v/g, "iso:", leading(np.ones(d),np.ones(d)))
import numpy as np
rng=np.random.default_rng(2)
# isotropo: kappa_d * prod L^2
for d in (2,3,4,5):
    L=rng.uniform(.3,2,d); print(d, leading(L,L)/np.prod(L**2), leading(np.ones(d),np.ones(d)))
# anisotropo: ¿factoriza por aristas? cambia arista 2 con dos fondos distintos
d=4
for trial in range(2):
    a=rng.uniform(.3,2,d); c=rng.uniform(.3,2,d)
    a2=a.copy(); c2=c.copy(); a2[2]=0.7; c2[2]=1.9
    a3=a.copy(); c3=c.copy(); a3[2]=1.3; c3[2]=0.4
    print("ratio", leading(a2,c2)/leading(a3,c3))

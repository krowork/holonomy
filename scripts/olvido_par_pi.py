"""Corolario cor:par de docs/tiempo_flecha.tex: con holonomía 0 o pi el olvido no deja magnetización y el salto es par.

Cálculo independiente de olvido.py (matrices densas, sin bloques): anillo de n sitios en la recta isótropa a f*vmax(0),
reloj K_A de la mitad {0,...,n/2-1} de rho_G (fijo), cinco pasos de tau = 1 con olvido sobre las vistas de arista
(A_e, B_e, C_e y Z_j), y desde rho_5 un paso de +-tau_p. Para Theta = 0, pi/2, pi da max|<Z_j>| y max|lambda_Z| en rho_5
y (dS(+tau_p) - dS(-tau_p)) / (dS(+tau_p) + dS(-tau_p)).
Predicción: magnetización nula con Theta = 0 y pi (simetría W = gauge * X^N); con pi/2, impar/par ~ 0,40 tau_p en n = 8
(Tabla tab:fisher). El cociente impar/par con Theta = 0 y pi solo mide la precisión del ajuste (BFGS).

Escribe data/olvido_par_pi.csv (n, f, Theta, magZ, lamZ, tau_p, impar_sobre_par).

Uso: python scripts/olvido_par_pi.py --n 8   (n = 6: segundos; n = 8: un par de minutos)
"""
import csv
from pathlib import Path
import numpy as np, sys
from scipy.linalg import expm, eigh
from scipy.optimize import minimize
n=int(sys.argv[sys.argv.index("--n")+1]) if "--n" in sys.argv else 8; f=0.9
X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1.,-1]).astype(complex);I2=np.eye(2)
def op(d):
    m=np.array([[1]],complex)
    for k in range(n): m=np.kron(m,d.get(k,I2))
    return m
ops=[]
for i in range(n):
    j=(i+1)%n
    ops+= [-(op({i:X,j:X})+op({i:Y,j:Y})), op({i:X,j:Y})-op({i:Y,j:X}), -op({i:Z,j:Z})]
for i in range(n): ops.append(op({i:Z}))
O=np.array(ops); NP=len(ops)
H=sum(op({i:P,(i+1)%n:P}) for i in range(n) for P in (X,Y,Z))
vmax=-np.linalg.eigvalsh(H)[0]/(3*n)
def gibbs(l):
    K=np.tensordot(l,O,1); w,V=eigh(K); w=w-w.max(); p=np.exp(w); Zs=p.sum()
    return (V*(p/Zs))@V.conj().T
def mean(r): return np.real(np.einsum('aij,ji->a',O,r))
def S(r):
    w=np.linalg.eigvalsh(r); w=w[w>1e-16]; return -np.sum(w*np.log(w))
def maxent(m,l0):
    def fun(l):
        K=np.tensordot(l,O,1); w,V=eigh(K); c=w.max(); p=np.exp(w-c)
        lnZ=np.log(p.sum())+c; r=(V*(p/p.sum()))@V.conj().T
        return lnZ-l@m, mean(r)-m
    res=minimize(fun,l0,jac=True,method='BFGS',options={'gtol':1e-12,'maxiter':5000})
    return res.x
def lnm(r):
    w,V=eigh(r); return (V*np.log(w))@V.conj().T
def run(Th):
    v=f*vmax; ph=Th/n; m=[]
    for i in range(n): m+=[2*v*np.cos(ph),2*v*np.sin(ph),v]
    m+=[0]*n; m=np.array(m)
    l=maxent(m,np.zeros(NP)); rG=gibbs(l)
    A=list(range(n//2)); dA=2**len(A)
    rA=np.trace(rG.reshape(dA,2**(n-len(A)),dA,2**(n-len(A))),axis1=1,axis2=3)
    KA=np.kron(-lnm(rA),np.eye(2**(n-len(A))))
    r=rG; lk=l
    for k in range(5):
        U=expm(-1j*KA); rp=U@r@U.conj().T; lk=maxent(mean(rp),lk); r=gibbs(lk)
    Zs=mean(r)[3*n:]
    t=0.05; out=[]
    for s in (t,-t):
        U=expm(-1j*s*KA); rp=U@r@U.conj().T; l2=maxent(mean(rp),lk); out.append(S(gibbs(l2))-S(r))
    filas.append(dict(n=n,f=f,Theta=Th,magZ=np.abs(Zs).max(),lamZ=np.abs(lk[3*n:]).max(),tau_p=t,
                      impar_sobre_par=(out[0]-out[1])/(out[0]+out[1])))
    print(f"n={n} Theta={Th:.4f}  max|<Z_j>| en rho_5 = {np.abs(Zs).max():.2e}  max|lam_Z| = {np.abs(lk[3*n:]).max():.2e}  "
          f"impar/par = {(out[0]-out[1])/(out[0]+out[1]):+.3e}")
filas=[]
for Th in (0,np.pi/2,np.pi): run(Th)
ruta=Path(__file__).resolve().parent.parent/"data"/"olvido_par_pi.csv"
viejas=[r for r in csv.DictReader(open(ruta))] if ruta.exists() else []
viejas=[r for r in viejas if int(r["n"])!=n]
with open(ruta,"w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(filas[0])); w.writeheader(); w.writerows(viejas+filas)

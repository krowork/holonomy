"""Relojes de dos observadores en el anillo de Heisenberg de 12: llegada t_A(j->k) a umbral eta, frente a
  GM: t ∝ (prod_e L_e)^{-1/d}   (lema del primer conmutador, umbral -> 0)
  HM: t ∝ sum_e 1/L_e           (tiempo óptico del artículo).
Escribe data/relojes_geometrica.csv (estado, K, eta, desp, magnitud, valor)."""
import numpy as np, sys
from numpy.linalg import eigh
n=12; w=6
X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1.,-1]).astype(complex);I2=np.eye(2)
def op(d,m):
    M=np.array([[1]],complex)
    for i in range(m): M=np.kron(M,d.get(i,I2))
    return M
# Hamiltoniano real del anillo, sum sigma.sigma
def Hring():
    H=np.zeros((2**n,2**n))
    for i in range(n):
        j=(i+1)%n
        for P in (X,Y,Z): H+=op({i:P,j:P},n).real if P is not Y else (op({i:P,j:P},n)).real
    return H
H=Hring(); E,U=eigh(H)
def rho_red(p,start):
    # rho = sum p_a |a><a|, traza parcial sobre el complemento del arco start..start+w-1 (rotamos el anillo)
    perm=[(start+i)%n for i in range(n)]
    R=np.zeros((2**w,2**w),complex)
    idx=np.nonzero(p>1e-16)[0]
    for a in idx:
        psi=U[:,a].reshape([2]*n).transpose(perm).reshape(2**w,-1)
        R+=p[a]*psi@psi.conj().T
    return R
def KA(R):
    e,V=eigh(R); K=-(V*np.log(e))@V.conj().T; return K-np.trace(K)/2**w*np.eye(2**w)
def lapsos(K):
    L=[]
    for e in range(w-1):
        jz=np.trace(op({e:Z,e+1:Z},w)@K).real/2**w
        jxy=np.trace(op({e:X,e+1:X},w)@K).real/2**w  # = J_xy sin flujo
        L.append((2*jxy+jz)/3)
    return np.array(L)
def nn_part(K):
    # proyección de K sobre sigma.sigma de primeros vecinos (isótropa)
    L=lapsos(K); return sum(L[e]*sum(op({e:P,e+1:P},w) for P in (X,Y,Z)) for e in range(w-1)), L
def llegadas(K,etas,smax=3.0,ds=1e-2):
    e,V=eigh(K); Zs=[V.conj().T@op({j:Z},w)@V for j in range(w)]
    out={}
    def N(A,B,si):
        ph=np.exp(-1j*e*si); As=(ph[:,None]*A)*ph.conj()[None,:]; C=As@B
        return 2-2**(1-w)*np.trace(C@C).real
    for j in range(w):
        for k in range(j+1,w):
            A=Zs[j]; B=Zs[k]
            for eta in etas:
                # malla geométrica: las llegadas a umbral pequeño son pequeñas
                s=np.geomspace(1e-4,smax,600); prev=0.0; t=np.nan
                for i,si in enumerate(s):
                    v=N(A,B,si)
                    if v>eta:
                        lo=s[i-1] if i>0 else 0.0; hi=si
                        for _ in range(50):
                            mid=(lo+hi)/2
                            if N(A,B,mid)>eta: hi=mid
                            else: lo=mid
                        t=(lo+hi)/2; break
                out[(j,k,eta)]=t
    return out
etas=(1.0,1e-2,1e-4)
FILAS=[]
estados={"T=0":None,"b=2.107":2.107,"b=0.277":0.277}
for nombre,b in estados.items():
    p=np.zeros(len(E)); 
    if b is None: p[0]=1
    else: q=np.exp(-b*(E-E[0])); p=q/q.sum()
    res={}
    for start in (0,1,2,3):
        K=KA(rho_red(p,start)); Knn,L=nn_part(K)
        frac=np.linalg.norm(Knn)**2/np.linalg.norm(K)**2
        res[start]=(L,llegadas(K,etas),llegadas(Knn,etas),frac)
    print(f"\n=== {nombre}  lapsos A1:",np.round(res[0][0],3)," NN:",round(res[0][3],4))
    for e_,l_ in enumerate(res[0][0],1): FILAS.append((nombre,"","","",f"lapso_e{e_}",f"{l_:.10g}"))
    FILAS.append((nombre,"","","","NN",f"{res[0][3]:.10g}"))
    for which,lab in ((1,"K_A completo"),(2,"parte NN")):
        for eta in etas:
            for sh in (1,2,3):
                L1=res[0][0]; L2=res[sh][0]; r=[];g=[];h=[]
                for j in range(sh,w):
                    for k in range(j+1,w):
                        # sitios globales j,k en A1 ; en A2 son j-sh,k-sh
                        t1=res[0][which][(j,k,eta)]; t2=res[sh][which][(j-sh,k-sh,eta)]
                        e1=L1[j:k]; e2=L2[j-sh:k-sh]; d=k-j
                        r.append(t2/t1); g.append((np.prod(e1)/np.prod(e2))**(1/d)); h.append(np.sum(1/e2)/np.sum(1/e1))
                r,g,h=map(np.array,(r,g,h))
                for mag,val in (("cociente_min",r.min()),("cociente_max",r.max()),("err_GM",np.max(np.abs(r/g-1))),("err_optico",np.max(np.abs(r/h-1)))):
                    FILAS.append((nombre,"completo" if which==1 else "NN",f"{eta:g}",sh,mag,f"{val:.10g}"))
                print(f"{lab:13s} eta={eta:<7g} desp {sh}: t2/t1 en [{r.min():.3f},{r.max():.3f}]  "
                      f"err max GM {np.max(np.abs(r/g-1)):.4f}  err max óptico {np.max(np.abs(r/h-1)):.4f}")

import csv
from pathlib import Path
with open(Path(__file__).resolve().parent.parent/"data"/"relojes_geometrica.csv","w",newline="") as fh:
    w_=csv.writer(fh); w_.writerow(("estado","K","eta","desp","magnitud","valor")); w_.writerows(FILAS)

"""Horquilla rigurosa (salvo redondeo) para la llegada del observador A2 a partir del flujo de A1 y del cociclo
u_s = e^{-i K2 s} e^{i lam K1 s} = (D omega_2 : D omega_1^{(lam)})_s,  omega_1^{(lam)} ∝ rho_1^lam,  en A1 ∪ A2.
  |sqrt N2(s) - sqrt N1(lam s)| <= 2 eps(s),   eps(s) = int_0^s ||[K2 - lam K1, sigma^1_{lam t}(Z_j)]||_2 dt."""
import numpy as np
exec(open(__file__.replace('relojes_cociclo.py','relojes_geometrica.py')).read().split('etas=(')[0])
def curvas(K1,K2,j,k,lam,m,smax=1.2,ns=600):
    e1,V1=eigh(K1); D=V1.conj().T@(K2-lam*K1)@V1
    Zj=V1.conj().T@op({j:Z},m)@V1; Zk=V1.conj().T@op({k:Z},m)@V1
    s=np.linspace(0,smax,ns+1); sq1=np.empty_like(s); g=np.empty_like(s)
    for i,si in enumerate(s):
        ph=np.exp(-1j*e1*lam*si); Zt=(ph[:,None]*Zj)*ph.conj()[None,:]
        C=Zt@Zk-Zk@Zt; sq1[i]=np.sqrt(max(np.vdot(C,C).real/2**m,0))
        Cd=D@Zt-Zt@D; g[i]=np.sqrt(np.vdot(Cd,Cd).real/2**m)
    ds=s[1]-s[0]
    # cota superior de la integral: g es suave; usamos el máximo de los extremos en cada paso (escalera superior aprox.)
    eps=np.concatenate([[0],np.cumsum(np.maximum(g[1:],g[:-1])*ds)])
    return s,sq1,eps
def cruce(s,f,r):
    i=np.argmax(f>r); return s[i] if f[i]>r else np.nan
def llegada(K,j,k,eta,m):
    e,V=eigh(K); Zj=V.conj().T@op({j:Z},m)@V; Zk=V.conj().T@op({k:Z},m)@V
    def N(si):
        ph=np.exp(-1j*e*si); Zt=(ph[:,None]*Zj)*ph.conj()[None,:]; C=Zt@Zk-Zk@Zt; return np.vdot(C,C).real/2**m
    s=np.linspace(0,2,201); i=next(i for i,x in enumerate(s) if N(x)>eta); lo,hi=s[i-1],s[i]
    for _ in range(40):
        mid=(lo+hi)/2; lo,hi=(lo,mid) if N(mid)>eta else (mid,hi)
    return (lo+hi)/2
for nombre,b in (("T=0",None),("b=2.107",2.107)):
    p=np.zeros(len(E))
    if b is None: p[0]=1
    else: q=np.exp(-b*(E-E[0])); p=q/q.sum()
    K1=KA(rho_red(p,0))
    for sh in (1,2):
        K2=KA(rho_red(p,sh)); m=w+sh
        K1m=np.kron(K1,np.eye(2**sh)); K2m=np.kron(np.eye(2**sh),K2)
        L1=lapsos(K1); L2=lapsos(K2)
        print(f"\n== {nombre} desp {sh}")
        for (j,k) in [(sh,w-1),(sh,sh+1),(w-2,w-1),(sh,sh+2),(sh+1,w-1)]:
            d=k-j; gm=(np.prod(L1[j:k])/np.prod(L2[j-sh:k-sh]))**(1/d)
            hm=np.sum(1/L1[j:k])/np.sum(1/L2[j-sh:k-sh])  # lam óptico
            for eta in (1.0,0.01):
                t2=llegada(K2m,j,k,eta,m)
                best=(np.inf,None)
                for lam in gm*np.array([0.92,0.96,1.0,1.04,1.08]):
                    s,sq1,eps=curvas(K1m,K2m,j,k,lam,m)
                    lo=cruce(s,sq1+2*eps,np.sqrt(eta)); hi=cruce(s,sq1-2*eps,np.sqrt(eta))
                    if np.isfinite(hi) and hi-lo<best[0]: best=(hi-lo,(lam,lo,hi))
                if best[1] is None: print(f"  ({j},{k}) eta={eta}: t2={t2:.4f}  sin horquilla"); continue
                lam,lo,hi=best[1]
                print(f"  ({j},{k}) d={d} eta={eta:<5}: t2={t2:.4f} ∈ [{lo:.4f},{hi:.4f}] ({'OK' if lo<=t2<=hi else 'FALLA'}), "
                      f"anchura rel {(hi-lo)/t2:.3f}, lam*={lam:.3f}, 1/lam GM={1/gm:.3f}, 1/lam opt={1/hm:.3f}")

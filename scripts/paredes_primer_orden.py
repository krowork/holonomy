"""Lema D, paso D2 en primer orden (celda_k_notas.md, 9.38): una fluctuación extra sobre la vuelta mínima y sobre el túnel.

Con la energía del vacío delta = (4/3) n eps^2 restada (z = -n - delta), hasta orden relativo eps^2
    suma(eps) = eps^m0 [U0 + eps^2 (U1 - (4/3) n U0')],
con U0 los caminos mínimos (m0 saltos), U1 los de m0 + 2 saltos (un par derecha-izquierda extra en algún enlace) y
U0' = sum sobre los mínimos de 2^m prod 1/W_i * sum_i 1/W_i (la derivada respecto de delta). Las fluctuaciones
lejanas (que crecen como n^{3/2}) se cancelan entre U1 y el término del vacío; r = (U1 - (4/3) n U0')/U0 es local
(lineal en n). (r_vuelta - r_tunel)/n es el c del Lema D en primer orden (9.36: c ~ 1,6 por ED).
Uso: python scripts/paredes_primer_orden.py n_max [n_min=6]
"""
import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collections import defaultdict
from tunel_signo import patrones
from orden_theta import energia
def hops(s):
    n=len(s)
    for j in range(n):
        k=(j+1)%n
        if s[j]>0 and s[k]<2:      # derecha: j -> j+1, J += 1
            t=list(s); t[j]-=1; t[k]+=1; yield tuple(t), 1
        if s[k]>0 and s[j]<2:      # izquierda
            t=list(s); t[k]-=1; t[j]+=1; yield tuple(t), -1
def suma(n, m, Jfin):
    """(peso, peso*sum 1/W) de caminos c0 -> c1 con m saltos y corriente Jfin, sin patrones intermedios."""
    pats=patrones(n); P=set(pats); c1=pats[1]
    fr={(pats[0],0):(1.0,0.0)}
    for step in range(1,m+1):
        nu=defaultdict(lambda:[0.0,0.0]); rest=m-step
        for (s,J),(w,dw) in fr.items():
            for t,dj in hops(s):
                J2=J+dj
                if abs(Jfin-J2)>rest: continue
                if sum(abs(a-b) for a,b in zip(t,c1))//2>rest: continue
                if step<m and t in P: continue
                v=nu[(t,J2)]; v[0]+=2*w; v[1]+=2*dw
        if step==m:
            v=nu.get((c1,Jfin),[0.0,0.0]); return v[0], v[1]
        fr={}
        for (t,J2),(w,dw) in nu.items():
            Wt=n+energia(t)
            fr[(t,J2)]=(w/Wt, dw/Wt + w/Wt/Wt)
for n in range(int(sys.argv[2]) if len(sys.argv)>2 else 6,int(sys.argv[1])+1,3):
    out=[]
    for nombre,m0,J in (("vuelta",n,n),("tunel",2*n//3,0)):
        U0,U0p=suma(n,m0,J); U1,_=suma(n,m0+2,J)
        # signos: (-1)^(m-1) en cada suma; normalizar por el signo de U0 (U1 tiene el mismo signo que U0 por paridad)
        r=(U1-(4/3)*n*U0p)/U0
        out.append((nombre,U0,U1/U0,(4/3)*n*U0p/U0,r))
    rw,rt=out[0][4],out[1][4]
    print(f"n={n}: "+"; ".join(f"{a}: U0={b:.4g} U1/U0={c:.4f} vac={d:.4f} r={e:.4f}" for a,b,c,d,e in out)+f"  -> (r_w - r_t)/n = {(rw-rt)/n:.4f}",flush=True)

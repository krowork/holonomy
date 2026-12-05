"""Flecha por olvido a tau pequeño: ¿el salto de entropía es la información de Fisher (Kubo-Mori) que el reloj saca de la familia?

Protocolo de olvido.py: rho_k en la familia de máxima entropía de las vistas de arista V (4n operadores U(1));
rho' = U rho_k U^+ con U = e^{-i K_A tau} (K_A fijo, el de rho_G); rho_{k+1} = máxima entropía con las medias de rho'.
Predicción: con delta = -i[K_A, rho_k] (la velocidad del flujo),
    Delta S_k = D(rho' || rho_{k+1}) = (tau^2/2) g_perp + O(tau^4),
    g_perp = g_KM(delta, delta) - v^T G^{-1} v,
    g_KM(delta, delta) = tr([K_A, rho][K_A, K]),  K = -ln rho_k,
    v_a = tr(delta O_a) = d<O_a>/dtau,  G_ab = d^2 lnZ / dl_a dl_b (covarianza de Kubo-Mori en la familia).
Orden tau^4 y no tau^3: si rho_k es invariante por T, Delta S es par en tau (Proposición olvido(b)).
Se comprueba en el primer paso (rho_0 = rho_G) y en un paso desde rho_5 (cinco pasos previos de tau = 1).

Resultado (data/olvido_fisher_n{8,10,12}.txt, f=0,9, reloj de la mitad A1): la parte par de Delta S cumple la predicción
en los tres tamaños, con par/pred = 0,9996-0,9998 a tau=0,0125 y una corrección -c tau^2, c = 1,3-6,0. La proyección solo
es distinta de cero con flujo y desde rho_5 (Theta=pi/2): sin ella el cociente se queda en 0,901 / 0,972 / 0,966 (n=8/10/12).
La parte impar (orden tau^3, rho_5 no es invariante por T) vale +0,40 / +0,035 / -0,005: tamaño finito.

Con --pi, solo Theta = pi (Corolario cor:par: proyección y parte impar nulas también desde rho_5; n = 8, unos 30 s).

Escribe data/olvido_fisher_n<n>[_pi].csv (n, f, Theta, desde, gKM, proy, gperp, tau, dS_mas, dS_menos, residuo), fila a fila.

Uso: python scripts/olvido_fisher.py --n 10 [--f 0.9] [--pi]
"""
import sys
import time
import numpy as np


def arg(nombre, defecto, tipo=float):
    return tipo(sys.argv[sys.argv.index(nombre) + 1]) if nombre in sys.argv else defecto


F = arg("--f", 0.9)
PI = "--pi" in sys.argv
src = open(__file__.replace("olvido_fisher.py", "olvido.py")).read()
src = src[:src.index("A1, A2 = list(range(0, 5))")].replace(
    'Path(__file__).with_name("markov_pegado.py")', 'Path(r"%s").with_name("markov_pegado.py")' % __file__)
exec(src)  # define mp, n, vmax0, ops, OBL, SECT, a_bloques, medias, gibbs, maxent


def lnrho_bl(lam):
    _, lnZ, _ = gibbs(lam)
    return [sum(l * o for l, o in zip(lam, ob)) - lnZ * np.eye(len(ob[0])) for ob in OBL]


def salto(bl, lam, ub):
    """Un paso del protocolo: devuelve (D(rho'||rho_{k+1}), lam_{k+1}, bloques de rho_{k+1})."""
    blp = [u @ b @ u.conj().T for u, b in zip(ub, bl)]
    lam2, bl2, S2, err = maxent(medias(blp), lam)
    _, lnZ, _ = gibbs(lam2)
    cross = -sum(np.sum(b.T * sum(l * o for l, o in zip(lam2, ob))).real for b, ob in zip(blp, OBL)) + lnZ
    return cross - S_bl(blp), lam2, bl2, err


def g_perp(bl, lam, kb):
    """g_KM de delta = -i[K_A, rho], su proyección sobre la familia y la parte ortogonal."""
    lr = lnrho_bl(lam)
    gkm = sum(np.trace((ka @ b - b @ ka) @ (ka @ (-l) - (-l) @ ka)).real for ka, b, l in zip(kb, bl, lr))
    v = np.array([sum((-1j * np.trace(b @ (o @ ka - ka @ o))).real for b, o, ka in zip(bl, [ob[a] for ob in OBL], kb))
                  for a in range(NP)])
    h = 1e-4
    G = np.empty((NP, NP))
    for a in range(NP):
        e = np.zeros(NP); e[a] = h
        G[:, a] = (medias(gibbs(lam + e)[0]) - medias(gibbs(lam - e)[0])) / (2 * h)
    G = (G + G.T) / 2
    proy = v @ np.linalg.solve(G, v)
    return gkm, proy, gkm - proy


TAUS = (0.2, 0.1, 0.05, 0.025, 0.0125)
import csv
from pathlib import Path
_csv = open(Path(__file__).resolve().parent.parent / "data" / f"olvido_fisher_n{n}{'_pi' if PI else ''}.csv", "w", newline="")
_w = csv.writer(_csv)
_w.writerow(("n", "f", "Theta", "desde", "gKM", "proy", "gperp", "tau", "dS_mas", "dS_menos", "residuo"))
A1, A2 = list(range(n // 2)), list(range(2, 2 + n // 2))
print(f"n={n}  f={F}  vmax(0)={vmax0:.6f}  reloj propio A1={A1[0]}..{A1[-1]}, ajeno A2={A2[0]}..{A2[-1]}", flush=True)
for Th in ((np.pi,) if PI else (0.0, np.pi / 2)):
    t0 = time.time()
    x, res = mp.maxent(F * vmax0, Th)
    rho0, SG = mp.rho_global(x)
    bl0 = a_bloques(rho0)
    lam0 = np.concatenate([np.tile(x, n), np.zeros(n)])
    lam0, bl0, _, err0 = maxent(medias(bl0), lam0)  # rho_G en la parametrización de V
    for nombre, reg in (("propio", A1),):  # A2 es una traslación de A1: mismas entropías globales
        r = mp.ptrace(rho0, reg)
        p, U = np.linalg.eigh((r + r.conj().T) / 2)
        KA = mp.embed((U * (-np.log(p))) @ U.conj().T, reg, n)
        KA = KA.toarray() if hasattr(KA, "toarray") else KA
        kb = [KA[np.ix_(ix, ix)] for ix in SECT]
        fuera = max(np.abs(KA[np.ix_(i1, i2)]).max() for i1 in SECT for i2 in SECT if i1 is not i2 and len(i1) and len(i2))
        estados = [("rho_0", bl0, lam0)]
        bl, lam = bl0, lam0
        w, V = zip(*[np.linalg.eigh((k + k.conj().T) / 2) for k in kb])
        U1 = [(Vi * np.exp(-1j * wi)) @ Vi.conj().T for wi, Vi in zip(w, V)]
        for _ in range(5):
            _, lam, bl, _ = salto(bl, lam, U1)
        estados.append(("rho_5", bl, lam))
        for etiq, bl, lam in estados:
            gkm, proy, gp = g_perp(bl, lam, kb)
            print(f"Th={Th:.2f} reloj {nombre} desde {etiq}: g_KM={gkm:.6e}  proyectada={proy:.6e}  g_perp={gp:.6e}"
                  f"  (K_A fuera de bloques {fuera:.0e})", flush=True)
            for tau in TAUS:
                ut = [(Vi * np.exp(-1j * tau * wi)) @ Vi.conj().T for wi, Vi in zip(w, V)]
                d, _, _, err = salto(bl, lam, ut)
                dm, _, _, errm = salto(bl, lam, [u.conj().T for u in ut])
                _w.writerow((n, F, f"{Th:.2f}", etiq, f"{gkm:.6e}", f"{proy:.6e}", f"{gp:.6e}", tau, f"{d:.6e}", f"{dm:.6e}",
                             f"{max(err, errm):.0e}"))
                _csv.flush()
                pred = tau**2 / 2 * gp
                par, impar = (d + dm) / 2 / pred, (d - dm) / 2 / pred
                print(f"    tau={tau:<7} DS(+)={d:.6e} DS(-)={dm:.6e}  pred={pred:.6e}  par/pred={par:.6f}"
                      f" (par/pred-1)/tau^2={(par-1)/tau**2:+.3f}  impar/(pred tau)={impar/tau:+.4f}"
                      f"  sin proyectar: par/(tau^2 gKM/2)={par*gp/gkm:.6f}  residuo {max(err, errm):.0e}", flush=True)
    print(f"  ({time.time()-t0:.0f} s)", flush=True)

"""Olvido con la memoria restringida a A (sección «Memoria local» de docs/tiempo_flecha.tex).

Anillo de n sitios en la recta isótropa a f*vmax(0) (rho_G de markov_pegado.py), observador A = {0,...,n/2-1}, reloj
K_A = -ln rho_A de rho_G (fijo). La memoria es V_A: A_e, B_e, C_e de las aristas internas de A y Z_j con j en A. La máxima
entropía con V_A es sigma_A (x) I/2^{|Abar|}, así que la sucesión vive en A:
    sigma_0 = Phi_A(rho_G),   sigma_{k+1} = Phi_A(U sigma_k U^+),   U = e^{-i tau K_A}.
Magnitudes:
    salto0   = S(sigma_0 (x) I) - S(rho_G): el primer olvido, de golpe y sin reloj (no depende de tau);
    IAAbar   = I(A:Abar) en rho_G;
    gKM, gperp: métrica de Kubo-Mori de -i[K_A, sigma_0] y su parte ortogonal a la familia de V_A;
    cociente = parte par de dS(+-tau_p) / (tau_p^2/2 gperp), impar = (dS(+) - dS(-)) / (dS(+) + dS(-)), tau_p = 0,02;
               los saltos son la entropía cruzada mínima menos S(sigma_k), exacta a segundo orden en el ajuste;
    salto_k  = S(sigma_k) - S(sigma_{k-1}) con tau = 1, k = 1..30; meseta = media de k = 16..30.

Escribe data/memoria_local_n<n>.csv (n, f, Theta, magnitud, k, valor).

Uso: python scripts/memoria_local.py --n 10   (n = 8, 10: segundos o minutos; n = 12: unos minutos)
"""
import _common  # noqa: F401  (fija OMP_NUM_THREADS antes de numpy)
import csv
import importlib.util
from pathlib import Path
import numpy as np
from scipy.linalg import expm, eigh
from scipy.optimize import minimize

spec = importlib.util.spec_from_file_location("mp", Path(__file__).with_name("markov_pegado.py"))
mp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mp)
n, F, TAUP, PASOS = mp.n, 0.9, 0.02, 30
X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1., -1]).astype(complex)


def op(m, d):
    r = np.array([[1]], complex)
    for k in range(m):
        r = np.kron(r, d.get(k, np.eye(2)))
    return r


def vistas_cadena(m):
    L = []
    for i in range(m - 1):
        j = i + 1
        L += [-(op(m, {i: X, j: X}) + op(m, {i: Y, j: Y})), op(m, {i: X, j: Y}) - op(m, {i: Y, j: X}), -op(m, {i: Z, j: Z})]
    L += [op(m, {i: Z}) for i in range(m)]
    return np.array(L)


def gibbs(l, O):
    w, V = eigh(np.tensordot(l, O, 1)); p = np.exp(w - w.max()); return (V * (p / p.sum())) @ V.conj().T


def medias(r, O): return np.real(np.einsum('aij,ji->a', O, r))


def S(r):
    w = np.linalg.eigvalsh(r); w = w[w > 1e-15]; return -np.sum(w * np.log(w))


def maxent(m, l0, O):
    def fun(l):
        w, V = eigh(np.tensordot(l, O, 1)); c = w.max(); p = np.exp(w - c)
        r = (V * (p / p.sum())) @ V.conj().T
        return np.log(p.sum()) + c - l @ m, medias(r, O) - m
    r = minimize(fun, l0, jac=True, method='BFGS', options={'gtol': 1e-11, 'maxiter': 10000})
    return r.x, r.fun  # r.fun = -tr(m ln pi_lambda) = entropía cruzada, igual a S(Phi) con error de segundo orden


def logm_h(r):
    w, V = eigh(r); return (V * np.log(w)) @ V.conj().T


E0 = min(np.linalg.eigvalsh(-(a_ + c_)).min() for a_, b_, c_ in mp.BLK); vmax = -E0 / (3 * n)
a = n // 2; OA = vistas_cadena(a)
filas = []
for Th in (0.0, np.pi / 2, np.pi):
    x, res = mp.maxent(F * vmax, Th); rG, SG = mp.rho_global(x)
    rG = np.asarray(rG.toarray() if hasattr(rG, "toarray") else rG)
    rA = mp.ptrace(rG, list(range(a))); rA = (rA + rA.conj().T) / 2; KA = -logm_h(rA)
    lA, _ = maxent(medias(rA, OA), np.zeros(len(OA)), OA); sg = gibbs(lA, OA)
    salto0 = S(sg) + (n - a) * np.log(2) - S(rG)
    IAA = 2 * S(rA) - S(rG)  # anillo con A la mitad: S(rho_Abar) = S(rho_A) por la reflexión
    Ks = -logm_h(sg)
    gkm = np.real(np.trace((KA @ sg - sg @ KA) @ (KA @ Ks - Ks @ KA)))
    vv = np.array([np.real(-1j * np.trace((KA @ sg - sg @ KA) @ o)) for o in OA])
    h = 1e-5; G = np.empty((len(OA), len(OA)))
    for b in range(len(OA)):
        e = np.zeros(len(OA)); e[b] = h
        G[:, b] = (medias(gibbs(lA + e, OA), OA) - medias(gibbs(lA - e, OA), OA)) / (2 * h)
    gp = gkm - vv @ np.linalg.solve((G + G.T) / 2, vv)
    dd = []
    for s in (TAUP, -TAUP):
        U = expm(-1j * s * KA); dd.append(maxent(medias(U @ sg @ U.conj().T, OA), lA, OA)[1] - S(sg))
    U = expm(-1j * KA); sk, lk, saltos = sg, lA, []
    for k in range(PASOS):
        lk, Sk = maxent(medias(U @ sk @ U.conj().T, OA), lk, OA); s2 = gibbs(lk, OA); saltos.append(Sk - S(sk)); sk = s2
    mes = np.mean(saltos[15:])
    print(f"n={n} Th={Th:.2f}: S(rho_G)={SG:.4f} salto0={salto0:.4f} I(A:Abar)={IAA:.4f} gKM={gkm:.4e} gperp={gp:.4e} "
          f"cociente={(dd[0]+dd[1])/2/(TAUP**2/2*gp):.4f} impar={(dd[0]-dd[1])/(dd[0]+dd[1]):+.1e} meseta={mes:.3e} "
          f"saltos1-5={['%.2e' % s for s in saltos[:5]]}", flush=True)
    for mag, val in (("S_rhoG", SG), ("salto0", salto0), ("IAAbar", IAA), ("gKM", gkm), ("gperp", gp),
                     ("cociente", (dd[0] + dd[1]) / 2 / (TAUP ** 2 / 2 * gp)), ("impar", (dd[0] - dd[1]) / (dd[0] + dd[1])),
                     ("meseta", mes)):
        filas.append((n, F, Th, mag, "", val))
    filas += [(n, F, Th, "salto", k + 1, s) for k, s in enumerate(saltos)]
with open(Path(__file__).resolve().parent.parent / "data" / f"memoria_local_n{n}.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["n", "f", "Theta", "magnitud", "k", "valor"]); w.writerows(filas)

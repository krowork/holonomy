"""Linealización del olvido con reloj actualizado y memoria extendida en su punto fijo pi = sigma_0 (x) sigmabar_0
(sección «El reloj actualizado» de docs/tiempo_flecha.tex).

En pi, una perturbación h del logaritmo a lo largo de las vistas del horizonte (A_e, B_e, C_e de las aristas (a-1,a) y
(n-1,0)) no cambia la marginal de A a primer orden (las medias de un sitio de sigma_0 y sigmabar_0 son nulas), y el paso
linealizado es
    L h = P_hor( u0 h u0^+ ),   u0 = sigma_0^{i tau} (x) I,
con P_hor la proyección de Kubo-Mori de pi sobre las vistas del horizonte. En la base de esas 6 vistas, L = G^{-1} C con
G_ab = <O_a, O_b>_KM y C_ab = <O_a, u0 O_b u0^+>_KM. ||L||_KM <= 1; si el radio espectral r(tau) < 1, pi atrae
localmente y D_{k+1}/D_k -> r^2.

Magnitudes: r, el menor |autovalor| y ||L||_KM con tau = 1, y el cociente de saltos 5 y 6 de olvido_reloj_n<n>.csv;
con Theta = 0, barrido de r en tau = 0,05 ... 6 (paso 0,05). El espectro de L no depende de Theta: en las cadenas A y Abar
las fases se quitan con un gauge, y sigma_0, sigmabar_0 son los mismos salvo ese gauge.

Escribe data/reloj_estabilidad_n<n>.csv (n, Theta, magnitud, tau, valor).

Uso: python scripts/reloj_estabilidad.py --n 10   (n = 8, 10: segundos o minutos; n = 12: una hora)
"""
import _common  # noqa: F401  (fija OMP_NUM_THREADS antes de numpy)
import csv
import importlib.util
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize

spec = importlib.util.spec_from_file_location("mp", Path(__file__).with_name("markov_pegado.py"))
mp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mp)
n = mp.n; a = n // 2
X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1., -1]).astype(complex)
RAIZ = Path(__file__).resolve().parent.parent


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
    return np.array(L + [op(m, {i: Z}) for i in range(m)])


def maxent_cadena(r, O):
    m = np.real(np.einsum('aij,ji->a', O, r))

    def f(l):
        w, V = eigh(np.tensordot(l, O, 1)); c = w.max(); p = np.exp(w - c)
        rr = (V * (p / p.sum())) @ V.conj().T
        return np.log(p.sum()) + c - l @ m, np.real(np.einsum('aij,ji->a', O, rr)) - m
    l = minimize(f, np.zeros(len(O)), jac=True, method='BFGS', options={'gtol': 1e-12, 'maxiter': 20000}).x
    w, V = eigh(np.tensordot(l, O, 1)); p = np.exp(w - w.max()); return p / p.sum(), V


def horizonte():
    """Las 6 vistas del horizonte como sumas de productos X (en A) (x) Y (en Abar), en índices locales.
    Arista (a-1, a): sitio a-1 de A con el 0 de Abar. Arista (n-1, 0): sitio a-1 de Abar con el 0 de A (orden i = n-1, j = 0)."""
    out = []
    for iA, jB, A_primero in ((a - 1, 0, True), (0, a - 1, False)):
        def par(PA, PB, s=1.0):
            return (s * op(a, {iA: PA}), op(a, {jB: PB}))
        # A_e = -(X_i X_j + Y_i Y_j), B_e = X_i Y_j - Y_i X_j, C_e = -Z_i Z_j, con i el primer sitio de la arista
        out.append([par(X, X, -1), par(Y, Y, -1)])
        out.append([par(X, Y, 1), par(Y, X, -1)] if A_primero else [par(Y, X, 1), par(X, Y, -1)])
        out.append([par(Z, Z, -1)])
    return out


def km(Ot1, Ot2, lm):
    """<O1, O2>_KM en pi, con los operadores ya en la base propia de pi: listas de (XA, XB); lm[i,j,k,l] = media log."""
    tot = 0.0
    for XA, XB in Ot1:
        for YA, YB in Ot2:
            tot += np.einsum('ik,jl,ki,lj,ijkl->', XA, XB, YA, YB, lm, optimize=True)
    return tot


filas = []
OC = vistas_cadena(a)
VMAX = min(np.linalg.eigvalsh(-(a_ + c_)).min() for a_, b_, c_ in mp.BLK) / (-3 * n)
TAUS = np.round(np.arange(0.05, 6.0001, 0.05), 2)
for Th in (0.0, np.pi / 2, np.pi):
    x, _ = mp.maxent(0.9 * VMAX, Th)
    rG, _ = mp.rho_global(x); rG = np.asarray(rG.toarray() if hasattr(rG, "toarray") else rG)
    p, V = maxent_cadena(mp.ptrace(rG, list(range(a))), OC)
    q, W = maxent_cadena(mp.ptrace(rG, list(range(a, n))), OC)
    P = p[:, None] * q[None, :]  # autovalores de pi = sigma_0 (x) sigmabar_0, índice (i, j)
    Pi, Pk = P[:, :, None, None], P[None, None, :, :]
    d = np.log(Pi) - np.log(Pk)  # media logarítmica (Pi - Pk)/(ln Pi - ln Pk) = Pk expm1(d)/d, estable con d -> 0
    lm = Pk * np.where(np.abs(d) < 1e-8, 1 + d / 2, np.expm1(d) / np.where(d == 0, 1, d))
    H = [[(V.conj().T @ XA @ V, W.conj().T @ XB @ W) for XA, XB in o] for o in horizonte()]
    G = np.array([[km(h1, h2, lm) for h2 in H] for h1 in H]).real
    lnp = np.log(p)

    def Lmat(tau):
        ph = np.exp(1j * tau * lnp)  # u0 = sigma_0^{i tau} en la base propia
        Hu = [[((ph[:, None] * XA) * ph.conj()[None, :], XB) for XA, XB in h] for h in H]
        C = np.array([[km(h1, h2, lm) for h2 in Hu] for h1 in H])
        return np.linalg.solve(G, C)

    def radio_norma(tau):
        Lm = Lmat(tau); r = np.abs(np.linalg.eigvals(Lm)).max()
        R = np.linalg.cholesky(G).T  # ||L||_KM = ||R L R^-1||_2
        return r, np.linalg.norm(R @ Lm @ np.linalg.inv(R), 2)
    r1, n1 = radio_norma(1.0)
    obs = None
    f = RAIZ / "data" / f"olvido_reloj_n{n}.csv"
    if f.exists():
        D = {int(r["k"]): float(r["valor"]) for r in csv.DictReader(open(f)) if r["magnitud"] == "D" and abs(float(r["Theta"]) - Th) < 1e-6}
        sal = {int(r["k"]): float(r["valor"]) for r in csv.DictReader(open(f)) if r["magnitud"] == "salto" and abs(float(r["Theta"]) - Th) < 1e-6}
        obs = sal[5] / sal[6]
    ev = np.sort(np.abs(np.linalg.eigvals(Lmat(1.0))))
    print(f"n={n} Th={Th:.2f}: tau=1  |autovalores|={np.round(ev, 4)}  ||L||={n1:.4f}  1/r^2={1 / r1**2:.2f}  "
          f"1/r_min^2={1 / ev[0]**2:.2f}  salto5/salto6 observado={obs}", flush=True)
    filas += [(n, Th, "r", 1.0, r1), (n, Th, "rmin", 1.0, ev[0]), (n, Th, "normaL", 1.0, n1),
              (n, Th, "salto5/salto6", 1.0, obs if obs else "")]
    if Th == 0.0:  # el espectro de L no depende de Theta (sigma_0 y sigmabar_0 son los mismos salvo un gauge)
        rs = np.array([radio_norma(t)[0] for t in TAUS])
        print(f"   barrido tau in [0,05, 6]: r max={rs.max():.5f} (tau={TAUS[rs.argmax()]}), r min={rs.min():.4f} "
              f"(tau={TAUS[rs.argmin()]})  (1-r(0,05))/0,05^2={(1 - rs[0]) / 0.05**2:.3f}", flush=True)
        filas += [(n, Th, "r_barrido", t, v) for t, v in zip(TAUS, rs)]
with open(RAIZ / "data" / f"reloj_estabilidad_n{n}.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["n", "Theta", "magnitud", "tau", "valor"]); w.writerows(filas)

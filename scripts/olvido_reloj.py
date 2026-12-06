"""Memoria extendida con reloj actualizado (variante abierta de la sección «La teoría mínima» de docs/tiempo_flecha.tex).

Anillo de n sitios a 0,9 vmax(0), A = {0,...,n/2-1}, Abar el resto. Sucesión de olvido.py (memoria V: vistas de todas las
aristas y Z_j), pero con el reloj actualizado en cada paso:
    K_A^(k) = -ln (rho_k)_A,   rho'_k = e^{-i tau K_A^(k)} rho_k e^{+i tau K_A^(k)},   rho_{k+1} = Phi(rho'_k).
El flujo conserva (rho_k)_A y Phi conserva las medias de V, así que las medias de V_A y de V_Abar son las de rho_G en todos los
pasos, y S(rho_k) <= S_cota = S(sigma_0) + S(sigmabar_0), con sigma_0 (sigmabar_0) la máxima entropía con las vistas de rho_G en A
(Abar). Magnitudes por paso: S_k - S_G, D_k = S_cota - S_k, I(A:Abar), deriva máxima de las medias de V_A y V_Abar, la mayor
|multiplicador| de las aristas del horizonte y de todas, y la anchura ln p_max - ln p_min del espectro de (rho_k)_A (las dos
hipótesis del Teorema teo:reloj-global; el CSV de n = 12, de una versión anterior, no las tiene). Se para cuando el salto baja de 1e-10 (el suelo numérico de D, de hasta
1e-7, lo fija la precisión de los ajustes).

Escribe data/olvido_reloj_n<n>[_tau<tau>].csv (n, Theta, magnitud, k, valor).

Uso: python scripts/olvido_reloj.py --n 8 [--tau 0.4]   (n = 8: segundos; n = 10: minutos; n = 12: dos horas)
"""
import _common  # noqa: F401  (fija OMP_NUM_THREADS antes de numpy)
import csv
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

_src = Path(__file__).with_name("olvido.py").read_text()
_src = _src[:_src.index("A1, A2 = list(range(0, 5))")].replace(
    'Path(__file__).with_name("markov_pegado.py")', 'Path(%r).with_name("markov_pegado.py")' % str(Path(__file__)))
exec(_src)
a = n // 2; A = list(range(a)); B = list(range(a, n))
HOR = [3 * (a - 1) + t for t in range(3)] + [3 * (n - 1) + t for t in range(3)]  # aristas (a-1,a) y (n-1,0)
IA = [3 * i + t for i in range(a - 1) for t in range(3)] + [3 * n + i for i in A]          # V_A
IB = [3 * i + t for i in range(a, n - 1) for t in range(3)] + [3 * n + i for i in B]       # V_Abar
TOL = 1e-10
TAU = float(sys.argv[sys.argv.index("--tau") + 1]) if "--tau" in sys.argv else 1.0
SUF = "" if TAU == 1.0 else f"_tau{TAU:g}"
PASOS = 30 if TAU == 1.0 else 80
X1 = np.array([[0, 1], [1, 0]], complex); Y1 = np.array([[0, -1j], [1j, 0]]); Z1 = np.diag([1., -1]).astype(complex)


def op(m, d):
    r = np.array([[1]], complex)
    for k in range(m):
        r = np.kron(r, d.get(k, np.eye(2)))
    return r


def vistas_cadena(m):
    L = []
    for i in range(m - 1):
        j = i + 1
        L += [-(op(m, {i: X1, j: X1}) + op(m, {i: Y1, j: Y1})), op(m, {i: X1, j: Y1}) - op(m, {i: Y1, j: X1}),
              -op(m, {i: Z1, j: Z1})]
    return np.array(L + [op(m, {i: Z1}) for i in range(m)])


def S_maxent_cadena(r, O):
    """S de la máxima entropía con las vistas de cadena O de r (= entropía cruzada mínima)."""
    m = np.real(np.einsum('aij,ji->a', O, r))

    def f(l):
        w, V = np.linalg.eigh(np.tensordot(l, O, 1)); c = w.max(); p = np.exp(w - c)
        rr = (V * (p / p.sum())) @ V.conj().T
        return np.log(p.sum()) + c - l @ m, np.real(np.einsum('aij,ji->a', O, rr)) - m
    return minimize(f, np.zeros(len(O)), jac=True, method='BFGS', options={'gtol': 1e-12, 'maxiter': 20000}).fun


def reloj(bl, t):
    """Bloques de e^{-i t K_A}, K_A = -ln (rho)_A del estado de bloques bl."""
    r = mp.ptrace(a_pleno(bl), A); p, V = np.linalg.eigh((r + r.conj().T) / 2)
    u = mp.embed((V * np.exp(1j * t * np.log(p))) @ V.conj().T, A, n)
    u = u.toarray() if hasattr(u, "toarray") else u
    return [u[np.ix_(ix, ix)] for ix in SECT]


def paso(bl, lam, t):
    ub = reloj(bl, t); blp = [u @ b @ u.conj().T for u, b in zip(ub, bl)]
    return maxent(medias(blp), lam)


OC = vistas_cadena(a)
filas = []
for Th in (0.0, np.pi / 2, np.pi):
    t0 = time.time()
    x, res = mp.maxent(0.9 * vmax0, Th); rho0, SG = mp.rho_global(x)
    rho0 = np.asarray(rho0.toarray() if hasattr(rho0, "toarray") else rho0)
    Scota = S_maxent_cadena(mp.ptrace(rho0, A), OC) + S_maxent_cadena(mp.ptrace(rho0, B), OC)
    bl = a_bloques(rho0); lam = np.concatenate([np.tile(x, n), np.zeros(n)]); lam, bl, S, _ = maxent(medias(bl), lam)
    m0 = medias(bl); Ss = [S]
    print(f"n={n} Th={Th:.2f}: S_G={SG:.6f}  S_cota-S_G={Scota - SG:.6f}", flush=True)
    filas += [(n, Th, "S_G", "", SG), (n, Th, "cota", "", Scota - SG)]
    for k in range(PASOS + 1):
        rp = a_pleno(bl); I = mp.S(mp.ptrace(rp, A)) + mp.S(mp.ptrace(rp, B)) - Ss[-1]; m = medias(bl)
        der = max(np.abs(m[IA] - m0[IA]).max(), np.abs(m[IB] - m0[IB]).max()); lh = np.abs(lam[HOR]).max()
        D = Scota - Ss[-1]
        r_ = mp.ptrace(rp, A); w_ = np.linalg.eigvalsh((r_ + r_.conj().T) / 2); anch = np.log(w_.max() / w_.min())
        filas += [(n, Th, "S_k-S_G", k, Ss[-1] - SG), (n, Th, "D", k, D), (n, Th, "IAAbar", k, I),
                  (n, Th, "deriva_VA", k, der), (n, Th, "lam_hor", k, lh), (n, Th, "anchura_lnrhoA", k, anch),
                  (n, Th, "lam_max", k, np.abs(lam).max())]
        if k <= 5 or k % 5 == 0:
            print(f"  k={k:2d}  S-S_G={Ss[-1] - SG:.6f}  D={D:.3e}  I(A:Abar)={I:.3e}  |lam_hor|={lh:.3e}  "
                  f"deriva V_A,V_Abar={der:.1e}  ({time.time() - t0:.0f} s)", flush=True)
        if k == PASOS or (k > 0 and Ss[-1] - Ss[-2] < TOL):
            break
        lam, bl, S, err = paso(bl, lam, TAU); Ss.append(S)
        if err > 1e-7:
            print(f"   aviso: residuo {err:.1e} en el paso {k + 1}", flush=True)
    d = np.diff(Ss)
    filas += [(n, Th, "salto", i + 1, s) for i, s in enumerate(d)]
    print(f"  saltos: {' '.join('%.2e' % s for s in d[:8])} ...  min salto = {d.min():.1e}", flush=True)
with open(Path(__file__).resolve().parent.parent / "data" / f"olvido_reloj_n{n}{SUF}.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["n", "Theta", "magnitud", "k", "valor"]); w.writerows(filas)

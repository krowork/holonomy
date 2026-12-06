"""Cota a priori de los multiplicadores del horizonte (Proposición prop:cota-multiplicadores de docs/tiempo_flecha.tex).

Anillo de n sitios a 0,9 vmax(0), Theta = 0, A = {0,...,n/2-1}. Para una dirección unitaria w de los 6 multiplicadores del
horizonte, rho(t w) es el estado de la familia con lambda_hor = t w y los multiplicadores de A y Abar ajustados a las medias de
los datos; S(t) = S(rho(t w)) decrece estrictamente con t (proposición) desde S(sigma_0 (x) sigmabar_0). T(w) es el t en que
S(t) = S(rho_G); si existe para todo w, sup_w T(w) acota los multiplicadores del horizonte de toda sucesión con el reloj
actualizado, con cualquier tau.

Por dirección: el primer t de la malla t = 0,25 * 1,25^m (hasta 60) con S(t) < S(rho_G), que acota T(w) por arriba, la
mayor aumento de S entre puntos consecutivos de la malla (comprobación de la monotonía: debe ser negativo) y
S - S(rho_G) en el último punto calculado, 4 veces el cruce (o t_max = 60 si no cruza). Direcciones: los 12 ejes +-e_i y
--rayos direcciones al azar (semilla 1). Además, T de la dirección de rho_G (debe ser |lambda_hor(rho_G)|).

Con --sonda, en lugar de lo anterior, siete direcciones cerca del ZZ puro del horizonte (e2, e5), con t_max = 400.

Escribe data/reloj_cota_multiplicadores_n<n>[_sonda].csv (n, dir, magnitud, valor).

Uso: python scripts/reloj_cota_multiplicadores.py --n 8 --rayos 100   (n = 8: una hora; n = 10: varias)
"""
import _common  # noqa: F401  (fija OMP_NUM_THREADS antes de numpy)
import csv
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, brentq

_src = Path(__file__).with_name("olvido.py").read_text()
_src = _src[:_src.index("A1, A2 = list(range(0, 5))")].replace(
    'Path(__file__).with_name("markov_pegado.py")', 'Path(%r).with_name("markov_pegado.py")' % str(Path(__file__)))
exec(_src)
a = n // 2; A = list(range(a)); B = list(range(a, n))
HOR = np.array([3 * (a - 1) + t for t in range(3)] + [3 * (n - 1) + t for t in range(3)])
IAB = np.array([3 * i + t for i in range(a - 1) for t in range(3)] + [3 * n + i for i in A]
               + [3 * i + t for i in range(a, n - 1) for t in range(3)] + [3 * n + i for i in B])
RAYOS = int(sys.argv[sys.argv.index("--rayos") + 1]) if "--rayos" in sys.argv else 100
TMAX = 60.0
MALLA = [0.25 * 1.25**m for m in range(40) if 0.25 * 1.25**m <= TMAX] + [TMAX]

x, _ = mp.maxent(0.9 * vmax0, 0.0); rho0, SG = mp.rho_global(x)
bl = a_bloques(rho0); lam0 = np.concatenate([np.tile(x, n), np.zeros(n)]); lam0, bl, _, _ = maxent(medias(bl), lam0)
mG = medias(bl)


def S_de(lh, l0):
    """Entropía del estado con multiplicadores del horizonte lh y los de A, Abar ajustados a los datos."""
    def f(lab):
        l = np.zeros(NP); l[IAB] = lab; l[HOR] = lh
        b, lnZ, _ = gibbs(l)
        return lnZ - lab @ mG[IAB], medias(b)[IAB] - mG[IAB]
    r = minimize(f, l0, jac=True, method="BFGS", options=dict(gtol=1e-9, maxiter=5000))
    l = np.zeros(NP); l[IAB] = r.x; l[HOR] = lh
    return gibbs(l)[2], r.x


def rayo(w):
    l0 = np.zeros(len(IAB)); S0, l0 = S_de(np.zeros(6), l0)
    Ss, tcruce = [S0], None
    for t in MALLA:
        S, l0 = S_de(t * w, l0); Ss.append(S)
        if tcruce is None and S < SG:
            tcruce = t
            if t < TMAX:
                continue
        if tcruce is not None and t >= min(TMAX, 4 * tcruce):
            break
    crece = max(np.diff(Ss))
    return tcruce, crece, Ss[-1] - SG, S0


filas = []
lhG = lam0[HOR]; TG = np.linalg.norm(lhG)
S0, l0 = S_de(np.zeros(6), np.zeros(len(IAB)))
print(f"n={n}: S_G={SG:.6f}  S(pi)={S0:.6f}  |lambda_hor(rho_G)|={TG:.6f}", flush=True)
wG = lhG / TG
TGr = brentq(lambda t: S_de(t * wG, l0)[0] - SG, 0.5 * TG, 1.5 * TG, xtol=1e-8)
print(f"  dirección de rho_G: T = {TGr:.6f} (|lambda_hor(rho_G)| = {TG:.6f})", flush=True)
filas += [(n, "rhoG", "T", TGr), (n, "rhoG", "norma_lambda_hor", TG), (n, "", "S_G", SG), (n, "", "S_pi", S0)]
rng = np.random.default_rng(1)
SONDA = "--sonda" in sys.argv  # direcciones cerca del ZZ puro del horizonte (e2, e5), con t_max = 400
if SONDA:
    TMAX = 400.0; MALLA[:] = [0.25 * 1.25**m for m in range(60) if 0.25 * 1.25**m <= TMAX] + [TMAX]
    e = np.eye(6)
    DIRS = [(nm, w / np.linalg.norm(w)) for nm, w in (
        ("e2+e5", e[2] + e[5]), ("e2-e5", e[2] - e[5]), ("e2+0,1e0", e[2] + 0.1 * e[0]), ("e2+0,1e1", e[2] + 0.1 * e[1]),
        ("e2+0,3e3", e[2] + 0.3 * e[3]), ("e2+e5+0,1e0", e[2] + e[5] + 0.1 * e[0]), ("e2+0,05e0", e[2] + 0.05 * e[0]))]
else:
    DIRS = [("+e%d" % i, np.eye(6)[i]) for i in range(6)] + [("-e%d" % i, -np.eye(6)[i]) for i in range(6)]
    for i in range(RAYOS):
        w = rng.normal(size=6); DIRS.append(("r%d" % i, w / np.linalg.norm(w)))
peor_T, peor_S = 0.0, -np.inf
for nombre, w in DIRS:
    tc, crece, Sfin, _ = rayo(w)
    filas += [(n, nombre, "t_cruce", tc if tc else ""), (n, nombre, "max_dS", crece), (n, nombre, "S_fin-S_G", Sfin)]
    peor_T = max(peor_T, tc if tc else np.inf); peor_S = max(peor_S, Sfin)
    print(f"  {nombre:5s} t_cruce<={tc}  max salto de S en la malla={crece:+.1e}  S_fin-S_G={Sfin:+.4f}", flush=True)
print(f"n={n}: {len(DIRS)} direcciones; sup T <= {peor_T:.3f}; max S_fin-S_G = {peor_S:+.4f}", flush=True)
filas += [(n, "", "sup_t_cruce", peor_T), (n, "", "max_S_fin-S_G", peor_S), (n, "", "direcciones", len(DIRS))]
with open(Path(__file__).resolve().parent.parent / "data" / f"reloj_cota_multiplicadores_n{n}{'_sonda' if SONDA else ''}.csv", "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["n", "dir", "magnitud", "valor"]); wr.writerows(filas)

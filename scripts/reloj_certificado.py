"""Certificado de que todo rayo de multiplicadores del horizonte cruza S(rho_G) (Proposición prop:certificado de
docs/tiempo_flecha.tex).

Anillo de n sitios a 0,9 vmax(0), A = {0,...,n/2-1}. rho(l) es el estado de la familia con multiplicadores del horizonte l y
los de A y Abar ajustados a las medias de los datos (reloj_cota_multiplicadores.py). Para cada punto calculado q_i = <O_hor> en
rho(l_i), con entropía S_i, la desigualdad de Gibbs da, para todo estado rho con las medias de los datos en A y Abar,
    S(rho) <= S_i - l_i . (mu(rho) - q_i),
así que todo estado con S(rho) >= S(rho_G) tiene mu(rho) en el poliedro P = interseccion de {l_i . (mu - q_i) <= S_i - S_G}.
Los q_i son medias de estados de rango completo: su envolvente convexa Q está en el interior del conjunto de medias. Si P esta en
Q, todo estado con S >= S(rho_G) tiene las medias del horizonte en el compacto Q del interior, los multiplicadores están acotados y
todo rayo cruza S(rho_G).

Comprobación: facetas de Q con qhull; para cada faceta a.mu <= b, programa lineal max a.mu en P; holgura b - max >= 0. Si alguna
falla, su vértice v de P (el máximo del programa lineal) se trata con un plano de corte: se resuelve la máxima entropía con
las medias de los datos y medias del horizonte v; si su entropía es menor que S_G, su plano tangente corta v; si no, v es
interior y entra en Q; si v no es alcanzable (el ajuste no converge), se corta en el punto s v del segmento con el mayor s
alcanzable. Se repite hasta que todas las facetas pasan o se agotan las rondas.

Con --reusar, lee los puntos de una corrida anterior en lugar de calcular los rayos.

Estado (2026-12-06): con n = 8, Theta = 0, 40 rayos al azar y lotes de 60, la holgura mínima pasó de -1,94 a -1,26, -0,89 y
-0,70 en tres rondas de cortes (unos 40 minutos por ronda, creciendo con el número de facetas de Q), y la corrida se detuvo sin
certificado. Mejoras pendientes: copias de los cortes por las simetrías de los datos (U(1) en Abar, P, reflexión del anillo) y
una Q con menos puntos.

Escribe data/reloj_certificado_n<n>_th<Theta>.csv (n, Theta, magnitud, valor) y los puntos en
data/reloj_certificado_puntos_n<n>_th<Theta>.csv.

Uso: python scripts/reloj_certificado.py --n 8 [--theta 0] [--rayos 60] [--rondas 30] [--reusar]
"""
import _common  # noqa: F401  (fija OMP_NUM_THREADS antes de numpy)
import csv
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, linprog
from scipy.spatial import ConvexHull

_src = Path(__file__).with_name("olvido.py").read_text()
_src = _src[:_src.index("A1, A2 = list(range(0, 5))")].replace(
    'Path(__file__).with_name("markov_pegado.py")', 'Path(%r).with_name("markov_pegado.py")' % str(Path(__file__)))
exec(_src)
arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d  # noqa: E731
TH, RAYOS, RONDAS, LOTE = arg("--theta", 0.0), arg("--rayos", 60), arg("--rondas", 30), arg("--lote", 60)
a = n // 2; A = list(range(a)); B = list(range(a, n))
HOR = np.array([3 * (a - 1) + t for t in range(3)] + [3 * (n - 1) + t for t in range(3)])
IAB = np.array([3 * i + t for i in range(a - 1) for t in range(3)] + [3 * n + i for i in A]
               + [3 * i + t for i in range(a, n - 1) for t in range(3)] + [3 * n + i for i in B])
MALLA = [0.25 * 1.25**m for m in range(40) if 0.25 * 1.25**m <= 120]
RAIZ = Path(__file__).resolve().parent.parent

x, _ = mp.maxent(0.9 * vmax0, TH); rho0, SG = mp.rho_global(x)
bl = a_bloques(rho0); lam0 = np.concatenate([np.tile(x, n), np.zeros(n)]); lam0, bl, _, _ = maxent(medias(bl), lam0)
mG = medias(bl)


def punto(lh, l0):
    """(S, q = medias del horizonte, multiplicadores de X, residuo) del estado con multiplicadores del horizonte lh."""
    def f(lab):
        l = np.zeros(NP); l[IAB] = lab; l[HOR] = lh
        b, lnZ, _ = gibbs(l)
        return lnZ - lab @ mG[IAB], medias(b)[IAB] - mG[IAB]
    r = minimize(f, l0, jac=True, method="BFGS", options=dict(gtol=1e-10, maxiter=8000))
    l = np.zeros(NP); l[IAB] = r.x; l[HOR] = lh
    b, _, S = gibbs(l); m = medias(b)
    return S, m[HOR], r.x, np.abs(m[IAB] - mG[IAB]).max()


PUNTOS = []  # (l (6), q (6), S, residuo)


def rayo(w):
    l0 = lam0[IAB].copy(); cruce = None
    for t in MALLA:
        S, q, l0, res = punto(t * w, l0)
        PUNTOS.append((t * w, q, S, res))
        if cruce is None and S < SG:
            cruce = t
        if cruce is not None and t >= 2 * cruce:
            break
    return cruce


CAJA = [(-2, 2), (-2, 2), (-1, 1)] * 2  # |<A_e>|, |<B_e>| <= 2, |<C_e>| <= 1: válida para todo estado


def comprobar():
    L = np.array([p[0] for p in PUNTOS]); Q = np.array([p[1] for p in PUNTOS]); S = np.array([p[2] for p in PUNTOS])
    Aub, bub = L, np.einsum("ij,ij->i", L, Q) + S - SG  # P: L_i . mu <= L_i . q_i + S_i - S_G
    hull = ConvexHull(Q)
    peor, malas = np.inf, []
    for eq in hull.equations:  # eq[:6] . mu + eq[6] <= 0 dentro de Q
        a_, b_ = eq[:6], -eq[6]
        r = linprog(-a_, A_ub=Aub, b_ub=bub, bounds=CAJA, method="highs")
        if r.status != 0:
            raise RuntimeError("P no acotado")
        hol = b_ - a_ @ r.x
        peor = min(peor, hol)
        if hol < 0:
            malas.append((hol, r.x))
    malas.sort(key=lambda z: z[0])
    return peor, malas, len(hull.equations)


def maxent_v(v, lam_ini):
    """Máxima entropía con las medias de los datos en X y v en el horizonte: (lam, S, q, residuo) o None."""
    m = mG.copy(); m[HOR] = v
    try:
        lam, b, S, err = maxent(m, lam_ini)
    except (FloatingPointError, np.linalg.LinAlgError):
        return None
    if not np.isfinite(S) or err > 1e-6 or np.abs(lam).max() > 1e3:
        return None
    return lam, S, medias(b)[HOR], err


def cortar(v):
    """Trata el vértice v: añade un plano de corte o un punto interior. Devuelve qué hizo."""
    lam_ini = lam0.copy()
    out = maxent_v(v, lam_ini)
    if out is not None:
        lam, S, q, err = out
        PUNTOS.append((lam[HOR], q, S, err))
        return "corte" if S < SG else "interior"
    lo, hi, mejor = 0.0, 1.0, None  # mayor s alcanzable en el segmento
    for _ in range(8):
        mid = (lo + hi) / 2
        o = maxent_v(mid * v, lam_ini)
        if o is None:
            hi = mid
        else:
            lo, lam_ini, mejor = mid, o[0], o
    if mejor is None:
        return "sin_punto"
    lam, S, q, err = mejor
    PUNTOS.append((lam[HOR], q, S, err))
    return "corte_segmento" if S < SG else "segmento_alto"


t0 = time.time()
print(f"n={n} Theta={TH:.2f}: S_G={SG:.6f}", flush=True)
suf = f"n{n}_th{TH:.2f}"
fpuntos = RAIZ / "data" / f"reloj_certificado_puntos_{suf}.csv"
rng = np.random.default_rng(1)
if "--reusar" in sys.argv and fpuntos.exists():
    for r in csv.DictReader(open(fpuntos)):
        PUNTOS.append((np.array([float(r[f"l{i}"]) for i in range(6)]), np.array([float(r[f"q{i}"]) for i in range(6)]),
                       float(r["S"]), float(r["residuo"])))
    nray = -1
else:
    e = np.eye(6)
    DIRS = [s_ * e[i] for i in range(6) for s_ in (1, -1)]
    DIRS += [w / np.linalg.norm(w) for w in (e[2] + e[5], e[2] - e[5], -e[2] + e[5], -e[2] - e[5])]
    DIRS += [w / np.linalg.norm(w) for w in rng.normal(size=(RAYOS, 6))]
    for w in DIRS:
        rayo(w)
    nray = len(DIRS)


def guardar():
    with open(fpuntos, "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow([f"l{i}" for i in range(6)] + [f"q{i}" for i in range(6)] + ["S", "residuo"])
        wr.writerows([list(p[0]) + list(p[1]) + [p[2], p[3]] for p in PUNTOS])


guardar()
print(f"  {len(PUNTOS)} puntos iniciales ({time.time() - t0:.0f} s)", flush=True)
cuenta = {}
for ronda in range(RONDAS + 1):
    peor, malas, nf = comprobar()
    print(f"  ronda {ronda}: {len(PUNTOS)} puntos, {nf} facetas de Q, holgura mínima {peor:+.3e}, {len(malas)} fallan "
          f"({time.time() - t0:.0f} s)", flush=True)
    if not malas or ronda == RONDAS:
        break
    elegidos = []
    for hol, v in malas:  # los vértices más salientes, sin repetir
        if all(np.linalg.norm(v - u) > 1e-3 for u in elegidos):
            elegidos.append(v)
        if len(elegidos) == LOTE:
            break
    for v in elegidos:
        k = cortar(v); cuenta[k] = cuenta.get(k, 0) + 1
    print(f"    vértices tratados: {cuenta}", flush=True)
    guardar()
res = max(p[3] for p in PUNTOS)
print(f"n={n} Theta={TH:.2f}: {'CERTIFICADO' if peor >= 0 else 'SIN CERTIFICADO'}  holgura mínima {peor:+.3e}, "
      f"{len(PUNTOS)} puntos, {nf} facetas, residuo máximo de las medias de los datos {res:.1e}", flush=True)
with open(RAIZ / "data" / f"reloj_certificado_{suf}.csv", "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["n", "Theta", "magnitud", "valor"])
    wr.writerows([(n, TH, "S_G", SG), (n, TH, "holgura_minima", peor), (n, TH, "certificado", int(peor >= 0)),
                  (n, TH, "rayos", nray), (n, TH, "puntos", len(PUNTOS)), (n, TH, "facetas", nf),
                  (n, TH, "residuo_max", res), (n, TH, "rondas", ronda)] + [(n, TH, "vertices_" + k, v) for k, v in cuenta.items()])
with open(fpuntos, "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow([f"l{i}" for i in range(6)] + [f"q{i}" for i in range(6)] + ["S", "residuo"])
    wr.writerows([list(p[0]) + list(p[1]) + [p[2], p[3]] for p in PUNTOS])

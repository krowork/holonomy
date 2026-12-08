"""Certificado de prop:caras con las simetrías de los datos (docs/tiempo_flecha.tex, Proposición prop:certificado).

Mismo esquema que reloj_certificado.py (cortes de Gibbs P, envolvente Q de medias de estados de rango completo, P en Q), en el
dominio fundamental de las simetrías de los datos con Theta = 0:
    U(1) en Abar: gira (A_1, B_1) un ángulo alpha y (A_2, B_2) un ángulo -alpha;
    P = X^n:      B_1, B_2 -> -B_1, -B_2;
    reflexión R:  (A_1, B_1, C_1) <-> (A_2, -B_2, C_2).
Las tres vienen de unitarias que dejan fijas las medias de los datos en X, así que conservan C, la entropía máxima S* y el
conjunto de nivel K = {S* >= S(rho_G)}. Todo punto de C se lleva por ellas al dominio fundamental
    D = {B_1 = 0, A_1 >= 0, B_2 >= 0, C_1 >= C_2},
y basta comprobar K n D en Q. Cada punto calculado (l, q, S) da, por cada simetría g, el punto interior g q y, si S < S_G, el
corte (g l) . (mu - g q) <= S - S_G. Se usan las imágenes por {id, R} x {id, P} x {rotaciones de k pi/8} y la rotación que
lleva el punto a B_1 = 0. Q es la envolvente de las imágenes en el hiperplano B_1 = 0 (cinco dimensiones).

Las matrices de las simetrías se calculan con las unitarias y se comprueba que son ortogonales y conservan los datos.
Comprobación: vértices de P_D (intersección de semiespacios, qhull) frente a las facetas de Q; equivale a los programas
lineales por faceta (comprobar_lp, con highspy), que son mucho más lentos.

Los vértices de P que fallan se cortan con el plano soporte de K en el punto del segmento de 0 al vértice donde la entropía
máxima cruza S(rho_G); el punto alcanzable más lejano del segmento entra en Q.

Lee los puntos de data/reloj_certificado_puntos_n<n>_th0.00.csv si existen (--reusar); escribe los nuevos en el mismo fichero y
el resumen en data/reloj_certificado_sim_n<n>.csv.

Opciones: --margen eta (Q solo con los puntos de S <= S_G - eta, fuera de K: sin ella, Q contiene los puntos de cruce, P la toca
y la holgura tiende a cero sin hacerse positiva); --empujar (cada vértice tratado aporta a Q el punto alcanzable más lejano en su
dirección, por continuación hasta la caja); --objetivo h (también se tratan los vértices con holgura menor que h, y se certifica
con holgura >= h); --errores (cortes aflojados con las correcciones de reloj_certificado_error.py); --solo (comprueba sin escribir).

Resultado (2026-12-08, n = 8): con --margen 0.02 --empujar --objetivo 1e-4, certificado en dos rondas; con --errores, holgura
mínima 1,03e-4, 12343 puntos, 748612 cortes útiles, 53920 vértices de Q, 527586 facetas (una hora por comprobación, 1,2 GB).

Uso: python scripts/reloj_certificado_sim.py --n 8 --reusar --rondas 8 --lote 300 --procesos 12 --sep 0.02 --margen 0.02 \
         --empujar --objetivo 1e-4
     python scripts/reloj_certificado_error.py --n 8
     python scripts/reloj_certificado_sim.py --n 8 --reusar --rondas 0 --margen 0.02 --objetivo 1e-5 --errores
"""
import _common  # noqa: F401  (fija OMP_NUM_THREADS antes de numpy)
import csv
import gc
import sys
import time
from pathlib import Path
import numpy as np
import highspy
import multiprocessing as mproc
from scipy.spatial import ConvexHull, HalfspaceIntersection

_cert = Path(__file__).with_name("reloj_certificado.py").read_text()
_cert = _cert[:_cert.index("t0 = time.time()")]
exec(compile(_cert, str(Path(__file__).with_name("reloj_certificado.py")), "exec"))
LOTE = arg("--lote", 60)

# --- simetrías: matrices 6x6 sobre las medias del horizonte (iguales para los multiplicadores: son ortogonales)
OH = [ops[i].toarray() for i in HOR]
dim = 2**n
BITS = np.array([[(b >> (n - 1 - j)) & 1 for j in range(n)] for b in range(dim)])


def matriz(U):
    M = np.array([[np.trace(U.conj().T @ Oa @ U @ Ob).real / np.trace(Ob @ Ob).real for Ob in OH] for Oa in OH])
    res = max(np.abs(U.conj().T @ Oa @ U - sum(M[i, j] * OH[j] for j in range(6))).max() for i, Oa in enumerate(OH))
    assert res < 1e-10 and np.allclose(M @ M.T, np.eye(6)), res
    return M


def unitaria_perm(pi):
    U = np.zeros((dim, dim))
    for b in range(dim):
        U[sum(BITS[b, j] << (n - 1 - pi[j]) for j in range(n)), b] = 1
    return U


Urot = np.diag(np.exp(-1j * 0.3 * (1 - 2 * BITS[:, a:]).sum(1) / 2))
Upx = np.zeros((dim, dim)); Upx[(dim - 1) ^ np.arange(dim), np.arange(dim)] = 1
Ur = unitaria_perm([a - 1 - j for j in range(a)] + [n - 1 - k for k in range(n - a)])
MPX, MR = matriz(Upx), matriz(Ur)
M03 = matriz(Urot)
SIGNO = np.sign(M03[1, 0])  # (A_1, B_1) gira en sentido SIGNO * alpha


def rot(al):
    c, s = np.cos(al), np.sin(al)
    M = np.eye(6)
    M[np.ix_([0, 1], [0, 1])] = [[c, -SIGNO * s], [SIGNO * s, c]]
    M[np.ix_([3, 4], [3, 4])] = [[c, SIGNO * s], [-SIGNO * s, c]]
    return M


assert np.allclose(rot(0.3), M03)
for U in (Urot, Upx, Ur):  # las simetrías conservan las medias de los datos en X
    r2 = U @ a_pleno(bl) @ U.conj().T
    assert np.abs(medias(a_bloques(r2))[IAB] - mG[IAB]).max() < 1e-10
PI = rot(np.pi)


def canon_rotP(mu):
    """Matriz g (rotación y P) que lleva mu a B_1 = 0, A_1 >= 0, B_2 >= 0."""
    g = rot(-SIGNO * np.arctan2(mu[1], mu[0]))
    if (g @ mu)[4] < 0:
        g = MPX @ g
    return g


def imagenes(mu):
    """Simetrías que llevan mu al hiperplano B_1 = 0, en las cuatro regiones de signos de A_1, B_2, para mu y R mu."""
    out = []
    for h in (np.eye(6), MR):
        g = canon_rotP(h @ mu) @ h
        out += [g, PI @ g, MPX @ g, PI @ MPX @ g]
    return out


ANG = [rot(k * np.pi / 8) for k in range(16)]
GCORTE = [r @ p @ h for r in ANG for p in (np.eye(6), MPX) for h in (np.eye(6), MR)]


CORR = None  # con --errores: correcciones de los cortes de reloj_certificado_error.py
if "--errores" in sys.argv:
    CORR = np.array([float(r["correccion"]) for r in csv.DictReader(open(RAIZ / "data" / f"reloj_certificado_error_n{n}.csv"))])
MARGEN = arg("--margen", -np.inf)  # sin --margen, Q con todos los puntos


def construir():
    L = np.array([p[0] for p in PUNTOS]); Qp = np.array([p[1] for p in PUNTOS]); S = np.array([p[2] for p in PUNTOS])
    qs, filas, rhs = [], [], []
    corr = CORR if CORR is not None else np.zeros(len(S))
    assert len(corr) == len(S)
    for l, q, s, c_ in zip(L, Qp, S, corr):
        gs = imagenes(q)
        if s <= SG - MARGEN:  # Q solo con puntos fuera de K, a distancia de entropía MARGEN: holgura robusta
            qs += [g @ q for g in gs]
        if s < SG:
            for g in gs + GCORTE:
                gl, gq = g @ l, g @ q
                filas.append(gl); rhs.append(gl @ gq + s + c_ - SG)  # c_: corrección por el error del ajuste
    return np.array(qs), np.array(filas), np.array(rhs)


RED = [0, 2, 3, 4, 5]  # coordenadas en el hiperplano B_1 = 0


BLOQUE = 10**7  # tamaño de bloque de la poda (con bloques de 1,2e5 la comprobación tardaba el triple)


def _envolvente(X):
    try:
        return ConvexHull(X)
    except Exception:  # puntos casi repetidos: perturbación de qhull de orden 1e-11
        return ConvexHull(X, qhull_options="QJ")


def _semiespacios(H, x0):
    try:
        return HalfspaceIntersection(H, x0)
    except Exception:  # semiespacios casi repetidos: perturbación de qhull de orden 1e-11
        return HalfspaceIntersection(H, x0, qhull_options="QJ")


def comprobar():
    """P_D en Q por los vértices de P_D (intersección de semiespacios) frente a las facetas de Q."""
    qs, Aub, bub = construir()
    qs = np.unique(np.round(qs, 10), axis=0)  # imágenes repetidas por las simetrías
    nq = len(qs)
    qs = qs[:, RED]
    if len(qs) > BLOQUE:  # los vértices de Q están entre los vértices de las envolventes de cada bloque
        qs = np.vstack([qs[i:i + BLOQUE][_envolvente(qs[i:i + BLOQUE]).vertices] for i in range(0, len(qs), BLOQUE)])
    hull = _envolvente(qs)
    # P_D en coordenadas RED: cortes, paredes A_1 >= 0, B_2 >= 0, C_1 >= C_2, y la caja
    x0 = np.array([0.02, 0.01, 0.0, 0.02, -0.01])  # cerca de pi (mu = 0), dentro de D
    Ah, bh = Aub[:, RED], bub
    nr = np.linalg.norm(Ah, axis=1)
    assert (bh[nr < 1e-12] >= 0).all()  # cortes sin componente en B_1 = 0: triviales
    Ah, bh, nr = Ah[nr >= 1e-12], bh[nr >= 1e-12], nr[nr >= 1e-12]
    assert (Ah @ x0 - bh).max() < 0, (Ah @ x0 - bh).max()
    Hn = np.hstack([Ah / nr[:, None], (bh / nr)[:, None]])  # cortes repetidos (las imágenes coinciden a menudo): se quitan
    _, ui = np.unique(np.round(Hn, 9), axis=0, return_index=True)
    cortes = np.hstack([Ah[ui], -bh[ui, None]])
    # paredes de D (A_1 >= 0, B_2 >= 0, C_1 >= C_2) y la caja, en coordenadas RED; en todos los bloques, que así son acotados
    paredes = []
    for k, (lo_, hi_) in enumerate([(0.0, 2.0), (-1.0, 1.0), (-2.0, 2.0), (0.0, 2.0), (-1.0, 1.0)]):
        e = np.zeros(6); e[k] = 1; e[5] = -hi_; paredes.append(e.copy())
        e = np.zeros(6); e[k] = -1; e[5] = lo_; paredes.append(e)
    paredes.append(np.array([0, -1.0, 0, 0, 1.0, 0.0]))  # C_2 - C_1 <= 0
    paredes = np.array(paredes); PARED = len(paredes)
    if len(cortes) > BLOQUE:  # los semiespacios no redundantes de P_D están entre los no redundantes de cada bloque
        utiles = []
        for i in range(0, len(cortes), BLOQUE):
            Hb = np.vstack([cortes[i:i + BLOQUE], paredes])
            act = np.unique(np.concatenate(_semiespacios(Hb, x0).dual_facets))  # activos en algún vértice
            utiles.append(Hb[act[act < len(Hb) - PARED]])
        cortes = np.vstack(utiles)
    hs = _semiespacios(np.vstack([cortes, paredes]), x0)
    ncortes_utiles = len(cortes)
    V = hs.intersections
    del hs
    Fa, Fb = hull.equations[:, :5], -hull.equations[:, 5]
    viol = np.full(len(V), -np.inf)
    paso = max(1, int(2e7 // len(Fb)))  # trozos de unos 160 MB: con trozos de 2000 vértices y 6e5 facetas eran 10 GB
    for i in range(0, len(V), paso):
        viol[i:i + paso] = (V[i:i + paso] @ Fa.T - Fb).max(1)
    peor = -viol.max()
    orden = np.argsort(-viol)
    malas = []
    for i in orden:
        if viol[i] <= -OBJETIVO:  # vértices con holgura menor que el objetivo
            break
        v6 = np.zeros(6); v6[RED] = V[i]
        malas.append((-viol[i], v6))
    return peor, malas, len(hull.equations), nq, len(Aub), ncortes_utiles, len(qs)


def comprobar_lp():
    qs, Aub, bub = construir()
    hull = ConvexHull(qs[:, RED])
    h = highspy.Highs(); h.setOptionValue("output_flag", False)
    inf = highspy.kHighsInf
    lo = [0.0, 0.0, -1.0, -2.0, 0.0, -1.0]; hi = [2.0, 0.0, 1.0, 2.0, 2.0, 1.0]  # caja, B_1 = 0, A_1 >= 0, B_2 >= 0
    for j in range(6):
        h.addVar(lo[j], hi[j])
    filas = np.vstack([Aub, np.array([[0, 0, 1, 0, 0, -1.0]])])  # C_1 - C_2 >= 0
    low = np.concatenate([-inf * np.ones(len(Aub)), [0.0]]); up = np.concatenate([bub, [inf]])
    nz = filas != 0
    starts = np.concatenate([[0], np.cumsum(nz.sum(1))[:-1]]).astype(np.int32)
    idx = np.nonzero(nz)[1].astype(np.int32); val = filas[nz]
    h.addRows(len(filas), low, up, len(val), starts, idx, val)
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)
    peor, malas = np.inf, []
    for eq in hull.equations:
        a5, b_ = eq[:5], -eq[5]
        c6 = np.zeros(6); c6[RED] = a5
        h.changeColsCost(6, np.arange(6, dtype=np.int32), c6)
        h.run()
        if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            raise RuntimeError(f"programa lineal: {h.modelStatusToString(h.getModelStatus())}")
        v = np.array(h.getSolution().col_value)
        hol = b_ - a5 @ v[RED]
        peor = min(peor, hol)
        if hol < 0:
            malas.append((hol, v))
    malas.sort(key=lambda z: z[0])
    return peor, malas, len(hull.equations), len(qs), len(Aub)


def cortar_punto(v):
    """Corte por el plano soporte de K: en el segmento de 0 a v, el punto donde la entropía máxima cruza S_G (su plano
    tangente soporta K, que es convexo, y deja fuera v); y el punto alcanzable más lejano, que entra en Q. Devuelve
    (tipo, [puntos])."""
    lam_ini = lam0.copy()
    if EMPUJAR:
        return empujar(v)
    lo, hi, lejos = 0.0, 1.0, None  # mayor s alcanzable
    o = maxent_v(v, lam_ini)
    if o is not None:
        lo, lejos = 1.0, o
    else:
        for _ in range(8):
            mid = (lo + hi) / 2
            o = maxent_v(mid * v, lam_ini)
            if o is None:
                hi = mid
            else:
                lo, lam_ini, lejos = mid, o[0], o
    if lejos is None:
        return "sin_punto", []
    pts = [(lejos[0][HOR], lejos[2], lejos[1], lejos[3])]
    if lejos[1] >= SG:
        return "interior", pts
    a_, b_, cruce, lam_c = 0.0, lo, lejos, lejos[0]  # S* >= S_G en a_, < S_G en b_
    for _ in range(10):
        mid = (a_ + b_) / 2
        o = maxent_v(mid * v, lam_c)
        if o is None or o[1] < SG:
            b_ = mid
            if o is not None:
                cruce, lam_c = o, o[0]
        else:
            a_ = mid
    pts.append((cruce[0][HOR], cruce[2], cruce[1], cruce[3]))
    return "soporte_K", pts


def empujar(v):
    """Como cortar_punto, pero el segmento llega hasta la caja y se recorre por continuación (cada ajuste arranca del
    anterior; el paso crece si converge y se divide si no): el punto alcanzable más lejano queda cerca del borde de C,
    muy por debajo de S_G, y entra en Q; el cruce de S* con S_G da el corte soporte de K."""
    v = v * min(c / abs(x) for c, x in zip((2, 2, 1, 2, 2, 1), v) if abs(x) > 1e-12)
    s_, h, lam, dentro, fuera, o_ult = 0.0, 0.05, lam0.copy(), (0.0, None), None, None
    while h > 2e-3 and s_ < 1.0:
        t = min(1.0, s_ + h)
        o = maxent_v(t * v, lam)
        if o is None:
            h /= 2
            continue
        s_, lam, o_ult, h = t, o[0], o, h * 1.5
        if o[1] >= SG:
            dentro = (t, o)
        elif fuera is None:
            fuera = (t, o)
    if o_ult is None:
        return "sin_punto", []
    pts = [(o_ult[0][HOR], o_ult[2], o_ult[1], o_ult[3])]
    if fuera is None:
        return "interior", pts
    (a_, oa), (b_, cruce) = dentro, fuera  # S* >= S_G en a_, < S_G en b_
    lam_c = oa[0] if oa is not None else lam0.copy()
    for _ in range(12):
        mid = (a_ + b_) / 2
        o = maxent_v(mid * v, lam_c)
        if o is None:
            break
        if o[1] < SG:
            b_, cruce = mid, o
        else:
            a_, lam_c = mid, o[0]
    pts.append((cruce[0][HOR], cruce[2], cruce[1], cruce[3]))
    return "soporte_K", pts


PROCESOS, SEP = arg("--procesos", 6), arg("--sep", 0.03)
EMPUJAR = "--empujar" in sys.argv  # con --margen: cada vértice que falla aporta a Q un punto cerca del borde de C
OBJETIVO = arg("--objetivo", 0.0)  # holgura mínima exigida: margen frente a los errores numéricos de los cortes
SOLO = "--solo" in sys.argv  # solo comprobar: no escribe ficheros
t0 = time.time()
suf = f"n{n}_th{TH:.2f}"
fpuntos = RAIZ / "data" / f"reloj_certificado_puntos_{suf}.csv"
if fpuntos.exists() and "--reusar" in sys.argv:
    for r in csv.DictReader(open(fpuntos)):
        PUNTOS.append((np.array([float(r[f"l{i}"]) for i in range(6)]), np.array([float(r[f"q{i}"]) for i in range(6)]),
                       float(r["S"]), float(r["residuo"])))
else:
    rng = np.random.default_rng(1); e = np.eye(6)
    for w in [s_ * e[i] for i in range(6) for s_ in (1, -1)] + [w / np.linalg.norm(w) for w in rng.normal(size=(RAYOS, 6))]:
        rayo(w)


def guardar():
    with open(fpuntos, "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow([f"l{i}" for i in range(6)] + [f"q{i}" for i in range(6)] + ["S", "residuo"])
        wr.writerows([list(p[0]) + list(p[1]) + [p[2], p[3]] for p in PUNTOS])


if not SOLO:
    guardar()
print(f"n={n} Theta={TH:.2f}: S_G={SG:.6f}; {len(PUNTOS)} puntos ({time.time() - t0:.0f} s)", flush=True)
cuenta = {}
for ronda in range(RONDAS + 1):
    peor, malas, nf, nq, nc, ncu, nqv = comprobar(); gc.collect()
    print(f"  ronda {ronda}: {len(PUNTOS)} puntos ({nq} imágenes en Q, {nqv} vértices; {nc} cortes, {ncu} útiles), "
          f"{nf} facetas, holgura mínima "
          f"{peor:+.3e}, {len(malas)} fallan ({time.time() - t0:.0f} s)", flush=True)
    if not malas or ronda == RONDAS:
        break
    elegidos = []
    for hol, v in malas:  # los vértices más salientes, separados entre sí
        if all(np.linalg.norm(v - u) > SEP for u in elegidos):
            elegidos.append(v)
        if len(elegidos) == LOTE:
            break
    with mproc.get_context("fork").Pool(PROCESOS) as pool:
        for k, pts in pool.map(cortar_punto, elegidos):
            cuenta[k] = cuenta.get(k, 0) + 1
            PUNTOS.extend(pts)
    print(f"    vértices tratados: {cuenta} ({time.time() - t0:.0f} s)", flush=True)
    guardar()
res = max(p[3] for p in PUNTOS)
if SOLO:
    print(f"solo comprobación, margen {MARGEN}: holgura mínima {peor:+.3e}, {len(malas)} fallan", flush=True)
    sys.exit()
print(f"n={n} Theta={TH:.2f}: {'CERTIFICADO' if peor >= OBJETIVO else 'SIN CERTIFICADO'}  holgura mínima {peor:+.3e}, "
      f"{len(PUNTOS)} puntos, {nf} facetas, residuo máximo {res:.1e}", flush=True)
with open(RAIZ / "data" / f"reloj_certificado_sim_n{n}.csv", "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["n", "Theta", "magnitud", "valor"])
    wr.writerows([(n, TH, "S_G", SG), (n, TH, "holgura_minima", peor), (n, TH, "certificado", int(peor >= OBJETIVO)), (n, TH, "objetivo", OBJETIVO), (n, TH, "margen_Q", MARGEN),
                  (n, TH, "correccion_max", 0.0 if CORR is None else CORR.max()),
                  (n, TH, "puntos", len(PUNTOS)), (n, TH, "imagenes_Q", nq), (n, TH, "cortes", nc), (n, TH, "cortes_utiles", ncu), (n, TH, "vertices_Q", nqv), (n, TH, "facetas", nf),
                  (n, TH, "residuo_max", res), (n, TH, "rondas", ronda)] + [(n, TH, "vertices_" + k, v) for k, v in cuenta.items()])

"""Cota del error numérico de los cortes del certificado (reloj_certificado_sim.py, docs/tiempo_flecha.tex).

Cada punto guardado (l, q, S) viene de un ajuste de máxima entropía cuyas medias de los datos en X difieren de las de rho_G en
un residuo delta (hasta 3e-7). Para cada punto con S < S_G (los que dan cortes) se reajusta el estado de Gibbs con los
multiplicadores del horizonte l fijos y los de X ajustados de nuevo: estado exacto rho(l, lam_X') con medias (mG + delta', q')
y entropía S'. La desigualdad de Gibbs para todo estado rho con las medias de los datos en X da, exactamente,
    S(rho) <= S' + lam_X' . delta' - l . (mu(rho) - q'),
así que el corte guardado l . mu <= l . q + S - S_G es válido si se le suma
    corr = max(0, -d),  d = l . (q' - q) + (S' - S) + lam_X' . delta'.
Escribe la corrección de cada punto en data/reloj_certificado_error_n<n>.csv (mismo orden que el fichero de puntos; 0 para los
puntos interiores) y el resumen en data/reloj_certificado_error_resumen_n<n>.csv. reloj_certificado_sim.py --errores la usa.

Uso: python scripts/reloj_certificado_error.py --n 8 [--procesos 12]
"""
import _common  # noqa: F401  (fija OMP_NUM_THREADS antes de numpy)
import csv
import sys
import time
import multiprocessing as mproc
from pathlib import Path

_cert = Path(__file__).with_name("reloj_certificado.py").read_text()
_cert = _cert[:_cert.index("t0 = time.time()\nprint")]
exec(compile(_cert, str(Path(__file__).with_name("reloj_certificado.py")), "exec"))
PROCESOS = arg("--procesos", 12)
suf = f"n{n}_th{TH:.2f}"
R = list(csv.DictReader(open(RAIZ / "data" / f"reloj_certificado_puntos_{suf}.csv")))
Lp = np.array([[float(r[f"l{i}"]) for i in range(6)] for r in R])
Qp = np.array([[float(r[f"q{i}"]) for i in range(6)] for r in R])
Sp = np.array([float(r["S"]) for r in R])


def reajuste(i):
    if Sp[i] >= SG:
        return i, 0.0, 0.0, 0.0, 0.0
    l = Lp[i]

    def f(lab):
        ll = np.zeros(NP); ll[IAB] = lab; ll[HOR] = l
        b, lnZ, _ = gibbs(ll)
        return lnZ - lab @ mG[IAB], medias(b)[IAB] - mG[IAB]
    r = minimize(f, lam0[IAB], jac=True, method="BFGS", options=dict(gtol=1e-12, maxiter=20000))
    ll = np.zeros(NP); ll[IAB] = r.x; ll[HOR] = l
    b, _, S2 = gibbs(ll); m = medias(b); dl = m[IAB] - mG[IAB]
    d = l @ (m[HOR] - Qp[i]) + (S2 - Sp[i]) + r.x @ dl
    return i, max(0.0, -d), np.abs(dl).max(), np.abs(m[HOR] - Qp[i]).max(), d


t0 = time.time()
with mproc.get_context("fork").Pool(PROCESOS) as pool:
    out = sorted(pool.map(reajuste, range(len(R)), chunksize=20))
corr = np.array([o[1] for o in out]); res2 = np.array([o[2] for o in out]); dq = np.array([o[3] for o in out])
d = np.array([o[4] for o in out]); cortes = Sp < SG
with open(RAIZ / "data" / f"reloj_certificado_error_n{n}.csv", "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["i", "correccion", "residuo_reajuste", "dq", "d"])
    wr.writerows([(i, corr[i], res2[i], dq[i], d[i]) for i in range(len(R))])
resumen = [(n, "puntos_corte", int(cortes.sum())), (n, "correccion_max", corr.max()),
           (n, "residuo_reajuste_max", res2[cortes].max()), (n, "dq_max", dq[cortes].max()),
           (n, "d_min", d[cortes].min()), (n, "d_max", d[cortes].max())]
with open(RAIZ / "data" / f"reloj_certificado_error_resumen_n{n}.csv", "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["n", "magnitud", "valor"]); wr.writerows(resumen)
for r_ in resumen:
    print(f"  {r_[1]} = {r_[2]}", flush=True)
print(f"({time.time() - t0:.0f} s)")

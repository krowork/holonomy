"""El margen de QHQ no es uniforme en n (sensibilidad_celda3.tex, Observación obs:QHQ).

Sector de carga 0 y momento 0, flujo estocástico (Lema lem:pf). P es el estado de patrones de momento 0 y Q = 1 - P.
Con psi_0 el fundamental, a = <P|psi_0> y delta = -n - lambda_0 (aquí P H P = -n), la identidad
    <Q psi_0|(H - lambda_0)|Q psi_0> = <P psi_0|(H - lambda_0)|P psi_0> = delta |a|^2
da la cota variacional  lambda_min(QHQ) - lambda_0 <= delta |a|^2 / (1 - |a|^2).
Imprime |a|^2, delta, la cota y el margen real lambda_min(QHQ) - lambda_0, por ED.
Uso: python scripts/margen_QHQ.py n eps [eps ...]
"""
import os
import sys

import numpy as np
from scipy.sparse.linalg import eigsh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv, sys.argv = sys.argv, sys.argv[:1]   # k1_racional lee sys.argv al importarse
import radio_F as RF  # noqa: E402
from F_uniforme import bloque  # noqa: E402
sys.argv = _argv


def margen(n, eps, dq0):
    ths = 0.0 if (eps < 0 or n % 2 == 0) else np.pi     # flujo estocástico
    H, p = bloque(n, eps, ths, 0, dq0)
    val, vec = eigsh(H, k=1, which='SA', tol=1e-14)
    l0, psi = val[0], vec[:, 0]
    a2 = abs(psi[p]) ** 2
    delta = -n - l0
    q = np.ones(H.shape[0], bool); q[p] = False
    Qi = np.nonzero(q)[0]
    lq = eigsh(H[Qi][:, Qi], k=1, which='SA', tol=1e-12)[0][0]
    # comprobación de la identidad
    pq = psi.copy(); pq[p] = 0
    lhs = np.vdot(pq, H @ pq - l0 * pq).real
    assert abs(lhs - delta * a2) < 1e-9 * max(1.0, abs(delta)), (lhs, delta * a2)
    return a2, delta, delta * a2 / (1 - a2), lq - l0


if __name__ == "__main__":
    n = int(sys.argv[1])
    base = RF.conjunto_k(n, 3 * n)                      # BFS hasta agotar el sector: base completa
    dq0 = RF.montar_k(n, 3 * n, 0, base)
    for e in sys.argv[2:]:
        a2, d, cota, m = margen(n, float(e), dq0)
        print(f"n={n} eps={float(e):.2f}: |a|^2 = {a2:.3f}, delta = {d:.3f}, cota = {cota:.3f}, "
              f"margen real = {m:.3f}", flush=True)

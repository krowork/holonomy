"""(F) uniforme por el gas de eventos de túnel de Z17 (celda_k_notas.md, 9.34).

Con eps real, |eps| < 8,2e-3 (Z17) y en el marco estocástico (9.33), las actividades de los eventos son >= 0 y
    t_{+-1} - t_0 >= (3/2) S_0 - sqrt3 S_w - 2 Corr,
con S_0 = suma de los eventos de túnel c -> c+-1 sin vuelta y S_w la de los que dan vuelta (w != 0, >= n saltos).
    Abajo:  S_0 >= 2 |T_n| eps^{2n/3} e^{-2 a kappa (2n/3)} (1 + lam')^{-(2n/3 - 1)}   (los caminos mínimos).
    Arriba: S_w <= n G(x) (A eps e^{2 a kappa} / x)^n,  G(x) = W_anc(x, lam')  (Z15c, con m >= n).
(F) vale si R_n := S_w/S_0 < (sqrt3/2)(1 - eta). Para cada n se da el eps crítico eps_n (R_n = sqrt3/2 (1-eta)).

T_n se suma con floats: todos los sumandos tienen el mismo signo (Proposición del túnel), así que el error relativo
es <= 3 (2n/3) u por camino, despreciable aquí; G con constantes_continuo.W_anclada (supersolución, 9.13 d).
Uso: python scripts/F_uniforme_z17.py [n_max=27]
"""
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv, sys.argv = sys.argv, [sys.argv[0], '40', 'z17']
import constantes_continuo as CC  # noqa: E402
from tunel_signo import saltos, patrones  # noqa: E402
from orden_theta import energia  # noqa: E402
sys.argv = _argv

A = CC.A          # 4: amplitud de salto 2, dos sentidos
X = 0.05          # radio de G certificado (cola: b' S/(1 - lam) <= 1 con S = 19,47)
ACOEF = 1e-3      # a de Z16 (KP) en eps ~ 1e-5: basta el menor de la rejilla (M1, M2 ~ 1e-9)
KAP = 1.0
ETA = 0.01        # corrección relativa de los racimos de >= 2 eventos (q_n ~ 1e-20 en n >= 21)


def tunel(n, destino=1):
    """T_n (c_0 -> c_destino) por caminos geodésicos (poda por distancia L1)."""
    pats = patrones(n)
    P = set(pats)
    c1 = pats[destino]
    L = 2 * n // 3
    frente = {pats[0]: 1.0}
    for m in range(1, L + 1):
        nuevo = defaultdict(float)
        for s, x in frente.items():
            for t in saltos(s):
                if sum(abs(a - b) for a, b in zip(t, c1)) // 2 <= L - m:
                    nuevo[t] += 2 * x
        if m == L:
            return nuevo.get(c1, 0.0)
        frente = {t: x / (-n - energia(t)) for t, x in nuevo.items() if t not in P}


def eps_critico(n, logT, G, lamp):
    """Mayor eps con R_n <= sqrt3/2 (1 - eta). R_n = n G (A e^{2a k} / X)^n eps^{n/3} / (2|T_n| pen)."""
    pen = np.exp(-2 * ACOEF * KAP * 2 * n / 3) * (1 + lamp) ** (-(2 * n / 3 - 1))
    log_c = (np.log(np.sqrt(3) / 2 * (1 - ETA)) + np.log(2 * pen) + logT - np.log(n * G)
             - n * np.log(A * np.exp(2 * ACOEF * KAP) / X))
    return np.exp(3 * log_c / n)


if __name__ == "__main__":
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 27
    lamp = 2 * ACOEF + 3 * 1e-8                     # lam' = 2a + 3 W_anc(eps ~ 1e-5)
    G = CC.W_anclada(X, lamp, riguroso=True)
    print(f"G({X}) = W_anc(x = {X}, lam' = {lamp:.4g}) <= {G:.6e} (supersolución); "
          f"coste por salto arriba: A e^(2a kappa)/x = {A * np.exp(2 * ACOEF * KAP) / X:.3f}")
    prev = None
    for n in range(6, nmax + 1, 3):
        T = tunel(n)
        T2 = tunel(n, 2) if n <= 15 else T
        g = None if prev is None else abs(T / prev)
        r = '' if g is None else f", |T_n/T_(n-3)| = {g:.4f}"
        print(f"n={n}: T_n = {T:.6e} (c_0 -> c_2: {T2:.6e}){r}; eps_n = {eps_critico(n, np.log(abs(T)), G, lamp):.4e}", flush=True)
        prev = T
    nu = n
    print(f"n > {nu}, con |T_(n+3)/T_n| >= g (sin demostrar): eps_n >= inf sobre n de la misma fórmula")
    for gg in (5.0, 6.2424, g):
        inf = min(eps_critico(m, np.log(abs(T)) + (m - nu) / 3 * np.log(gg), G, lamp) for m in range(nu, 30000, 3))
        lim = gg * X**3 / (A**3 * np.exp(6 * ACOEF * KAP))
        print(f"  g = {gg:.4f}: inf_n eps_n = {inf:.4e}  (límite n -> inf: {lim:.4e})")

"""(F) uniforme por el gas de eventos de túnel de Z17 (celda_k_notas.md, 9.34).

Con eps real, |eps| < 8,2e-3 (Z17) y en el marco estocástico (9.33), las actividades de los eventos son >= 0 y
    t_{+-1} - t_0 >= (3/2) S_0 - sqrt3 S_w - 2 Corr,
con S_0 = suma de los eventos de túnel c -> c+-1 sin vuelta y S_w la de los que dan vuelta (w != 0, >= n saltos).
    Abajo:  S_0 >= 2 |T_n| eps^{2n/3} e^{-2 a kappa (2n/3)} (1 + lam')^{-(2n/3 - 1)}   (los caminos mínimos).
    Arriba: S_w <= n G(x) (A eps e^{2 a kappa} / x)^n,  G(x) = W_anc(x, lam')  (Z15c, con m >= n)   [modo saltos]
            S_w <= 2 n G(x) e^{-eta_J n},  4 cosh(eta_J) eps e^{2 a kappa} = x   [modo corriente: |J| >= n e
            inclinación e^{eta_J J}; la suma inclinada es Z15c con A = 2 e^{eta_J} + 2 e^{-eta_J}].
(F) vale si R_n := S_w/S_0 < (sqrt3/2)(1 - eta). Para cada n se da el eps crítico eps_n (R_n = sqrt3/2 (1-eta)).

Lema (9.34): los caminos mínimos son los órdenes de 2n/3 saltos fijos (L_k: 3k+2 -> 3k+1, R_k: 3k+2 -> 3k+3), con
paredes W = sum_e w_e [x_u != x_v] en un anillo de variables binarias con pesos alternos 1, 2. Por Laplace,
    |T_n| = (1/2 pi) int [32/((1+k^2)(4+k^2))]^{n/3} dk ,
y por Cauchy-Schwarz |T_{n+3}/T_n| es no decreciente (>= 206/33 = 6,2424), con límite 8.
T_n por caminos se suma con floats: todos los sumandos tienen el mismo signo (Proposición del túnel), así que el error relativo
es <= 3 (2n/3) u por camino, despreciable aquí; G con constantes_continuo.W_anclada (supersolución, 9.13 d).
Uso: python scripts/F_uniforme_z17.py [n_max=27]   (caminos hasta n_max; la integral hasta n = 9000)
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
    log_pen = -2 * ACOEF * KAP * 2 * n / 3 - (2 * n / 3 - 1) * np.log1p(lamp)
    log_c = (np.log(np.sqrt(3) / 2 * (1 - ETA)) + np.log(2) + log_pen + logT - np.log(n * G)
             - n * np.log(A * np.exp(2 * ACOEF * KAP) / X))
    return np.exp(3 * log_c / n)


def eps_corriente(ns, logT, G, lamp, lo=1e-8, hi=5e-3, it=60):
    """Modo corriente, vectorizado en n: mayor eps con R_n <= sqrt3/2 (1 - eta) (bisección en log eps;
    R_n es creciente en eps). R_n = 2 n G e^{-eta_J n} / (2 |T_n| eps^{2n/3} pen)."""
    ns = np.asarray(ns, float); logT = np.asarray(logT, float)
    log_pen = -2 * ACOEF * KAP * 2 * ns / 3 - (2 * ns / 3 - 1) * np.log1p(lamp)
    obj = np.log(np.sqrt(3) / 2 * (1 - ETA))
    a, b = np.full(ns.shape, np.log(lo)), np.full(ns.shape, np.log(hi))
    for _ in range(it):
        m = (a + b) / 2
        eta = np.arccosh(X / (4 * np.exp(m) * np.exp(2 * ACOEF * KAP)))
        logR = np.log(2 * ns * G) - eta * ns - (np.log(2) + log_pen + logT + 2 * ns / 3 * m)
        ok = logR <= obj
        a, b = np.where(ok, m, a), np.where(ok, b, m)
    return np.exp(a)


if __name__ == "__main__":
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 27
    lamp = 2 * ACOEF + 3 * 3e-7                     # lam' = 2a + 3 W_anc (W_anc <= 2,2e-7 en eps <= 2e-4)
    G = CC.W_anclada(X, lamp, riguroso=True)
    print(f"G({X}) = W_anc(x = {X}, lam' = {lamp:.4g}) <= {G:.6e} (supersolución); "
          f"coste por salto arriba: A e^(2a kappa)/x = {A * np.exp(2 * ACOEF * KAP) / X:.3f}")
    prev = None
    Tc = {}
    for n in range(6, nmax + 1, 3):
        T = tunel(n)
        Tc[n] = T
        T2 = tunel(n, 2) if n <= 15 else T
        g = None if prev is None else abs(T / prev)
        r = '' if g is None else f", |T_n/T_(n-3)| = {g:.4f}"
        print(f"n={n}: T_n = {T:.6e} (c_0 -> c_2: {T2:.6e}){r}; eps_n = {eps_critico(n, np.log(abs(T)), G, lamp):.4e}", flush=True)
        prev = T
    from scipy.integrate import quad

    def logI(N):
        """log |T_{3N}| por la integral de Fourier (8^N factorizado; pico de anchura ~ 1/sqrt(N), par en k)."""
        h = 1 / np.sqrt(N)
        f = lambda k: np.exp(N * (np.log(4) - np.log1p(k * k) - np.log1p(k * k / 4) - np.log(4)))
        v = sum(quad(f, lo, hi, epsabs=0, epsrel=1e-13, limit=200)[0]
                for lo, hi in ((0, h), (h, 5 * h), (5 * h, 40 * h)))
        v += quad(f, 40 * h, np.inf, epsabs=0, epsrel=1e-10)[0]
        return N * np.log(8) + np.log(2 * v / (2 * np.pi))

    print("Lema: |T_n| = (1/2pi) int [32/((1+k^2)(4+k^2))]^(n/3) dk; comprobación con los caminos:")
    for N in range(2, nmax // 3 + 1):
        print(f"  n={3 * N}: integral = {np.exp(logI(N)):.10e}, caminos = {abs(Tc[3 * N]):.10e}")
    Ns = list(range(2, 200)) + list(range(200, 3001, 50))
    best = (np.inf, None)
    for N in Ns:
        e = eps_critico(3 * N, logI(N), G, lamp)
        if e < best[0]:
            best = (e, 3 * N)
    NL = Ns[-1]
    r = float(np.exp(logI(NL) - logI(NL - 1)))
    cola = min(eps_critico(3 * M, logI(NL) + (M - NL) * np.log(r), G, lamp) for M in range(NL, 10**7, 97))
    print(f"inf de eps_n en n <= {3 * NL}: {best[0]:.6e} (en n = {best[1]}); n > {3 * NL}, con |T_(n+3)/T_n| >= "
          f"{r:.6f} (cocientes crecientes): eps_n >= {cola:.6e}")
    print(f"RADIO UNIFORME de (F), modo saltos (todo n en 3Z): {min(best[0], cola):.6e}")
    # modo corriente
    lT = np.array([logI(N) for N in Ns])
    ec = eps_corriente(3 * np.array(Ns), lT, G, lamp)
    i = int(np.argmin(ec))
    Ms = np.arange(NL, 10**7, 97)
    ecola = eps_corriente(3 * Ms, logI(NL) + (Ms - NL) * np.log(r), G, lamp).min()
    for N in (2, 3, 5, 9, 20, 80, 400, 3000):
        print(f"  corriente n={3 * N}: eps_n = {ec[Ns.index(N)]:.4e}")
    print(f"modo corriente: inf en n <= {3 * NL}: {ec[i]:.6e} (en n = {3 * Ns[i]}); n > {3 * NL}: >= {ecola:.6e}")
    print(f"RADIO UNIFORME de (F), modo corriente (todo n en 3Z): {min(ec[i], ecola):.6e} "
          f"(límite n -> inf: x^3/(e^(6 a kappa)(1+lam')^2) = {X**3 / (np.exp(6 * ACOEF * KAP) * (1 + lamp)**2):.4e})")

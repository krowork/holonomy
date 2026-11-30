"""La vuelta mínima (celda_k_notas.md, 9.35).

Un evento c_0 -> c_1 con una vuelta de la carga (J = +n) tiene al menos n saltos. Los de exactamente n saltos van
todos hacia la derecha y, por capacidad, son: uno en cada enlace 3k -> 3k+1 (A_k) y dos en cada 3k+2 -> 3k+3 (C_k).
Las paredes vuelven a ser un anillo alterno de pesos 1 y 2 sobre (..., C_{k-1}, A_k, C_k, ...):
    (A_k, C_k), peso 1: pared en [min(a, c), max(a, d)];   (C_k, A_{k+1}), peso 2: pared en [c, max(d, a')],
con a el instante de A_k, c < d los de C_k y la restricción a' > c (el sitio 3k+3 necesita la carga de C_k).
Por Laplace, U_n = 8^N (1/2pi) int Tr K(k)^N dk, con N = n/3 y el núcleo K(g -> g', s) en g = d - c, s = c' - c.

1. U_n por caminos (exacto en floats, todos del mismo signo (-1)^(n-1)).
2. U_6 por el núcleo discretizado (comprobación) y el autovalor de Perron Lambda de K(0): U_{n+3}/U_n -> 8 Lambda.
Uso: python scripts/vuelta_minima.py [n_max=15]
"""
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tunel_signo import patrones  # noqa: E402
from orden_theta import energia  # noqa: E402


def derecha(s):
    n = len(s)
    for j in range(n):
        k = (j + 1) % n
        if s[j] > 0 and s[k] < 2:
            t = list(s)
            t[j] -= 1
            t[k] += 1
            yield tuple(t)


def U(n):
    pats = patrones(n)
    P = set(pats)
    fr = {pats[0]: 1.0}
    for m in range(1, n + 1):
        nu = defaultdict(float)
        for s, x in fr.items():
            for t in derecha(s):
                nu[t] += 2 * x
        if m == n:
            return nu.get(pats[1], 0.0)
        fr = {t: x / (-n - energia(t)) for t, x in nu.items() if t not in P}


def nucleo(h=0.04, gmax=9.0, smax=10.0):
    G = np.arange(h / 2, gmax, h)
    S = np.arange(-smax + h / 2, smax, h)
    gg, gp, ss = np.meshgrid(G, G, S, indexing='ij')
    b = ss + gp
    pts = np.sort(np.stack([np.zeros_like(gg), gg, np.maximum(ss, 0), np.maximum(b, 0)]), 0)
    cotas = [pts[0], pts[1], pts[2], pts[3], np.full_like(gg, 60.0)]
    K = np.zeros_like(gg)
    for i in range(4):
        lo, hi = cotas[i], np.maximum(cotas[i + 1], cotas[i])
        mid = (lo + hi) / 2
        # exponente -2 max(g, a) - max(a, b) + min(a, s), lineal en a dentro de cada tramo
        p = (np.where(mid > gg, -2, 0) + np.where(mid > b, -1, 0) + np.where(mid < ss, 1, 0)).astype(float)
        q = np.where(mid > gg, 0, -2 * gg) + np.where(mid > b, 0, -b) + np.where(mid < ss, 0, ss)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            r = np.where(p == 0, (hi - lo) * np.exp(q), (np.exp(p * hi + q) - np.exp(p * lo + q)) / np.where(p == 0, 1, p))
        K += np.where(hi > lo, r, 0.0)
    return K, h


if __name__ == "__main__":
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    prev = None
    for n in range(6, nmax + 1, 3):
        u = U(n)
        print(f"n={n}: U_n = {u:.6e}" + ('' if prev is None else f", |U_n/U_(n-3)| = {abs(u / prev):.4f}"), flush=True)
        prev = u
    K, h = nucleo()
    Z2 = np.einsum('ijs,jis->', K, K[:, :, ::-1]) * h**3
    lam = np.max(np.abs(np.linalg.eigvals(K.sum(2) * h * h)))
    print(f"Laplace: U_6 = {64 * Z2:.6f} (caminos: 5,728395); Perron Lambda = {lam:.5f}, 8 Lambda = {8 * lam:.4f}")
    print(f"vuelta/túnel por celda: (8 Lambda eps^3)/(8 eps^2) = {lam:.4f} eps  (9.33 por ED: rho^3 ~ 0,73 eps)")

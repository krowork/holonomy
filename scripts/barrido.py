"""El barrido: cota inferior explícita de |b0| (sensibilidad_celda3.tex, Lema del barrido; celda_k_notas.md, 9.42).

Los caminos de n saltos directos de c_0 a c_1 (uno en cada enlace 3k -> 3k+1, dos en cada 3k+2 -> 3k+3) pesan
2^n prod 1/W_m, con W_m el número de enlaces no ascendentes del intermedio m. El barrido
    C_0 C_0  A_1 C_1 C_1  ...  A_{N-1} C_{N-1}  A_0  C_{N-1}
tiene W = 3, 3, (2, 4, 3)^(N-1) y peso (8/3) 3^{-N}, exacto en fracciones.
1. Comprueba el barrido (capacidad, intermedios y peso) para n = 6..n_max.
2. Programación dinámica del camino de mayor peso (n <= 15): es el barrido.
Uso: python scripts/barrido.py [n_max=30]
"""
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paredes_un_par import paredes, capacidad_ok  # noqa: E402


def barrido(n):
    N = n // 3
    js = [2, 2]
    for k in range(1, N):
        js += [3 * k, 3 * k + 2, 3 * k + 2]
    return js[:-1] + [0, js[-1]]


def peso(n, js):
    h = [0] * n
    w, Ws = Fraction(1), []
    for m, j in enumerate(js):
        h[j] += 1
        assert capacidad_ok(h), (n, m)
        W = sum(paredes(h))
        Ws.append(W)
        w *= 2
        if m < n - 1:
            assert W > 0, (n, m)
            w /= W
    F = [1 if i % 3 == 0 else (2 if i % 3 == 2 else 0) for i in range(n)]
    assert h == F and Ws[-1] == 0
    return w, Ws


def mejor(n):
    F = [1 if i % 3 == 0 else (2 if i % 3 == 2 else 0) for i in range(n)]
    fr = {tuple([0] * n): (Fraction(1), [])}
    for paso in range(n):
        nu = {}
        for h, (w, p) in fr.items():
            for j in range(n):
                if h[j] < F[j]:
                    h2 = list(h); h2[j] += 1
                    if not capacidad_ok(h2):
                        continue
                    W = sum(paredes(h2))
                    if paso < n - 1 and W == 0:
                        continue
                    w2 = 2 * w / (W if paso < n - 1 else 1)
                    t = tuple(h2)
                    if t not in nu or nu[t][0] < w2:
                        nu[t] = (w2, p + [j])
        fr = nu
    return fr[tuple(F)]


if __name__ == "__main__":
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    for n in range(6, nmax + 1, 3):
        N = n // 3
        w, Ws = peso(n, barrido(n))
        assert w == Fraction(8, 3) / 3 ** N
        assert Ws[:-1] == [3, 3] + [2, 4, 3] * (N - 1)
        txt = f"n={n}: barrido con peso (8/3) 3^-{N} = {w}; N rotaciones: 4|b0| >= {float(4 * N * w):.4e}"
        if n <= 15:
            wm, p = mejor(n)
            txt += f"; camino de mayor peso = {wm} ({'el barrido' if p == barrido(n) else p})"
        print(txt, flush=True)

"""(F) uniforme: reducción de Feshbach por número de vueltas (celda_k_notas.md, 9.33).

En cada sector de momento kappa = -2 pi q/3 (base de órbitas de traslación, radio_F.montar_k con el BFS
completo), el complemento de Schur sobre el estado de patrones da
    mu_kappa(z) = a_0(z) + a_1(z) e^{i kappa} + conj(a_1(z)) e^{-i kappa},
con (a_0, a_1) la matriz circulante 3 x 3 de Feshbach sobre los tres patrones. Con z fijo, a_1(z, Theta) es un
polinomio trigonométrico en Theta, a_1 = -sum_w W_w(z) e^{i w Theta} (w = vueltas de la carga). En el marco
estocástico (Perron-Frobenius) W_0 > 0, y (F) vale si sum_{w != 0} |W_w| < (sqrt3/2) W_0.

Imprime, con z = lambda_0 en el flujo estocástico, W_0, W_{+-1}, el cociente R_n = sum_{w!=0}|W_w|/W_0 y
lambda_min(QHQ) - lambda_0 (el margen de la reducción).
Uso: python scripts/F_uniforme.py n eps [eps ...]
"""
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg, eigsh, splu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv, sys.argv = sys.argv, sys.argv[:1]   # k1_racional lee sys.argv al importarse
import radio_F as RF  # noqa: E402
sys.argv = _argv


def bloque(n, eps, th, q, datos):
    N, H0, r, c, w, P = datos
    A = sp.coo_matrix((2.0 * np.exp(1j * th / n) * w, (r, c)), shape=(N, N)).tocsr()
    return (sp.diags(H0.astype(complex)) + eps * (A + A.getH())).tocsc(), P[0]


def schur(H, p, z):
    """H_pp - h^H (H_QQ - z)^{-1} h. Con z < lambda_min(QHQ), H_QQ - z es definida positiva: para N grande
    (n >= 15, donde la LU se llena) se usa gradiente conjugado con precondicionador diagonal."""
    N = H.shape[0]
    q = np.ones(N, bool); q[p] = False
    Qi = np.nonzero(q)[0]
    HQQ = H[Qi][:, Qi]; h = H[Qi][:, [p]].toarray()[:, 0]
    Az = (HQQ - z * sp.identity(Qi.size, format='csc')).tocsr()
    if N < 60000:
        x = splu(Az.tocsc()).solve(h)
    else:
        d = Az.diagonal().real
        x, info = cg(Az, h, rtol=1e-15, atol=0, maxiter=20000, M=sp.diags(1 / d))
        assert info == 0, info
    return H[p, p] - np.vdot(h, x)


def analiza(n, eps, M=8):
    base = RF.conjunto_k(n, 3 * n)                      # BFS hasta agotar el sector: base completa
    dq = {q: RF.montar_k(n, 3 * n, q, base) for q in range(3)}
    ths = 0.0 if (eps < 0 or n % 2 == 0) else np.pi     # flujo estocástico
    H, p = bloque(n, eps, ths, 0, dq[0])
    l0 = eigsh(H, k=1, which='SA', tol=1e-14)[0][0]
    q = np.ones(H.shape[0], bool); q[p] = False
    lq = eigsh(H[np.nonzero(q)[0]][:, np.nonzero(q)[0]], k=1, which='SA', tol=1e-12)[0][0]
    a1 = []
    for j in range(M):
        th = 2 * np.pi * j / M
        mu = [schur(*bloque(n, eps, th, qq, dq[qq]), l0).real for qq in range(3)]
        re = (mu[0] - (mu[1] + mu[2]) / 2) / 3
        im = -(mu[1] - mu[2]) / (2 * np.sqrt(3))
        a1.append(re + 1j * im)
    W = -np.fft.fft(np.array(a1)) / M
    return W, l0, lq


if __name__ == "__main__":
    n = int(sys.argv[1])
    for e in sys.argv[2:]:
        eps = float(e)
        W, l0, lq = analiza(n, eps)
        R = np.abs(W[1:]).sum() / abs(W[0])
        print(f"n={n} eps={eps:+.3f}: W0 = {W[0].real:+.4e}, W_+1 = {W[1].real:+.3e}, W_-1 = {W[-1].real:+.3e}; "
              f"R_n = {R:.3e} (F pide < 0,866); lambda_min(QHQ) - lambda_0 = {lq - l0:.3f}", flush=True)

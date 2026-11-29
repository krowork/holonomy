"""Radio de (F) (radio_F.py) con radios de error rigurosos en lugar de la tolerancia TOL.

La serie de lambda_q en cada sector (Rayleigh-Schrödinger + cociente de Rayleigh, regla 2n+1) se calcula en
aritmética punto medio-radio (serie_intervalos.MR, mismas cotas de redondeo); la DFT en Theta con giros
redondeados desde mpmath; y la función f(eps) de radio_F.py se evalúa en mpmath con c_m por debajo y los C_k
por arriba (incluidos los radios). f es decreciente en eps para rho fijo, así que f(eps_F, rho) > 0 certifica
(0, eps_F]. Los ceros de orden < m (Proposición del túnel) se ponen a cero y se comprueba que caben en su radio.
Uso: python scripts/radio_F_intervalos.py n j M [k]
"""
import os
import sys

import mpmath as mp
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import radio_F as RF  # noqa: E402
from serie_intervalos import MR, Op, U, gam, up, fase, mm, sinv, smul, stack, DEL  # noqa: E402

mp.mp.prec = 120


def serie_lambda(n, j, s_th, M, q, datos):
    if len(datos) == 6:
        N, H0, r, c, w, pats = datos
    else:
        N, H0, r, c, pats = datos
        w = np.ones(r.size)
    vals = 2.0 * fase(s_th, M, 1, n) * w            # 2 e^{i Theta/n} w, Theta = 2 pi s/M
    A = sp.coo_matrix((vals, (r, c)), shape=(N, N)).tocsr()
    Aa = sp.coo_matrix((np.abs(vals) * (1 + DEL), (r, c)), shape=(N, N)).tocsr()
    T = Op(A + A.getH(), (Aa + Aa.T) * (1 + 4 * U), DEL + gam(2 * n))
    E0 = -float(n)
    d = H0 - E0
    esP = np.zeros(N, bool); esP[pats] = True
    d[esP] = 1.0
    chi = MR(np.zeros(N, complex))
    if len(datos) == 6:
        chi.m[pats[0]] = np.sqrt(3.0); chi.r[pats[0]] = 2 * U * np.sqrt(3.0)
    else:
        for rr, p in enumerate(pats):
            chi.m[p] = fase(q * rr, 3, 1, 1); chi.r[p] = 2 * U
    psi = [chi]
    E = [MR(np.array(0j))]
    for k in range(1, j + 1):
        Tp = T @ psi[k - 1]
        Ek = sum((Tp[p] * complex(np.conj(chi.m[p])) for p in pats), MR(np.array(0j)))
        # chi en P: |chi_p| exacto 1 o sqrt3; su radio se añade aparte
        Ek = MR(Ek.m, Ek.r + up(sum(chi.r[p] * (abs(Tp.m[p]) + Tp.r[p]) for p in pats))) / 3.0
        E.append(Ek)
        rhs = -Tp
        for l in range(1, k):
            rhs = rhs + psi[k - l] * E[l]
        v = rhs / d
        v[esP] = 0.0
        psi.append(v)
    P = stack(psi)                                          # (j+1) x N
    dm = MR(d * (~esP))
    G0 = mm(P.conj(), (P * dm[None, :]).T)
    G1 = mm(P.conj(), (T @ P.T))
    S = mm(P.conj(), P.T)
    K = 2 * j + 1

    def acumula(G, desp):
        m = np.zeros(K + 1, complex); rr = np.zeros(K + 1); ab = np.zeros(K + 1); cnt = np.zeros(K + 1)
        for a in range(j + 1):
            for b in range(j + 1):
                if a + b + desp <= K:
                    m[a + b + desp] += G.m[a, b]; rr[a + b + desp] += G.r[a, b]
                    ab[a + b + desp] += abs(G.m[a, b]); cnt[a + b + desp] += 1
        return m, rr, ab, cnt

    m0, r0, a0, c0 = acumula(G0, 0)
    m1, r1, a1, c1 = acumula(G1, 1)
    num_m = m0 + m1
    num = MR(num_m, up(r0 + r1 + gam(int((c0 + c1).max())) * (a0 + a1)))
    md, rd, ad, cd = acumula(S, 0)
    den = MR(md, up(rd + gam(int(cd.max())) * ad))
    lam = smul(num, sinv(den, K), K)
    return lam


def dft(Xs, M):
    """c_w = (1/M) sum_s x_s e^{-2 pi i s w/M} para una lista de MR (M x (K+1))."""
    X = np.array([x.m for x in Xs]); Xr = np.array([x.r for x in Xs])
    Wt = np.array([[fase(-s * w, M, 1, 1) for s in range(M)] for w in range(M)])
    m = np.tensordot(Wt, X, axes=([1], [0])) / M
    r = (Xr.sum(axis=0) + (gam(M + 2) + 2 * U) * np.abs(X).sum(axis=0)) / M
    r = up(r + 3 * U * np.abs(m).max(axis=0))
    return m, np.broadcast_to(r, m.shape)


def coeficientes(n, j, M, k=False):
    if k:
        base = RF.conjunto_k(n, j)
        dq = {q: RF.montar_k(n, j, q, base) for q in range(3)}
        # pesos sqrt(p_r/p_r') e^{-2 pi i q t/3}: sqrt y cociente correctamente redondeados, fase redondeada:
        # error relativo <= 4u, dentro de DEL = 16u
    else:
        datos = RF.montar(n, j)
        dq = {q: datos for q in range(3)}
    K = 2 * j + 1
    m = 2 * n // 3
    lam = {(q, s): serie_lambda(n, j, s, M, q, dq[q]) for q in range(3) for s in range(M)}
    res = {}
    for q in (1, 2):
        g = [lam[q, s] - lam[0, s] for s in range(M)]
        # Re: lambda real (hermítico); |Re z - Re m| <= r
        g = [MR(np.real(x.m), x.r) for x in g]
        viol = max((np.abs(x.m[:m]) / (x.r[:m] + 1e-300)).max() for x in g)
        gm, gr = dft(g, M)
        g0 = np.real(gm[0])
        cm_inf = g0[m] - gr[0, m] - (np.abs(gm[1:, m]) + gr[1:, m]).sum()
        Ck = np.abs(g0[m + 1:]) + gr[0, m + 1:] + (np.abs(gm[1:, m + 1:]) + gr[1:, m + 1:]).sum(axis=0)
        res[q] = dict(cm=cm_inf * (1 - 1e-12), Ck=Ck * (1 + 1e-8), viol=viol, g0=g0,
                      radio_rel=(gr[0, m:] / (np.abs(g0[m:]) + 1e-300)).max())
    return res, K, m


def f_mp(eps, R, K, m, n, rho):
    eps = mp.mpf(eps); rho = mp.mpf(rho)
    s = mp.mpf(R['cm']) - sum(mp.mpf(float(C)) * eps ** (i + 1) for i, C in enumerate(R['Ck']))
    Mr = 4 * mp.sqrt(2) * n * rho
    return s - Mr * eps ** (K + 1 - m) / (rho ** (K + 1) * (1 - eps / rho))


def radio(n, res, K, m):
    rho0 = 1 / (2 * mp.sqrt(2) * n)

    def ok(eps):
        for q in (1, 2):
            rhos = [mp.mpf(eps) + (rho0 * (1 - mp.mpf(10) ** -12) - eps) * t for t in np.linspace(1e-3, 1, 400)]
            if not any(f_mp(eps, res[q], K, m, n, rho) > 0 for rho in rhos):
                return False
        return True
    hi = float(rho0) * (1 - 1e-9)
    if ok(hi):
        return hi
    lo = hi * 1e-30
    if not ok(lo):
        return 0.0
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


if __name__ == "__main__":
    n, j, M = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    K = 2 * j + 1
    if M <= 2 * (K // n):
        raise SystemExit(f"hace falta M > {2 * (K // n)}")
    res, K, m = coeficientes(n, j, M, k='k' in sys.argv[4:])
    for q in (1, 2):
        R = res[q]
        print(f"  q={q}: |valor|/radio en los órdenes < {m} (ceros del túnel, debe ser <= 1): {R['viol']:.2g}; "
              f"c_m >= {R['cm']:.10g}; radio relativo máximo de g_k (k >= m) {R['radio_rel']:.1e}")
    e = radio(n, res, K, m)
    print(f"n={n}, j={j} (K={K}), M={M}: (F) RIGUROSA en 0 < eps <= {e:.4g}")

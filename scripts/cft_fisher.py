"""Fisher de la holonomía en el anillo XXZ crítico frente a la predicción de la CFT (bosón compacto).

H(Theta) = sum_i [ 1/2 (e^{i Theta/n} S+_i S-_{i+1} + h.c.) + Delta Sz_i Sz_{i+1} ], gauge uniforme, convención de
`holonomy.anillo_k` (bit 1 = arriba). Para -1 < Delta <= 1 el límite continuo es un líquido de Luttinger: bosón
compacto, invariante de Lorentz con velocidad v, parámetro K (K = 1 libre, K = 1/2 Heisenberg). Bethe:
    gamma = arccos Delta,  v = (pi/2) sin(gamma)/gamma,  K = pi / (2 (pi - gamma)).
Espectro de baja energía (n par):
    E - E0 = (2 pi v / n) [ dM^2/(4K) + K (J + Theta/2pi)^2 + N + Nbar ],  J entero.

Parte A (test de Lorentz). Tres velocidades medidas por separado:
    v    : E(k0 + 2pi/n, dM = 0) - E0 = 2 pi v / n          (descendiente de la corriente)
    v_J  : E0(Theta) - E0(0) = v_J Theta^2 / (2 pi n),  v_J = pi n E0''(0)   (rigidez: v_J = v K)
    v_N  : E(dM = 1) - E0 = pi v_N / (2 n),  v_N = 2 n (E1 - E0)/pi           (compresibilidad: v_N = v / K)
Un punto fijo gaussiano con una sola velocidad (Lorentz emergente) exige v_J v_N = v^2. Con Delta > 1 (Néel, gap)
no hay v: el test no aplica y E0'' cae como e^{-n/xi}.

Parte B (Fisher del fundamental). g_TT = || (H - E0)^{-1} Q dH psi ||^2 con Q = 1 - |psi><psi|, en el bloque
(M = n/2, k0); de la misma resolución, E0'' = <d2H> - 2 <dH psi, x>. dH = (1/n) (corriente de espín). En el punto
fijo la corriente total es un modo cero conservado, así que g_TT solo recibe operadores irrelevantes: la CFT predice
g_TT = A/n + ... con A no universal (UV), y una dependencia en Theta subdominante y algebraica (no e^{-n/xi}).

Parte C (Fisher de Kubo--Mori del estado de Gibbs). Para rho = e^{-beta H(Theta)}/Z, exactamente
    F_KM(Theta) = beta <d2H> + d2_Theta ln Z,      <d2H> = -<H_xy>/n^2,
la versión de Gibbs de F_KM = Lambda - S'' (cpt_holonomia.tex, sec:maxent): beta<d2H> es local y la holonomía está
en ln Z. La CFT da, con x = beta v_J / n y salvo términos independientes de Theta,
    ln Z(Theta) = ln sum_J exp[ -(x/2pi) (2 pi J + Theta)^2 ] + ...
así que d2 ln Z es una función universal Phi(Theta; x): solo depende de beta v_J / n. Por Poisson, con x -> 0,
la parte de holonomía d2lnZ(pi) - d2lnZ(0) decae como e^{-pi n/(2 beta v_J)}: longitud xi = 2 beta v_J/pi, lineal en
beta, frente a una xi que se satura en la del fundamental cuando hay gap.

Resultados (n <= 24 en A/B, n <= 16 en C; 2026-12-01):
  A. v_J v_N / v^2 -> 1 como n^{-2} para Delta = -0.5, 0, 0.5 (0.990, 1.010, 1.013 en n = 24); 0.992 en 0.9 y 0.975 en
     1 (correcciones lentas/logarítmicas); -> 0 con Delta = 2 (0.22 en n = 24).
  B. g_TT(Theta) = A/n + B n^{4-8K} f_K(Theta/2pi) + C Theta^2/n^3. El término B es el umklapp (J = +-2, dimensión
     4K) con forma universal f_K(t) = sum_{+-} sum_N [Gamma(N+4K)/(N! Gamma(4K))]^2 / (4K(1+-t) + 2N)^4; el C, la
     curvatura de banda (dimensión 3). Exponentes medidos de g(pi/2) - g(0): -2.84 (K = 3/2, C: -3), -1.88
     (K = 3/4, B: -2), -0.78 (K = 0.584, B: -0.67), -0.52 (K = 1/2, marginal, log). La forma en Theta coincide con
     f_K a un 3 % (Delta = 0.9, 1) y con Theta^2 (Delta = -0.5). Con Delta = 0 (libres) g = 0 exactamente.
  C. d2lnZ / Phi = 1.000-1.008 en Delta = 0.5, n = 16, x >= 0.5; xi medida 2.46 frente a 2 beta v_J/pi = 2.48
     (beta = 4). A baja T, xi crece con beta y luego con n (algebraico); con Delta = 4, xi = 1.2 fija para beta = 4..32.
     Heisenberg: correcciones logarítmicas grandes (cocientes 1.1-1.3 a baja T).

Parte D (baja temperatura). Parte de holonomía d2lnZ(pi) - d2lnZ(0) con beta = 4..32, Delta = 0.5 (crítico) y
Delta = 4 (gap): longitud local xi_n = 2 / ln(H_n / H_{n+2}).

Comprobaciones: en n = 8, g_TT frente a la fidelidad por diferencias finitas y F_KM directa (media logarítmica en la
base propia) frente a beta<d2H> + d2lnZ; después, los criterios de las partes A--D.

Escribe data/cft_fisher_A.csv, data/cft_fisher_C.csv, data/cft_fisher_D.csv.
Con NMAX_A = 24 y NMAX_C = 16, unos 35 minutos (n = 24 domina).

Uso: OMP_NUM_THREADS=6 .venv/bin/python scripts/cft_fisher.py [NMAX_A] [NMAX_C]
"""
import csv
import os
import sys
import time

import _common  # noqa: F401
from _common import Checker

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, minres, LinearOperator
from scipy.special import gammaln, logsumexp

from holonomy import anillo_k

NMAX_A = int(sys.argv[1]) if len(sys.argv) > 1 else 24
NMAX_C = int(sys.argv[2]) if len(sys.argv) > 2 else 16
DELTAS_A = (-0.5, 0.0, 0.5, 0.9, 1.0, 2.0)
DELTAS_C = (0.5, 1.0, 2.0)
THS_A = tuple(np.pi * np.array([0.0, 0.25, 0.5, 0.75, 0.9]))


def bethe(D):
    g = np.arccos(D)
    v = np.pi / 2 if D == 1 else np.pi / 2 * np.sin(g) / g
    K = np.pi / (2 * (np.pi - g))
    return v, K


def f_umklapp(K, t, Nmax=200000):
    """Forma universal del canal de umklapp: sum_{+-} sum_N c_N / (4K(1 +- t) + 2N)^4,
    c_N = [Gamma(N + 4K) / (N! Gamma(4K))]^2 (los dos quirales del nivel (N, N) del vértice de dimensión 4K)."""
    h = 2 * K
    N = np.arange(Nmax)
    c = np.exp(2 * (gammaln(N + 2 * h) - gammaln(N + 1) - gammaln(2 * h)))
    return sum(float((c / (4 * K * (1 + s * t) + 2 * N) ** 4).sum()) for s in (1, -1))


def bloque(n, M, q):
    """F (salto hacia delante) y diag(SzSz) del bloque (M, k = 2 pi q/n)."""
    reps, per, diag, a, b, l = anillo_k.sector(n, M)
    k = 2 * np.pi * q / n
    ok = (q * per) % n == 0
    sel = np.flatnonzero(ok)
    if len(sel) == 0:
        return None
    loc = -np.ones(len(reps), dtype=np.int64)
    loc[sel] = np.arange(len(sel))
    m = ok[a] & ok[b]
    val = np.exp(1j * k * l[m]) * np.sqrt(per[a[m]] / per[b[m]])
    F = sp.coo_matrix((val, (loc[b[m]], loc[a[m]])), shape=(len(sel), len(sel))).tocsr()
    F.sum_duplicates()
    return F, diag[sel]


def hams(F, dg, n, D, Th):
    e = np.exp(1j * Th / n)
    eF = e * F
    Hxy = 0.5 * (eF + eF.conj().T)
    H = Hxy + sp.diags(D * dg)
    dH = (0.5j / n) * (eF - eF.conj().T)
    return H, dH, Hxy


def minimo(H, k=1):
    if H.shape[0] <= 400:
        w, V = np.linalg.eigh(H.toarray())
        return w[:k], V[:, :k]
    w, V = eigsh(H, k=k, which="SA", tol=1e-13, ncv=max(20, 2 * k + 10))
    o = np.argsort(w)
    return w[o], V[:, o]


def fundamental(n, D, Th, q0):
    F, dg = bloque(n, n // 2, q0)
    H, dH, Hxy = hams(F, dg, n, D, Th)
    w, V = minimo(H)
    E0, psi = w[0], V[:, 0]
    b = dH @ psi
    b = b - psi * (psi.conj() @ b)
    N = H.shape[0]

    def mv(x):
        x = x - psi * (psi.conj() @ x)
        y = H @ x - E0 * x
        return y - psi * (psi.conj() @ y)

    A = LinearOperator((N, N), matvec=mv, dtype=complex)
    x, info = minres(A, b, rtol=1e-13, maxiter=20000)
    x = x - psi * (psi.conj() @ x)
    res = np.linalg.norm(mv(x) - b) / np.linalg.norm(b)
    g = float(np.real(x.conj() @ x))
    d2 = -float(np.real(psi.conj() @ (Hxy @ psi))) / n**2
    Epp = d2 - 2 * float(np.real(b.conj() @ x))
    return E0, g, Epp, res


def parte_A():
    rows = []
    print("Parte A/B: n, Delta, E0, v, v_J, v_N, vJvN/v^2, g(0)*n, g(pi/2)*n, g(0.9pi)*n")
    for D in DELTAS_A:
        vB, KB = bethe(D) if D <= 1 else (np.nan, np.nan)
        print(f"# Delta={D}: Bethe v={vB:.6f} K={KB:.6f} vJ={vB*KB:.6f} vN={vB/KB:.6f}")
        for n in range(8, NMAX_A + 1, 2):
            t0 = time.time()
            # momento del fundamental: 0 o pi
            cand = []
            for q in (0, n // 2):
                F, dg = bloque(n, n // 2, q)
                cand.append((minimo(hams(F, dg, n, D, 0.0)[0])[0][0], q))
            E0, q0 = min(cand)
            F, dg = bloque(n, n // 2, (q0 + 1) % n)
            Ev = minimo(hams(F, dg, n, D, 0.0)[0])[0][0]
            E1 = np.inf
            for q in range(n):
                bl = bloque(n, n // 2 + 1, q)
                if bl is not None:
                    E1 = min(E1, minimo(hams(*bl, n, D, 0.0)[0])[0][0])
            v = n * (Ev - E0) / (2 * np.pi)
            vN = 2 * n * (E1 - E0) / np.pi
            out = {}
            for Th in THS_A:
                out[Th] = fundamental(n, D, Th, q0)
            E0c, g0, Epp, res = out[0.0]
            vJ = np.pi * n * Epp
            r = dict(n=n, Delta=D, q0=q0, E0=E0, v=v, vJ=vJ, vN=vN, lorentz=vJ * vN / v**2,
                     g0=g0, g_pi2=out[np.pi / 2][1], g_09pi=out[0.9 * np.pi][1],
                     Epp_pi2=out[np.pi / 2][2], res=max(o[3] for o in out.values()))
            for Th in THS_A:
                r[f"g_{Th/np.pi:.2f}pi"] = out[Th][1]
            rows.append(r)
            print(f"{n:3d} {D:5.2f} {E0:.10f} {v:.6f} {vJ:.6f} {vN:.6f} {r['lorentz']:.6f} "
                  f"{g0*n:.6e} {r['g_pi2']*n:.6e} {r['g_09pi']*n:.6e}  res={r['res']:.1e} ({time.time()-t0:.1f}s)",
                  flush=True)
    escribir("data/cft_fisher_A.csv", rows)
    return rows


def espectro_xxz(n, D, Th):
    """Autovalores con multiplicidad (M <= n/2 por inversión de espín) y <H_xy> por nivel no hace falta: se usa
    d/dDelta. Devuelve (E, peso)."""
    Es, ws = [], []
    for M in range(n // 2 + 1):
        mult = 1 if 2 * M == n else 2
        for q in range(n):
            bl = bloque(n, M, q)
            if bl is None:
                continue
            H = hams(*bl, n, D, Th)[0].toarray()
            e = np.linalg.eigvalsh(H)
            Es.append(e)
            ws.append(np.full(len(e), mult))
    return np.concatenate(Es), np.concatenate(ws)


def lnZ(n, D, Th, betas):
    E, w = espectro_xxz(n, D, Th)
    return np.array([logsumexp(-b * E, b=w) for b in betas]), E, w


def phi_cft(Th, x, J=np.arange(-30, 31)):
    """d2/dTheta2 ln sum_J exp[-(x/2pi)(2 pi J + Theta)^2]."""
    a = x / (2 * np.pi)
    u = 2 * np.pi * J + Th
    lw = -a * u**2
    p = np.exp(lw - logsumexp(lw))
    m1 = p @ (-2 * a * u)
    m2 = p @ ((-2 * a * u) ** 2)
    return float(-2 * a + m2 - m1**2)


def parte_C():
    rows = []
    h = 2e-3
    print("\nParte C: n, Delta, x = beta v_J/n, Theta, d2lnZ, Phi_CFT, beta<d2H>, F_KM")
    for D in DELTAS_C:
        if D <= 1:
            vB, KB = bethe(D)
            vJ = vB * KB
        else:
            vJ = 1.0  # sin v: x es solo beta/n
        xs0 = (0.25, 0.5, 1.0, 2.0)
        bfix = (1.0, 2.0, 4.0)
        for n in range(8, NMAX_C + 1, 2):
            t0 = time.time()
            betas = np.array([x * n / vJ for x in xs0] + list(bfix))
            xs = [b * vJ / n for b in betas]
            for Th in (0.0, np.pi / 2, np.pi):
                L0, E, w = lnZ(n, D, Th, betas)
                Lp = lnZ(n, D, Th + h, betas)[0]
                Lm = lnZ(n, D, Th - h, betas)[0]
                d2 = (Lp - 2 * L0 + Lm) / h**2
                # <H_xy> = <H> - Delta <Zt>, <Zt> = -(1/beta) d lnZ/dDelta
                dD = 1e-4
                LDp = lnZ(n, D + dD, Th, betas)[0]
                LDm = lnZ(n, D - dD, Th, betas)[0]
                for ib, (x, b) in enumerate(zip(xs, betas)):
                    p = w * np.exp(-b * E - L0[ib])
                    Hm = p @ E
                    Zt = -(LDp[ib] - LDm[ib]) / (2 * dD) / b
                    Hxy = Hm - D * Zt
                    loc = -b * Hxy / n**2
                    ph = phi_cft(Th, x) if D <= 1 else np.nan
                    rows.append(dict(n=n, Delta=D, x=x, beta=b, Theta=Th, d2lnZ=d2[ib], phi=ph, local=loc,
                                     FKM=loc + d2[ib]))
                    print(f"{n:3d} {D:4.1f} {x:5.2f} {Th:6.4f} {d2[ib]: .6e} {ph: .6e} {loc: .6e} {loc+d2[ib]: .6e}")
            print(f"   ({time.time()-t0:.1f}s)", flush=True)
    escribir("data/cft_fisher_C.csv", rows)
    return rows


def holonomia_baja_T(n, D, betas, h=2e-3):
    d2 = []
    for Th in (0.0, np.pi):
        L = [lnZ(n, D, Th + s, betas)[0] for s in (-h, 0.0, h)]
        d2.append((L[0] - 2 * L[1] + L[2]) / h**2)
    return d2[1] - d2[0]


def parte_D():
    rows = []
    betas = np.array([4.0, 8.0, 16.0, 32.0])
    print("\nParte D: parte de holonomía d2lnZ(pi) - d2lnZ(0) a baja T")
    for D in (0.5, 4.0):
        for n in range(8, min(NMAX_C, 16) + 1, 2):
            Hh = holonomia_baja_T(n, D, betas)
            for b, x in zip(betas, Hh):
                rows.append(dict(n=n, Delta=D, beta=b, hol=x))
            print(f"{n:3d} {D:4.1f} " + " ".join(f"{x:.4e}" for x in Hh), flush=True)
    escribir("data/cft_fisher_D.csv", rows)
    return rows


# ---------------------------------------------------------------- comprobaciones

def comprobacion_densa(chk, n=8, D=0.5, Th=0.7, beta=1.3):
    # g_TT frente a la fidelidad, en el bloque del fundamental
    q0 = min((minimo(hams(*bloque(n, n // 2, q), n, D, 0.0)[0])[0][0], q) for q in (0, n // 2))[1]
    E0, g, Epp, res = fundamental(n, D, Th, q0)
    hh = 1e-3
    ps = [minimo(hams(*bloque(n, n // 2, q0), n, D, Th + s)[0])[1][:, 0] for s in (-hh, hh)]
    gfd = (1 - abs(np.vdot(ps[0], ps[1])) ** 2) / (2 * hh) ** 2
    chk.check(abs(gfd - g) < 1e-5 * g, f"n = {n}, Delta = {D}: g_TT = {g:.10e} = fidelidad {gfd:.10e}")
    Efd = (minimo(hams(*bloque(n, n // 2, q0), n, D, Th + hh)[0])[0][0]
           - 2 * E0 + minimo(hams(*bloque(n, n // 2, q0), n, D, Th - hh)[0])[0][0]) / hh**2
    chk.check(abs(Efd - Epp) < 1e-5 * abs(Epp), f"n = {n}: E0'' = {Epp:.10e} = diferencias {Efd:.10e}")
    # F_KM directa
    fkm = d2H = mdH = 0.0
    Ls = []
    blocks = []
    for M in range(n // 2 + 1):
        mult = 1 if 2 * M == n else 2
        for q in range(n):
            bl = bloque(n, M, q)
            if bl is None:
                continue
            H, dH, Hxy = (X.toarray() for X in hams(*bl, n, D, Th))
            w, V = np.linalg.eigh(H)
            blocks.append((mult, w, V, dH, Hxy))
            Ls.append(logsumexp(-beta * w, b=np.full(len(w), mult)))
    lz = logsumexp(Ls)
    for mult, w, V, dH, Hxy in blocks:
        lp = -beta * w - lz
        A = V.conj().T @ dH @ V
        d = lp[:, None] - lp[None, :]
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.where(np.abs(d) < 1e-12, 1.0 + d / 2, np.expm1(d) / d)
        Lm = np.exp(lp[None, :]) * f
        fkm += mult * beta**2 * float(np.sum(np.abs(A) ** 2 * Lm))
        p = np.exp(lp)
        mdH += mult * float(np.real(p @ np.diag(A)))
        d2H -= mult * float(np.real(p @ np.diag(V.conj().T @ Hxy @ V))) / n**2
    fkm -= (beta * mdH) ** 2
    L = [lnZ(n, D, Th + s, [beta])[0][0] for s in (-hh, 0.0, hh)]
    otro = beta * d2H + (L[0] - 2 * L[1] + L[2]) / hh**2
    chk.check(abs(fkm - otro) < 1e-6 * fkm, f"n = {n}: F_KM = {fkm:.10f} = beta<d2H> + d2lnZ = {otro:.10f}")


def criterios(chk, A, C, D_):
    nA = max(r["n"] for r in A)
    fila = {(r["Delta"], r["n"]): r for r in A}
    for D, tol in ((-0.5, 0.02), (0.0, 0.02), (0.5, 0.02), (0.9, 0.02), (1.0, 0.04)):
        L = fila[(D, nA)]["lorentz"]
        chk.check(abs(L - 1) < tol, f"Lorentz, Delta = {D}: v_J v_N / v^2 = {L:.4f} (n = {nA})")
    chk.check(fila[(2.0, nA)]["lorentz"] < fila[(2.0, nA - 2)]["lorentz"] < fila[(2.0, 8)]["lorentz"] < 1,
              f"Delta = 2 (gap): v_J v_N / v^2 = {fila[(2.0, nA)]['lorentz']:.4f}, decreciente")
    chk.check(max(fila[(0.0, n)]["g0"] for n in range(8, nA + 1, 2)) < 1e-25, "Delta = 0: g_TT = 0 (libres)")
    # exponentes de g(pi/2) - g(0)
    pred = {-0.5: -3.0, 0.5: -2.0, 0.9: 4 - 8 * bethe(0.9)[1]}
    for D, e in pred.items():
        a, b = fila[(D, nA - 2)], fila[(D, nA)]
        ex = np.log((b["g_0.50pi"] - b["g_0.00pi"]) / (a["g_0.50pi"] - a["g_0.00pi"])) / np.log(nA / (nA - 2))
        chk.check(abs(ex - e) < 0.25, f"Delta = {D}: exponente de g(pi/2) - g(0) = {ex:.3f} (predicho {e:.3f})")
    # forma en Theta del término de umklapp
    for D in (0.9, 1.0):
        K = bethe(D)[1]
        r = fila[(D, nA)]
        f0, f2 = f_umklapp(K, 0), f_umklapp(K, 0.25)
        for c, t in (("g_0.25pi", 0.125), ("g_0.75pi", 0.375), ("g_0.90pi", 0.45)):
            med = (r[c] - r["g_0.00pi"]) / (r["g_0.50pi"] - r["g_0.00pi"])
            pr = (f_umklapp(K, t) - f0) / (f2 - f0)
            chk.check(abs(med / pr - 1) < 0.07, f"Delta = {D}, Theta/2pi = {t}: forma {med:.4f}, f_K {pr:.4f}")
    r = fila[(-0.5, nA)]
    for c, t in (("g_0.25pi", 0.25), ("g_0.75pi", 2.25), ("g_0.90pi", 3.24)):
        med = (r[c] - r["g_0.00pi"]) / (r["g_0.50pi"] - r["g_0.00pi"])
        chk.check(abs(med / t - 1) < 0.05, f"Delta = -0.5: forma {med:.4f}, Theta^2 {t:.4f}")
    # Gibbs
    nC = max(r["n"] for r in C)
    for r in C:
        if r["Delta"] == 0.5 and r["n"] == nC and r["x"] >= 0.49 and r["Theta"] in (0.0, np.pi) and r["beta"] > 4.5:
            q = r["d2lnZ"] / r["phi"]
            chk.check(abs(q - 1) < 0.01, f"Delta = 0.5, n = {nC}, x = {r['x']:.2f}, Theta = {r['Theta']:.3f}: "
                      f"d2lnZ / Phi = {q:.5f}")
    vJ = np.prod(bethe(0.5))
    hol = {(r["n"], r["beta"]): r["hol"] for r in D_ if r["Delta"] == 0.5}
    nD = max(n for n, _ in hol)
    xi = 2 / np.log(hol[(nD - 2, 4.0)] / hol[(nD, 4.0)])
    chk.check(abs(xi / (8 * vJ / np.pi) - 1) < 0.02, f"Delta = 0.5, beta = 4: xi = {xi:.4f}, 2 beta v_J/pi = {8 * vJ / np.pi:.4f}")
    hol4 = {(r["n"], r["beta"]): r["hol"] for r in D_ if r["Delta"] == 4.0}
    xis = [2 / np.log(hol4[(nD - 2, b)] / hol4[(nD, b)]) for b in (4.0, 8.0, 16.0, 32.0)]
    chk.check(max(xis) - min(xis) < 0.15, "Delta = 4 (gap): xi = " + ", ".join(f"{x:.3f}" for x in xis) + " para beta = 4..32")
    xis5 = [2 / np.log(hol[(nD - 2, b)] / hol[(nD, b)]) for b in (4.0, 32.0)]
    chk.check(xis5[1] > 2.5 * xis5[0], f"Delta = 0.5: xi = {xis5[0]:.3f} (beta = 4) -> {xis5[1]:.3f} (beta = 32), algebraico")


def escribir(path, rows):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    chk = Checker("cft_fisher")
    comprobacion_densa(chk)
    A = parte_A()
    C = parte_C()
    D_ = parte_D()
    criterios(chk, A, C, D_)
    chk.finish()

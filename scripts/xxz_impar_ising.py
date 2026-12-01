"""Anillos impares del XXZ con Delta grande (docs/xxz_anillo_retorcido.tex, Sección sec:impar).

Con n impar el fundamental está en S^z = +-1/2 y tiene una pared de dominio. La Conjetura
conj:impar (de la derivación de Bethe de robustez_mps.tex) dice
    E0(n, Phi) = -n e_inf(Delta) + E_sp(theta_n(Phi)) + r_n(Phi),
    theta_n(Phi) = dist(Phi - pi, 2 pi Z) / (2n),
con E_sp(theta) = sinh(gamma)/pi K(k) sqrt(1 - k^2 cos^2 theta) y r_n exponencialmente pequeño.
Comprobaciones, con diagonalización exacta en el sector S^z = 1/2 (gauge uniforme):
  1. el residuo r_n va como epsilon^{(n-1)/2} (epsilon = 1/Delta), uniformemente en Phi: el exponente
     local log(r(25)/r(40)) / log(40/25) está a menos de 0,15 de (n-1)/2 con Phi = 0, pi/2 y pi,
     n = 5..13 impar. Es el exponente ceil(n/2) - 1 del caso par (Teorema de la energía);
  2. r_n(0) < 0 < r_n(pi) en todos los casos (el residuo cambia de signo con Phi);
  3. Proposición prop:marshallimpar: E0(n, Phi) >= E0(n, pi) en una rejilla de Phi, y el fundamental
     de Phi = pi, con el flujo en el enlace (n, 1) y el giro de Marshall, tiene signo constante;
  4. orden principal de la banda: Delta |E_sp(theta) - (Delta/2 - cos 2 theta)| <= 3 con Delta = 25 y 40;
  5. saltos de la pared (Lema lem:blochpared): la banda de n niveles resuelta en momento es
     E(k) = sum_s c_s e^{2iks} con |c_s| Delta^{s-1} = C_{s-1}/2^s al 1 % (Catalan, n = 11, Delta = 80,
     s <= 4), y los anillos n = 9 y 11 coinciden hasta s = 3 y difieren en s = 4 = (9-1)/2 (localidad);
  6. el sector S^z = 3/2 por encima del de 1/2 (Proposición prop:separacion);
  7. constantes del Lema lem:contrpared (M_3 = 2000) y del Teorema teo:impar;
  8. Proposición prop:separacion (Gershgorin) y Lema lem:monotonia, con el hueco medido;
  9. Corolario cor:impar: kappa_1 y n_0;
  10. Lema lem:flujocomplejo (M_4 = 2400) y constantes del Teorema teo:supremo;
  11. Lema lem:maxflujo y constantes del Teorema teo:minimo.
Escribe data/xxz_impar_ising.csv.
"""
import csv
import itertools
import sys
from pathlib import Path

import numpy as np
from mpmath import mp

ROOT = Path(__file__).resolve().parents[1]

OK = True
mp.dps = 40


def check(cond, msg):
    global OK
    print(("OK    " if cond else "FALLO ") + msg, flush=True)
    OK &= bool(cond)


def hamiltoniano(n, D, Phi, concentrado=False, m=None):
    """H_n(Delta, Phi) en el sector con m espines arriba (por defecto S^z = 1/2); flujo uniforme o
    concentrado en el enlace (n, 1)."""
    m = (n + 1) // 2 if m is None else m
    states = [sum(1 << i for i in c) for c in itertools.combinations(range(n), m)]
    idx = {s: i for i, s in enumerate(states)}
    h = np.zeros((len(states), len(states)), complex)
    for a, s in enumerate(states):
        for j in range(n):
            k = (j + 1) % n
            bj, bk = (s >> j) & 1, (s >> k) & 1
            h[a, a] += D * (0.25 if bj == bk else -0.25)
            if bj != bk:
                ph = (Phi if j == n - 1 else 0.0) if concentrado else Phi / n
                t = s ^ (1 << j) ^ (1 << k)
                # e^{i ph} S^+_j S^-_k sube j y baja k
                h[idx[t], a] += 0.5 * np.exp(1j * ph if bj == 0 else -1j * ph)
    return h, states


def e_inf(D):
    g = mp.acosh(D)
    return mp.sinh(g) * (mp.mpf(1) / 2 + 2 * mp.nsum(lambda m: mp.exp(-2 * m * g) / (1 + mp.exp(-2 * m * g)),
                                                     [1, mp.inf])) - mp.mpf(D) / 4


def E_sp(D, th):
    g = mp.acosh(D)
    q = mp.exp(-g)
    k = (mp.jtheta(2, 0, q) / mp.jtheta(3, 0, q)) ** 2
    return mp.sinh(g) / mp.pi * mp.ellipk(k ** 2) * mp.sqrt(1 - k ** 2 * mp.cos(th) ** 2)


def theta_n(n, Phi):
    return abs((Phi - np.pi + np.pi) % (2 * np.pi) - np.pi) / (2 * n)


if __name__ == "__main__":
    NS = [5, 7, 9, 11, 13]
    DS = [6, 10, 16, 25, 40]
    PHIS = {"0": 0.0, "pi/2": np.pi / 2, "pi": np.pi}
    rows, R = [], {}
    print("  n  Delta   r(0)        r(pi/2)     r(pi)       r(pi) Delta^((n-1)/2)")
    for n in NS:
        for D in DS:
            ei = float(e_inf(D))
            rs = {}
            for lab, P in PHIS.items():
                E = np.linalg.eigvalsh(hamiltoniano(n, D, P)[0])[0]
                rs[lab] = E + n * ei - float(E_sp(D, theta_n(n, P)))
                rows.append(dict(n=n, Delta=D, Phi=P, E0=E, residuo=rs[lab]))
            R[n, D] = rs
            print(f" {n:2d}  {D:4d}  {rs['0']:+.3e}  {rs['pi/2']:+.3e}  {rs['pi']:+.3e}  "
                  f"{rs['pi'] * D ** ((n - 1) / 2):+.4f}", flush=True)

    worst = 0.0
    for n in NS:
        for lab in PHIS:
            p = np.log(R[n, 25][lab] / R[n, 40][lab]) / np.log(40 / 25)
            worst = max(worst, abs(p - (n - 1) / 2))
    check(worst < 0.15, f"exponente local de r_n en epsilon = (n-1)/2 a {worst:.3f} (n = 5..13, tres Phi)")
    check(all(R[k]["0"] < 0 < R[k]["pi"] for k in R), "r_n(0) < 0 < r_n(pi) en todos los casos")

    ok_min, ok_pos = True, True
    for n in (5, 7, 9, 11):
        for D in (3.0, 10.0):
            e_pi = np.linalg.eigvalsh(hamiltoniano(n, D, np.pi)[0])[0]
            for P in np.linspace(0, 2 * np.pi, 13):
                ok_min &= np.linalg.eigvalsh(hamiltoniano(n, D, P)[0])[0] >= e_pi - 1e-10
            h, st = hamiltoniano(n, D, np.pi, concentrado=True)
            w, v = np.linalg.eigh(h)
            # giro de Marshall en los sitios 1, 3, ..., n (índices 0, 2, ..., n-1)
            sgn = np.array([(-1) ** bin(s & int("01" * n, 2) & ((1 << n) - 1)).count("1") for s in st])
            u = v[:, 0] * sgn
            u = u / u[np.argmax(abs(u))]
            ok_pos &= bool(np.all(u.real > 1e-12)) and np.max(abs(u.imag)) < 1e-10 and w[1] - w[0] > 1e-8
    check(ok_min, "E0(n, Phi) >= E0(n, pi) (n = 5..11, Delta = 3 y 10, 13 valores de Phi)")
    check(ok_pos, "fundamental de Phi = pi con signo constante tras el giro de Marshall, y único en el sector")

    dev = max(D * abs(float(E_sp(D, th)) - (D / 2 - np.cos(2 * th)))
              for D in (25, 40) for th in np.linspace(0, np.pi / 2, 7))
    check(dev <= 3, f"Delta |E_sp - (Delta/2 - cos 2 theta)| <= {dev:.2f}")

    # 5. saltos de la pared: la banda de n niveles, resuelta en momento, es E(k) = sum_s c_s e^{2iks};
    #    |c_s| Delta^{s-1} -> C_{s-1} / 2^s (Catalan), y n = 9 y 11 coinciden hasta s = (9-1)/2.
    def saltos(n, D):
        h, st = hamiltoniano(n, D, np.pi)
        idx = {s: i for i, s in enumerate(st)}
        T = np.zeros((len(st), len(st)))
        for a, s in enumerate(st):
            T[idx[((s << 1) | (s >> (n - 1))) & ((1 << n) - 1)], a] = 1
        w, v = np.linalg.eigh(h)
        mu, u = np.linalg.eig(v[:, :n].conj().T @ T @ v[:, :n])
        E = np.real(np.diag(np.linalg.inv(u) @ np.diag(w[:n]) @ u))
        m = np.round(np.angle(mu) * n / (2 * np.pi)).astype(int) % n
        Ej = np.zeros(n)
        Ej[(2 * m) % n] = E
        c = np.fft.fft(Ej) / n
        return np.array([abs(c[s]) * D ** (s - 1) for s in range(1, (n + 1) // 2)])

    cat = np.array([1, 1, 2, 5, 14]) / 2.0 ** np.arange(1, 6)
    s11 = saltos(11, 80)
    s9 = saltos(9, 80)
    print("  |t_s| Delta^{s-1} (n = 11, Delta = 80):", " ".join(f"{x:.4f}" for x in s11))
    check(np.all(abs(s11[:4] / cat[:4] - 1) < 0.01), "saltos de la pared: |t_s| Delta^{s-1} = C_{s-1}/2^s al 1 % (s <= 4)")
    check(np.all(abs(s9[:3] / s11[:3] - 1) < 1e-3) and abs(s9[3] / s11[3] - 1) > 1e-3,
          "n = 9 y 11 coinciden en s <= 3 y difieren en s = 4 = (9-1)/2, en el orden siguiente")

    # 6. Proposición prop:separacion: el sector S^z = 3/2 queda por encima del de 1/2.
    ok6 = True
    for n in (5, 7, 9, 11):
        for D in (1.2, 1.5, 3.0, 10.0):
            for P in (0.0, np.pi / 2, np.pi):
                e1 = np.linalg.eigvalsh(hamiltoniano(n, D, P)[0])[0]
                e3 = np.linalg.eigvalsh(hamiltoniano(n, D, P, m=(n + 3) // 2)[0])[0]
                ok6 &= e3 > e1
    check(ok6, "E0 del sector S^z = 3/2 > E0 del sector 1/2 (n = 5..11, Delta = 1,2..10, tres Phi)")

    # 7. constantes del Lema lem:contrpared: M_3 = 2000, M delta = 30, M T = 6,2, M D = 128.
    def contr(M, x=30.0, Tt=6.2, Dt=128.0, n=5):
        pi = np.pi
        d, T, D = x / M, Tt / M, Dt / M
        e = np.exp(D / 4)
        K = np.exp(d) - 1 + d * np.exp(d) + (3 + d) * np.exp(d) / M + pi / M * (1.5 + d / 2) * np.exp(d / 2)
        Lb = np.exp(d) - 1 + np.exp(d) / M + pi / M * np.exp(d / 2)
        L2 = np.exp(d) * (1 + 1 / M) + pi * np.exp(d / 2) / (2 * M)
        Q = (16 * (4 / M + K * d) + 4 * (np.exp(d) - 1 - d) + 4 * (np.exp(d) - 1) / M
             + 8 * pi * (np.exp(d / 2) - 1) / (5 * M) + 4 / M + 4 * pi * np.exp(d / 2) / M)
        LII = 16 * K + 4 * (np.exp(d) - 1 + np.exp(d) / M + pi * np.exp(d / 2) / (5 * M)) + 2 * pi * np.exp(d / 2) / M
        inv = (4 / M + 2 * K * d + 2 * T * e <= d and 4 / M + 2 * K * d + T * (e - 1) <= T
               and 2 * Lb * D + Q + 4 * T * e <= D)
        lip = max(2 * K + T * D / (2 * d) * e + 2 * T / d * e, 2 * K * d / T + D / 4 * e + e - 1,
                  (6 * L2 * D + LII) * d / D + 2 * Lb + T * e + 4 * T / D * e)
        B = 2 * ((np.exp(4 / M) - 1 - 4 / M) + (1 + np.exp(4 / M)) / M)
        CE = (np.exp(d) - 1 - d) + (np.exp(d) - 1) / M + 2 * pi * (np.exp(d / 2) - 1) / (5 * M) + T * e / 5
        Cc = (2 * (2 * (np.exp(d) - 1 - d) + 2 * (np.exp(d) - 1) / M + 2 / M) + 6 * d + 2 * T * e) / (1 - 2 * Lb)
        Bw = 2 + B / 2 + (np.exp(d) - 1 - d) + (np.exp(d) - 1) / M + (np.exp(d) - 1 + np.exp(d) / M) * Cc + T * e + T
        return inv, lip, dict(K=K, Lb=Lb, MQ=M * Q, CE=CE, Cc=Cc, Bw=Bw, slope=CE + B / 2, const=2 + T + Bw)

    okc = all(contr(M)[0] and contr(M)[1] <= 0.5 for M in np.geomspace(2000, 1e8, 400))
    inv, lip, cc = contr(2000)
    print("  Lema contrpared en M = 2000:", {k: round(float(v), 5) for k, v in cc.items()}, f"Lipschitz {lip:.4f}")
    check(okc and not contr(1900)[0] or (okc and contr(1900)[1] > 0.5),
          "Lema contrpared: bola invariante y constante <= 1/2 para M >= 2000 (y no en M = 1900)")
    check(cc["CE"] <= 8e-4 and cc["Cc"] <= 0.103 and cc["Bw"] <= 2.01 and cc["slope"] <= 0.002 and cc["const"] <= 4.02,
          "constantes: C_E <= 8e-4, C_c <= 0,103, B_omega <= 2,01, rho_n <= (M/4)(0,002 n + 4,02)(M/Delta)^((n-1)/2)")

    # 8. Proposición prop:separacion y Lema lem:monotonia.
    M = 2000.0
    d, T, D = 30 / M, 6.2 / M, 128 / M
    a = np.exp(d) - 1 + np.exp(d) / M
    rb = T * np.exp(D / 4) + 4 * a + 4 * np.pi * np.exp(d / 2) / M
    rp = 4 * (1 - 2 * a) - T * np.exp(D / 4) - 4 * np.pi * np.exp(d / 2) / M
    Sx = lambda x: sum(s * s * x ** (s - 2) for s in range(2, 400))  # noqa: E731
    mono = (1 / 19) * (8.2 + 6.2 * Sx(1 / 19))
    print(f"  separación: rho_banda = {rb:.4f}, r_+ = {rp:.4f}; monotonía en x = 1/19: {mono:.3f} < 2")
    check(rb <= 0.072 and rp >= 3.86 and rb < rp and mono < 2 and (1 / 18) * (8.2 + 6.2 * Sx(1 / 18)) > 2,
          "Gershgorin: banda en |lambda - E| <= 0,072, resto >= E + 3,86; E_sp monótona con Delta > 19 M_3")
    okg = True
    for n in (7, 9):
        for P in (0.0, np.pi / 2, np.pi):
            w1 = np.linalg.eigvalsh(hamiltoniano(n, 60.0, P)[0])
            w3 = np.linalg.eigvalsh(hamiltoniano(n, 60.0, P, m=(n - 3) // 2)[0])
            resto = min(w1[n], w3[0])
            okg &= (resto - w1[n - 1]) / 60.0 >= 0.95 * 0.99
    check(okg, "hueco entre la banda y el resto (incluido S^z = -3/2) >= 0,94 Delta con Delta = 60 (n = 7, 9)")

    # 9. Corolario cor:impar: kappa_1 (Delta_inf = 19 M_3) y n_0 con kappa = kappa_1 / 2.
    def kappa_de(Dl):
        Dl = mp.mpf(Dl)
        return (e_inf(Dl) / mp.diff(e_inf, Dl) - Dl) / 2

    k1 = kappa_de(38000)
    k2 = kappa_de(76000)
    Finf = lambda x, k: 4 * e_inf(x) / (x + 2 * k)  # noqa: E731
    vinf = Finf(mp.mpf(76000), k2)
    D1 = (38000 + 76000) / 2
    n0 = max(2 / (1 - vinf), mp.mpf("2.24") / (Finf(mp.mpf(D1), k2) - vinf))
    print(f"  kappa_1 = {float(k1):.6e} (Delta_inf kappa = {float(38000 * k1):.12f}); con Delta_inf = 76000: "
          f"kappa = {float(k2):.4e}, 1 - v_inf = {float(1 - vinf):.3e}, n_0 = {float(n0):.2e}")
    check(2.63157e-5 <= k1 < 2.63158e-5 and 1e11 < float(n0) < 1.3e11,
          "kappa_1 = 2,63157e-5 <= kappa(Delta_inf = 38000) y n_0(kappa_1/2) ~ 1,2e11 (Corolario cor:impar)")

    # 10. Lema lem:flujocomplejo y Teorema teo:supremo.
    def contr_c(M, x=36.0, Tt=7.5, Dt=158.0):
        sphi, cphi, src = 4.27, 1.0201, 1.2215
        d, T, D = x / M, Tt / M, Dt / M
        e = np.exp(D / 4)
        K = (np.exp(d) - 1 + d * np.exp(d) + cphi * (3 + d) * np.exp(d) / M
             + sphi / M * (1.5 + d / 2) * np.exp(d / 2))
        Lb = np.exp(d) - 1 + cphi * np.exp(d) / M + sphi / M * np.exp(d / 2)
        L2 = np.exp(d) * (1 + cphi / M) + sphi * np.exp(d / 2) / (2 * M)
        Q = (16 * (4 * src / M + K * d) + 4 * (np.exp(d) - 1 - d) + 4 * cphi * (np.exp(d) - 1) / M
             + 8 * sphi * (np.exp(d / 2) - 1) / (5 * M) + 4 * src / M + 4 * sphi * np.exp(d / 2) / M)
        LII = (16 * K + 4 * (np.exp(d) - 1 + cphi * np.exp(d) / M + sphi * np.exp(d / 2) / (5 * M))
               + 2 * sphi * np.exp(d / 2) / M)
        inv = (4 * src / M + 2 * K * d + 2 * T * e <= d and 4 * src / M + 2 * K * d + T * (e - 1) <= T
               and 2 * Lb * D + Q + 4 * T * e <= D)
        lip = max(2 * K + T * D / (2 * d) * e + 2 * T / d * e, 2 * K * d / T + D / 4 * e + e - 1,
                  (6 * L2 * D + LII) * d / D + 2 * Lb + T * e + 4 * T / D * e)
        CE = ((np.exp(d) - 1 - d) + cphi * (np.exp(d) - 1) / M + 2 * sphi * (np.exp(d / 2) - 1) / (5 * M)
              + T * e / 5)
        B = 2 * ((np.exp(4 / M) - 1 - 4 / M) + (1 + np.exp(4 / M)) / M)
        return inv, lip, CE, B

    okm4 = all(contr_c(m)[0] and contr_c(m)[1] <= 0.5 for m in np.geomspace(2400, 1e8, 300))
    _, lip4, CE4, B4 = contr_c(2400)
    q3 = 5 / 12
    omb = 2.006 + 2 * 0.0031 * (q3 * np.exp(0.2)) / (1 - q3 * np.exp(0.2))
    x = 1 / 19
    G2 = 8 * (2 + 32.8 * x + sum(6.2 * s * s * 2 ** s * x ** (s - 1) for s in range(2, 80)))
    G1 = 8 * (2 * x + 8.2 * x * x + (2 + 32.8 * x) * x + sum(6.2 * s * s * (x ** s + (2 * x) ** s) for s in range(2, 80)))
    coef = np.pi ** 2 / 2 * (0.5 * G2 + G1 / 2000)
    print(f"  flujo complejo: Lipschitz {lip4:.4f}, C_E = {CE4:.2e}, F'_n = {CE4 + B4 / 2:.5f} n + {2 + 7.5 / 2400 + omb:.4f}; "
          f"G2'' <= {G2:.2f}, G1'' <= {G1:.2f}/M_3, coef = {coef:.1f}, 76 coef = {76 * coef:.0f}")
    check(okm4 and lip4 <= 0.4993 and CE4 <= 8e-4 and CE4 + B4 / 2 <= 0.0016 and 2 + 7.5 / 2400 + omb <= 4.02
          and G2 <= 83.7 and G1 <= 6.06 and coef <= 207 and 76 * 207 <= 1.6e4,
          "Lema flujocomplejo (M_4 = 2400) y constantes del Teorema teo:supremo (207, 1,6e4)")

    # 11. Lema lem:maxflujo y Teorema teo:minimo.
    M3_, M4_ = 2000.0, 2400.0
    ok11 = True
    for n in range(21, 401, 2):
        for Dl in (38000.0, 1e5, 1e6):
            Fp = 0.0016 * n + 4.02
            b = Dl / 4 * Fp * (2 * M4_ / Dl) ** ((n + 1) / 2)
            rho = M3_ / 4 * (0.002 * n + 4.02) * (M3_ / Dl) ** ((n - 1) / 2)
            sep = 0.09 * (np.sin(3 * np.pi / (2 * n)) ** 2 - np.sin(np.pi / (2 * n)) ** 2)
            ok11 &= b < 0.045 / n ** 2 and sep > 2 * rho
    b21 = 38000 / 4 * (0.0016 * 21 + 4.02) * (2 * M4_ / 38000) ** 11
    print(f"  máximo en Phi = 0: b(n = 21, Delta = 19 M_3) = {b21:.2e} < 0,045/21^2 = {0.045 / 441:.2e}; "
          f"u(1) = ln 2 - 1/2 = {np.log(2) - 0.5:.4f}")
    x19 = 1 / 19
    ok11 &= 2 - x19 * (8.2 + 6.2 * Sx(x19)) >= 0.09          # constante 0,09 de dE_sp/dtheta
    ok11 &= 4 * (np.log(2) - 0.5) >= 0.77 and 0.77 - 6 / 23 > 2 * k1   # región Delta <= 1
    ok11 &= 4 * (2 + 1) / 1 <= 12                             # región 1 <= Delta <= D_1
    check(ok11 and b21 <= 5.2e-6 and np.log(2) - 0.5 >= 0.193,
          "Lema maxflujo (b < 0,045/n^2, separación > 2 rho_n, n = 21..399) y u(1) >= 0,193 (Teorema teo:minimo)")

    out = ROOT / "data" / "xxz_impar_ising.csv"
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"escrito {out}")
    sys.exit(0 if OK else 1)

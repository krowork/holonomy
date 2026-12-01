"""Información de Fisher de la holonomía en los anillos: KM, SLD y la parte espectral (Drude).

Datos de Werner v con holonomía Theta repartida uniformemente (gauge uniforme). En el anillo, por traslación,
la máxima entropía es rho = exp(K)/Z con K = u_r Hr(Theta) + u_i Hi(Theta) + u_z Zt, donde
    Hr = sum 1/2 (e^{i Theta/n} S+_i S-_{i+1} + h.c.),  Hi = sum 1/2 (i e^{i Theta/n} S+_i S-_{i+1} + h.c.),
    Zt = sum Sz_i Sz_{i+1},
y las restricciones son <Hr> = -n v/2, <Hi> = 0, <Zt> = -n v/4 (marco de los datos). El giro puro es u = -4b (1, 0, 1).
Todo conmuta con la magnetización y la traslación: se trabaja por bloques (M, k) (holonomy.anillo_k).

La tangente de la curva Theta -> rho es dK = u'.O + (u_r Hi - u_i Hr)/n, con u' = -g^{-1} d_Theta m|_u. Con A = V^+ dK V
en la base propia y L_ij la media logarítmica de p_i y p_j:
    F_KM   = sum |A_ij|^2 L_ij - <dK>^2                      (Kubo--Mori)
    F_SLD  = sum |A_ij|^2 2 L_ij^2/(p_i + p_j) - <dK>^2      (Bures, la de Cramér--Rao)
    F_diag = sum_{niveles} p sum_{i,j en el nivel} |A_ij|^2 - <dK>^2   (Fisher clásica del espectro)
con F_diag <= F_SLD <= F_KM. En Theta = 0, dK es proporcional a la corriente y F_diag/F_KM es la fracción de Drude
(Mazur) de su susceptibilidad.

Comprobaciones:
  1. n = 6 denso: F_SLD frente a la fidelidad de Uhlmann por diferencias finitas; F_KM = d - S'' (Prop. curvatura,
     S'' por diferencias); el gauge uniforme minimiza F_KM entre los gauges locales sum c_i Z_i.
  2. Anillos n = 4..NMAX, v en VS, Theta en THS: F_KM, F_SLD, F_diag, y la parte de holonomía F - d.

Escribe data/fisher_holonomia.csv.

Con NMAX = 16, unos 86 min (n = 16 domina).

Uso: (ulimit -v 12000000; OMP_NUM_THREADS=4 .venv/bin/python scripts/fisher_holonomia.py [NMAX])
"""
import sys

import _common  # noqa: F401
from _common import Checker

import numpy as np
from scipy.linalg import eigh, sqrtm
from scipy.optimize import brentq
from scipy.special import logsumexp

from holonomy import anillo_k
from holonomy.report import write_csv

NMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 16
VS = (0.2, 0.3, 0.4, 0.5)
THS = (0.0, np.pi / 2, np.pi)
TOL_DEG = 1e-9


def bloques(n):
    """Lista de (multiplicidad, F, diag) por bloque (M, k), M <= n/2; F es el salto en la base de momento."""
    out = []
    for M in range(n // 2 + 1):
        reps, per, diag, a, b, l = anillo_k.sector(n, M)
        mult = 1 if 2 * M == n else 2
        for q in range(n):
            k = 2 * np.pi * q / n
            ok = (q * per) % n == 0
            if not ok.any():
                continue
            sel = np.flatnonzero(ok)
            loc = -np.ones(len(reps), dtype=np.int64)
            loc[sel] = np.arange(len(sel))
            m = ok[a] & ok[b]
            F = np.zeros((len(sel), len(sel)), dtype=complex)
            np.add.at(F, (loc[b[m]], loc[a[m]]), np.exp(1j * k * l[m]) * np.sqrt(per[a[m]] / per[b[m]]))
            out.append((mult, F, diag[sel].astype(complex)))
    return out


def ops(F, dg, n, Th):
    e = np.exp(1j * Th / n)
    Hr = 0.5 * (e * F + (e * F).conj().T)
    Hi = 0.5 * (1j * e * F + (1j * e * F).conj().T)
    return Hr, Hi, np.diag(dg)


def logmedia(w):
    """L_ij = media logarítmica de p_i = e^{w_i}, p_j = e^{w_j}."""
    d = w[:, None] - w[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(np.abs(d) < 1e-12, 1.0 + d / 2, np.expm1(d) / d)
    return np.exp(w[None, :]) * f


class Anillo:
    def __init__(self, n):
        self.n = n
        self.bl = bloques(n)

    def estado(self, u, Th):
        """Diagonaliza K = u.O bloque a bloque. Devuelve lista de (mult, w (ln p), V, (Hr, Hi, Zt)) y ln Z."""
        res = []
        for mult, F, dg in self.bl:
            O = ops(F, dg, self.n, Th)
            K = u[0] * O[0] + u[1] * O[1] + u[2] * O[2]
            w, V = eigh(K)
            res.append([mult, w, V, O])
        lz = logsumexp(np.concatenate([r[1] for r in res]), b=np.concatenate([np.full(len(r[1]), r[0]) for r in res]))
        for r in res:
            r[1] = r[1] - lz
        return res, lz

    @staticmethod
    def km(res, As, Bs):
        """sum mult sum_ij conj(A_ij) B_ij L_ij para operadores dados por bloque en la base original."""
        s = 0.0
        for (mult, w, V, _), A, B in zip(res, As, Bs):
            a = V.conj().T @ A @ V
            b = V.conj().T @ B @ V
            s += mult * float(np.real(np.sum(a.conj() * b * logmedia(w))))
        return s

    @staticmethod
    def media(res, As):
        return sum(r[0] * float(np.real(np.exp(r[1]) @ np.einsum("ij,ji->i", r[2].conj().T @ A, r[2]))) for r, A in zip(res, As))

    def momentos(self, res):
        m = np.array([self.media(res, [r[3][k] for r in res]) for k in range(3)])
        g = np.empty((3, 3))
        for k in range(3):
            for l in range(k, 3):
                g[k, l] = g[l, k] = self.km(res, [r[3][k] for r in res], [r[3][l] for r in res]) - m[k] * m[l]
        return m, g

    def b_puro(self, v, Th):
        def f(b):
            res, _ = self.estado(-4 * b * np.array([1.0, 0, 1]), Th)
            m = np.array([self.media(res, [r[3][k] for r in res]) for k in (0, 2)])
            return -4 * m.sum() / (3 * self.n) - v
        return brentq(f, 1e-6, 20.0, xtol=1e-15)

    def maxent(self, v, Th, u0=None):
        n = self.n
        t = np.array([-n * v / 2, 0.0, -n * v / 4])
        u = -4 * self.b_puro(v, Th) * np.array([1.0, 0, 1]) if u0 is None else np.array(u0, float)
        for it in range(40):
            res, lz = self.estado(u, Th)
            m, g = self.momentos(res)
            r = m - t
            if np.abs(r).max() < 1e-12 * n:
                break
            u = u - np.linalg.solve(g, r)
        else:
            raise RuntimeError(f"Newton sin converger: n={n} v={v} Th={Th} r={r}")
        return u, res, lz, m, g, t

    def fisher(self, v, Th):
        n = self.n
        u, res, lz, m, g, t = self.maxent(v, Th)
        S = lz - u @ t
        dO = [(r[3][1] / n, -r[3][0] / n, 0 * r[3][2]) for r in res]  # dHr = Hi/n, dHi = -Hr/n
        uDO = [u[0] * a + u[1] * b for a, b, _ in dO]
        dm = np.array([self.media(res, [d[k] for d in dO]) for k in range(3)])
        dm += np.array([self.km(res, [r[3][k] for r in res], uDO) for k in range(3)]) - m * self.media(res, uDO)
        up = -np.linalg.solve(g, dm)
        dK = [up[0] * r[3][0] + up[1] * r[3][1] + up[2] * r[3][2] + x for r, x in zip(res, uDO)]
        mu = self.media(res, dK)
        fkm = fsld = fdg = 0.0
        for (mult, w, V, _), D in zip(res, dK):
            A = V.conj().T @ D @ V
            A2 = np.abs(A) ** 2
            L = logmedia(w)
            p = np.exp(w)
            fkm += mult * np.sum(A2 * L)
            fsld += mult * np.sum(A2 * 2 * L**2 / (p[:, None] + p[None, :]))
            # niveles degenerados dentro del bloque
            lab = np.concatenate([[0], np.cumsum(np.diff(w) > TOL_DEG * (1 + np.abs(w[1:])))])
            mismo = lab[:, None] == lab[None, :]
            fdg += mult * np.sum(A2 * mismo * p[None, :])
        d = -u[0] * v / (2 * n)
        return dict(u=u, S=S, d=d, KM=fkm - mu**2, SLD=fsld - mu**2, diag=fdg - mu**2, up=up)


# ---------------------------------------------------------------- comprobación densa (n = 6)

def densos(n, Th):
    """Hr, Hi, Zt densos con la convención de anillo_k (bit 1 = arriba, salto S+_i S-_{i+1})."""
    D = 1 << n
    Hr = np.zeros((D, D), complex)
    Hi = np.zeros((D, D), complex)
    Zt = np.zeros((D, D), complex)
    Zs = []
    e = np.exp(1j * Th / n)
    for s in range(D):
        for i in range(n):
            j = (i + 1) % n
            bi, bj = (s >> i) & 1, (s >> j) & 1
            Zt[s, s] += 0.25 if bi == bj else -0.25
            if bi == 0 and bj == 1:  # S+_i S-_{i+1}
                t = (s | (1 << i)) & ~(1 << j)
                Hr[t, s] += 0.5 * e
                Hr[s, t] += 0.5 * np.conj(e)
                Hi[t, s] += 0.5 * 1j * e
                Hi[s, t] += np.conj(0.5 * 1j * e)
    for i in range(n):
        Zs.append(np.diag([0.5 if (s >> i) & 1 else -0.5 for s in range(D)]).astype(complex))
    return Hr, Hi, Zt, Zs


def rho_denso(n, u, Th):
    Hr, Hi, Zt, _ = densos(n, Th)
    w, V = eigh(u[0] * Hr + u[1] * Hi + u[2] * Zt)
    p = np.exp(w - logsumexp(w))
    return (V * p) @ V.conj().T


def fid(r1, r2):
    s = sqrtm(r1)
    return float(np.real(np.trace(sqrtm(s @ r2 @ s))) ** 2)


def comprobacion_densa(chk, n=6, v=0.3, Th=0.7):
    an = Anillo(n)
    f = an.fisher(v, Th)
    # 1a. SLD frente a la fidelidad de Uhlmann
    h = 2e-3
    rp = rho_denso(n, an.maxent(v, Th + h)[0], Th + h)
    rm = rho_denso(n, an.maxent(v, Th - h)[0], Th - h)
    F_fid = 8 * (1 - np.sqrt(fid(rp, rm))) / (2 * h) ** 2
    chk.check(abs(F_fid - f["SLD"]) < 1e-4 * f["SLD"], f"n = {n}, v = {v}, Theta = {Th}: F_SLD = {f['SLD']:.10f} "
              f"frente a la fidelidad {F_fid:.10f}")
    # 1b. F_KM = d - S''
    hs = 2e-2
    Sv = {k: an.fisher(v, Th + k * hs)["S"] for k in (-2, -1, 1, 2)}
    Sv[0] = f["S"]
    S2 = (-Sv[2] + 16 * Sv[1] - 30 * Sv[0] + 16 * Sv[-1] - Sv[-2]) / (12 * hs**2)
    chk.check(abs(f["d"] - S2 - f["KM"]) < 1e-6 * f["KM"], f"n = {n}: F_KM = {f['KM']:.10f} = d - S'' = {f['d'] - S2:.10f}")
    chk.check(f["diag"] <= f["SLD"] + 1e-14 and f["SLD"] <= f["KM"] + 1e-14,
              f"n = {n}: F_diag {f['diag']:.6f} <= F_SLD {f['SLD']:.6f} <= F_KM {f['KM']:.6f}")
    # 1c. el gauge uniforme minimiza F_KM entre los gauges locales
    u = f["u"]
    Hr, Hi, Zt, Zs = densos(n, Th)
    K = u[0] * Hr + u[1] * Hi + u[2] * Zt
    w, V = eigh(K)
    w = w - logsumexp(w)
    L = logmedia(w)
    up = f["up"]
    dK = up[0] * Hr + up[1] * Hi + up[2] * Zt + (u[0] * Hi - u[1] * Hr) / n
    gens = [1j * (Z @ K - K @ Z) for Z in Zs]

    def km(A, B):
        a, b = V.conj().T @ A @ V, V.conj().T @ B @ V
        return float(np.real(np.sum(a.conj() * b * L)))  # las medias de i[G,K] son nulas
    p = np.exp(w)
    mu = float(np.real(np.trace((V * p) @ V.conj().T @ dK)))
    G = np.array([[km(a, b) for b in gens] for a in gens])
    c = np.array([km(a, dK) for a in gens])
    cmin = -np.linalg.lstsq(G, c, rcond=None)[0]
    Fmin = km(dK, dK) - mu**2 + 2 * cmin @ c + cmin @ G @ cmin
    chk.check(abs(Fmin - f["KM"]) < 1e-10 and np.abs(c).max() < 1e-10,
              f"n = {n}: el gauge uniforme es estacionario (|grad| = {np.abs(c).max():.1e}) y mínimo: F_KM = {f['KM']:.10f}, "
              f"mínimo sobre gauges = {Fmin:.10f}")


def barrido(chk):
    filas = []
    for n in range(4, NMAX + 1):
        an = Anillo(n)
        for v in VS:
            for Th in THS:
                try:
                    f = an.fisher(v, Th)
                except (RuntimeError, ValueError) as e:
                    chk.info(f"n = {n}, v = {v}, Theta = {Th:.3f}: sin máxima entropía ({e})")
                    continue
                ok = f["diag"] <= f["SLD"] * (1 + 1e-9) + 1e-15 and f["SLD"] <= f["KM"] * (1 + 1e-9)
                chk.check(ok, f"n = {n:2d}, v = {v}, Theta = {Th:.4f}: n F_KM = {n * f['KM']:.8f}, n F_SLD = {n * f['SLD']:.8f}, "
                          f"n F_diag = {n * f['diag']:.3e}, n d = {n * f['d']:.8f}, n(F_KM - d) = {n * (f['KM'] - f['d']):+.3e}")
                filas.append([n, v, Th, f["u"][0], f["u"][1], f["u"][2], f["S"], f["d"], f["KM"], f["SLD"], f["diag"]])
    write_csv("fisher_holonomia.csv", ("n", "v", "Theta", "u_r", "u_i", "u_z", "S_G", "d", "F_KM", "F_SLD", "F_diag"), filas)
    return filas


if __name__ == "__main__":
    chk = Checker("fisher_holonomia")
    comprobacion_densa(chk)
    barrido(chk)
    chk.finish()

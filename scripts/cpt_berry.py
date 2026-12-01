"""Simetrías C, P, T del modelo de la celda 3 y geometría del fundamental en el plano (Theta, eps).

Modelo de la sección sec:modelo: espín 1, s in {0,1,2}, Q = s - 1 (carga entera, de tipo eléctrico),
    H(eps, Theta) = -sum P_asc + eps sum (e^{i Theta/n} S+_j S-_{j+1} + h.c.)   (gauge uniforme).
Con Q como carga: C: s -> 2 - s; P: j -> -j; T = K (conjugación compleja en la base de s).
Variante no quiral ("sim"): -sum (P_asc + P_desc), que conserva además C, P y CT.

Comprobaciones:
  1. En el sector Q = 0 (n = 6, 9): C y P cambian P_asc por P_desc; CP y T conmutan con H(Theta) y con
     H(-Theta) respectivamente; CPT lleva H(Theta) a H(-Theta); CT no es simetría del modelo quiral
     y sí del no quiral.
  2. Fundamental (sector Q = 0, momento 0, no degenerado): curvatura de Berry Omega = -2 Im <d_Th psi|d_eps psi>
     y tensor métrico g por teoría de perturbaciones (MINRES en el complemento de psi), para Theta = 0, pi/2, pi.
     Paridad: Omega(Theta) = Omega(-Theta), g_{Th eps}(Theta) = -g_{Th eps}(-Theta).
  3. Bombeo de Thouless: con Gamma = exp(-i 2pi X/n), X = sum_x x Q_x, el gauge grande, psi(Theta + 2pi) = Gamma psi(Theta).
     La fase de Berry gamma(eps) del lazo Theta: 0 -> 2pi cerrado con Gamma cumple, por Stokes,
         d gamma / d eps = -int_0^{2pi} Omega dTheta,
     y gamma/(2pi) es la polarización de Ortiz--Martin (la de Resta es su versión de un solo eslabón).
  4. Variante no quiral: Omega = 0 (CT antiunitaria fija Theta).

Uso: .venv/bin/python scripts/cpt_berry.py [NMAX]   (NMAX = 15 por defecto; n = 15 tarda unos minutos)
"""
import sys

import _common  # noqa: F401
from _common import Checker

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh, minres


def sector0(n):
    """Configuraciones de carga 0: códigos en base 3 y dígitos (n, N)."""
    codes = np.arange(3**n, dtype=np.int64)
    dig = np.empty((n, codes.size), dtype=np.int8)
    c = codes.copy()
    for i in range(n):
        dig[i] = c % 3
        c //= 3
    keep = dig.sum(0) == n
    return codes[keep], dig[:, keep].astype(np.int64)


def encode(dig):
    return (dig * (3 ** np.arange(dig.shape[0], dtype=np.int64))[:, None]).sum(0)


def operadores(n, quiral=True, alpha=0.0, mu=None):
    """Diagonal clásica, matriz de saltos S+_j S-_{j+1} (sin la fase de Theta) y datos del sector Q = 0.

    Con alpha != 0, los saltos desde el par (0,1) llevan e^{i alpha} y los desde (1,2), e^{-i alpha}:
    datos invariantes por CPT que rompen T y CP (no es un gauge: la fase depende de la configuración).
    Con mu, la diagonal es -sum (P_asc + mu P_desc) (mu = 0 es el modelo quiral, mu = 1 el no quiral)."""
    if mu is None:
        mu = 0.0 if quiral else 1.0
    codes, dig = sector0(n)
    N = codes.size
    diag = np.zeros(N)
    rows, cols, vals = [], [], []
    pw = 3 ** np.arange(n, dtype=np.int64)
    for i in range(n):
        j = (i + 1) % n
        a, b = dig[i], dig[j]
        diag -= ((b - a) % 3 == 1) + mu * ((a - b) % 3 == 1)
        m = (a < 2) & (b > 0)
        rows.append(np.searchsorted(codes, codes[m] + pw[i] - pw[j]))
        cols.append(np.nonzero(m)[0])
        fase = np.ones(m.sum(), dtype=complex)
        fase[(a[m] == 0) & (b[m] == 1)] = np.exp(1j * alpha)
        fase[(a[m] == 1) & (b[m] == 2)] = np.exp(-1j * alpha)
        vals.append(2.0 * fase)
    r, c = np.concatenate(rows), np.concatenate(cols)
    S = sp.csr_matrix((np.concatenate(vals), (r, c)), shape=(N, N))  # S+_j S-_{j+1}, amplitud 2
    return codes, dig, diag, S


def hamiltoniano(diag, S, n, eps, th):
    A = (eps * np.exp(1j * th / n)) * S
    return (A + A.getH() + sp.diags(diag)).tocsr()


def permutacion(codes, dig_nuevo):
    return np.searchsorted(codes, encode(dig_nuevo))


def base_k0(codes, dig):
    """Matriz B (N x M) de la base de momento 0: sumas normalizadas sobre órbitas de la traslación."""
    n = dig.shape[0]
    rep = codes.copy()
    d = dig.copy()
    for _ in range(n - 1):
        d = np.roll(d, 1, axis=0)
        rep = np.minimum(rep, encode(d))
    _, orb = np.unique(rep, return_inverse=True)
    M = orb.max() + 1
    tam = np.bincount(orb)
    B = sp.csr_matrix((1.0 / np.sqrt(tam[orb]), (np.arange(codes.size), orb)), shape=(codes.size, M))
    return B


class Fundamental:
    def __init__(self, n, quiral=True, alpha=0.0, mu=None):
        self.n = n
        self.codes, self.dig, self.diag, self.S = operadores(n, quiral, alpha, mu)
        self.B = base_k0(self.codes, self.dig)
        X = (self.dig - 1).T @ np.arange(n)
        self.Gamma = np.exp(-2j * np.pi * X / n)  # gauge grande (diagonal), Gamma H(Th) Gamma^+ = H(Th + 2pi)

    def H0(self, eps, th):
        H = hamiltoniano(self.diag, self.S, self.n, eps, th)
        return (self.B.T @ H @ self.B).tocsr()

    def gs(self, eps, th):
        H = self.H0(eps, th)
        if H.shape[0] < 600:
            w, v = np.linalg.eigh(H.toarray())
            return w[0], v[:, 0], H, w[1] - w[0]
        w, v = eigsh(H, k=2, which="SA", tol=1e-13)
        o = np.argsort(w)
        return w[o[0]], v[:, o[0]], H, w[o[1]] - w[o[0]]

    def geometria(self, eps, th):
        """(Omega, g_TT, g_Te, g_ee) del fundamental en (Theta, eps), por perturbaciones."""
        n = self.n
        E, u, H, gap = self.gs(eps, th)
        ph = np.exp(1j * th / n)
        Sk = (self.B.T @ self.S @ self.B).tocsr()
        dT = (1j * eps * ph / n) * Sk
        dT = dT + dT.getH()
        dE = ph * Sk
        dE = dE + dE.getH()
        op = LinearOperator(H.shape, matvec=lambda x: H @ x - E * x + u * (u.conj() @ x), dtype=complex)

        def deriv(V):
            b = V @ u
            b = b - u * (u.conj() @ b)
            x, info = minres(op, -b, rtol=1e-14, maxiter=5000)
            assert info == 0
            return x - u * (u.conj() @ x)

        xT, xE = deriv(dT), deriv(dE)
        q = lambda a, b: a.conj() @ b  # noqa: E731
        return -2 * q(xT, xE).imag, q(xT, xT).real, q(xT, xE).real, q(xE, xE).real, gap

    def fase_lazo(self, eps, M=32):
        """Fase de Berry del lazo Theta: 0 -> 2pi, cerrado con Gamma (Wilson discreto)."""
        us = [self.B @ self.gs(eps, 2 * np.pi * k / M)[1] for k in range(M)]
        us.append(self.Gamma * us[0])
        prod = 1.0 + 0j
        for a, b in zip(us[:-1], us[1:]):
            prod *= a.conj() @ b
        resta = us[0].conj() @ (self.Gamma * us[0])
        return -np.angle(prod), -np.angle(resta)


def simetrias(chk, n):
    for quiral in (True, False):
        codes, dig, diag, S = operadores(n, quiral)
        C = permutacion(codes, 2 - dig)
        P = permutacion(codes, dig[(-np.arange(n)) % n])
        CP = C[P]
        eps, th = 0.07, 0.9
        H = hamiltoniano(diag, S, n, eps, th).toarray()
        Hm = hamiltoniano(diag, S, n, eps, -th).toarray()
        conj = lambda A, p: A[np.ix_(p, p)]  # noqa: E731
        e = lambda A, B: np.abs(A - B).max()  # noqa: E731
        t = "quiral" if quiral else "no quiral"
        rompe = 1e-12 if not quiral else 1.0
        if quiral:
            chk.check(e(conj(H, C), H) > 1 and e(conj(H, C), Hm) > 1, f"n={n} {t}: C no es simetría")
            chk.check(e(conj(H, P), H) > 1 and e(conj(H, P), Hm) > 1, f"n={n} {t}: P no es simetría")
            chk.check(e(conj(H.conj(), C), H) > 1, f"n={n} {t}: CT no es simetría")
        else:
            chk.check(e(conj(H, C), Hm) < rompe and e(conj(H, P), Hm) < rompe,
                      f"n={n} {t}: C y P llevan H(Th) a H(-Th)")
            chk.check(e(conj(H.conj(), C), H) < 1e-12, f"n={n} {t}: CT conmuta con H(Th)")
        chk.check(e(conj(H, CP), H) < 1e-12, f"n={n} {t}: CP conmuta con H(Th)")
        chk.check(e(H.conj(), Hm) < 1e-12, f"n={n} {t}: T = K lleva H(Th) a H(-Th)")
        chk.check(e(conj(H.conj(), CP), Hm) < 1e-12, f"n={n} {t}: CPT lleva H(Th) a H(-Th)")


def main():
    NMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    chk = Checker("cpt_berry")
    for n in (6, 9):
        simetrias(chk, n)

    print("\n n   eps    gap_k0    Omega(0)       Omega(pi)-Omega(0)   g_TT(0)      g_Te(pi/2)  "
          "|g_Te(0)|,|g_Te(pi)|")
    filas = []
    for n in range(6, NMAX + 1, 3):
        F = Fundamental(n)
        for eps in (0.03, 0.05, 0.07):
            O0, gTT, gTe0, gee, gap = F.geometria(eps, 0.0)
            Op, _, gTep, _, _ = F.geometria(eps, np.pi)
            Oh, _, gTeh, _, _ = F.geometria(eps, np.pi / 2)
            Ohm, _, gTehm, _, _ = F.geometria(eps, -np.pi / 2)
            print(f"{n:3d}  {eps:.2f}  {gap:.4f}  {O0: .8e}  {Op - O0: .3e}          {gTT:.4e}  {gTeh: .3e}"
                  f"   {abs(gTe0):.1e}, {abs(gTep):.1e}", flush=True)
            chk.check(abs(Oh - Ohm) < 1e-10 * abs(O0) + 1e-14 and abs(gTeh + gTehm) < 1e-12,
                      f"n={n} eps={eps}: Omega par y g_Te impar en Theta (CPT)")
            chk.check(abs(gTe0) < 1e-12 and abs(gTep) < 1e-12, f"n={n} eps={eps}: g_Te = 0 en Theta = 0, pi")
            filas.append((n, eps, O0, Op - O0))
        # bombeo: d gamma/d eps frente a -int Omega
        eps, h = 0.05, 1e-4

        def dfase(M):
            gp, rp = F.fase_lazo(eps + h, M)
            gm, rm = F.fase_lazo(eps - h, M)
            return np.angle(np.exp(1j * (gp - gm))) / (2 * h), np.angle(np.exp(1j * (rp - rm))) / (2 * h)

        d16, dr = dfase(16)
        d32, _ = dfase(32)
        dg = (4 * d32 - d16) / 3  # Richardson: el lazo discreto tiene error O(1/M^2)
        ths = np.linspace(0, 2 * np.pi, 9)[:-1]
        intO = 2 * np.pi * np.mean([F.geometria(eps, t)[0] for t in ths])
        print(f"     bombeo n={n}, eps={eps}: d gamma/d eps = {dg: .8e}, -int Omega = {-intO: .8e}, "
              f"Resta (1 eslabón) = {dr: .6e}  [cociente {dr / dg:.4f}]", flush=True)
        chk.check(abs(dg + intO) < 1e-5 * abs(intO), f"n={n}: Stokes, d gamma/d eps = -int Omega")
        chk.check(abs(F.geometria(0.03, 0.0)[0] / 0.03 - 8 / 27) < 2 * 0.03**2,
                  f"n={n}: Omega media = (8/27) eps + O(eps^3)")
        chk.check(abs(F.geometria(0.03, 0.0)[1] * n / 0.03**2 - 4 / 9) < 0.03,
                  f"n={n}: g_TT = 4 eps^2/(9n) + O(eps^4)")

    # datos CPT sin T ni CP: niveles por momento pares en Theta, k y -k separados
    for n in (6, 9):
        codes, dig, diag, S = operadores(n, True, alpha=0.4)
        C = permutacion(codes, 2 - dig)
        P = permutacion(codes, dig[(-np.arange(n)) % n])
        CP = C[P]
        H = hamiltoniano(diag, S, n, 0.07, 0.9).toarray()
        Hm = hamiltoniano(diag, S, n, 0.07, -0.9).toarray()
        e = lambda A, B: np.abs(A - B).max()  # noqa: E731
        chk.check(e(H[np.ix_(CP, CP)].conj(), Hm) < 1e-12 and e(H.conj(), Hm) > 1e-2 and e(H[np.ix_(CP, CP)], H) > 1e-2,
                  f"n={n} alpha=0.4: CPT es simetría; T y CP no")
        T = permutacion(codes, np.roll(dig, 1, axis=0))
        niveles = {}
        for th in (0.0, 0.9, -0.9):
            w, v = np.linalg.eigh(hamiltoniano(diag, S, n, 0.07, th).toarray())
            for i in range(3):
                k = int(round(np.angle(v[:, i].conj() @ v[T, i]) / (2 * np.pi / 3))) % 3
                niveles[(th, k)] = w[i]
        par = max(abs(niveles[(0.9, k)] - niveles[(-0.9, k)]) for k in range(3))
        sep = abs(niveles[(0.0, 1)] - niveles[(0.0, 2)])
        chk.check(par < 1e-12 and sep > 1e-8,
                  f"n={n} alpha=0.4: E_k(Th) = E_k(-Th) (dif {par:.1e}); E_k != E_-k en Th = 0 (dif {sep:.1e})")

    for n in (6, 9):
        F = Fundamental(n, quiral=False)
        O = max(abs(F.geometria(0.07, t)[0]) for t in (0.0, 0.7, np.pi / 2))
        chk.check(O < 1e-12, f"n={n} no quiral: Omega = 0 (max {O:.1e})")
    chk.finish()


if __name__ == "__main__":
    main()

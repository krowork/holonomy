"""Curvatura de Berry en el plano (Theta, y) para clases de anillos U(1): qué simetría la anula.

Anillo Z_n, espacio local C^d, carga Q = s - (d-1)/2, término de arista h invariante por la U(1), girado en el
gauge uniforme: h(Theta) = (1 x V) h (1 x V)^+, V = exp(-i Theta Q/n). Nivel: el más bajo del sector de carga
total mínima en valor absoluto (0 en los casos usados) y momento 0, calculado denso.
Tensor geométrico por la suma sobre estados: Q_ab = sum_{m != 0} <0|d_a H|m><m|d_b H|0>/(E_m - E_0)^2,
Omega = -2 Im Q_{Theta y}.

Clases (y = una dirección aleatoria U(1)-invariante en el espacio de términos de arista):
  A. qubits, h U(1)-invariante aleatorio y complejo: PT es simetría -> Omega = 0.
  B. d = 3, h real y simétrico bajo el intercambio salvo un gradiente diagonal g(a) - g(b): PT -> Omega = 0.
  C. d = 3, h aleatorio: Omega != 0 y no es par en Theta.
  D. d = 3, h aleatorio simetrizado por theta2 = F (C x C) K (CPT): Omega != 0 y par en Theta.
  E. espín 1 bilineal-bicuadrático con flujo (real, simétrico): Omega = 0.
  F. familia -sum (P_asc + mu P_desc) + eps saltos, sector de carga 0 y momento 0 (cpt_berry.Fundamental):
     Omega/eps -> (8/27)(2/(1-mu)^2 - 1) y n g_TT/eps^2 -> (4/27)(2/(1-mu)^2 + 1).

Uso: .venv/bin/python scripts/cpt_extensiones.py   (menos de un minuto)
"""
import itertools

import _common  # noqa: F401
from _common import Checker

import numpy as np

from cpt_berry import Fundamental

RNG = np.random.default_rng(20261201)


def carga_local(d):
    return np.arange(d) - (d - 1) / 2


def bloques_u1(d):
    """Pares (a, b), (c, e) de estados de dos sitios con la misma carga: base de los términos U(1)-invariantes."""
    est = list(itertools.product(range(d), repeat=2))
    out = []
    for (a, b), (c, e) in itertools.product(est, est):
        if a + b == c + e:
            out.append((a * d + b, c * d + e))
    return out


def h_aleatorio(d, real=False):
    h = np.zeros((d * d, d * d), dtype=complex)
    for i, j in bloques_u1(d):
        if i <= j:
            z = RNG.normal() + (0 if real or i == j else 1j * RNG.normal())
            h[i, j] += z
            if i != j:
                h[j, i] += np.conj(z)
    return h


def intercambio(d):
    F = np.zeros((d * d, d * d))
    for a, b in itertools.product(range(d), repeat=2):
        F[b * d + a, a * d + b] = 1
    return F


def cpt2(h, d):
    """theta2 h theta2^-1 con theta2 = F (C x C) K, C: s -> d-1-s."""
    C = np.eye(d)[::-1]
    U = intercambio(d) @ np.kron(C, C)
    return U @ h.conj() @ U.T


class Anillo:
    def __init__(self, n, d):
        self.n, self.d = n, d
        q = carga_local(d)
        confs = np.array(list(itertools.product(range(d), repeat=n)))  # sitio 0 es el primer dígito
        tot = q[confs].sum(1)
        self.sel = np.flatnonzero(np.abs(tot - tot[np.argmin(np.abs(tot))]) < 1e-9)
        self.confs = confs
        # base de momento 0 en el sector
        pw = d ** np.arange(n)[::-1]
        codigo = confs @ pw
        idx = {c: i for i, c in enumerate(self.sel)}
        orbitas = {}
        for c in self.sel:
            rot = min(int(np.roll(confs[c], s) @ pw) for s in range(n))
            orbitas.setdefault(rot, set()).add(int(codigo[c]))
        B = np.zeros((self.sel.size, len(orbitas)))
        for o, miembros in enumerate(orbitas.values()):
            for c in miembros:
                B[idx[c], o] = 1 / np.sqrt(len(miembros))
        self.B = B
        self.Q = q[confs[self.sel]]  # (N, n)

    def H(self, h, th):
        n, d = self.n, self.d
        V = np.diag(np.exp(-1j * th / n * carga_local(d)))
        hg = np.kron(np.eye(d), V) @ h @ np.kron(np.eye(d), V).conj().T
        N = self.sel.size
        c = self.confs[self.sel]
        pos = {tuple(x): i for i, x in enumerate(c)}
        Hm = np.zeros((N, N), dtype=complex)
        for j in range(n):
            k = (j + 1) % n
            par = c[:, j] * d + c[:, k]
            for col in range(d * d):
                amp = hg[col, par]  # <col|h|par>
                nz = np.flatnonzero(np.abs(amp) > 0)
                for i in nz:
                    x = c[i].copy()
                    x[j], x[k] = divmod(col, d)
                    Hm[pos[tuple(x)], i] += amp[i]
        return self.B.T @ Hm @ self.B

    def omega(self, h, dh, th, paso=1e-5):
        H = self.H(h, th)
        w, v = np.linalg.eigh(H)
        assert w[1] - w[0] > 1e-6, "nivel degenerado"
        dT = (self.H(h, th + paso) - self.H(h, th - paso)) / (2 * paso)
        dY = self.H(h + dh, th) - H  # H es lineal en h
        u = v[:, 0]
        a = (v[:, 1:].conj().T @ dT @ u) / (w[1:] - w[0])
        b = (v[:, 1:].conj().T @ dY @ u) / (w[1:] - w[0])
        return -2 * (a.conj() @ b).imag


def main():
    chk = Checker("cpt_extensiones")
    ths = (0.4, 1.3, 2.5)

    def barrido(n, d, h, dh):
        return [(R.omega(h, dh, t), R.omega(h, dh, -t)) for R in [Anillo(n, d)] for t in ths]

    # A. qubits
    for n in (8, 10):
        for rep in range(3):
            h, dh = h_aleatorio(2), h_aleatorio(2)
            vals = barrido(n, 2, h, dh)
            m = max(max(abs(a), abs(b)) for a, b in vals)
            chk.check(m < 1e-9, f"A qubits n={n} (h complejo aleatorio {rep}): Omega = 0 (max {m:.1e})")

    # B. d = 3, real, simétrico salvo gradiente
    F3 = intercambio(3)
    for rep in range(2):
        def hB():
            h = h_aleatorio(3, real=True)
            h = (h + F3 @ h @ F3) / 2
            g = RNG.normal(size=3)
            return h + np.diag([g[a] - g[b] for a in range(3) for b in range(3)])
        h, dh = hB(), hB()
        vals = barrido(6, 3, h, dh)
        m = max(max(abs(a), abs(b)) for a, b in vals)
        chk.check(m < 1e-9, f"B d=3 n=6 real y simétrico salvo gradiente ({rep}): Omega = 0 (max {m:.1e})")

    # C. d = 3 genérico; D. d = 3 invariante por CPT
    for rep in range(2):
        h, dh = h_aleatorio(3), h_aleatorio(3)
        vals = barrido(6, 3, h, dh)
        m = min(abs(a) for a, _ in vals)
        imp = max(abs(a - b) for a, b in vals)
        print(f"   C rep {rep}: Omega(Th), Omega(-Th) = " + ", ".join(f"({a:.3e}, {b:.3e})" for a, b in vals))
        chk.check(m > 1e-6 and imp > 1e-6, f"C d=3 n=6 genérico ({rep}): Omega != 0 y no par en Theta")
        hD, dhD = (h + cpt2(h, 3)) / 2, (dh + cpt2(dh, 3)) / 2
        vals = barrido(6, 3, hD, dhD)
        m = min(abs(a) for a, _ in vals)
        par = max(abs(a - b) for a, b in vals)
        print(f"   D rep {rep}: Omega(Th), Omega(-Th) = " + ", ".join(f"({a:.3e}, {b:.3e})" for a, b in vals))
        chk.check(m > 1e-6 and par < 1e-9 * max(1, m),
                  f"D d=3 n=6 invariante por CPT ({rep}): Omega != 0 y par en Theta (dif {par:.1e})")

    # E. bilineal-bicuadrático (espín 1) con flujo, y = el ángulo
    Sp = np.diag([np.sqrt(2), np.sqrt(2)], -1)  # S+ en la base s = 0,1,2 (Q = s - 1): |s> -> |s+1>
    Sz = np.diag([-1.0, 0, 1])
    SS = np.kron(Sz, Sz) + 0.5 * (np.kron(Sp, Sp.T) + np.kron(Sp.T, Sp))
    for beta in (1 / 3, -0.4):
        h = SS + beta * SS @ SS
        vals = barrido(6, 3, h, SS @ SS)
        m = max(max(abs(a), abs(b)) for a, b in vals)
        chk.check(m < 1e-9, f"E bilineal-bicuadrático beta={beta:.3f} n=6: Omega = 0 (max {m:.1e})")

    # F. la familia mu
    print("\n  n    mu      Omega/eps    (8/27)(2/(1-mu)^2-1)   n g/eps^2   (4/27)(2/(1-mu)^2+1)")
    eps = 0.004
    for n in (6, 9):
        for mu in (-0.5, 1 - np.sqrt(2), 0.25, 0.5):
            Fm = Fundamental(n, mu=mu)
            O, gTT, *_ = Fm.geometria(eps, 0.7)
            r = 2 / (1 - mu) ** 2
            pO, pg = 8 / 27 * (r - 1), 4 / 27 * (r + 1)
            print(f"  {n}  {mu: .4f}  {O / eps: .6e}  {pO: .6e}          {n * gTT / eps**2:.6f}    {pg:.6f}")
            chk.check(abs(O / eps - pO) < 5e-3 * max(1, abs(pO)) and abs(n * gTT / eps**2 - pg) < 5e-3 * pg,
                      f"F n={n} mu={mu:.4f}: Omega y g al primer orden")
    chk.finish()


if __name__ == "__main__":
    main()

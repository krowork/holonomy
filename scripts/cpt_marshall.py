"""Signo de la dependencia en Theta por el argumento de Marshall (Proposición prop:marshall de cpt_holonomia.tex).

Si todos los elementos fuera de la diagonal de h que mueven carga son saltos de una unidad con la misma amplitud t
(la del salto que lleva la carga del sitio j+1 al j), el punto de Marshall es Theta_0 = n (pi - arg t), y
    tr exp(-beta H(Theta)) <= tr exp(-beta H(Theta_0)),   E_0(Theta) >= E_0(Theta_0).

Comprobaciones:
  1. Modelo quiral de espín 1, -sum(P_asc + mu P_desc) + eps sum(e^{i Theta/n} S+ S- + h.c.), t = 2 eps:
     Theta_0 = n pi con eps > 0 y 0 con eps < 0. n = 6 (E_0 y Z, denso) y n = 9 (E_0, Lanczos).
  2. Qubits con h U(1)-invariante aleatorio y complejo: Theta_0 = n (pi - arg t), n = 7, 8 (denso).

Uso: .venv/bin/python scripts/cpt_marshall.py   (unos dos minutos)
"""
import itertools

import _common  # noqa: F401
from _common import Checker

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.linalg import eigvalsh

RNG = np.random.default_rng(20261201)
THS = np.linspace(0, 2 * np.pi, 25)


def anillo(n, d, diag, salto, Th):
    """H = sum_j diag(s_j, s_{j+1}) + (salto(s_j, s_{j+1}) e^{i Th/n} |s_j+1, s_{j+1}-1><s_j, s_{j+1}| + h.c.).

    salto(a, b) es la amplitud del salto que sube el sitio j (de a a a+1) y baja el j+1 (de b a b-1), es decir,
    que lleva una unidad de carga del sitio j+1 al j.
    """
    confs = list(itertools.product(range(d), repeat=n))
    idx = {c: i for i, c in enumerate(confs)}
    rows, cols, vals = [], [], []
    ph = np.exp(1j * Th / n)
    for c in confs:
        i = idx[c]
        e = 0.0
        for j in range(n):
            a, b = c[j], c[(j + 1) % n]
            e += diag(a, b)
            if a < d - 1 and b > 0:
                amp = salto(a, b)
                if amp != 0:
                    dd = list(c)
                    dd[j] += 1
                    dd[(j + 1) % n] -= 1
                    k = idx[tuple(dd)]
                    rows += [k, i]
                    cols += [i, k]
                    vals += [amp * ph, np.conj(amp * ph)]
        rows.append(i)
        cols.append(i)
        vals.append(e)
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(confs),) * 2)


def quiral(mu, eps):
    def diag(a, b):
        if b == (a + 1) % 3:
            return -1.0
        if a == (b + 1) % 3:
            return -mu
        return 0.0
    return diag, (lambda a, b: 2 * eps)


def e0(H):
    if H.shape[0] <= 1000:
        return eigvalsh(H.toarray())[0]
    return sla.eigsh(H, k=1, which="SA", tol=1e-13)[0][0]


def lnZ(H, beta=1.0):
    w = eigvalsh(H.toarray())
    return -beta * w[0] + np.log(np.sum(np.exp(-beta * (w - w[0]))))


def comprueba(ck, etiqueta, n, d, diag, salto, Th0, con_Z):
    E0 = e0(anillo(n, d, diag, salto, Th0))
    Es = np.array([e0(anillo(n, d, diag, salto, t)) for t in THS])
    ck.check(Es.min() - E0 >= -1e-11, f"{etiqueta}: min_Theta E_0 - E_0(Theta_0) = {Es.min() - E0:+.2e} "
             f"(rango {Es.max() - Es.min():.2e})")
    if con_Z:
        Z0 = lnZ(anillo(n, d, diag, salto, Th0))
        Zs = np.array([lnZ(anillo(n, d, diag, salto, t)) for t in THS])
        ck.check(Zs.max() - Z0 <= 1e-11, f"{etiqueta}: max_Theta ln Z - ln Z(Theta_0) = {Zs.max() - Z0:+.2e}")


def main():
    ck = Checker("cpt_marshall")
    for n in (6, 9):
        for eps, mu in ((0.05, 0.0), (0.3, 0.0), (1.0, 0.5), (0.3, -1.0), (-0.3, 0.0)):
            diag, salto = quiral(mu, eps)
            Th0 = n * np.pi if eps > 0 else 0.0
            comprueba(ck, f"quiral n={n} eps={eps} mu={mu}, Theta_0={Th0 % (2 * np.pi):.3f}", n, 3, diag, salto,
                      Th0, con_Z=(n == 6))
    for n in (7, 8):
        for _ in range(3):
            a = RNG.normal(size=4)
            t = complex(RNG.normal(), RNG.normal())
            diag = (lambda a_: (lambda x, y: a_[2 * x + y]))(a)
            salto = (lambda t_: (lambda x, y: t_))(t)
            Th0 = n * (np.pi - np.angle(t))
            comprueba(ck, f"qubits n={n} arg t={np.angle(t):+.3f}, Theta_0={Th0 % (2 * np.pi):.3f}", n, 2, diag,
                      salto, Th0, con_Z=True)
    ck.finish()


if __name__ == "__main__":
    main()

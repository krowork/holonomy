"""Relojes de observadores en el anillo: las cifras numéricas de tiempo_flecha.tex que no salen de otros guiones.

Partes (--parte):
  rindler   Anillo de 12 sin flujo, mitad A1 = {0..5}, estados T=0 (fundamental de H = sum sigma.sigma) y máxima
            entropía a 0,99 vmax: lapso L^A(e) frente al perfil de Bisognano-Wichmann zeta(x) (eq. bw), y R^2 del ajuste
            por el origen de las llegadas t_A(j->k) (umbral eta=1, 30 pares ordenados) a la distancia d y al tiempo óptico
            tau = sum 1/L, para K_A1 y para el control plano Lbar sum sigma.sigma. Orden de llegadas con fuente en 3 para
            A1 y A2 = A1 + 1.
  termico   Anillo de 10 sin flujo, mitad de 5: lapso frente al perfil térmico zeta_b (eq. bwtermico), v/vmax = 0,25..0,99.
  asimetria Anillo de 10 con Theta = pi/2, v = 0,9 y 0,97 vmax(0), arco {0..4}: max |t(j->k) - t(k->j)| con eta=1.
  paridad   Anillo de 10, v = 0,9 vmax(0), Theta = 0 y pi/2: S(A1)(s) con rho(s) = U_s rho_G U_s^+, U_s = e^{-i K_A2 s},
            A1 = {0..4}, A2 = {2..6}: paridad en s y mínimo en s = 0.
  distancia Anillos de 6, 8 y 10 a 0,5 vmax(0), Theta = 0 y pi/2: d_mod(0,j) = primer r con [ad_K^r Z_0, Z_j] != 0
            frente a la distancia de grafo, y (b0, b1) del complejo de clique de {d_mod <= r}.

Escribe data/relojes_observadores_<parte>_n<n>.csv en formato largo (caso, magnitud, valor).

Uso: python scripts/relojes_observadores.py --n 12 --parte rindler     (las demás con --n 10; distancia, cualquier --n)
"""
import sys
import importlib.util
import itertools
from pathlib import Path
import csv
import numpy as np

FILAS = []


def reg(caso, magnitud, valor):
    FILAS.append((caso, magnitud, f"{float(valor):.10g}"))


parte = sys.argv[sys.argv.index("--parte") + 1]
spec = importlib.util.spec_from_file_location("mp", Path(__file__).with_name("markov_pegado.py"))
mp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mp)
n = mp.n
E0 = min(np.linalg.eigvalsh(-(a + c)).min() for a, b, c in mp.BLK)
vmax0 = -E0 / (3 * n)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Zp = np.diag([1.0, -1.0]).astype(complex)
SP = (np.array([[0, 1], [0, 0]], complex))  # sigma^+ = (X + iY)/2


def lop(d, m):
    """Operador local en m qubits, qubit k = bit k (convención de mp.ptrace con keep ordenado)."""
    M = np.array([[1]], complex)
    for k in range(m - 1, -1, -1):
        M = np.kron(M, d.get(k, np.eye(2)))
    return M


def KA_de(rho, reg):
    r = mp.ptrace(rho, reg)
    p, U = np.linalg.eigh((r + r.conj().T) / 2)
    K = (U * (-np.log(p))) @ U.conj().T
    return K - np.trace(K).real / len(K) * np.eye(len(K))


def lapsos(K, m):
    L, nn = [], 0.0
    for e in range(m - 1):
        jz = np.trace(lop({e: Zp, e + 1: Zp}, m) @ K).real / 2**m
        jxy = abs(np.trace(lop({e: SP, e + 1: SP.conj().T}, m) @ K)) * 2 / 2**m
        L.append((2 * jxy + jz) / 3)
        for P, Q in itertools.product((X, Y, Zp), repeat=2):
            nn += (np.trace(lop({e: P, e + 1: Q}, m) @ K).real / 2**m) ** 2
    tot = np.trace(K @ K).real / 2**m
    return np.array(L), nn / tot


class Flujo:
    def __init__(self, K, m):
        self.e, V = np.linalg.eigh(K)
        self.m = m
        self.Zs = [V.conj().T @ lop({j: Zp}, m) @ V for j in range(m)]

    def N(self, j, k, s):
        ph = np.exp(-1j * self.e * s)
        Zt = (ph[:, None] * self.Zs[j]) * ph.conj()[None, :]
        C = Zt @ self.Zs[k] - self.Zs[k] @ Zt
        return np.vdot(C, C).real / 2**self.m

    def llegada(self, j, k, eta=1.0, ds=5e-3, smax=20.0):
        s = 0.0
        while s < smax:
            if self.N(j, k, s + ds) > eta:
                lo, hi = s, s + ds
                for _ in range(50):
                    mid = (lo + hi) / 2
                    lo, hi = (lo, mid) if self.N(j, k, mid) > eta else (mid, hi)
                return (lo + hi) / 2
            s += ds
        return np.nan


def R2(t, x):
    a = (t @ x) / (x @ x)
    return 1 - ((t - a * x) ** 2).sum() / ((t - t.mean()) ** 2).sum()


def estado(f, Th):
    x, res = mp.maxent(f * vmax0, Th)
    rho, _ = mp.rho_global(x)
    return rho, x


def fundamental():
    Hs = sum(mp.pauli({i: P, (i + 1) % n: P}) for i in range(n) for P in (mp.X, mp.Y, mp.Zm))
    w, V = np.linalg.eigh(Hs.toarray().real)
    g = V[:, 0]
    return np.outer(g, g.conj())


print(f"n={n} vmax(0)={vmax0:.6f} parte={parte}", flush=True)
if parte == "rindler":
    w = n // 2
    A1 = list(range(w))
    zeta = np.array([n / np.pi * np.sin(np.pi * x / n) * np.sin(np.pi * (w - x) / n) / np.sin(np.pi * w / n) for x in range(1, w)])
    for nombre, rho in (("T=0", fundamental()), ("0,99 vmax", estado(0.99, 0.0)[0])):
        K1 = KA_de(rho, A1)
        L, nn = lapsos(K1, w)
        for e, (l, z) in enumerate(zip(L, zeta), 1):
            reg(nombre, f"lapso_e{e}", l); reg(nombre, f"zeta_e{e}", z)
        reg(nombre, "NN", nn)
        print(f"{nombre}: lapsos {np.round(L, 3)}  NN={nn:.4f}  BW zeta={np.round(zeta, 3)}  desv. rel.={np.round(L/zeta-1, 3)}")
        Lb = L.mean()
        Kp = Lb * sum(lop({e: P, e + 1: P}, w) for e in range(w - 1) for P in (X, Y, Zp))
        for etiq, K in (("K_A1", K1), ("plano", Kp)):
            fl = Flujo(K, w)
            t, d, tau = [], [], []
            for j, k in itertools.permutations(range(w), 2):
                t.append(fl.llegada(j, k)); d.append(abs(j - k))
                a, b = sorted((j, k)); tau.append(sum(1 / L[e] for e in range(a, b)))
            t, d, tau = map(np.array, (t, d, tau))
            reg(nombre, f"R2_d_{etiq}", R2(t, d)); reg(nombre, f"R2_tau_{etiq}", R2(t, tau))
            print(f"   {etiq}: R2 frente a d = {R2(t, d):.3f}, frente a tau = {R2(t, tau):.3f}  ({len(t)} pares)")
        K2 = KA_de(rho, [q + 1 for q in A1])
        f1, f2 = Flujo(K1, w), Flujo(K2, w)
        # sitio 3 del anillo: local 3 en A1 y local 2 en A2; sitios 2 y 4: locales 2,4 en A1 y 1,3 en A2
        for mag, (fl, j, k) in {"A1_3a2": (f1, 3, 2), "A1_3a4": (f1, 3, 4), "A2_3a2": (f2, 2, 1), "A2_3a4": (f2, 2, 3)}.items():
            reg(nombre, f"llegada_{mag}", fl.llegada(j, k))
        print(f"   fuente en 3: A1 llega a 2 en {f1.llegada(3, 2):.4f} y a 4 en {f1.llegada(3, 4):.4f};"
              f" A2 llega a 2 en {f2.llegada(2, 1):.4f} y a 4 en {f2.llegada(2, 3):.4f}", flush=True)

elif parte == "termico":
    w = n // 2
    for f in (0.25, 0.5, 0.75, 0.9, 0.99):
        rho, x = estado(f, 0.0)
        b = abs(x[0])
        L, nn = lapsos(KA_de(rho, list(range(w))), w)
        zb = np.array([2 * b * np.sinh(x_ / (2 * b)) * np.sinh((w - x_) / (2 * b)) / np.sinh(w / (2 * b)) for x_ in range(1, w)])
        reg(f"f={f}", "b", b); reg(f"f={f}", "desv_max", np.abs(L / zb - 1).max())
        print(f"f={f}: b={b:.4f} lapsos {np.round(L, 4)} zeta_b {np.round(zb, 4)}  max desv. rel. {np.abs(L/zb-1).max():.4f}", flush=True)

elif parte == "asimetria":
    w = n // 2
    for f in (0.9, 0.97):
        rho, x = estado(f, np.pi / 2)
        fl = Flujo(KA_de(rho, list(range(w))), w)
        asim = max(abs(fl.llegada(j, k) - fl.llegada(k, j)) for j, k in itertools.combinations(range(w), 2))
        reg(f"Theta=pi/2 f={f}", "asimetria_max", asim)
        print(f"Theta=pi/2 f={f}: max |t(j->k)-t(k->j)| = {asim:.2e}", flush=True)

elif parte == "paridad":
    A1, A2 = list(range(5)), list(range(2, 7))
    ss = np.linspace(-2, 2, 41)
    for Th in (0.0, np.pi / 2):
        rho, x = estado(0.9, Th)
        r2 = mp.ptrace(rho, A2)
        p, U = np.linalg.eigh((r2 + r2.conj().T) / 2)
        SA = []
        for s in ss:
            u = mp.embed((U * np.exp(1j * s * np.log(p))) @ U.conj().T, A2, n)
            SA.append(mp.S(mp.ptrace(u @ rho @ u.conj().T, A1)))
        SA = np.array(SA)
        c = f"Theta={Th:.2f}"
        reg(c, "impar_max", np.abs(SA - SA[::-1]).max()); reg(c, "s_min", ss[SA.argmin()]); reg(c, "S2_menos_S0", SA[-1] - SA[20])
        print(f"Theta={Th:.2f}: max|S(s)-S(-s)| = {np.abs(SA - SA[::-1]).max():.1e};  S(0) = {SA[20]:.6f},"
              f" min_s S(s) - S(0) = {SA.min() - SA[20]:.1e} (en s = {ss[SA.argmin()]:+.2f}); S(+-2)-S(0) = {SA[-1]-SA[20]:.4f}", flush=True)

elif parte == "distancia":
    for Th in (0.0, np.pi / 2):
        rho, x = estado(0.5, Th)
        p, U = np.linalg.eigh((rho + rho.conj().T) / 2)
        K = (U * (-np.log(p))) @ U.conj().T
        Z = [mp.pauli({j: mp.Zm}).toarray() for j in range(n)]
        O, dm = Z[0].copy(), [None] * n
        dm[0] = 0
        for r in range(1, n // 2 + 1):
            O = K @ O - O @ K
            nO = np.linalg.norm(O)
            for j in range(1, n):
                if dm[j] is None and np.linalg.norm(Z[j] @ O - O @ Z[j]) > 1e-9 * nO:
                    dm[j] = r
        dg = [min(j, n - j) for j in range(n)]
        betti = []
        for rr in range(1, n // 2 + 1):
            # complejo de clique de {d_mod <= rr} (por traslación, d_mod(i,j) = dm[|i-j| mod n]); b1 = dim C1 - rk d1 - rk d2
            E = [(i, j) for i, j in itertools.combinations(range(n), 2) if dm[(j - i) % n] <= rr]
            Es = set(E)
            T = [t for t in itertools.combinations(range(n), 3) if all(e in Es for e in itertools.combinations(t, 2))]
            d1 = np.zeros((n, len(E)))
            for c, (i, j) in enumerate(E):
                d1[i, c], d1[j, c] = -1, 1
            idx = {e: c for c, e in enumerate(E)}
            d2 = np.zeros((len(E), len(T)))
            for c, (a, b, cc) in enumerate(T):
                d2[idx[(b, cc)], c], d2[idx[(a, cc)], c], d2[idx[(a, b)], c] = 1, -1, 1
            r1 = np.linalg.matrix_rank(d1) if E else 0
            r2 = np.linalg.matrix_rank(d2) if T else 0
            betti.append((int(n - r1), int(len(E) - r1 - r2)))
        c = f"Theta={Th:.2f}"
        reg(c, "dmod_igual_d", dm == dg)
        for rr, (b0, b1) in enumerate(betti, 1):
            reg(c, f"b1_r{rr}", b1); reg(c, f"b0_r{rr}", b0)
        print(f"Theta={Th:.2f}: d_mod(0,j) = {dm}  distancia de grafo = {dg}  iguales: {dm == dg};"
              f"  (b0,b1) por r = {betti}", flush=True)

with open(Path(__file__).resolve().parent.parent / "data" / f"relojes_observadores_{parte}_n{n}.csv", "w", newline="") as fh:
    w_ = csv.writer(fh)
    w_.writerow(("caso", "magnitud", "valor"))
    w_.writerows(FILAS)

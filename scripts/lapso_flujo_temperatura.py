"""Lapso de una mitad del anillo con flujo: holonomía frente a cambio de temperatura.

Para la mitad A = {0..n/2-1} del anillo de n sitios (máxima entropía U(1) isótropa, como en markov_pegado.py),
calcula el lapso isótropo L^A(e) = (2 J^A_xy(e) + J^A_z(e))/3 de regiones_holonomia.tex (eq:lapso) en tres estados:
    x0: máxima entropía sin flujo a v;
    xm: máxima entropía con flujo Theta a v (los mismos datos);
    xT: x0 reescalado para tener el lapso isótropo global de xm (sin flujo, a la temperatura de xm).
Imprime, por arista, L(xm)/L(x0) - 1 (el cambio con flujo que da la sección "El lapso con flujo"),
L(xT)/L(x0) - 1 (el que da el puro cambio de temperatura) y L(xm)/L(xT) - 1 (lo que queda).

Escribe data/lapso_flujo_temperatura_n<n>.csv (n, f, Theta, lapso_g, tipo, arista, valor).

Uso: python scripts/lapso_flujo_temperatura.py --n 10
"""
import sys
import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("mp", Path(__file__).with_name("markov_pegado.py"))
mp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mp)
n = mp.n
E0 = min(np.linalg.eigvalsh(-(a + c)).min() for a, b, c in mp.BLK)
vmax0 = -E0 / (3 * n)
k = n // 2

X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)
SP = (X + 1j * Y) / 2


def op(d, nq):
    out = np.eye(1, dtype=complex)
    for q in range(nq - 1, -1, -1):
        out = np.kron(out, d.get(q, np.eye(2)))
    return out


SPM = [op({i: SP, i + 1: SP.conj().T}, k) for i in range(k - 1)]
ZZ = [op({i: Z, i + 1: Z}, k) for i in range(k - 1)]
lapso_g = lambda x: (2 * np.hypot(x[0], x[1]) + abs(x[2])) / 3


def lapsos(x):
    rho, _ = mp.rho_global(x)
    rA = mp.ptrace(rho, list(range(k)))
    del rho
    K = -mp.logm_h(rA)[0]
    jxy = np.array([abs(2.0**(1 - k) * np.trace(SPM[i] @ K)) for i in range(k - 1)])
    jz = np.array([(2.0**(-k) * np.trace(ZZ[i] @ K)).real for i in range(k - 1)])
    return (2 * jxy + jz) / 3


print(f"n={n} vmax(0)={vmax0:.6f} mitad de {k} sitios; columnas por arista e=1..{k-1}", flush=True)
import csv
from pathlib import Path
FILAS = []
x0 = None
for f in (0.25, 0.5, 0.75, 0.9, 0.97):
    x0, r0 = mp.maxent(f * vmax0, 0.0, x0)
    L0 = lapsos(x0)
    xm = x0.copy()
    for Th in (np.pi / 2, np.pi):
        xm, rm = mp.maxent(f * vmax0, Th, xm)
        if rm > 1e-6:
            print(f"f={f} Th={Th:.3f}: no factible (residuo {rm:.1e})", flush=True)
            continue
        xT = x0 * lapso_g(xm) / lapso_g(x0)
        Lm, LT = lapsos(xm), lapsos(xT)
        fm = lambda a: " ".join(f"{t:+.5f}" for t in a)
        for tipo, r_ in (("flujo", Lm / L0 - 1), ("temp", LT / L0 - 1), ("resto", Lm / LT - 1)):
            FILAS += [(n, f, f"{Th:.3f}", f"{lapso_g(xm)/lapso_g(x0):.5f}", tipo, e + 1, f"{t:+.5f}") for e, t in enumerate(r_)]
        print(f"f={f} Th={Th:.3f} lapso_g xm/x0={lapso_g(xm)/lapso_g(x0):.5f}\n"
              f"   flujo  L(xm)/L(x0)-1: {fm(Lm/L0-1)}  max {np.abs(Lm/L0-1).max():.4f}\n"
              f"   temp   L(xT)/L(x0)-1: {fm(LT/L0-1)}  max {np.abs(LT/L0-1).max():.4f}\n"
              f"   resto  L(xm)/L(xT)-1: {fm(Lm/LT-1)}  max {np.abs(Lm/LT-1).max():.4f}", flush=True)

with open(Path(__file__).resolve().parent.parent / "data" / f"lapso_flujo_temperatura_n{n}.csv", "w", newline="") as fh:
    w_ = csv.writer(fh)
    w_.writerow(("n", "f", "Theta", "lapso_g", "tipo", "arista", "valor"))
    w_.writerows(FILAS)

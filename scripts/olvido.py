"""Flecha por olvido: reloj modular de un observador + reinferencia de máxima entropía con las vistas de arista.

Anillo de n qubits, estado inicial rho_0 = rho_G(v, Theta) (máxima entropía U(1) isótropa, como en markov_pegado.py).
Paso k:
    rho'      = U rho_k U^+,  U = rho_A^{i tau} = e^{-i K_A tau}  en la región A del reloj (identidad fuera);
    rho_{k+1} = máxima entropía con las vistas de arista de rho': todas las medias U(1)-invariantes de dos sitios,
                <A_e>, <B_e>, <C_e> en cada arista y <Z_j> en cada sitio (4n datos).
S(rho_{k+1}) - S(rho_k) = S(rho' || rho_{k+1}) >= 0 (Jaynes): la información que no está en las vistas, olvidada en el paso.
Relojes: K_A2 con A2 = {2..6} (ajeno a A1 = {0..4}), K_A1 (propio) y K (global, control: rho_G es estacionario).
Por la invariancia de rho_G y K_A por T = (iY)^n K, tau y -tau deben dar las mismas entropías.

Escribe data/olvido_n<n>[_largo].csv (archivo, f, Theta, reloj, tau, magnitud, k, valor).

Uso: python scripts/olvido.py --n 10 [largo]   (largo: 60 pasos a 0,9 vmax, Theta = 0, pi/2, pi)
"""
import sys
import importlib.util
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

spec = importlib.util.spec_from_file_location("mp", Path(__file__).with_name("markov_pegado.py"))
mp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mp)
n, X, Y, Zm, pauli, SECT = mp.n, mp.X, mp.Y, mp.Zm, mp.pauli, mp.SECT
E0 = min(np.linalg.eigvalsh(-(a + c)).min() for a, b, c in mp.BLK)
vmax0 = -E0 / (3 * n)

ops = []
for i in range(n):
    j = (i + 1) % n
    ops.append(-(pauli({i: X, j: X}) + pauli({i: Y, j: Y})))
    ops.append(pauli({i: X, j: Y}) - pauli({i: Y, j: X}))
    ops.append(-pauli({i: Zm, j: Zm}))
for i in range(n):
    ops.append(pauli({i: Zm}))
NP = len(ops)
OBL = [[O[np.ix_(ix, ix)].toarray() for O in ops] for ix in SECT]  # bloques por sector de S^z


def a_bloques(rho):
    return [rho[np.ix_(ix, ix)] for ix in SECT]


def a_pleno(bl):
    rho = np.zeros((2**n, 2**n), complex)
    for ix, b in zip(SECT, bl):
        rho[np.ix_(ix, ix)] = b
    return rho


def medias(bl):
    return np.array([sum(np.sum(b.T * o[k]).real for b, o in zip(bl, OBL)) for k in range(NP)])


def gibbs(lam):
    esp = []
    for o in OBL:
        h = sum(l * ok for l, ok in zip(lam, o))
        esp.append(np.linalg.eigh((h + h.conj().T) / 2))
    emax = max(e.max() for e, _ in esp)
    Zs = sum(np.exp(e - emax).sum() for e, _ in esp)
    bl, S = [], 0.0
    for e, V in esp:
        p = np.exp(e - emax) / Zs
        bl.append((V * p) @ V.conj().T)
        S -= (p[p > 0] * np.log(p[p > 0])).sum()
    return bl, np.log(Zs) + emax, S


def maxent(m, lam0):
    def f(lam):
        bl, lnZ, _ = gibbs(lam)
        return lnZ - lam @ m, medias(bl) - m
    r = minimize(f, lam0, jac=True, method="BFGS", options=dict(gtol=1e-11, maxiter=5000))
    bl, _, S = gibbs(r.x)
    return r.x, bl, S, np.abs(medias(bl) - m).max()


def S_bl(bl):
    return sum(-(p[p > 1e-15] * np.log(p[p > 1e-15])).sum() for p in (np.linalg.eigvalsh((b + b.conj().T) / 2) for b in bl))


def cmi3(rho):
    """Suma sobre j de I(j-1 : j+1 | j) del estado pleno."""
    tot = 0.0
    for j in range(n):
        a, b, c = (j - 1) % n, j, (j + 1) % n
        tot += (mp.S(mp.ptrace(rho, [a, b])) + mp.S(mp.ptrace(rho, [b, c])) - mp.S(mp.ptrace(rho, [b]))
                - mp.S(mp.ptrace(rho, [a, b, c])))
    return tot


A1, A2 = list(range(0, 5)), list(range(2, 7))
LARGO = "largo" in sys.argv
PASOS, TAU = (60, 1.0) if LARGO else (12, 1.0)
FS = (0.9,) if LARGO else (0.5, 0.9)
THS = (0.0, np.pi / 2, np.pi) if LARGO else (0.0, np.pi / 2)
SIGNOS = (+1,) if LARGO else (+1, -1)
import csv
_CSV = Path(__file__).resolve().parent.parent / "data" / f"olvido_n{n}{'_largo' if LARGO else ''}.csv"
FILAS = []
print(f"n={n} vmax(0)={vmax0:.6f}  {PASOS} pasos de tau={TAU}; S máxima n ln 2 = {n*np.log(2):.4f}", flush=True)
for f in FS:
    for Th in THS:
        x, res = mp.maxent(f * vmax0, Th)
        if res > 1e-6:
            print(f"f={f} Th={Th:.2f}: no factible (residuo {res:.1e})", flush=True); continue
        rho0, SG = mp.rho_global(x)
        SA10 = mp.S(mp.ptrace(rho0, A1))
        lam0 = np.concatenate([np.tile(x, n), np.zeros(n)])
        relojes = {}
        for nombre, reg in (("ajeno K_A2", A2), ("propio K_A1", A1)):
            r = mp.ptrace(rho0, reg)
            p, U = np.linalg.eigh((r + r.conj().T) / 2)
            relojes[nombre] = (reg, p, U)
        for nombre, (reg, p, U) in relojes.items():
            for sg in SIGNOS:
                u = mp.embed((U * np.exp(1j * sg * TAU * np.log(p))) @ U.conj().T, reg, n)
                bl, lam, Ss, saltos, dkl, cm, SA1 = a_bloques(rho0), lam0.copy(), [SG], [], [], [], []
                for k in range(PASOS):
                    rp = a_pleno(bl)
                    rp = u @ rp @ u.conj().T
                    blp = a_bloques(rp)
                    lam, bl, S, err = maxent(medias(blp), lam)
                    lnr = a_bloques(sum(l * O for l, O in zip(lam, ops)).toarray())
                    _, lnZ, _ = gibbs(lam)
                    cross = -sum(np.sum(b.T * l).real for b, l in zip(blp, lnr)) + lnZ
                    dkl.append(cross - S_bl(blp))
                    if k < 3 and not LARGO:
                        cm.append(cmi3(rp))
                    SA1.append(mp.S(mp.ptrace(a_pleno(bl), A1)))
                    saltos.append(S - Ss[-1]); Ss.append(S)
                    if err > 1e-7:
                        print(f"   aviso: residuo {err:.1e} en el paso {k+1}", flush=True)
                cab = (_CSV.name, f, f"{Th:.2f}", nombre.split()[0], f"{sg*TAU:+.0f}")
                FILAS.extend((*cab, "S_k-S_G", i + 1, f"{v - SG:.4f}") for i, v in enumerate(Ss[1:]))
                FILAS.extend((*cab, "S(A1)_k-S(A1)_G", i + 1, f"{v - SA10:+.4f}") for i, v in enumerate(SA1))
                FILAS.extend((*cab, "salto", i + 1, f"{v:.3e}") for i, v in enumerate(saltos))
                FILAS.append((*cab, "max_salto_menos_D", "", f"{max(abs(a - b) for a, b in zip(saltos, dkl)):.1e}"))
                paso = 5 if LARGO else 1
                print(f"f={f} Th={Th:.2f} reloj {nombre} tau={sg*TAU:+.0f}: S_k - S_G (cada {paso}) =",
                      " ".join(f"{s - SG:.4f}" for s in Ss[paso::paso]), flush=True)
                print(f"      S(A1)_k - S(A1)_G (cada {paso}) =", " ".join(f"{s - SA10:+.4f}" for s in SA1[paso-1::paso]), flush=True)
                print(f"      saltos: {' '.join(f'{d:.2e}' for d in saltos[:6])} ... {' '.join(f'{d:.2e}' for d in saltos[-3:])}"
                      f"  |  max|salto-D(rho'||rho_k+1)| = {max(abs(a - b) for a, b in zip(saltos, dkl)):.1e}"
                      + (f"  |  sum_j I(j-1:j+1|j) en rho' (pasos 1-3): {' '.join(f'{c:.2e}' for c in cm)}" if cm else ""),
                      flush=True)

with open(_CSV, "w", newline="") as fh:
    w_ = csv.writer(fh)
    w_.writerow(("archivo", "f", "Theta", "reloj", "tau", "magnitud", "k", "valor"))
    w_.writerows(FILAS)

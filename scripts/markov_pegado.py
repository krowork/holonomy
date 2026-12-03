"""Defecto de Markov del pegado de dos observadores (arcos) en el anillo con holonomía.

Estado: máxima entropía rho_G = e^{x.O}/Z de la familia U(1) isótropa del anillo de n qubits, con datos
tr(rho A_e) = 2v cos(Theta/n), tr(rho B_e) = 2v sin(Theta/n), tr(rho C_e) = v, y A=-(XX+YY), B=XY-YX, C=-ZZ
(los de regiones_holonomia.tex). Por invariancia de traslación, x = (x_A, x_B, x_C) es uniforme; se resuelve el dual
convexo min_x ln Z(x) - x.m por sectores de S^z.

E1 (solape abierto). L, M, R consecutivos, |L| = |R| = l, |M| = w, y el resto E del anillo:
    I(L:R|M),  ||Delta K||_2,  Delta K = K_{LM} + K_{MR} - K_M - K_{LMR}  (en LMR, norma HS normalizada),
    y la tasa de decaimiento en w frente al multiplicador b = |x_A| (CFT a temperatura finita: ~ e^{-w/b}).
E2 (recubrimiento cerrado). L, M1, R, M2 recubren el anillo, A1 = M2 L M1 y A2 = M1 R M2:
    I(L:R|M1 M2) en el estado global, su dependencia en Theta frente a la de S_G y a la de las entropías de arco,
    y el pegado de Petz sigma = rho_A2^{1/2} rho_M^{-1/2} rho_A1 rho_M^{-1/2} rho_A2^{1/2}: -ln F(sigma, rho_G) y
    la distancia de traza.

Uso: python scripts/markov_pegado.py [--n 12]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "6")
import sys
import itertools
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize

n = 12
if "--n" in sys.argv:
    n = int(sys.argv[sys.argv.index("--n") + 1])
D = 2**n

# ---------------------------------------------------------------- operadores (bit q del índice = qubit q)
X = sp.csr_matrix(np.array([[0, 1], [1, 0]], complex))
Y = sp.csr_matrix(np.array([[0, -1j], [1j, 0]]))
Zm = sp.csr_matrix(np.diag([1.0, -1.0]).astype(complex))
I2 = sp.identity(2, dtype=complex, format="csr")


def pauli(d):
    out = sp.identity(1, dtype=complex, format="csr")
    for q in range(n - 1, -1, -1):
        out = sp.kron(out, d.get(q, I2), format="csr")
    return out


OA = sum(-(pauli({i: X, (i + 1) % n: X}) + pauli({i: Y, (i + 1) % n: Y})) for i in range(n))
OB = sum(pauli({i: X, (i + 1) % n: Y}) - pauli({i: Y, (i + 1) % n: X}) for i in range(n))
OC = sum(-pauli({i: Zm, (i + 1) % n: Zm}) for i in range(n))
pop = np.array([bin(s).count("1") for s in range(D)])
SECT = [np.nonzero(pop == k)[0] for k in range(n + 1)]
BLK = [[O[np.ix_(ix, ix)].toarray() for O in (OA, OB, OC)] for ix in SECT]


def espectro(x):
    out = []
    for ix, (a, b, c) in zip(SECT, BLK):
        h = x[0] * a + x[1] * b + x[2] * c
        e, V = np.linalg.eigh((h + h.conj().T) / 2)
        out.append((e, V))
    return out


def dual(x, m):
    sp_ = espectro(x)
    emax = max(e.max() for e, _ in sp_)
    Zs = sum(np.exp(e - emax).sum() for e, _ in sp_)
    g = np.zeros(3)
    for (e, V), blk in zip(sp_, BLK):
        p = np.exp(e - emax) / Zs
        for k in range(3):
            g[k] += (p * (V.conj() * (blk[k] @ V)).sum(0)).real.sum()
    return np.log(Zs) + emax - x @ m, g - m


def maxent(v, Th, x0=None):
    phi = Th / n
    m = n * np.array([2 * v * np.cos(phi), 2 * v * np.sin(phi), v])
    x0 = np.zeros(3) if x0 is None else x0
    r = minimize(dual, x0, args=(m,), jac=True, method="BFGS", options=dict(gtol=1e-11, maxiter=2000))
    f, g = dual(r.x, m)
    return r.x, np.abs(g).max()


def rho_global(x):
    sp_ = espectro(x)
    emax = max(e.max() for e, _ in sp_)
    Zs = sum(np.exp(e - emax).sum() for e, _ in sp_)
    rho = np.zeros((D, D), complex)
    ent = 0.0
    for ix, (e, V) in zip(SECT, sp_):
        p = np.exp(e - emax) / Zs
        rho[np.ix_(ix, ix)] = (V * p) @ V.conj().T
        ent -= (p[p > 0] * np.log(p[p > 0])).sum()
    return rho, ent


# ---------------------------------------------------------------- información
def ptrace(rho, keep, nq=None):
    nq = n if nq is None else nq
    keep = sorted(keep)
    T = rho.reshape([2] * (2 * nq))
    fuera = [nq - 1 - q for q in range(nq) if q not in keep]
    for quit, e in enumerate(sorted(fuera, reverse=True)):
        T = np.trace(T, axis1=e, axis2=e + nq - quit)
    d = 2**len(keep)
    return T.reshape(d, d)


def logm_h(r):
    p, U = np.linalg.eigh((r + r.conj().T) / 2)
    return (U * np.log(np.maximum(p, 1e-300))) @ U.conj().T, p


def S(r):
    p = np.linalg.eigvalsh((r + r.conj().T) / 2)
    p = p[p > 1e-15]
    return float(-(p * np.log(p)).sum())


def potencia(r, s):
    p, U = np.linalg.eigh((r + r.conj().T) / 2)
    q = np.where(p > 1e-14, np.abs(p)**s, 0.0)
    return (U * q) @ U.conj().T


def embed(M, qs, nq):
    """M en los qubits ordenados qs (bit k = qs[k]) extendido por I a nq qubits ordenados 0..nq-1."""
    qs = list(qs)
    fuera = [q for q in range(nq) if q not in qs]
    T = np.kron(np.eye(2**len(fuera)), M)  # índice = (fuera, qs) con bits altos = fuera
    # T está en el orden de qubits [qs..., fuera...] (bit k = qs[k] para k<m, luego fuera)
    orden = qs + fuera
    perm = np.zeros(2**nq, int)
    for s in range(2**nq):
        t = 0
        for k, q in enumerate(orden):
            t |= ((s >> q) & 1) << k
        perm[s] = t
    return T[np.ix_(perm, perm)]


def relabel(rho_full, sitios):
    """Marginal en los sitios del anillo `sitios`, con el qubit k de la salida = sitios ordenados k."""
    return ptrace(rho_full, sitios)


# ---------------------------------------------------------------- E1: solape abierto
def e1(rho, l, w):
    L = list(range(l)); M = list(range(l, l + w)); R = list(range(l + w, 2 * l + w))
    LMR = L + M + R
    r = ptrace(rho, LMR); nq = len(LMR)
    loc = {q: k for k, q in enumerate(LMR)}
    rLM = ptrace(r, [loc[q] for q in L + M], nq)
    rMR = ptrace(r, [loc[q] for q in M + R], nq)
    rM = ptrace(r, [loc[q] for q in M], nq)
    I = S(rLM) + S(rMR) - S(rM) - S(r)
    KLMR, _ = logm_h(r)
    dK = (embed(logm_h(rLM)[0], [loc[q] for q in L + M], nq) + embed(logm_h(rMR)[0], [loc[q] for q in M + R], nq)
          - embed(logm_h(rM)[0], [loc[q] for q in M], nq) - KLMR)
    dK -= np.trace(dK) / 2**nq * np.eye(2**nq)
    return I, np.sqrt(np.vdot(dK, dK).real / 2**nq)


# ---------------------------------------------------------------- E2: recubrimiento cerrado
def e2(rho, SG, w, con_petz=True):
    l = (n - 2 * w) // 2
    L = list(range(0, l)); M1 = list(range(l, l + w)); R = list(range(l + w, 2 * l + w))
    M2 = list(range(2 * l + w, n))
    A1 = sorted(M2 + L + M1); A2 = sorted(M1 + R + M2); M = sorted(M1 + M2)
    r1, r2, rM = ptrace(rho, A1), ptrace(rho, A2), ptrace(rho, M)
    S1, S2, SM = S(r1), S(r2), S(rM)
    I = S1 + S2 - SM - SG
    if not con_petz:
        return dict(I=I, S1=S1, S2=S2, SM=SM, SG=SG, arco=len(A1))
    # Petz: sigma = r2^{1/2} rM^{-1/2} r1 rM^{-1/2} r2^{1/2} en el anillo entero
    Kp = embed(potencia(r2, 0.5), A2, n) @ embed(potencia(rM, -0.5), M, n)
    sig = Kp @ embed(r1, A1, n) @ Kp.conj().T
    tr = np.trace(sig).real
    sig /= tr
    d = 0.5 * np.abs(np.linalg.eigvalsh(sig - rho)).sum()
    sq = potencia(rho, 0.5)
    F = np.sqrt(np.abs(np.linalg.eigvalsh(sq @ sig @ sq))).sum()**2
    return dict(I=I, S1=S1, S2=S2, SM=SM, SG=SG, petz_tr=tr, petz_d=d, petz_mlnF=-np.log(F))


if __name__ == "__main__":
    # vmax(0) = -E0/(3n) del Heisenberg sum sigma.sigma = -(A+C)
    E0 = min(np.linalg.eigvalsh(-(a + c)).min() for a, b, c in BLK)
    vmax0 = -E0 / (3 * n)
    print(f"n={n}  vmax(0)={vmax0:.6f}", flush=True)
    modo = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "todo"
    fracs = (0.3, 0.5, 0.7, 0.9, 0.97)
    if modo in ("e1", "todo"):
      for l in (1, 2):
        print(f"\n== E1: solape abierto, l={l}; I(L:R|M) y ||dK|| frente a w")
        for Th in (0.0, np.pi / 2, np.pi):
            x = None
            for f in fracs:
                x, res = maxent(f * vmax0, Th, x)
                if res > 1e-6:
                    print(f"Th={Th:.3f} v/vmax0={f:.2f}: no factible (residuo {res:.1e})", flush=True); continue
                rho, SG = rho_global(x)
                fila = []
                for w in range(1, (n - 2 * l) // 2 + 1):
                    I, dK = e1(rho, l, w)
                    fila.append((w, I, dK))
                ws = np.array([a for a, _, _ in fila]); Is = np.array([b for _, b, _ in fila])
                ok = Is > 1e-13
                tasa = -np.polyfit(ws[ok][1:-1], np.log(Is[ok][1:-1]), 1)[0] if ok.sum() > 3 else np.nan
                b = (2 * np.hypot(x[0], x[1]) + abs(x[2])) / 3  # lapso isótropo de K (no |x_A|)
                print(f"Th={Th:.3f} v/vmax0={f:.2f} b={b:.4f} xB/xA={x[1]/x[0]:+.6f} res={res:.1e} | "
                      + " ".join(f"w{w}:I={I:.2e},dK={dK:.2e}" for w, I, dK in fila)
                      + f" | tasa={tasa:.3f}  tasa*b={tasa*b:.3f}", flush=True)
    if modo in ("e2", "todo"):
        print("\n== E2: recubrimiento cerrado, w=|M1|=|M2|")
        for f in fracs:
            res0 = {}
            for Th in (0.0, np.pi / 2, np.pi):
                x, res = maxent(f * vmax0, Th)
                if res > 1e-6:
                    print(f"v/vmax0={f:.2f} Th={Th:.3f}: no factible (residuo {res:.1e})", flush=True); continue
                rho, SG = rho_global(x)
                for w in (1, 2, 3):
                    r = e2(rho, SG, w)
                    if Th == 0.0:
                        res0[w] = r
                        print(f"v/vmax0={f:.2f} w={w} Th=0     I={r['I']:.4e}  SG={SG:.6f}  "
                              f"Petz: -lnF={r['petz_mlnF']:.3e} d_tr={r['petz_d']:.3e}", flush=True)
                    else:
                        r0 = res0[w]
                        dI = r["I"] - r0["I"]; dSG = SG - r0["SG"]
                        dArc = (r["S1"] + r["S2"] - r["SM"]) - (r0["S1"] + r0["S2"] - r0["SM"])
                        print(f"v/vmax0={f:.2f} w={w} Th={Th:.3f} dI={dI:+.3e} dSG={dSG:+.3e} "
                              f"d(S1+S2-SM)={dArc:+.3e}  Petz: -lnF={r['petz_mlnF']:.3e} d_tr={r['petz_d']:.3e}",
                              flush=True)
    if modo == "limpio":
        # Separación de los confusores. Para cada (v, Theta) se comparan cuatro estados de Gibbs del anillo:
        #   x0: máxima entropía sin flujo con los datos v;
        #   xm: máxima entropía con flujo, mismos datos v (lo que se calculó en E2);
        #   xg: giro puro, las amplitudes de x0 con la fase Theta/n (multiplicadores fijos: efecto directo);
        #   xT: x0 reescalado al lapso isótropo de xm (sin flujo, a la temperatura de xm).
        # Delta_total = xm - x0 = directo (xg - x0) + renormalización (xm - xg); se compara la renormalización con
        # el puro cambio de temperatura (xT - x0). Todas las diferencias se imprimen con precisión completa.
        import csv
        from pathlib import Path
        lapso = lambda x: (2 * np.hypot(x[0], x[1]) + abs(x[2])) / 3
        ws2 = [w for w in (1, 2, 3) if n - 2 * w >= 2]
        ws1 = [w for w in range(1, n // 2) if n - 2 - w >= w + 4]  # E1, l=1: la vuelta, >= w+4 sitios más larga
        filas = []

        def medir(x):
            rho, SG = rho_global(x)
            out = {"SG": SG}
            for w in ws2:
                r = e2(rho, SG, w, con_petz=False)
                out[f"I2_{w}"] = r["I"]; out[f"arc_{w}"] = r["S1"] + r["S2"] - r["SM"]; out[f"tam_{w}"] = r["arco"]
            for w in ws1:
                out[f"I1_{w}"] = e1(rho, 1, w)[0]
            del rho
            return out

        x0 = None
        for f in (0.5, 0.7, 0.9, 0.97):
            v = f * vmax0
            x0, res0 = maxent(v, 0.0, x0)
            m0 = medir(x0)
            print(f"\n## n={n} v/vmax0={f}  x0={np.round(x0, 6)}  lapso={lapso(x0):.6f}  res={res0:.1e}", flush=True)
            filas.append(dict(n=n, f=f, Th=0.0, estado="x0", lapso=lapso(x0), **m0))
            for Th in (np.pi / 2, np.pi):
                ph = Th / n
                a0 = np.hypot(x0[0], x0[1])
                xg = np.array([a0 * np.cos(ph), a0 * np.sin(ph), x0[2]])
                xm, res = maxent(v, Th, xg)
                if res > 1e-6:
                    print(f"  Th={Th:.3f}: no factible (residuo {res:.1e})", flush=True); continue
                xT = x0 * lapso(xm) / lapso(x0)
                M = {"xm": medir(xm), "xg": medir(xg), "xT": medir(xT)}
                for k, xx in (("xm", xm), ("xg", xg), ("xT", xT)):
                    filas.append(dict(n=n, f=f, Th=Th, estado=k, lapso=lapso(xx), **M[k]))
                print(f"  Th={Th:.3f} xm={np.round(xm, 6)} lapso xm/x0={lapso(xm)/lapso(x0):.6f}", flush=True)
                for q in ["SG"] + [f"I2_{w}" for w in ws2] + [f"arc_{w}" for w in ws2] + [f"I1_{w}" for w in ws1]:
                    tot = M["xm"][q] - m0[q]; dirc = M["xg"][q] - m0[q]; ren = M["xm"][q] - M["xg"][q]
                    tem = M["xT"][q] - m0[q]
                    print(f"    {q:7s} total={tot:+.6e} directo={dirc:+.6e} renorm={ren:+.6e} temperatura={tem:+.6e}",
                          flush=True)
                for w in ws2:
                    d = M["xg"]; fr = -(d[f"I2_{w}"] - m0[f"I2_{w}"]) / (d["SG"] - m0["SG"])
                    print(f"    w={w} (arco de {m0[f'tam_{w}']} sitios): fracción directa en la CMI = {fr:+.4f}",
                          flush=True)
        Path("data").mkdir(exist_ok=True)
        with open(f"data/markov_limpio_n{n}.csv", "w", newline="") as fh:
            cl = list(filas[0].keys())
            wr = csv.DictWriter(fh, fieldnames=cl); wr.writeheader(); wr.writerows(filas)
        print(f"\nescrito data/markov_limpio_n{n}.csv", flush=True)

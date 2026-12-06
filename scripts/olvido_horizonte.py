"""Protocolo de olvido completo (memoria de todas las aristas): cómo se borra la correlación a través del horizonte.

Sucesión de olvido.py (por bloques de S^z) en el anillo de n sitios a 0,9 vmax(0), tau = 1, reloj propio de la mitad
A = {0,...,n/2-1} (K_A de rho_G, fijo). En los pasos k = 0, 1, 2, 3, 5, 10, 20, 30 da I(A:Abar) del estado rho_k y la coherencia
transversal |<sigma^+_i sigma^-_j>| = |(<A_e>, <B_e>)|/2 de las dos aristas del horizonte; y la media de los saltos de los
pasos 16 a 30, para compararla con la memoria restringida a A (memoria_local.py).

Con --corto, solo Theta = 0 y los pasos 0 a 5 (sin meseta): basta para ver el borrado del horizonte en n = 10.

Escribe data/olvido_horizonte_n<n>[_corto].csv (n, Theta, magnitud, k, valor).

Uso: python scripts/olvido_horizonte.py --n 8   (n = 8: unos minutos; n = 10 --corto: una hora)
"""
import _common  # noqa: F401  (fija OMP_NUM_THREADS antes de numpy)
import csv
import sys
from pathlib import Path
import numpy as np

_src = Path(__file__).with_name("olvido.py").read_text()
_src = _src[:_src.index("A1, A2 = list(range(0, 5))")].replace(
    'Path(__file__).with_name("markov_pegado.py")', 'Path(%r).with_name("markov_pegado.py")' % str(Path(__file__)))
exec(_src)
a = n // 2; A = list(range(a)); B = list(range(a, n)); HOR = [3 * (a - 1), 3 * (n - 1)]  # aristas (a-1,a) y (n-1,0)
CORTO = "--corto" in sys.argv
PASOS = 5 if CORTO else 30
MUESTRA = (0, 1, 2, 3, 5) if CORTO else (0, 1, 2, 3, 5, 10, 20, 30)
filas = []
for Th in ((0.0,) if CORTO else (0.0, np.pi / 2)):
    x, res = mp.maxent(0.9 * vmax0, Th); rho0, SG = mp.rho_global(x)
    r = mp.ptrace(rho0, A); p, V = np.linalg.eigh((r + r.conj().T) / 2)
    KA = mp.embed((V * (-np.log(p))) @ V.conj().T, A, n); KA = KA.toarray() if hasattr(KA, "toarray") else KA
    ub = []
    for ix in SECT:
        k = KA[np.ix_(ix, ix)]; w, W = np.linalg.eigh((k + k.conj().T) / 2); ub.append((W * np.exp(-1j * w)) @ W.conj().T)
    bl = a_bloques(rho0); lam = np.concatenate([np.tile(x, n), np.zeros(n)]); lam, bl, S, _ = maxent(medias(bl), lam)
    Ss = [S]
    # k = 0 es rho_G (Phi(rho_G) = rho_G)
    for k in range(PASOS + 1):
        if k in MUESTRA:
            rp = a_pleno(bl); I = mp.S(mp.ptrace(rp, A)) + mp.S(mp.ptrace(rp, B)) - Ss[-1]; m = medias(bl)
            coh = [np.hypot(m[h], m[h + 1]) / 2 for h in HOR]
            print(f"n={n} Th={Th:.2f} k={k:2d}  I(A:Abar)={I:.4e}  coherencia horizonte={coh[0]:.3e}, {coh[1]:.3e}", flush=True)
            filas += [(n, Th, "IAAbar", k, I), (n, Th, "coh_hor1", k, coh[0]), (n, Th, "coh_hor2", k, coh[1])]
        if k == PASOS:
            break
        blp = [u @ b @ u.conj().T for u, b in zip(ub, bl)]; lam, bl, S, _ = maxent(medias(blp), lam); Ss.append(S)
    d = np.diff(Ss)
    filas += [(n, Th, "salto", k + 1, s) for k, s in enumerate(d)]
    if not CORTO:
        print(f"n={n} Th={Th:.2f}  primer salto={d[0]:.4f}  meseta 16-30={np.mean(d[15:30]):.3e}", flush=True)
        filas.append((n, Th, "meseta", "", np.mean(d[15:30])))
with open(Path(__file__).resolve().parent.parent / "data" / f"olvido_horizonte_n{n}{'_corto' if CORTO else ''}.csv", "w",
          newline="") as fh:
    w = csv.writer(fh); w.writerow(["n", "Theta", "magnitud", "k", "valor"]); w.writerows(filas)

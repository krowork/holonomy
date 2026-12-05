"""Ritmo estacionario de producción de entropía en el protocolo de olvido, con control de temperatura.

Protocolo de olvido.py (reloj modular de la mitad A1 = {0..n/2-1} durante tau, y reinferencia de máxima entropía con las
vistas de arista U(1)), a v = f vmax(0). Para cada Theta compara el estado con flujo con el estado sin flujo enfriado
al mismo lapso isótropo global (x0 L(xm)/L(x0)): si el ritmo depende de Theta solo por la temperatura, los dos coinciden.
Ritmo = media de los saltos de entropía en la segunda mitad de los pasos.

Resultado (data/olvido_ritmo_*.txt): en n=10 el flujo multiplica el ritmo frente al enfriado (x3-x32 según tau y Theta),
pero en n=12 (tau=1) no: x0,97 a pi/2 y x0,72 a pi. El efecto en el ritmo estacionario no es robusto en n.

Escribe data/olvido_ritmo_n<n>_tau<tau>.csv (n, tau, caso, lapso, S_G, primer_salto, ritmo, pasos, archivo).

Uso: python scripts/olvido_ritmo.py --n 10 [--tau 1] [--pasos 30] [--f 0.9]
"""
import sys
import time
import numpy as np


def arg(nombre, defecto, tipo=float):
    return tipo(sys.argv[sys.argv.index(nombre) + 1]) if nombre in sys.argv else defecto


TAU, PASOS, F = arg("--tau", 1.0), arg("--pasos", 30, int), arg("--f", 0.9)
src = open(__file__.replace("olvido_ritmo.py", "olvido.py")).read()
src = src[:src.index("A1, A2 = list(range(0, 5))")].replace(
    'Path(__file__).with_name("markov_pegado.py")', 'Path(r"%s").with_name("markov_pegado.py")' % __file__)
exec(src)  # define mp, n, vmax0, ops, a_bloques, a_pleno, medias, gibbs, maxent

lapso = lambda x: (2 * np.hypot(x[0], x[1]) + abs(x[2])) / 3
A1 = list(range(n // 2))


def ritmo(x, etiqueta):
    t0 = time.time()
    rho0, SG = mp.rho_global(x)
    r = mp.ptrace(rho0, A1)
    p, U = np.linalg.eigh((r + r.conj().T) / 2)
    u = mp.embed((U * np.exp(1j * TAU * np.log(p))) @ U.conj().T, A1, n)
    del r
    bl, lam, Ss = a_bloques(rho0), np.concatenate([np.tile(x, n), np.zeros(n)]), [SG]
    del rho0
    peor = 0.0
    for k in range(PASOS):
        rp = a_pleno(bl)
        rp = u @ rp @ u.conj().T
        lam, bl, S, err = maxent(medias(a_bloques(rp)), lam)
        del rp
        peor = max(peor, err)
        Ss.append(S)
    d = np.diff(Ss)
    h = d[PASOS // 2:]
    with open(_CSV, "a", newline="") as fh:
        csv.writer(fh).writerow((n, TAU, etiqueta.strip(), f"{lapso(x):.5f}", f"{SG:.4f}", f"{d[0]:.4f}", f"{h.mean():.4e}",
                                 f"{PASOS//2+1}-{PASOS}", _CSV.name))
    print(f"{etiqueta:30s} lapso={lapso(x):.5f} S_G={SG:.4f} primer salto={d[0]:.4f} "
          f"ritmo (pasos {PASOS//2+1}-{PASOS})={h.mean():.4e} ± {h.std():.1e}  últimos: "
          f"{' '.join(f'{v:.3e}' for v in d[-3:])}  residuo máx {peor:.0e}  ({time.time()-t0:.0f} s)", flush=True)


import csv
from pathlib import Path
_CSV = Path(__file__).resolve().parent.parent / "data" / f"olvido_ritmo_n{n}_tau{TAU:g}.csv"
with open(_CSV, "w", newline="") as fh:
    csv.writer(fh).writerow(("n", "tau", "caso", "lapso", "S_G", "primer_salto", "ritmo", "pasos", "archivo"))
print(f"n={n} tau={TAU} pasos={PASOS} v={F} vmax(0)  reloj: K de la mitad {A1[0]}..{A1[-1]}", flush=True)
x0, _ = mp.maxent(F * vmax0, 0.0)
ritmo(x0, "Th=0")
for Th in (np.pi / 2, np.pi):
    xm, res = mp.maxent(F * vmax0, Th)
    if res > 1e-6:
        print(f"Th={Th:.2f}: no factible (residuo {res:.1e})", flush=True)
        continue
    ritmo(xm, f"Th={Th:.2f}")
    ritmo(x0 * lapso(xm) / lapso(x0), f"Th=0 enfriado al lapso de {Th:.2f}")

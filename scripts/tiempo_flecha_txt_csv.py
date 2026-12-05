"""Convierte a CSV las salidas en pantalla (.txt de data/) de las corridas largas que usa tiempo_flecha.tex.

Esas corridas (olvido_fisher con n = 10, 12: ~16 min y ~9 h; olvido_ritmo con n = 12: 30-90 min por caso; olvido.py
largo; lapso_flujo_temperatura con n = 12: 25 min) se hicieron cuando los guiones solo imprimían. Este guion lee
los .txt, que se conservan como registro, y escribe los CSV con el mismo esquema que escriben ahora los guiones:

  olvido_fisher_n{8,10,12}.txt          -> olvido_fisher_n{n}.csv   (n, f, Theta, desde, gKM, proy, gperp, tau,
                                                                        dS_mas, dS_menos, residuo)
  olvido_ritmo_n*_tau*.txt              -> olvido_ritmo.csv         (n, tau, caso, lapso, S_G, primer_salto, ritmo,
                                                                        pasos, archivo)
  olvido_n10{,_largo}.txt               -> olvido_n10{,_largo}.csv          (archivo, f, Theta, reloj, tau, magnitud, k, valor)
  lapso_flujo_temperatura_n{10,12}.txt  -> lapso_flujo_temperatura_n{n}.csv (n, f, Theta, lapso_g, tipo, arista, valor)

Uso: python scripts/tiempo_flecha_txt_csv.py   (menos de 1 s)
"""
import csv
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
NUM = r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?"


def escribe(nombre, cabecera, filas):
    with open(DATA / nombre, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cabecera)
        w.writerows(filas)
    print(f"{nombre}: {len(filas)} filas")


# olvido_fisher
for n in (8, 10, 12):
    filas, caso = [], None
    for ln in (DATA / f"olvido_fisher_n{n}.txt").read_text().splitlines():
        m = re.match(rf"Th=({NUM}) reloj propio desde (rho_\d): g_KM=({NUM})\s+proyectada=({NUM})\s+g_perp=({NUM})", ln)
        if m:
            caso = m.groups()
            continue
        m = re.match(rf"\s+tau=({NUM})\s+DS\(\+\)=({NUM}) DS\(-\)=({NUM}).*residuo ({NUM})", ln)
        if m and caso:
            Th, desde, g, pr, gp = caso
            filas.append((n, 0.9, Th, desde, g, pr, gp, *m.groups()))
    escribe(f"olvido_fisher_n{n}.csv", ("n", "f", "Theta", "desde", "gKM", "proy", "gperp", "tau", "dS_mas", "dS_menos",
                                         "residuo"), filas)

# olvido_ritmo
filas = []
# olvido_n10_temperatura.txt (pasos 21-30, versión anterior de olvido_ritmo.py) queda solo como registro: la fila
# n = 10, tau = 1 sale de olvido_ritmo_n10_tau1.txt, con la misma ventana 16-30 que las demás de n = 10.
for f in sorted(DATA.glob("olvido_ritmo_n*_tau*.txt")):
    for ln in f.read_text().splitlines():
        m = re.match(rf"n=(\d+) tau=({NUM})", ln)
        if m:
            n, tau = int(m.group(1)), float(m.group(2))
            continue
        m = re.match(rf"(Th=.*?)\s+lapso=({NUM}) S_G=({NUM}) primer salto=({NUM}) ritmo \(pasos ([\d-]+)\)=({NUM})", ln)
        if m:
            caso, lap, SG, ps, pasos, r = m.groups()
            caso = re.sub(r"\s+", " ", caso.strip()).replace("enfriado al lapso de", "enfriado a").replace("enfriado a Th=", "enfriado a ")
            filas.append((n, tau, caso, lap, SG, ps, r, pasos, f.name))
escribe("olvido_ritmo.csv", ("n", "tau", "caso", "lapso", "S_G", "primer_salto", "ritmo", "pasos", "archivo"), filas)

# olvido.py
for nombre in ("olvido_n10.txt", "olvido_n10_largo.txt"):
    filas, cab = [], None
    for ln in (DATA / nombre).read_text().splitlines():
        m = re.match(rf"f=({NUM}) Th=({NUM}) reloj (\w+) K_A\d tau=({NUM}): S_k - S_G(?: \(cada (\d+)\))? = (.*)", ln)
        if m:
            f, Th, reloj, tau, cada, vals = m.groups()
            cada = int(cada or 1)
            cab = (nombre.replace(".txt", ".csv"), f, Th, reloj, tau)
            for i, v in enumerate(vals.split()):
                filas.append((*cab, "S_k-S_G", cada * (i + 1), v))
            continue
        m = re.match(rf"\s+S\(A1\)_k - S\(A1\)_G \(cada (\d+)\) = (.*)", ln)
        if m and cab:
            cada = int(m.group(1))
            for i, v in enumerate(m.group(2).split()):
                filas.append((*cab, "S(A1)_k-S(A1)_G", cada * (i + 1), v))
            continue
        m = re.match(rf"\s+saltos: (.*?)\s+(?:\.\.\.|\|).*?max\|salto-D\(rho'\|\|rho_k\+1\)\| = ({NUM})", ln)
        if m and cab:
            for i, v in enumerate(m.group(1).split()):
                filas.append((*cab, "salto", i + 1, v))
            filas.append((*cab, "max_salto_menos_D", "", m.group(2)))
    escribe(nombre.replace(".txt", ".csv"), ("archivo", "f", "Theta", "reloj", "tau", "magnitud", "k", "valor"), filas)

# lapso_flujo_temperatura
for n in (10, 12):
    filas, cab = [], None
    for ln in (DATA / f"lapso_flujo_temperatura_n{n}.txt").read_text().splitlines():
        m = re.match(rf"f=({NUM}) Th=({NUM}) lapso_g xm/x0=({NUM})", ln)
        if m:
            cab = (n, *m.groups())
            continue
        m = re.match(r"\s+(flujo|temp|resto)\s+L\(\w+\)/L\(\w+\)-1: (.*?)\s+max", ln)
        if m and cab:
            for e, v in enumerate(m.group(2).split(), 1):
                filas.append((*cab, m.group(1), e, v))
    escribe(f"lapso_flujo_temperatura_n{n}.csv", ("n", "f", "Theta", "lapso_g", "tipo", "arista", "valor"), filas)

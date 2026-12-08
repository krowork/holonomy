"""Números de docs/tiempo_flecha.tex (solo lectura).

No calcula nada caro: lee los CSV de modular_frente.py, relojes_geometrica.py, relojes_observadores.py,
lapso_flujo_temperatura.py, markov_pegado.py (modo limpio), olvido.py, olvido_ritmo.py, olvido_fisher.py, olvido_par_pi.py, memoria_local.py,
olvido_horizonte.py, olvido_reloj.py y reloj_estabilidad.py (los de las
corridas largas, convertidos de sus .txt por tiempo_flecha_txt_csv.py). Solo recalcula vmax(0) de los anillos de 8, 10
y 12 (energía fundamental del Heisenberg, con Lanczos) y el perfil zeta de Bisognano-Wichmann, que es una fórmula.

Dos comprobaciones, como en fisher_numeros.py:
  1. Cada cifra contra su CSV, redondeada como en el texto (cifra() de diamond_numeros.py); las cotas («a menos de»,
     «menor que») se comprueban como desigualdades.
  2. Cobertura: todo número del texto (decimales y m\\times10^{e}, extraídos como en rigidez_numeros.py) está comprobado
     en 1 o en OTROS, cada uno con su motivo.

Uso: python scripts/tiempo_flecha_numeros.py [ruta del .tex]   (por defecto docs/tiempo_flecha.tex; unos 2 s)
"""
import _common  # noqa: F401  (fija OMP_NUM_THREADS antes de numpy)
from _common import Checker

import csv
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from diamond_numeros import cifra
from rigidez_numeros import cuerpo, numeros, sin_signo

RAIZ = Path(__file__).resolve().parent.parent
DATA = RAIZ / "data"
TEX = RAIZ / "docs" / "tiempo_flecha.tex"

OTROS = {
    "1,1": "J_1, J_2 de la sucesión de Jacobsthal 1,1,3,5,11", "3,5": "J_3, J_4 de Jacobsthal",
    "2,2": "malla s en [-2,2]", "8,10": "nombre de fichero olvido_fisher_n{8,10,12}.csv",
    # parámetros de los cálculos
    "0,25": "v/vmax de las rejillas", "0,3": "v/vmax de la rejilla de modular_frente.py", "0,5": "v/vmax y tau",
    "0,6": "v/vmax de la rejilla de modular_frente.py", "0,7": "v/vmax", "0,75": "v/vmax", "0,9": "v/vmax",
    "0,97": "v/vmax (y cociente del ritmo con n = 12, comprobado aparte)", "0,99": "v/vmax",
    "0,1": "arista (0,1) de A y mezcla de la sonda de reloj_cota_multiplicadores.py", "1,0": "sitios {a-1,0} del horizonte, no es un número",
    "0,2": "tau", "0,4": "tau de las sucesiones del Teorema teo:reloj-global", "0,10": "segundo punto de la malla de tau de reloj_estabilidad.py", "0,02": "tau_p de memoria_local.py y margen de entropía de Q en reloj_certificado_sim.py", "0,0125": "tau", "0,05": "paso de la malla de modular_frente.py y tau",
    "0,04": "umbral del frente de modular_frente.py (0,2 al cuadrado)",
    "2,107": "b del estado de 0,99 vmax del anillo de 12, parámetro de relojes_geometrica.py",
    "0,277": "b del estado de 0,5 vmax (parámetro de relojes_geometrica.py) y lapso central de la Tabla tab:lapsos",
    "10,12": "lista n = 10, 12, no es un dato", "12,14": "nombre de fichero inclusiones_modulares_*_n{8,10,12,14}.csv",
    "1,6": "corte L de inclusiones_modulares.py (comprobado como ventana)", "2,1": "corte L de inclusiones_modulares.py (comprobado como ventana)",
    "1,3": "extremo inferior del intervalo de c (comprobado como mínimo)",
    "2,3": "horas de olvido_fisher.py con n = 12 (tiempo medido, no un dato)",
    "99,5": "cota de la parte de primeros vecinos (comprobada como mínimo de NN)",
}


def leer(nombre):
    with open(DATA / nombre, newline="") as fh:
        return list(csv.DictReader(fh))


def vmax0(n):
    X = sp.csr_matrix(np.array([[0, 1], [1, 0]], float))
    Yi = sp.csr_matrix(np.array([[0, 1], [-1, 0]], float))  # Y = i * Yi; Y Y = - Yi Yi
    Z = sp.csr_matrix(np.diag([1.0, -1.0]))

    def dos(P, i, j):
        ops = [sp.identity(2, format="csr")] * n
        ops[i], ops[j] = P, P
        M = ops[0]
        for o in ops[1:]:
            M = sp.kron(M, o, format="csr")
        return M
    H = sum(dos(X, i, (i + 1) % n) - dos(Yi, i, (i + 1) % n) + dos(Z, i, (i + 1) % n) for i in range(n))
    return -eigsh(H, k=1, which="SA")[0][0] / (3 * n)


def main():
    chk = Checker("tiempo_flecha_numeros")
    ruta = Path(sys.argv[1]) if len(sys.argv) > 1 else TEX
    s = cuerpo(ruta.read_text())
    en_tex = set(numeros(s))
    vistas = set()

    def esta(key):  # "1e-3" se escribe $10^{-3}$, que numeros() no recoge
        return key in en_tex or (key.startswith("1e") and f"10^{{{key[2:]}}}" in s)

    def c(txt, x, msg):
        key = sin_signo(txt)
        vistas.add(key)
        nota = "" if esta(key) else "  [no aparece en el .tex]"
        chk.check(cifra(abs(x), key) and not nota, f"{msg}: {x:.6e} -> «{txt}»{nota}")

    def cota(txt, x, msg, menor=True):
        key = sin_signo(txt)
        vistas.add(key)
        t = float(key.replace(",", "."))
        nota = "" if esta(key) else "  [no aparece en el .tex]"
        ok = (x < t) if menor else (x > t)
        chk.check(ok and not nota, f"{msg}: {x:.6e} {'<' if menor else '>'} {txt}{nota}")

    # --- §2: vmax(0), lapso global con flujo, x_B/x_A
    for n, txt in ((8, "0,608516"), (10, "0,602060"), (12, "0,598599")):
        c(txt, vmax0(n), f"vmax(0) del anillo de {n}")
    lft = {n: leer(f"lapso_flujo_temperatura_n{n}.csv") for n in (10, 12)}

    def lapso_g(n, f, Th):
        return float(next(r["lapso_g"] for r in lft[n] if float(r["f"]) == f and abs(float(r["Theta"]) - Th) < 1e-3))
    c("2,4", 100 * (lapso_g(10, 0.9, np.pi / 2) - 1), "lapso global con Theta = pi/2, n = 10, 0,9 vmax: % de aumento")
    c("4,7", 100 * (lapso_g(10, 0.9, np.pi) - 1), "lapso global con Theta = pi: % de aumento")
    fr = leer("modular_frente.csv")
    for v, txt in ((0.3, "0,158385"), (0.6, "0,158552"), (0.9, "0,173680")):
        r = next(r for r in fr if float(r["v_sobre_vmax"]) == v and abs(float(r["Theta"]) - np.pi / 2) < 1e-9)
        c(txt, float(r["xB_sobre_xA"]), f"x_B/x_A con Theta = pi/2, v = {v} vmax")
    c("0,158384", np.tan(np.pi / 20), "tan(pi/20)")

    # --- §3.3: frente (modular_frente, Theta = 0)
    vb = []
    for v, tb, tv in ((0.3, "0,164", "1,124"), (0.6, "0,348", "2,330"), (0.9, "0,805", "5,382")):
        r = next(r for r in fr if float(r["v_sobre_vmax"]) == v and float(r["Theta"]) == 0.0)
        c(tb, float(r["b"]), f"b a {v} vmax")
        c(tv, float(r["velocidad"]), f"velocidad del frente a {v} vmax")
        vb.append(float(r["velocidad_sobre_b"]))
    c("6,7", min(vb), "velocidad/b mínima (0,3-0,9 vmax)")
    c("6,8", max(vb), "velocidad/b máxima (0,3-0,9 vmax)")
    for v in (0.3, 0.6):
        s_ = {tuple(r[f"s{j}"] for j in range(1, 6)) for r in fr if float(r["v_sobre_vmax"]) == v}
        chk.check(len(s_) == 1, f"llegadas del frente iguales para Theta = 0, pi/2, pi a {v} vmax")

    # --- §3.4: lapsos (relojes_geometrica) y Bisognano-Wichmann
    rg = leer("relojes_geometrica.csv")

    def g(estado, mag, K="", eta="", desp=""):
        return float(next(r["valor"] for r in rg if r["estado"] == estado and r["magnitud"] == mag and r["K"] == K
                          and r["eta"] == eta and str(r["desp"]) == str(desp)))
    for estado, txts, nn in (("T=0", ("0,970", "1,737", "2,035", "1,737", "0,970"), "0,9995"),
                             ("b=2.107", ("0,814", "1,252", "1,429", "1,252", "0,814"), "0,9956"),
                             ("b=0.277", ("0,263", "0,276", "0,277", "0,276", "0,263"), "1,0000")):
        for e, txt in enumerate(txts, 1):
            c(txt, g(estado, f"lapso_e{e}"), f"lapso {estado}, arista {e}")
        c(nn, g(estado, "NN"), f"fracción NN {estado}")
        cota("99,5", 100 * g(estado, "NN"), f"NN {estado} en %", menor=False)
    zeta = [12 / np.pi * np.sin(np.pi * x / 12) * np.sin(np.pi * (6 - x) / 12) for x in (1, 2, 3)]
    for z, txt in zip(zeta, ("0,955", "1,654", "1,910")):
        c(txt, z, "zeta de Bisognano-Wichmann, anillo de 12, mitad de 6")
    c("1,5", 100 * (g("T=0", "lapso_e1") / zeta[0] - 1), "desviación del lapso en el horizonte, %")
    c("6,6", 100 * (g("T=0", "lapso_e3") / zeta[2] - 1), "desviación del lapso en el centro, %")
    term = {r["caso"]: r for r in leer("relojes_observadores_termico_n10.csv") if r["magnitud"] == "desv_max"}
    cota("3,6", 100 * max(float(term[f"f={f}"]["valor"]) for f in (0.25, 0.5, 0.75, 0.9)),
         "desviación máxima del perfil térmico, n = 10, 0,25-0,9 vmax, %")
    if not (DATA / "relojes_observadores_rindler_n12.csv").exists():
        chk.check(False, "falta data/relojes_observadores_rindler_n12.csv (relojes_observadores.py --n 12 --parte rindler)")
        for t in ("0,989", "0,905", "0,882", "0,990", "0,995", "0,953"):
            vistas.add(t)
        rin = None
    else:
        rin = {(r["caso"], r["magnitud"]): float(r["valor"]) for r in leer("relojes_observadores_rindler_n12.csv")}
    for est, txts in (() if rin is None else (("T=0", ("0,989", "0,905", "0,882", "0,990")), ("0,99 vmax", ("0,995", "0,953", None, None)))):
        c(txts[0], rin[est, "R2_tau_K_A1"], f"R2 frente a tau, K_A1, {est}")
        c(txts[1], rin[est, "R2_d_K_A1"], f"R2 frente a d, K_A1, {est}")
        if txts[2]:
            c(txts[2], rin[est, "R2_tau_plano"], f"R2 frente a tau, control plano, {est}")
            c(txts[3], rin[est, "R2_d_plano"], f"R2 frente a d, control plano, {est}")
    for est in (() if rin is None else ("T=0", "0,99 vmax")):
        a = rin[est, "llegada_A1_3a2"] < rin[est, "llegada_A1_3a4"]
        b = rin[est, "llegada_A2_3a4"] < rin[est, "llegada_A2_3a2"]
        chk.check(a and b, f"{est}: A1 llega antes a 2 que a 4, y A2 al revés")

    # --- §3.5: dos observadores y Tabla tab:leyes (relojes_geometrica)
    c("0,44", g("T=0", "cociente_min", "completo", "1", 2), "t2/t1 mínimo, T=0, eta=1")
    c("2,29", g("T=0", "cociente_max", "completo", "1", 2), "t2/t1 máximo, T=0, eta=1")
    c("0,984", min(g("b=0.277", "cociente_min", "completo", "1", d) for d in (2, 3)), "t2/t1 mínimo, 0,5 vmax")
    c("1,016", max(g("b=0.277", "cociente_max", "completo", "1", d) for d in (2, 3)), "t2/t1 máximo, 0,5 vmax")
    c("0,951", g("b=0.277", "cociente_min", "completo", "0.01", 1), "t2/t1 mínimo, 0,5 vmax, desplazamiento 1, eta=1e-2")
    c("1,052", g("b=0.277", "cociente_max", "completo", "0.01", 1), "t2/t1 máximo, 0,5 vmax, desplazamiento 1, eta=1e-2")
    c("0,2", 100 * g("b=0.277", "err_GM", "completo", "0.01", 1), "error GM %, 0,5 vmax, desplazamiento 1, eta=1e-2")
    leyes = {("T=0", "1"): ("0,133", "0,086", "0,141", "0,098"), ("T=0", "0.01"): ("0,010", "0,041", "0,017", "0,066"),
             ("T=0", "0.0001"): ("0,002", "0,050", "0,110", "0,077"),
             ("b=2.107", "1"): ("0,066", "0,037", "0,091", "0,069"),
             ("b=2.107", "0.01"): ("0,006", "0,022", "0,370", "0,333"),
             ("b=2.107", "0.0001"): ("0,001", "0,027", "1,28", "1,22")}
    for (est, eta), txts in leyes.items():
        vals = [max(g(est, mag, K, eta, d) for d in (1, 2)) for K in ("NN", "completo") for mag in ("err_GM", "err_optico")]
        for txt, x, et in zip(txts, vals, ("NN GM", "NN óptico", "completo GM", "completo óptico")):
            c(txt, x, f"Tabla tab:leyes, {est}, eta = {eta}, {et}")
    opt = [max(g(est, "err_optico", "NN", eta, d) for d in (1, 2)) for est in ("T=0", "b=2.107") for eta in ("0.01", "0.0001")]
    chk.check(0.02 <= min(opt) and max(opt) <= 0.05, f"la ley óptica falla un 2-5 % con eta <= 1e-2: {np.round(opt, 3)}")

    # --- asimetría, paridad, distancia (relojes_observadores)
    asi = max(float(r["valor"]) for r in leer("relojes_observadores_asimetria_n10.csv"))
    cota("2e-13", asi, "asimetría máxima de las llegadas con flujo")
    par = leer("relojes_observadores_paridad_n10.csv")
    chk.check(all(float(r["valor"]) < 1e-12 for r in par if r["magnitud"] == "impar_max"), "S(A1)(s) par a 1e-12")
    chk.check(all(float(r["valor"]) == 0.0 for r in par if r["magnitud"] == "s_min"), "mínimo de S(A1)(s) en s = 0")
    for n in (6, 8, 10):
        dist = leer(f"relojes_observadores_distancia_n{n}.csv")
        chk.check(all(r["valor"] == "1" for r in dist if r["magnitud"] == "dmod_igual_d"), f"d_mod = d en el anillo de {n}")
        b1 = {(r["caso"], int(r["magnitud"][4:])): int(float(r["valor"])) for r in dist if r["magnitud"].startswith("b1_")}
        chk.check(all(v == (1 if 3 * rr < n else 0) for (cas, rr), v in b1.items()),
                  f"b1 = 1 mientras r < n/3 en el anillo de {n}")

    # --- apéndice sec:holonomia-reloj: lapso con flujo y cantidades entrópicas
    def maxabs(n, f, Th, tipo):
        return max(abs(float(r["valor"])) for r in lft[n]
                   if float(r["f"]) == f and abs(float(r["Theta"]) - Th) < 1e-3 and r["tipo"] == tipo)
    cota("0,3", 100 * max(maxabs(10, f, Th, "flujo") for f in (0.25, 0.5, 0.75) for Th in (np.pi / 2, np.pi)),
         "cambio del lapso con flujo, 0,25-0,75 vmax, %")
    c("3,8", 100 * maxabs(10, 0.9, np.pi, "flujo"), "cambio del lapso con flujo pi, 0,9 vmax, %")
    c("1,9", 100 * maxabs(10, 0.9, np.pi / 2, "flujo"), "cambio con flujo pi/2, %")
    c("1,8", 100 * maxabs(10, 0.9, np.pi / 2, "temp"), "cambio al enfriar, pi/2, %")
    c("3,6", 100 * maxabs(10, 0.9, np.pi, "temp"), "cambio al enfriar, pi, %")
    c("0,19", 100 * max(maxabs(10, 0.9, Th, "resto") for Th in (np.pi / 2, np.pi)), "resto, n = 10, %")
    c("0,03", 100 * max(maxabs(12, 0.9, Th, "resto") for Th in (np.pi / 2, np.pi)), "resto, n = 12, %")

    def cociente(n, f, col, Th=np.pi / 2):
        R = {(round(float(r["f"]), 2), round(float(r["Th"]), 2), r["estado"]): r for r in leer(f"markov_limpio_n{n}.csv")}
        a = lambda e, t: float(R[(f, round(t, 2), e)][col])  # noqa: E731
        return (a("xm", Th) - a("xg", Th)) / (a("xT", Th) - a("x0", 0.0))
    cota("1,1e-3", max(abs(1 - cociente(n, f, "I2_1", Th)) for n in (10, 12, 14) for f in (0.5, 0.7)
                      for Th in (np.pi / 2, np.pi)) - 1e-12, "|1 - cociente| de I(L:R|M1M2) hasta 0,7 vmax")
    for n, txt in ((10, "0,95"), (12, "0,98"), (14, "0,993")):
        c(txt, cociente(n, 0.9, "I2_1"), f"cociente renormalización/enfriamiento de I(L:R|M1M2), n = {n}, 0,9 vmax")
    for n, txt in ((10, "0,989"), (12, "0,998"), (14, "0,9996")):
        c(txt, cociente(n, 0.7, "SG"), f"cociente en la entropía global, n = {n}, 0,7 vmax")
    for n, txt in ((10, "0,82"), (12, "0,92"), (14, "0,97")):
        c(txt, cociente(n, 0.9, "SG"), f"cociente en la entropía global, n = {n}, 0,9 vmax")

    # --- §4.4: trayectorias (olvido.py)
    o10 = leer("olvido_n10.csv")
    ol = leer("olvido_n10_largo.csv")

    def ov(rows, f, Th, reloj, mag, k, tau="+1"):
        return float(next(r["valor"] for r in rows if float(r["f"]) == f and float(r["Theta"]) == Th and r["reloj"] == reloj
                          and r["tau"] == tau and r["magnitud"] == mag and r["k"] == str(k)))
    cota("5e-8", max(float(r["valor"]) for r in o10 + ol if r["magnitud"] == "max_salto_menos_D"),
         "max |salto - D| en olvido.py")
    c("0,2626", ov(o10, 0.5, 0.0, "ajeno", "S_k-S_G", 12), "subida de S tras 12 pasos a 0,5 vmax")
    c("1,06", ov(o10, 0.9, 0.0, "ajeno", "salto", 1), "primer salto a 0,9 vmax")
    c("0,555", ov(ol, 0.9, 0.0, "ajeno", "S(A1)_k-S(A1)_G", 5), "S(A1) tras 5 pasos, reloj ajeno")
    c("0,003", ov(ol, 0.9, 0.0, "propio", "S(A1)_k-S(A1)_G", 5), "S(A1) tras 5 pasos, reloj propio")
    for tau in ("+1", "-1"):
        chk.check(ov(o10, 0.9, 0.0, "ajeno", "S_k-S_G", 12, tau) == ov(o10, 0.9, 0.0, "ajeno", "S_k-S_G", 12),
                  f"mismas entropías con tau = {tau}")

    # --- §4.4: olvido_ritmo y Tabla tab:olvido
    rr = leer("olvido_ritmo.csv")

    def ritmo(n, tau, caso, col="ritmo"):
        return float(next(r[col] for r in rr if int(r["n"]) == n and float(r["tau"]) == tau and r["caso"] == caso))
    c("5,84e-4", ritmo(10, 1.0, "Th=0"), "ritmo estacionario n = 10, Theta = 0")
    c("1,059", ritmo(10, 1.0, "Th=0", "primer_salto"), "primer salto n = 10 sin flujo")
    c("1,072", ritmo(10, 1.0, "Th=1.57", "primer_salto"), "primer salto n = 10 con flujo")
    c("1,083", ritmo(10, 1.0, "Th=0 enfriado a 1.57", "primer_salto"), "primer salto n = 10 enfriado")
    c("1,0465", ritmo(12, 1.0, "Th=0", "primer_salto"), "primer salto n = 12 sin flujo")
    c("1,050", ritmo(12, 1.0, "Th=1.57", "primer_salto"), "primer salto n = 12 con flujo")
    c("1,054", ritmo(12, 1.0, "Th=0 enfriado a 1.57", "primer_salto"), "primer salto n = 12 enfriado")
    tabla = {(10, 0.5): ("4,25", "14,9", "4,54", "23,1", "4,83", "3,3", "4,8"),
             (10, 1.0): ("5,84", "25,0", "6,11", "29,9", "6,38", "4,1", "4,7"),
             (10, 2.0): ("0,813", "32,7", "1,03", "9,00", "1,29", "32", "7,0"),
             (12, 1.0): ("9,76", "9,83", "10,2", "7,59", "10,6", "0,97", "0,72")}
    for (n, tau), t in tabla.items():
        v = [1e4 * ritmo(n, tau, k) for k in ("Th=0", "Th=1.57", "Th=0 enfriado a 1.57", "Th=3.14",
                                               "Th=0 enfriado a 3.14")]
        for txt, x, et in zip(t[:5], v, ("0", "pi/2", "enfr.", "pi", "enfr.")):
            c(txt, x, f"Tabla tab:olvido n = {n}, tau = {tau}, {et}")
        if t[5].isdigit():  # entero: numeros() no lo recoge
            chk.check(round(v[1] / v[2]) == int(t[5]), f"cociente pi/2, n = {n}, tau = {tau}: {v[1] / v[2]:.3f} -> «{t[5]}»")
        else:
            c(t[5], v[1] / v[2], f"cociente pi/2, n = {n}, tau = {tau}")
        c(t[6], v[3] / v[4], f"cociente pi, n = {n}, tau = {tau}")
    c("9,76e-4", ritmo(12, 1.0, "Th=0"), "ritmo sin flujo n = 12")

    # --- §4.4: ley de Fisher (olvido_fisher)
    T = 0.0125
    tf = {}
    for n in (8, 10, 12):
        for r in leer(f"olvido_fisher_n{n}.csv"):
            if float(r["tau"]) == T:
                tf[n, float(r["Theta"]) > 0, r["desde"]] = {k: float(v) for k, v in r.items() if k not in ("desde",)}
    textos = {
        (False, "rho_0"): (("7,173", "7,095", "6,959"), ("0,99968", "0,99968", "0,99968"), ("2,03", "2,07", "2,05")),
        (False, "rho_5"): (("2,46e-2", "5,39e-3", "7,23e-3"), ("0,99979", "0,99970", "0,99963"), ("1,33", "1,92", "2,35")),
        (True, "rho_0"): (("8,080", "7,369", "7,043"), ("0,99962", "0,99966", "0,99967"), ("2,44", "2,18", "2,09")),
        (True, "rho_5"): (("3,77e-2", "3,23e-2", "7,30e-3"), ("0,99958", "0,99907", "0,99969"), ("2,70", "5,96", "1,99")),
    }
    coc, cs, coc0, cs0 = [], [], [], []
    for (fl, desde), (tg, tc, tcc) in textos.items():
        for n, a, b, d in zip((8, 10, 12), tg, tc, tcc, strict=True):
            r = tf[n, fl, desde]
            pred = T**2 / 2 * r["gperp"]
            q = (r["dS_mas"] + r["dS_menos"]) / 2 / pred
            coc.append(q); cs.append((1 - q) / T**2)
            if not fl:
                coc0.append(q); cs0.append((1 - q) / T**2)
            et = f"n = {n}, {'pi/2' if fl else '0'}, {desde}"
            c(a, r["gperp"], f"g_perp {et}")
            c(b, q, f"cociente par {et}")
            c(d, (1 - q) / T**2, f"c {et}")
            if desde == "rho_0" or not fl:
                chk.check(r["proy"] < 1e-20 and abs(r["dS_mas"] - r["dS_menos"]) < 1e-12 * r["dS_mas"],
                          f"proyección y parte impar nulas, {et}")
    for n, tp, ts, ti in ((8, "0,099", "0,901", "0,404"), (10, "0,027", "0,972", "0,035"), (12, "0,034", "0,966", "0,005")):
        r = tf[n, True, "rho_5"]
        pred = T**2 / 2 * r["gperp"]
        q = (r["dS_mas"] + r["dS_menos"]) / 2 / pred
        c(tp, r["proy"] / r["gKM"], f"proyección relativa n = {n}")
        c(ts, q * r["gperp"] / r["gKM"], f"cociente sin proyectar n = {n}")
        c(ti, (r["dS_mas"] - r["dS_menos"]) / 2 / pred / T, f"parte impar n = {n}")
        c({8: "0,40", 10: "0,035", 12: "0,005"}[n], abs((r["dS_mas"] - r["dS_menos"]) / 2 / pred / T),
          f"parte impar (texto) n = {n}")
        c({8: "0,901", 10: "0,972", 12: "0,966"}[n], q * r["gperp"] / r["gKM"], f"sin proyectar (texto) n = {n}")
    c("0,9996", min(coc0), "cociente mínimo sin holonomía (cuerpo)")
    c("0,9998", max(coc0), "cociente máximo sin holonomía (cuerpo)")
    c("2,35", max(cs0), "c máximo sin holonomía (cuerpo)")
    c("1,33", min(cs0), "c mínimo sin holonomía (cuerpo)")
    c("0,9991", min(coc), "cociente mínimo")
    c("0,9998", max(coc), "cociente máximo")
    c("6,0", max(cs), "c máximo")
    c("1,3", min(cs), "c mínimo")
    chk.check(max(tf[n, fl, "rho_0"]["proy"] for n in (8, 10, 12) for fl in (False, True)) < 1e-27,
              "proyección en rho_G menor que 1e-27")
    for n, a, b in ((8, "7,17", "8,08"), (10, "7,10", "7,37"), (12, "6,96", "7,04")):
        c(a, tf[n, False, "rho_0"]["gKM"], f"g_KM primer paso n = {n}, Theta = 0")
        c(b, tf[n, True, "rho_0"]["gKM"], f"g_KM primer paso n = {n}, Theta = pi/2")
    cota("1e-3", 1 - min(coc), "resumen: la ley se cumple a menos de 1e-3")

    # --- Tabla tab:fisher, Theta = pi (olvido_fisher.py --n 8 --pi)
    T0 = 0.0125
    for r in leer("olvido_fisher_n8_pi.csv"):
        d, m, gp = float(r["dS_mas"]), float(r["dS_menos"]), float(r["gperp"])
        chk.check(d == m, f"Theta = pi, n = 8, {r['desde']}, tau = {r['tau']}: parte impar nula")
        chk.check(float(r["proy"]) < 1e-22, f"Theta = pi, n = 8, {r['desde']}: proyección {float(r['proy']):.0e} < 1e-22")
        if float(r["tau"]) == T0:
            q = (d + m) / 2 / (T0**2 / 2 * gp)
            g, qq, cc = {"rho_0": ("9,066", "0,99955", "2,89"), "rho_5": ("4,43e-2", "0,99953", "2,98")}[r["desde"]]
            c(g, gp, f"tab:fisher Theta = pi, {r['desde']}: g_perp")
            c(qq, q, f"tab:fisher Theta = pi, {r['desde']}: cociente")
            c(cc, (1 - q) / T0**2, f"tab:fisher Theta = pi, {r['desde']}: c")
    chk.check(esta("1e-22"), "cota 1e-22 citada en el texto")
    vistas.add("1e-22")

    # --- cor:par con Theta = pi (olvido_par_pi.py): magnetización nula con 0 y pi, no nula con pi/2
    for r in leer("olvido_par_pi.csv"):
        th, mz = float(r["Theta"]), float(r["magZ"])
        if abs(th - np.pi / 2) < 1e-9:
            chk.check(mz > 1e-3, f"cor:par n = {r['n']}, Theta = pi/2: hay magnetización ({mz:.1e})")
        else:
            chk.check(mz < 1e-8, f"cor:par n = {r['n']}, Theta = {th:.4f}: magnetización nula ({mz:.1e})")
    # --- tab:olvido: dispersión de las mesetas menor que un 1 % (de los .txt de olvido_ritmo.py)
    import re
    disp = []
    for f in sorted(DATA.glob("olvido_ritmo_n1*_tau*.txt")):
        for m in re.finditer(r"ritmo \(pasos [0-9-]+\)=([0-9.e+-]+) ± ([0-9.e+-]+)", f.read_text()):
            disp.append(float(m.group(2)) / float(m.group(1)))
    chk.check(len(disp) == 20 and max(disp) < 0.01, f"tab:olvido: dispersión máxima de las mesetas {max(disp):.2%} < 1 %")

    # --- sec:memoria-local, Tabla tab:memoria (memoria_local.py, olvido_horizonte.py)
    ml = {}
    for n in (8, 10, 12):
        for r in leer(f"memoria_local_n{n}.csv"):
            th = round(float(r["Theta"]), 2)
            if r["magnitud"] == "salto":
                ml.setdefault((n, th, "saltos"), []).append(float(r["valor"]))
            else:
                ml[n, th, r["magnitud"]] = float(r["valor"])
    oh8 = leer("olvido_horizonte_n8.csv")

    def ohv(rows, th, mag, k):
        return float(next(r["valor"] for r in rows if round(float(r["Theta"]), 2) == th and r["magnitud"] == mag and r["k"] == k))
    ext = {(8, 0.0): ohv(oh8, 0.0, "meseta", ""), (8, 1.57): ohv(oh8, 1.57, "meseta", ""),
           (10, 0.0): ritmo(10, 1.0, "Th=0"), (10, 1.57): ritmo(10, 1.0, "Th=1.57"), (10, 3.14): ritmo(10, 1.0, "Th=3.14"),
           (12, 0.0): ritmo(12, 1.0, "Th=0"), (12, 1.57): ritmo(12, 1.0, "Th=1.57"), (12, 3.14): ritmo(12, 1.0, "Th=3.14")}
    tmem = {(8, 0.0): ("2,470", "1,173", "2,54e-2", "29,6", "29,7"), (8, 1.57): ("2,514", "1,213", "3,57e-2", "53,0", "53,2"),
            (8, 3.14): ("2,561", "1,254", "6,08e-2", "34,6", None),
            (10, 0.0): ("2,886", "1,161", "5,54e-3", "5,84", "5,84"), (10, 1.57): ("2,900", "1,174", "1,84e-2", "25,0", "25,0"),
            (10, 3.14): ("2,913", "1,186", "3,39e-2", "29,9", "29,9"),
            (12, 0.0): ("3,303", "1,149", "6,36e-3", "9,76", "9,76"), (12, 1.57): ("3,307", "1,152", "7,57e-3", "9,81", "9,83"),
            (12, 3.14): ("3,311", "1,156", "9,23e-3", "7,58", "7,59")}
    dif, Ds = [], []
    for (n, th), (ts0, tI, tg, tl, te) in tmem.items():
        et = f"tab:memoria n = {n}, Theta = {th}"
        sal = np.array(ml[n, th, "saltos"]); loc = sal[10:20].mean() if n == 12 else sal[15:30].mean()
        c(ts0, ml[n, th, "salto0"], f"{et}: salto inicial")
        c(tI, ml[n, th, "IAAbar"], f"{et}: I(A:Abar)")
        c(tg, ml[n, th, "gperp"], f"{et}: g_perp")
        c(tl, 1e4 * loc, f"{et}: meseta local")
        if te:
            c(te, 1e4 * ext[n, th], f"{et}: meseta extendida")
            dif.append(abs(loc / ext[n, th] - 1))
        SA = (ml[n, th, "S_rhoG"] + ml[n, th, "IAAbar"]) / 2  # S(rho_A) = S(rho_Abar) por la reflexión del anillo
        Ds.append(ml[n, th, "salto0"] - ml[n, th, "IAAbar"] - (n / 2 * np.log(2) - SA))
    d8 = [np.std(ml[8, th, "saltos"][15:30]) / np.mean(ml[8, th, "saltos"][15:30]) for th in (0.0, 1.57, 3.14)]
    chk.check(0.01 < min(d8) and max(d8) < 0.02, f"tab:memoria: dispersión de los saltos con n = 8 entre 1 y 2 % ({d8})")
    dif8 = max(abs(1e4 * np.mean(ml[8, th, "saltos"][15:30]) / (1e4 * ext[8, th]) - 1) for th in (0.0, 1.57))
    cota("0,6", 100 * dif8, "mesetas local y extendida en n = 8 a menos de un 0,6 %")
    fr = [(n / 2 * np.log(2) - (ml[n, th, "S_rhoG"] + ml[n, th, "IAAbar"]) / 2) / ml[n, th, "salto0"] for (n, th) in tmem]
    chk.check(min(fr) > 0.5, f"más de la mitad de Delta S_0 es el estado de Abar (mínimo {min(fr):.3f})")
    chk.check(min(Ds) > 0, f"D(rho_A||sigma_0) > 0 en todos los casos (mínimo {min(Ds):.1e})")
    cota("0,006", max(Ds), "D(rho_A||sigma_0) máximo")
    c("2,470", min(ml[k] for k in ml if k[2] == "salto0"), "salto inicial mínimo")
    c("3,311", max(ml[k] for k in ml if k[2] == "salto0"), "salto inicial máximo")
    c("1,149", min(ml[k] for k in ml if k[2] == "IAAbar"), "I(A:Abar) mínima")
    c("1,254", max(ml[k] for k in ml if k[2] == "IAAbar"), "I(A:Abar) máxima")
    c("0,9992", min(ml[k] for k in ml if k[2] == "cociente" and k[1] == 0.0), "cociente mínimo desde sigma_0 sin holonomía (cuerpo)")
    c("0,9994", max(ml[k] for k in ml if k[2] == "cociente" and k[1] == 0.0), "cociente máximo desde sigma_0 sin holonomía (cuerpo)")
    chk.check(all(ml[k] == 0.0 for k in ml if k[2] == "impar" and k[1] == 0.0), "parte impar desde sigma_0 nula sin holonomía (cuerpo)")
    c("2,470", min(ml[k] for k in ml if k[2] == "salto0" and k[1] == 0.0), "salto inicial mínimo sin holonomía (cuerpo)")
    c("3,303", max(ml[k] for k in ml if k[2] == "salto0" and k[1] == 0.0), "salto inicial máximo sin holonomía (cuerpo)")
    c("1,149", min(ml[k] for k in ml if k[2] == "IAAbar" and k[1] == 0.0), "I(A:Abar) mínima sin holonomía (cuerpo)")
    c("1,173", max(ml[k] for k in ml if k[2] == "IAAbar" and k[1] == 0.0), "I(A:Abar) máxima sin holonomía (cuerpo)")
    c("0,9986", min(ml[k] for k in ml if k[2] == "cociente"), "cociente mínimo de la ley desde sigma_0")
    c("0,9994", max(ml[k] for k in ml if k[2] == "cociente"), "cociente máximo de la ley desde sigma_0")
    imp = max(abs(ml[k]) for k in ml if k[2] == "impar")
    chk.check(esta("1e-9") and imp < 1e-9, f"parte impar desde sigma_0: {imp:.1e} < 1e-9 (citada en el texto)")
    vistas.add("1e-9")
    chk.check(max(dif) < 0.01, f"mesetas local y extendida a menos de un 1 % (máximo {max(dif):.2%})")
    for k, txt in ((0, "1,173"), (1, "8,81e-2"), (2, "4,57e-3"), (3, "2,00e-4"), (5, "3,4e-7")):
        c(txt, ohv(oh8, 0.0, "IAAbar", str(k)), f"I(A:Abar) memoria extendida n = 8, paso {k}")
    for k, txt in ((0, "0,548"), (5, "2,8e-4")):
        for h in ("coh_hor1", "coh_hor2"):
            c(txt, ohv(oh8, 0.0, h, str(k)), f"coherencia del horizonte n = 8, paso {k}, {h}")
    oh10 = leer("olvido_horizonte_n10_corto.csv")
    c("1,8e-6", ohv(oh10, 0.0, "IAAbar", "5"), "I(A:Abar) memoria extendida n = 10, paso 5")

    # --- sec:reloj-actualizado (olvido_reloj.py; reloj fijo de olvido_horizonte.py)
    cotas, I0, rat, D5, Dfin, Ifin, der, s1, cotas0 = [], [], [], [], [], [], [], [], []
    for n in (8, 10, 12):
        rr = leer(f"olvido_reloj_n{n}.csv")
        for th in sorted({r["Theta"] for r in rr}):
            def g(mag):
                return {r["k"]: float(r["valor"]) for r in rr if r["Theta"] == th and r["magnitud"] == mag}
            D = {int(k): v for k, v in g("D").items()}; I = {int(k): v for k, v in g("IAAbar").items()}
            cotas.append(g("cota")[""]); I0.append(cotas[-1] - I[0])
            if float(th) == 0.0:
                cotas0.append(cotas[-1])
            rat += [D[k] / D[k + 1] for k in range(1, 5)]; D5.append(D[5])
            Dfin.append(abs(D[max(D)])); Ifin.append(abs(I[max(I)])); der.append(max(g("deriva_VA").values()))
            if n == 8:
                s1.append((round(float(th), 2), g("salto")["1"]))
    c("1,149", min(cotas), "reloj actualizado: cota mínima")
    c("1,266", max(cotas), "reloj actualizado: cota máxima")
    c("1,149", min(cotas0), "reloj actualizado: cota mínima sin holonomía (cuerpo)")
    c("1,175", max(cotas0), "reloj actualizado: cota máxima sin holonomía (cuerpo)")
    cota("0,012", max(I0), "reloj actualizado: cota - I(A:Abar) máxima")
    chk.check(13 <= min(rat) < 14 and 21 < max(rat) <= 22.5, f"reloj actualizado: D_k/D_k+1 entre 13 y 22 ({min(rat):.2f}, {max(rat):.2f})")
    c("5,1e-7", min(D5), "reloj actualizado: D_5 mínima")
    c("2,1e-6", max(D5), "reloj actualizado: D_5 máxima")
    cota("2e-7", max(Dfin), "reloj actualizado: distancia final a la cota")
    chk.check(esta("1e-9") and max(Ifin) < 1e-9, f"reloj actualizado: I(A:Abar) final {max(Ifin):.1e} < 1e-9")
    vistas.add("1e-9")
    chk.check(esta("1e-7") and max(der) < 1e-7, f"reloj actualizado: deriva de las medias {max(der):.1e} < 1e-7")
    vistas.add("1e-7")
    for th, v in s1:
        if th in (0.0, 1.57):
            v0 = float(next(r["valor"] for r in oh8 if round(float(r["Theta"]), 2) == th and r["magnitud"] == "salto" and r["k"] == "1"))
            chk.check(abs(v - v0) < 1e-6, f"reloj actualizado n = 8, Theta = {th}: primer salto igual al del reloj fijo ({v:.6f}, {v0:.6f})")
    rr8 = leer("olvido_reloj_n8.csv")
    for th, t5, t30, tc in ((0.0, "1,187", "1,263", "1,175"), (1.57, "1,242", "1,378", "1,220")):
        sal = np.cumsum([float(r["valor"]) for r in oh8 if round(float(r["Theta"]), 2) == th and r["magnitud"] == "salto"])
        cc = float(next(r["valor"] for r in rr8 if round(float(r["Theta"]), 2) == th and r["magnitud"] == "cota"))
        c(t5, sal[4], f"reloj fijo n = 8, Theta = {th}: entropía producida en 5 pasos")
        c(t30, sal[29], f"reloj fijo n = 8, Theta = {th}: entropía producida en 30 pasos")
        c(tc, cc, f"reloj actualizado n = 8, Theta = {th}: cota")
        chk.check(sal[4] > cc, f"reloj fijo n = 8, Theta = {th}: supera la cota en el quinto paso")

    # --- Proposición prop:reloj-estabilidad (reloj_estabilidad.py)
    rr1, nL, obs, rmax, rmin, zen, dth = {}, [], [], [], [], [], []
    for n in (8, 10, 12):
        es = leer(f"reloj_estabilidad_n{n}.csv")
        def ge(th, mag):
            return [(float(r["tau"]), float(r["valor"])) for r in es if round(float(r["Theta"]), 2) == th and r["magnitud"] == mag]
        rr1[n] = ge(0.0, "r")[0][1]
        for th in (0.0, 1.57, 3.14):
            r_, nl_ = ge(th, "r")[0][1], ge(th, "normaL")[0][1]
            dth.append(abs(r_ - rr1[n])); dth.append(abs(ge(th, "rmin")[0][1] - ge(0.0, "rmin")[0][1]))
            chk.check(abs(r_ - nl_) < 1e-6, f"n = {n}, Theta = {th}: ||L|| = r ({nl_:.6f}, {r_:.6f})")
            nL.append(nl_); obs.append(ge(th, "salto5/salto6")[0][1])
            chk.check(obs[-1] > 1 / nl_**2, f"n = {n}, Theta = {th}: salto5/salto6 = {obs[-1]:.2f} > 1/||L||^2 = {1 / nl_**2:.2f}")
        sw = ge(0.0, "r_barrido"); ts, vs = np.array([t for t, _ in sw]), np.array([v for _, v in sw])
        chk.check(len(sw) == 120 and vs.max() < 1 and abs(ts[vs.argmax()] - 0.05) < 1e-9,
                  f"n = {n}: r < 1 en la malla de tau (máximo {vs.max():.5f} en tau = {ts[vs.argmax()]})")
        rmax.append(vs.max()); rmin.append(vs.min()); zen.append((1 - vs[0]) / 0.05**2)
    chk.check(max(dth) < 1e-6, f"espectro de L igual para los tres Theta (diferencia máxima {max(dth):.1e})")
    for n, txt in ((8, "0,254"), (10, "0,250"), (12, "0,243")):
        c(txt, rr1[n], f"||L|| con tau = 1, n = {n}")
    c("16,0", min(obs), "cociente de saltos 5 y 6 mínimo")
    c("22,6", max(obs), "cociente de saltos 5 y 6 máximo")
    c("15,5", min(1 / np.array(nL)**2), "1/||L||^2 mínimo")
    c("16,9", max(1 / np.array(nL)**2), "1/||L||^2 máximo")
    c("0,996", max(rmax), "r máximo en la malla (tau = 0,05)")
    c("0,996", min(rmax), "r en tau = 0,05, todos los tamaños")
    c("0,026", min(rmin), "r mínimo en la malla")
    c("1,54", min(zen), "(1 - r)/tau^2 en tau = 0,05, mínimo")
    c("1,58", max(zen), "(1 - r)/tau^2 en tau = 0,05, máximo")

    # --- Teorema teo:reloj-global: hipótesis sobre la sucesión (olvido_reloj.py con --tau 0.4)
    lmax, anch, tD, Dfin4, pas4 = {}, {}, [], [], []
    for n in (8, 10):
        for suf, tau in (("", 1.0), ("_tau0.4", 0.4)):
            rr = leer(f"olvido_reloj_n{n}{suf}.csv")
            for th in sorted({r["Theta"] for r in rr}):
                def g(mag):
                    return [float(r["valor"]) for r in rr if r["Theta"] == th and r["magnitud"] == mag]
                lm, an = g("lam_max"), g("anchura_lnrhoA")
                chk.check(max(lm) <= lm[0] + 1e-9, f"n = {n}, tau = {tau}, Theta = {th}: multiplicadores <= los de rho_G ({max(lm):.4f}, {lm[0]:.4f})")
                lmax[n] = max(lmax.get(n, 0), lm[0]); anch.setdefault(n, []).append(an[-1])
                if tau == 0.4:
                    tD.append((n, tau * an[-1])); Dfin4.append(abs(g("D")[-1])); pas4.append(len(g("D")) - 1)
                    chk.check(abs(g("D")[-1]) < 3e-7, f"n = {n}, tau = 0,4, Theta = {th}: llega a la cota ({g('D')[-1]:.1e})")
    c("0,908", lmax[8], "mayor multiplicador de rho_G, n = 8")
    c("0,822", lmax[10], "mayor multiplicador de rho_G, n = 10")
    for n, txt in ((8, "5,906"), (10, "7,720")):
        chk.check(max(anch[n]) - min(anch[n]) < 1e-3, f"n = {n}: anchura final igual en todos los casos")
        c(txt, anch[n][0], f"anchura final de ln rho_A, n = {n}")
    c("2,36", max(v for n, v in tD if n == 8), "tau Delta, n = 8, tau = 0,4")
    c("3,09", max(v for n, v in tD if n == 10), "tau Delta, n = 10, tau = 0,4")
    chk.check(max(v for _, v in tD) < np.pi, "tau Delta < pi con tau = 0,4")
    cota("3e-7", max(Dfin4), "distancia final a la cota con tau = 0,4")
    chk.check(min(pas4) == 44 and max(pas4) == 47, f"pasos con tau = 0,4 entre 44 y 47 ({pas4})")
    c("0,53", np.pi / anch[8][0], "pi/Delta, n = 8")
    c("0,41", np.pi / anch[10][0], "pi/Delta, n = 10")

    # --- Proposición prop:cota-multiplicadores (reloj_cota_multiplicadores.py)
    tal, tzz, ndir = [], [], {}
    for n, txt in ((8, "1,604"), (10, "1,609")):
        cm = leer(f"reloj_cota_multiplicadores_n{n}.csv")
        def gm(d, mag):
            return next(float(r["valor"]) for r in cm if r["dir"] == d and r["magnitud"] == mag)
        c(txt, gm("rhoG", "T"), f"T en la dirección de rho_G, n = {n}")
        chk.check(abs(gm("rhoG", "T") - gm("rhoG", "norma_lambda_hor")) < 1e-5, f"n = {n}: T(rho_G) = |lambda_hor(rho_G)|")
        dirs = sorted({r["dir"] for r in cm if r["magnitud"] == "t_cruce"})
        ndir[n] = len(dirs)
        chk.check(all(next(r["valor"] for r in cm if r["dir"] == d and r["magnitud"] == "t_cruce") != "" for d in dirs),
                  f"n = {n}: las {len(dirs)} direcciones cruzan S(rho_G)")
        chk.check(max(gm(d, "max_dS") for d in dirs) < 0, f"n = {n}: S_w decrece en toda la malla")
        tal += [gm(d, "t_cruce") for d in dirs if d.startswith("r")]
        tzz += [gm(d, "t_cruce") for d in ("+e2", "-e2", "+e5", "-e5")]
        chk.check(max(gm(d, "t_cruce") for d in dirs) == max(gm(d, "t_cruce") for d in ("+e2", "-e2", "+e5", "-e5")),
                  f"n = {n}: la dirección más lenta es la del ZZ puro")
    chk.check(ndir[8] == 72 and ndir[10] == 24, f"direcciones: {ndir}")
    c("11,1", max(tal), "t de cruce máximo de las direcciones al azar")
    chk.check(max(tzz) < 53, f"t de cruce del ZZ puro < 53 ({max(tzz):.2f})")
    so = leer("reloj_cota_multiplicadores_n8_sonda.csv")
    def gs(d):
        return float(next(r["valor"] for r in so if r["dir"] == d and r["magnitud"] == "t_cruce"))
    c("11,1", gs("e2+0,1e0"), "T con mezcla 0,1 (cota de la malla)")
    c("17,3", gs("e2+0,05e0"), "T con mezcla 0,05 (cota de la malla)")
    c("8,9", gs("e2+e5"), "T con los dos ZZ (cota de la malla)")

    # --- Proposición prop:certificado (reloj_certificado_sim.py --errores, reloj_certificado_error.py)
    ce = {r["magnitud"]: float(r["valor"]) for r in leer("reloj_certificado_sim_n8.csv")}
    chk.check(ce["certificado"] == 1, "n = 8: certificado P_D en Q")
    chk.check(ce["correccion_max"] > 0, "n = 8: la comprobación usa los cortes aflojados (--errores)")
    chk.check(ce["margen_Q"] == 0.02, "Q solo con S <= S_G - 0,02")
    c("1,03e-4", ce["holgura_minima"], "holgura mínima del certificado (x 1e-4)")
    chk.check(ce["holgura_minima"] >= 1e-4, "holgura >= 1e-4, el objetivo de las rondas")
    c("3,2e-7", ce["residuo_max"], "residuo máximo de las medias de los datos (x 1e-7)")
    c("7,3e-6", ce["correccion_max"], "corrección máxima de los cortes (x 1e-6)")
    for k, v in (("puntos", 12343), ("cortes_utiles", 748612), ("vertices_Q", 53920), ("facetas", 527586)):
        chk.check(ce[k] == v and str(v) in s, f"certificado: {k} = {ce[k]:.0f} ({v} en el texto)")
    er = {r["magnitud"]: float(r["valor"]) for r in leer("reloj_certificado_error_resumen_n8.csv")}
    chk.check(abs(er["correccion_max"] - ce["correccion_max"]) < 1e-15, "corrección máxima: la misma en los dos CSV")

    # --- §3.6: álgebra de los relojes (inclusiones_modulares.py)
    def im(nombre):
        return {(r["caso"], r["magnitud"]): float(r["valor"]) for r in leer(f"inclusiones_modulares_{nombre}.csv")}
    dos_pi = 2 * np.pi
    p1r, p1c, p3r, p2r, esc = [], [], [], [], []
    for t, ns_txt in (("T0", {8: ("0,631", "23,6", "0,398", "0,672", "0,6"), 10: ("0,763", "23,7", "0,583", "0,798", "1,6"),
                              12: ("0,835", "23,7", "0,697", "0,867", "1,6"), 14: ("0,879", "23,8", "0,772", "0,907", "2,1")}),
                      ("T0_D0", {8: ("0,750", "16,0", "0,563", "0,796", "1,1"), 10: ("0,841", "15,9", "0,707", "0,878", "1,6"),
                                 12: ("0,890", "15,9", "0,792", "0,921", "1,6"), 14: ("0,919", "15,8", "0,845", "0,945", "2,1")})):
        nn2 = []
        for n, (tev, tn2, ta1, tp, tL) in ns_txt.items():
            d = im(f"{t}_n{n}")
            casos = sorted({k[0] for k in d if k[0].startswith("L=")}, key=lambda x: float(x[2:]))
            ev = d[("L=0.6", "P3_ev0_max_re")] / dos_pi
            c(tev, ev, f"{t}, n = {n}: lambda_0 / 2 pi")
            c(tn2, n * n * (1 - ev), f"{t}, n = {n}: n^2 (1 - lambda_0 / 2 pi)")
            nn2.append(n * n * (1 - ev))
            c(ta1, d[("L=0.6", "P3_a0_Kh1_sobre_4pi2")], f"{t}, n = {n}: a_1")
            c(tp, -d[("L=1.1", "P2_cociente")], f"{t}, n = {n}: |c_P|")
            chk.check(d[("L=1.1", "P2_cociente")] < 0, f"{t}, n = {n}: signo de c_P negativo con el convenio del guion")
            # D1: espejo de D0, (a1_Kh0, a1_Kh1) / (-1, cos th1) igual a a0_Kh1
            th1 = 2 * np.pi / n
            chk.check(abs(d[("L=0.6", "P3_a1_Kh0_sobre_4pi2")] / -1 - d[("L=0.6", "P3_a0_Kh1_sobre_4pi2")]) < 1e-6
                      and abs(d[("L=0.6", "P3_a1_Kh1_sobre_4pi2")] / np.cos(th1) - d[("L=0.6", "P3_a0_Kh0_sobre_4pi2")] / -np.cos(th1)) < 1e-6,
                      f"{t}, n = {n}: i[Kh_1, C] es el espejo de i[Kh_0, C]")
            chk.check(d[("L=0.6", "P3_killing_pos")] == 2 and d[("L=0.6", "P3_killing_neg")] == 1
                      and d[("L=0.6", "P3_ev0_max_im")] < 1e-9, f"{t}, n = {n}: signatura (+,+,-) y autovalor real en los primarios")
            lor = [x for x in casos if d[(x, "P3_killing_pos")] == 2 and d[(x, "P3_ev0_max_im")] < 1e-9]
            c(tL, float(lor[-1][2:]), f"{t}, n = {n}: mayor corte L con signatura de Lorentz")
            chk.check(all(x in lor for x in casos[:casos.index(lor[-1]) + 1]), f"{t}, n = {n}: la ventana de Lorentz es un intervalo")
            chk.check(d[(casos[-1], "P3_killing_pos")] == 0, f"{t}, n = {n}: con el mayor corte el álgebra es compacta")
            p1r += [d[(x, "P1_residuo_max")] for x in casos]; p1c += [d[(x, "P1_desv_coef_max")] for x in casos]
            p3r.append(d[("L=0.6", "P3_residuo_D0C")]); p2r.append(d[("L=1.1", "P2_residuo")])
            esc.append(d[("estado", "escalera_peso_min")])
        lo, hi = ("23,6", "23,8") if t == "T0" else ("15,8", "16,0")
        c(lo, min(nn2), f"{t}: mínimo de n^2 (1 - lambda_0 / 2 pi)"); c(hi, max(nn2), f"{t}: máximo")
        chk.check(max(nn2) / min(nn2) - 1 < 0.0105, f"{t}: n^2 (1 - lambda_0/2pi) constante a un 1 % ({max(nn2)/min(nn2)-1:.4f})")
    cota("0,09", max(p1r), "P1: residuo máximo")
    cota("0,013", max(p1c), "P1: desviación máxima de los coeficientes")
    cota("0,11", max(p3r), "P3: residuo máximo del ajuste en los primarios")
    cota("0,10", max(p2r), "P2: residuo máximo con L = 1,1")
    cota("0,999", min(esc), "escalera: peso mínimo a un nivel", menor=False)
    for n in (10, 12):
        d5, d99 = im(f"f0.5_n{n}"), im(f"f0.99_n{n}")
        c("0,28", d5[("estado", "b")], f"b a 0,5 vmax, n = {n}")
        c("0,99", d5[("L=0.6", "P1_residuo_max")], f"0,5 vmax, n = {n}: residuo de P1")
        chk.check(all(d5[(x, "P3_killing_pos")] == 0 for x in ("L=0.6", "L=1.1")), f"0,5 vmax, n = {n}: álgebra compacta")
        c({10: "0,25", 12: "0,36"}[n], d99[("L=0.6", "P1_residuo_max")], f"0,99 vmax, n = {n}: residuo de P1")
        c({10: "0,664", 12: "0,692"}[n], d99[("L=0.6", "P3_ev0_max_re")] / dos_pi, f"0,99 vmax, n = {n}: lambda_0 / 2 pi")
        chk.check(d99[("L=0.6", "P3_ev0_max_re")] < im(f"T0_n{n}")[("L=0.6", "P3_ev0_max_re")], f"0,99 vmax, n = {n}: por debajo de T = 0")
    c("0,71", im("f0.5_n12")[("estado", "escalera_peso_min")], "0,5 vmax, n = 12: peso de la escalera")

    # --- cobertura
    faltan = sorted(set(en_tex) - vistas - set(OTROS))
    chk.check(not faltan, f"cobertura: números del texto sin comprobar ni motivo: {faltan}")
    sobran = sorted(k for k in OTROS if k not in en_tex)
    chk.check(not sobran, f"OTROS sin uso en el texto: {sobran}")
    print(f"\n{chk.count} comprobaciones, {chk.failures} fallos")
    sys.exit(1 if chk.failures else 0)


if __name__ == "__main__":
    main()

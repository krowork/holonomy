"""Invariancia de Lorentz emergente en el álgebra de los relojes modulares de las mitades del anillo.

Observadores: las n/2 mitades H_j = {j, ..., j+n/2-1} del anillo y sus hamiltonianos modulares completos
    Kh_j = K_{H_j} (x) I - I (x) K_{H_j complemento},   K_R = -ln rho_R,
con rho el estado global (fundamental del XXZ, o la máxima entropía térmica como control). Con estado puro, Kh_j |Omega> = 0.

Predicción de la teoría conforme (vacío del anillo; Bisognano-Wichmann / Hislop-Longo): Kh_j = (2 pi / v) int zeta_j T_00 con
zeta_j(x) = (n / 2 pi) sin(2 pi (x - j) / n), un elemento de sl(2) + sl(2). Sin parámetros:
  (P1) los Kh_j viven en un plano: Kh_j = a_j Kh_0 + b_j Kh_1, a_j = sin(th_1 - th_j)/sin th_1, b_j = sin th_j / sin th_1,
       th_j = 2 pi j / n;
  (P2) el conmutador de dos relojes es el momento: C = i[Kh_0, Kh_1] = 2 pi n sin(th_1) P, con P el momento de red respecto
       del fundamental, reducido módulo pi (los puntos de Fermi 0 y pi);
  (P3) {Kh_0, Kh_1, C} cierran un álgebra de Lie de dimensión 3 isomorfa a so(2,1) (Lorentz en 2+1): i ad_{Kh_0} tiene
       autovalores {0, +2 pi, -2 pi}, reales (boost, no rotación), y la forma de Killing tiene signatura (2 +, 1 -).
       Un álgebra compacta (rotaciones, so(3)) daría autovalores imaginarios y signatura (0, 3).
En dimensión finita ninguna de las tres puede ser exacta (un álgebra de matrices hermíticas cerrada es compacta): se evalúan
aplicadas a los estados bajos psi de H (sin el fundamental, que todas anulan) con E - E0 <= L niveles conformes 2 pi v/n,
como vectores (identidad) psi, con los operadores completos: sin truncar intermedios ni comprimir. Los ajustes libres son
mínimos cuadrados en esos vectores. Comprimir a un bloque V^+ X V da resultados que dependen del corte y no sirve.

Resultado (Delta = 1 y Delta = 0, n = 8..14; data/inclusiones_modulares_*.csv):
  - Kh_0 lleva los estados bajos exactamente a +-1 nivel conforme (peso >= 0,999 en n = 8, 10, 12): es un operador escalera.
  - P1: residuo 0,02-0,08 y coeficientes a menos de 0,012 de los predichos, en todos los n y cortes.
  - P3 en los primarios (L = 0,6): signatura (+2,-1) y autovalor real; 1 - ev/2pi = c/n^2 con c = 23,6-23,8 (Delta=1) y
    15,8-16,0 (Delta=0), constante en n = 8..14: tiende a 2 pi. El coeficiente de Kh_1 tiende a 1 como 1/n^2.
  - P2 (L = 1,1): |cociente| 0,67 -> 0,91 (Delta=1) y 0,80 -> 0,94 (Delta=0), correcciones ~1/n^2.
  - Ventana: al subir L el álgebra ajustada se vuelve compacta (Killing (0,-3)); el corte en que ocurre sube con n.
  - Control térmico: a 0,5 vmax (b = 0,28) no hay plano (P1 residuo 0,99) y el álgebra es compacta; a 0,99 vmax, intermedio
    y peor con n.

Estados: --estado T0 (fundamental de H = sum XX + YY + Delta ZZ, --delta, por defecto 1) o --estado f=0.99 (máxima entropía
de la familia isótropa a f vmax, n <= 12; control: con b finito no hay sl(2)).

Escribe data/inclusiones_modulares_<estado>_n<n>.csv en formato largo (caso, magnitud, valor).

Uso: .venv/bin/python scripts/inclusiones_modulares.py --n 12 [--estado T0] [--delta 1] [--m 60]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "6")
import sys
import csv
import importlib.util
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh


def arg(nombre, defecto, tipo=float):
    return tipo(sys.argv[sys.argv.index(nombre) + 1]) if nombre in sys.argv else defecto


n = arg("--n", 12, int)
estado = arg("--estado", "T0", str)
delta = arg("--delta", 1.0)
mmax = arg("--m", 60, int)
pcorte = arg("--pcorte", 1e-30)
h = n // 2
D = 2**n
FILAS = []


def reg(caso, magnitud, valor):
    FILAS.append((caso, magnitud, f"{float(valor):.10g}"))


# ------------------------------------------------------------------ H, traslación (bit q del índice = sitio q)
idx = np.arange(D)
bits = (idx[:, None] >> np.arange(n)[None, :]) & 1
zz = sum((1 - 2 * bits[:, i]) * (1 - 2 * bits[:, (i + 1) % n]) for i in range(n)).astype(float)
filas, cols = [], []
for i in range(n):
    j = (i + 1) % n
    dif = bits[:, i] != bits[:, j]
    s = idx[dif]
    filas.append(s); cols.append(s ^ ((1 << i) | (1 << j)))
filas, cols = np.concatenate(filas), np.concatenate(cols)
H = sp.csr_matrix((2.0 * np.ones(len(filas)), (filas, cols)), shape=(D, D)) + delta * sp.diags(zz)  # XX+YY = 2(s+s- + s-s+)


def rotl(i, k=1):
    k %= n
    return ((i << k) | (i >> (n - k))) & (D - 1)


# S: lleva el sitio q al q+1; (S psi)[k] = psi[rotr(k)]
S = sp.csr_matrix((np.ones(D), (rotl(idx), idx)), shape=(D, D))


def trasl(V, j):
    """S^j V."""
    return V[rotl(idx, -j)] if j % n else V


# estados bajos: H + eps i(S - S^+) separa los momentos +-k degenerados sin mover energías más de ~eps
eps = 1e-4
Hk = H.astype(complex) + eps * 1j * (S - S.T)
E, V = eigsh(Hk, k=mmax, which="SA", tol=1e-12)
Q, _ = np.linalg.qr(V)  # eigsh no da vectores ortonormales dentro de los multipletes degenerados: Rayleigh-Ritz
E, W = np.linalg.eigh(Q.conj().T @ (Hk @ Q))
V = Q @ W
Et = np.real(np.einsum("im,im->m", V.conj(), H @ V))
k = np.angle(np.einsum("im,im->m", V.conj(), S @ V))
dk = k - k[0]
P = dk - np.pi * np.round(dk / np.pi)  # momento conforme: respecto del punto de Fermi más cercano (0 o pi)
P = (P + np.pi / 2) % np.pi - np.pi / 2

# ------------------------------------------------------------------ K de la mitad H_0 = {0..h-1} (bits bajos) y su complemento
if estado == "T0":
    psi = V[:, 0]
    # quitar la fase y la mezcla de eps: el fundamental del anillo par es único; usamos el de H exacto
    e0, v0 = eigsh(H, k=1, which="SA", tol=1e-14)
    psi = v0[:, 0].real
    M = psi.reshape(2**(n - h), 2**h)  # fila = complemento (bits altos), columna = H_0 (bits bajos)
    U, s, Vh = np.linalg.svd(M)
    p = np.maximum(s**2, pcorte)
    lp = -np.log(p)
    KA = (Vh.T * lp) @ Vh.conj()           # rho_A = Vh^T S^2 Vh^*
    KC = (U * lp) @ U.conj().T             # rho_C = U S^2 U^+
    reg("estado", "p_min", s.min()**2)
    print(f"n={n} T0 Delta={delta}: E0={e0[0]:.8f}, p_min={s.min()**2:.3e} (corte {pcorte:.0e})", flush=True)
else:
    f = float(estado.split("=")[1])
    spec = importlib.util.spec_from_file_location("mp", Path(__file__).with_name("markov_pegado.py"))
    mp = importlib.util.module_from_spec(spec); spec.loader.exec_module(mp)
    E0g = min(np.linalg.eigvalsh(-(a + c)).min() for a, b, c in mp.BLK)
    x, _ = mp.maxent(f * (-E0g / (3 * n)), 0.0)
    rho, _ = mp.rho_global(x)
    T = rho.reshape(2**(n - h), 2**h, 2**(n - h), 2**h)
    rA = np.einsum("xbxc->bc", T); rC = np.einsum("xbyb->xy", T)

    def menoslog(r):
        q, W = np.linalg.eigh((r + r.conj().T) / 2)
        return (W * -np.log(q)) @ W.conj().T
    KA, KC = menoslog(rA), menoslog(rC)
    del rho, T
    print(f"n={n} {estado}: b={abs(x[0]):.4f}", flush=True)
    reg("estado", "b", abs(x[0]))


def Kh0(W):
    """(K_A (x) I - I (x) K_C) W, W de forma (D, m)."""
    m = W.shape[1]
    T = W.reshape(2**(n - h), 2**h, m)
    return (np.einsum("ab,xbm->xam", KA, T) - np.einsum("xy,ybm->xbm", KC, T)).reshape(D, m)


def Kh(j, W):
    """Kh_j = S^j Kh_0 S^-j."""
    return trasl(Kh0(trasl(W, -j)), j)


if estado == "T0":
    res0 = np.linalg.norm(Kh0(psi[:, None])) / np.linalg.norm(KA)
    print(f"   |Kh_0 Omega| / |K_A| = {res0:.2e}")
    reg("estado", "Kh0_Omega", res0)


# ------------------------------------------------------------------ identidades aplicadas a los estados bajos
def ajuste(Y, base):
    """Mínimos cuadrados de Y (D x m) en span(base + Psi) con la norma de los vectores; coeficientes y residuo relativo."""
    B = np.stack([x.ravel() for x in base], axis=1)
    c, *_ = np.linalg.lstsq(B, Y.ravel(), rcond=None)
    return c, np.linalg.norm(Y.ravel() - B @ c) / np.linalg.norm(Y)


def Cop(W):
    return 1j * (Kh(0, Kh(1, W)) - Kh(1, Kh(0, W)))


ths = 2 * np.pi * np.arange(h) / n
vs = 2 * np.pi if delta == 1 else 4 * np.pi * np.sqrt(1 - delta**2) / (2 * np.arccos(delta))  # Bethe, J = 4
nivel = 2 * np.pi * vs / n  # separación de niveles conformes (solo fija los cortes; las predicciones no dependen de v)
pred2 = 2 * np.pi * n * np.sin(ths[1])
cortesL = [L for L in (0.6, 1.1, 1.6, 2.1, 2.6) if (E - E[0] > L * nivel).any()]
print(f"   nivel conforme 2 pi v/n = {nivel:.4f}; estados bajos hasta {(E[-1]-E[0])/nivel:.2f} niveles", flush=True)
# escalera: peso de Kh_0 phi, con phi el primer multiplete excitado, en los estados a un nivel conforme de phi (+-0,5)
pri = np.nonzero(np.abs(E - E[1]) < 1e-3)[0]
Wp = Kh(0, V[:, pri])
amp = np.abs(V.conj().T @ Wp)**2
ventana = np.abs(E - E[1] - nivel) <= 0.5 * nivel
pesc = (amp[ventana].sum(axis=0) / (np.abs(Wp)**2).sum(axis=0)).min()
reg("estado", "escalera_peso_min", pesc); reg("estado", "primario_E_niveles", (E[1] - E[0]) / nivel)
print(f"   escalera: peso mínimo de Kh_0 phi a un nivel de phi = {pesc:.4f} ({len(pri)} estados de phi,"
      f" E_phi - E0 = {(E[1]-E[0])/nivel:.3f} niveles)", flush=True)
for L in cortesL:
    sel = np.nonzero((E - E[0] <= L * nivel) & (np.arange(len(E)) > 0))[0]
    if len(sel) == 0:
        continue
    Psi = V[:, sel]
    caso = f"L={L}"
    K0, K1 = Kh(0, Psi), Kh(1, Psi)
    # (P1) plano
    r1, dev1 = [], []
    for j in range(2, h):
        cf, r = ajuste(Kh(j, Psi), [K0, K1, Psi])
        pred = np.array([np.sin(ths[1] - ths[j]), np.sin(ths[j])]) / np.sin(ths[1])
        r1.append(r); dev1.append(np.abs(cf[:2].real - pred).max())
    # (P2) conmutador = momento
    CP = Cop(Psi)
    cf2, r2 = ajuste(CP, [Psi * P[sel]])
    # (P3) álgebra {Kh0, Kh1, C}: ajuste libre y predicción sin parámetros
    D0 = 1j * (Kh(0, CP) - Cop(K0))
    D1 = 1j * (Kh(1, CP) - Cop(K1))
    a0, r30 = ajuste(D0, [K0, K1, CP, Psi])
    a1, r31 = ajuste(D1, [K0, K1, CP, Psi])
    rpred = np.linalg.norm(D0 - 4 * np.pi**2 * (K1 - np.cos(ths[1]) * K0)) / np.linalg.norm(D0)
    a0, a1 = a0[:3].real, a1[:3].real
    ad0 = np.array([[0, 0, a0[0]], [0, 0, a0[1]], [0, 1, a0[2]]])
    ad1 = np.array([[0, 0, a1[0]], [0, 0, a1[1]], [-1, 0, a1[2]]])
    adC = np.column_stack([-a0, -a1, np.zeros(3)])
    ads = [ad0, ad1, adC]
    sig = np.linalg.eigvalsh(np.array([[np.trace(x @ y) for y in ads] for x in ads]))
    ev0 = np.linalg.eigvals(ad0); ev0 = ev0[np.argsort(-ev0.real)]
    for nom, val in (("estados", len(sel)), ("P1_residuo_max", max(r1)), ("P1_desv_coef_max", max(dev1)),
                     ("P2_residuo", r2), ("P2_cociente", cf2[0].real / pred2),
                     ("P3_residuo_D0C", r30), ("P3_residuo_D1C", r31), ("P3_residuo_prediccion", rpred),
                     ("P3_a0_Kh0_sobre_4pi2", a0[0] / (4 * np.pi**2)), ("P3_a0_Kh1_sobre_4pi2", a0[1] / (4 * np.pi**2)),
                     ("P3_a1_Kh0_sobre_4pi2", a1[0] / (4 * np.pi**2)), ("P3_a1_Kh1_sobre_4pi2", a1[1] / (4 * np.pi**2)),
                     ("P3_ev0_max_re", ev0[0].real), ("P3_ev0_max_im", abs(ev0[0].imag)),
                     ("P3_killing_pos", (sig > 0).sum()), ("P3_killing_neg", (sig < 0).sum())):
        reg(caso, nom, val)
    print(f"   E-E0 <= {L} niv. ({len(sel):3d} estados): P1 res {max(r1):.4f} coef {max(dev1):.4f}"
          f" | P2 res {r2:.3f} cociente {cf2[0].real/pred2:+.3f}"
          f" | P3 res {r30:.3f}/{r31:.3f}, pred. {rpred:.3f}; a0/4pi2 = ({a0[0]/(4*np.pi**2):+.3f}, {a0[1]/(4*np.pi**2):+.3f},"
          f" {a0[2]/(4*np.pi**2):+.3f}) [pred ({-np.cos(ths[1]):+.3f}, +1, 0)]; i ad_0 / 2pi ="
          f" {np.array2string(ev0/(2*np.pi), precision=3)}; Killing (+{(sig > 0).sum()},-{(sig < 0).sum()})", flush=True)

out = Path(__file__).resolve().parent.parent / "data" / f"inclusiones_modulares_{estado.replace('=', '')}{'' if delta == 1 else f'_D{delta:g}'}_n{n}.csv"
with open(out, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(("caso", "magnitud", "valor")); w.writerows(FILAS)
print(f"   -> {out.name}")

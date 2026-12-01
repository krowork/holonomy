"""Teorema principal para todo n >= 21, con las cotas uniformes de Z26 (sensibilidad_celda3.tex, apéndice de
uniformidad; celda_k_notas.md, 9.22 y 9.41).

Datos uniformes en n (certifica_tO.py, intervalos): en el polidisco |eps| <= eps_a, |x| <= t',
    |e(x) - (-1 + x.o)| <= A_e(n) = W + q/n,   |chi(c; eps)| <= M_chi(n) = (2W + 2q/n)/t'^2   (|c| = 1),
con (eps_a, t', W, q) de la tabla de abajo. A_e y M_chi decrecen con n.
1. Positividad. La hessiana de orden K = 8 de n = 21 es universal para todo n >= 21 (Corolario de universalidad).
   chi_W(eps) >= eps^4 lambda_min(J_K(eps)) / (2 sigma_max(B)^2) - M_chi r^{K+1}/(1 - r),  r = eps/eps_a,
   con J_K la serie graduada truncada (n18_intervalos.lam_inf sin la cola de Bauer-Fike) y el resto de Cauchy de Z26.
2. Newton-Kantorovich sin graduar (n18_intervalos.newton) con A_e(n) en lugar de la constante de Bauer-Fike.
3. Monotonía en n: D_W, |p_E - 1| y |chi(Theta) - chi(0)| llevan r^{n-c} y A_e(n), que decrecen con n; L y beta solo
   mejoran. Así, si las condiciones valen en n = 21, valen para todo n >= 21.
Uso: python scripts/uniforme_intervalos.py ichi21.npz
"""
import os
import sys

import mpmath as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv = sys.argv
sys.argv = [_argv[0], 'x', '21']
import n18_intervalos as NI  # noqa: E402
sys.argv = _argv

KI, U, ub, gam = NI.KI, NI.U, NI.ub, NI.gam
N0 = 21
# (eps_a, t', W, q): extremos superiores certificados por certifica_tO.py (parámetros de Z17)
PARAMS = [(7e-3, 3e-3, 4.130774e-4, 1.025053e-2), (6.5e-3, 4e-3, 3.983563e-4, 9.882595e-3),
          (6e-3, 5e-3, 3.838981e-4, 9.521427e-3), (5e-3, 6e-3, 3.214941e-4, 7.950916e-3),
          (4e-3, 8e-3, 2.958316e-4, 7.312973e-3)]


def lam_trunc(S, el, er):
    """Cota inferior de lambda_min(J_K(eps)) en [el, er]: la serie truncada, sin cola (redondeo y derivada)."""
    K = S['K']
    k = np.arange(K + 1)
    pe = KI.Pot(el, -60, 60); pr = KI.Pot(er, -60, 60)
    e2 = S['he']
    p2 = k[None, None, :] - e2[..., None]
    J0 = -(S['h0'] * pe(p2.clip(0), 'mid')).sum(-1)
    J0 = (J0 + J0.T) / 2
    EJ = ub(((S['h0r'] + gam(K + 4) * np.abs(S['h0'])) * pe(p2.clip(0))).sum(-1)) + 2 * U * np.abs(J0)
    lam_l = KI.lmin_cert(J0)
    dJ = ub((S['h0a'] * np.where(p2 >= 1, p2 * pr((p2 - 1).clip(0)), 0)).sum(-1))
    pert = ub(np.linalg.norm(ub(EJ + (er - el) * dJ)))
    return (lam_l - pert) - 2 * U * (abs(lam_l) + pert)


def kappa_unif(S, el, er, ea, Mchi):
    lam = mp.mpf(lam_trunc(S, el, er))
    sig = (1 + mp.mpf(er) * S['nB1']) ** 2
    r = mp.mpf(er) / ea
    cola = Mchi * r ** (S['K'] + 1) / (1 - r)
    # chi >= el^4 lam/(2 sig) - cola  =>  kappa = (lam/(2 sig)) - cola/el^4
    return (lam / (2 * sig) - cola / mp.mpf(el) ** 4) * (1 - mp.mpf(10) ** -20)


def newton_unif(ea, tp, Ae, el, er, kap, n):
    """Las condiciones de n18_intervalos.newton con A_e uniforme (sin el polidisco de Bauer-Fike)."""
    ea, tp, Ae = mp.mpf(ea), mp.mpf(tp), mp.mpf(Ae)
    L = 216 * Ae / tp ** 3
    E_l, E_r = mp.mpf(el), mp.mpf(er)
    r = E_r / ea
    Dw = (2 * Ae / tp) * r ** (n - 2) / (1 - r)
    dchi = 4 * Ae / tp ** 2 * r ** (n - 4) / (1 - r)
    kk = kap * E_l ** 4 - dchi
    if kk <= 0:
        return False, None
    beta = 1 / (2 * kk)
    pE1 = 2 * Ae * r ** n / (1 - r) / NI.TAUH
    F = lambda d: Dw + (pE1 + (beta * d ** 2 + mp.mpf(3) / 5 * L * (2 * beta * d) ** 3) / NI.TAUH) * NI.TAUN
    d = Dw + pE1 * NI.TAUN
    for _ in range(6):
        d = F(d)
    d = d * (1 + mp.mpf(10) ** -15)
    if not F(d) <= d:
        return False, None
    x = 2 * beta * d
    h = beta ** 2 * L * d
    defE = (x * d / 2 + mp.mpf(3) / 5 * L * x ** 3) / NI.TAUH
    return (h <= mp.mpf(1) / 2 and x <= tp / 2), (h, defE)


def radio(S, ea, tp, W, q, n=N0):
    Ae = W + q / n
    Mchi = (2 * W + 2 * q / n) / tp ** 2
    el, kmin, ult = 1e-30, mp.inf, None
    while True:
        er = el * 1.01
        kap = kappa_unif(S, el, er, ea, Mchi)
        ok, info = (False, None) if kap <= 0 else newton_unif(ea, tp, Ae, el, er, kap, n)
        if not ok:
            return el, kmin, ult
        kmin = min(kmin, kap)
        ult = info
        el = er


def b4_inf(n):
    """Cota inferior de 4|b0(n)|. n = 21: b0_flotante.py (99128,05). n >= 24: los sumandos de b0 tienen todos el
    signo (-1)^(n-1) (Corolario de b0), así que |b0| >= |B(c0 -> c1)| >= N (8/3) 3^{-N}: el barrido A_k, C_k, C_k
    celda a celda (paredes 3, 3, (2, 4, 3)...) tiene peso (8/3) 3^{-N}, y sus N rotaciones por celdas son caminos
    distintos (9.42)."""
    if n == 21:
        return mp.mpf('99128.05')
    N = n // 3
    return 4 * N * mp.mpf(8) / 3 * mp.mpf(3) ** (-N) * (1 - mp.mpf(10) ** -15)


def eps_estrella(S, ea, tp, W, q, n, e_max):
    """Mayor eps <= e_max con deficit < principal/2 en todos los intervalos de (1e-30, eps]."""
    Ae = W + q / n
    Mchi = (2 * W + 2 * q / n) / tp ** 2
    B4 = b4_inf(n)
    el = 1e-30
    while el < e_max:
        er = min(el * 1.01, e_max)
        kap = kappa_unif(S, el, er, ea, Mchi)
        ok, info = (False, None) if kap <= 0 else newton_unif(ea, tp, Ae, el, er, kap, n)
        if not ok:
            return el
        princ2 = B4 * mp.mpf(el) ** n / (2 * n * (mp.mpf(2) / 3 + 2 * mp.mpf(S['c2']) * mp.mpf(er) ** 2))
        if not info[1] < princ2:
            return el
        el = er
    return e_max


if __name__ == "__main__":
    S = NI.carga(sys.argv[1])
    print(f"hessiana universal (n = 21), K = {S['K']}", flush=True)
    estrella = 'estrella' in sys.argv
    best = None
    for ea, tp, W, q in (PARAMS[:1] if estrella else PARAMS):
        e, kmin, ult = radio(S, ea, tp, W, q)
        print(f"  eps_a = {ea:g}, t' = {tp:g}: A_e(21) <= {W + q / 21:.4e}, M_chi(21) <= {(2*W + 2*q/21)/tp**2:.2f}; "
              f"vale en [1e-30, {e:.4e}], kappa >= {float(kmin):.4e}, h en el borde = {float(ult[0]) if ult else float('nan'):.3f}",
              flush=True)
        if best is None or e > best[0]:
            best = (e, ea, tp)
    print(f"RIGUROSO (n >= 21, por monotonía en n): el Teorema principal vale para 0 < eps <= {best[0]:.4e} "
          f"(eps_a = {best[1]:g}, t' = {best[2]:g})")
    if estrella:
        # Para n >= 24 y eps <= eps_U, el déficit de n + 3 es <= r^6 el de n y el principal gana el^3/3; como
        # er^6/el^3 <= eps_a^6/3, la condición déficit < principal/2 se hereda de n a n + 3: basta n = 21 y 24.
        ea, tp, W, q = PARAMS[0]
        eU = best[0]
        assert (mp.mpf(eU) * mp.mpf(1.01) ** 2) ** 3 <= mp.mpf(ea) ** 6 / 3   # er^6 / el^3 <= ea^6 / 3
        for n in (21, 24, 27, 30, 45, 60, 120):
            print(f"  n={n}: eps* >= {eps_estrella(S, ea, tp, W, q, n, eU):.4e}  (4|b0| >= {float(b4_inf(n)):.3e})", flush=True)

"""n = 18 con aritmética de intervalos: positividad de chi y Newton-Kantorovich sin graduar (z23_kantorovich.py).

1. Positividad. Con la hessiana en Theta = 0 hasta orden K (serie_intervalos.py ... D=K+2, con radios), en las
   coordenadas y de la base graduada B(eps) = B0 + eps B1 (B0 ortonormal, ||B1||_F = 3,127):
      chi_x(eps) >= eps^4 lambda_min(J(eps)) / (2 sigma_max(B(eps))^2),   sigma_max(B) <= 1 + eps ||B1||_F,
   con J = S^{-1}(-Hess_y)S^{-1} la matriz graduada de kantorovich_series.py (S = diag(1, eps, eps^2)).
   lambda_min(J) se acota por intervalos como en kantorovich_intervalos.py (LDL^T exacto + Weyl con radios,
   redondeo, derivada y la cola de Cauchy del polidisco (eps_a, R)). Da kappa(intervalo) con chi >= kappa eps^4.
2. Newton-Kantorovich sin graduar (Sección sin graduar del artículo) en intervalos [el, el*1,01] desde 1e-30,
   en mpmath, con el kappa certificado de cada intervalo en lugar de kappa' = 1,337e-3: D, |chi(Theta)-chi(0)|,
   |p_E - 1| en er; kappa el^4 en el; el déficit con un punto fijo verificado (supersolución); y el déficit frente
   al principal 4|b0| el^18 / (18 (2/3 + 2 c2 er^2)) con 4|b0| >= 20789,15 (b0_flotante.py: sumandos del mismo
   signo, error relativo < 1e-12).
Uso: python scripts/n18_intervalos.py ichi18.npz [n=18]
También vale para n = 21 (hessiana de serie_intervalos.py 21 8 x.npz 1 D=10, universal para todo n >= 21 por el
Corolario de universalidad): cambian 4|b0| (B4_INF), el polidisco (eps_a) y los parámetros de z23. Con n >= 24, la
misma hessiana (universal) con el polidisco de cada n, y 4|b0| del Lema del barrido.
"""
import os
import sys

import mpmath as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv, sys.argv = sys.argv, sys.argv[:1]
import kantorovich_series as KS  # noqa: E402
import kantorovich_intervalos as KI  # noqa: E402
import newton_graduado as NG  # noqa: E402
from serie_intervalos import gam, U  # noqa: E402
sys.argv = _argv

mp.mp.prec = 120
n = int(sys.argv[2]) if len(sys.argv) > 2 else 18
B4_INF = {18: mp.mpf('20789.15'), 21: mp.mpf('99128.05')}.get(n)        # 4|b0| >= ... (b0_flotante.py n; redondeado hacia abajo)
if B4_INF is None and n >= 24:                       # Lema del barrido: 4|b0| >= 4 N (8/3) 3^{-N} (barrido.py)
    B4_INF = 4 * (n // 3) * mp.mpf(8) / 3 * mp.mpf(3) ** (-(n // 3)) * (1 - mp.mpf(10) ** -15)
EPS_A = {18: 0.015, 21: 0.014}.get(n, 0.29 / n)             # polidisco de lam_inf: n * Amp < 1 - R[2]
TAUH = mp.mpf(3) / 5                 # |tau_h| >= 0,6
TAUN = mp.mpf(1)                     # ||tau||_HS <= 1
ub = KI.ub


def carga(fn):
    z = np.load(fn)
    K = int(z['K'])
    B0 = NG.base_explicita(0.0); B1 = NG.base_explicita(1.0) - B0
    rB1 = 16 * U * np.abs(B1); rB0 = np.zeros_like(B0)
    X, Xr = z['hess'][0], z['hess_r'][0]
    out_m = np.zeros_like(X); out_r = np.zeros(X.shape)
    for sel in range(4):
        Ym, Yr = X, Xr
        for i in range(2):
            b1 = (sel >> i) & 1
            Ym, Yr = KI.contraer(Ym, Yr, B1 if b1 else B0, rB1 if b1 else rB0, i)
        sh = bin(sel).count('1')
        out_m[..., sh:] += Ym[..., :K + 1 - sh]
        out_r[..., sh:] = (out_r[..., sh:] + Yr[..., :K + 1 - sh] + U * np.abs(out_m[..., sh:])) * KI.FU
    h0 = np.real(out_m); h0r = out_r
    e2 = KS.exponentes(2)
    k = np.arange(K + 1)
    mask = k[None, None, :] < e2[..., None]
    viol = (np.abs(h0) * mask / (h0r + 1e-300)).max()
    h0 = np.where(mask, 0, h0); h0r = np.where(mask, 0, h0r)
    E = z['E'][0]; Er = z['E_r'][0]
    c2 = (abs(np.real(E[2])) + Er[2]) * KI.FU
    return dict(K=K, h0=h0, h0r=h0r, h0a=(np.abs(h0) + h0r) * KI.FU, he=e2, viol=viol, c2=c2,
                nB1=np.linalg.norm(B1) * KI.FU)


def lam_inf(S, el, er, eps_a, R):
    """Cota inferior de lambda_min(J(eps)) en [el, er] (Theta = 0)."""
    K = S['K']
    Rv = np.array([R[0]] * 8 + [R[1]] * 2 + [R[2]] * 4)
    s2 = mp.sqrt(2)
    Amp = 2 * s2 * eps_a + 8 * mp.mpf(R[0]) / s2 + 2 * mp.mpf(R[1]) / s2 + mp.mpf(eps_a) * R[2] * (2 + mp.mpf(2) / 3)
    assert n * Amp < 1 - mp.mpf(R[2])
    A = KI.fu(Amp)
    rr = mp.mpf(er) / eps_a
    cola = KI.fu(rr ** (K + 1) / (1 - rr))
    k = np.arange(K + 1)
    pe = KI.Pot(el, -60, 60); pr = KI.Pot(er, -60, 60)
    sup_pot = lambda p: np.where(np.asarray(p) < 0, pe(np.clip(p, -60, 60)), pr(np.clip(p, -60, 60)))
    e2 = S['he']
    p2 = k[None, None, :] - e2[..., None]
    J0 = -(S['h0'] * pe(p2.clip(0), 'mid')).sum(-1)
    J0 = (J0 + J0.T) / 2
    EJ = ub(((S['h0r'] + gam(K + 4) * np.abs(S['h0'])) * pe(p2.clip(0))).sum(-1)) + 2 * U * np.abs(J0)
    lam_l = KI.lmin_cert(J0)
    dJ = ub((S['h0a'] * np.where(p2 >= 1, p2 * pr((p2 - 1).clip(0)), 0)).sum(-1))
    colaJ = ub((1 + np.eye(14)) * A / np.outer(Rv, Rv) * cola * sup_pot(-e2))
    pert = ub(np.linalg.norm(ub(EJ + (er - el) * dJ + colaJ)))
    return (lam_l - pert) - 2 * U * (abs(lam_l) + pert), J0


def kappa_inf(S, el, er, eps_a, R):
    lam, _ = lam_inf(S, el, er, eps_a, R)
    sig = (1 + mp.mpf(er) * S['nB1']) ** 2
    return mp.mpf(lam) / (2 * sig) * (1 - mp.mpf(10) ** -20)


def z23_params():
    """Los (eps_a, t', A_e) que elige z23_kantorovich.py para n = 18 (mejor radio en su rejilla)."""
    import contextlib
    import io
    s2 = 2 ** 0.5
    sys.argv = sys.argv[:1]
    with contextlib.redirect_stdout(io.StringIO()):
        import z23_kantorovich as Z
    best = None
    for ea in np.linspace(0.05, 0.95, 19) / (2 * s2 * n):
        tp = (1 - 1e-9) / n - 2 * s2 * ea
        Ae = 2 * s2 * ea + 2 * tp
        f = io.StringIO()
        with contextlib.redirect_stdout(f):
            Z.analiza(n, ea, tp, Ae, 0.002674 / 2, 'x')
        out = f.getvalue()
        if 'vale en' in out:
            emax = float(out.split(', ')[1].split(']')[0])
            if best is None or emax > best[0]:
                best = (emax, ea, tp)
    return best[1], best[2]


def newton(S, ea, tp, el, er, kap):
    """Condiciones de Kantorovich sin graduar en [el, er] (mpmath). Devuelve (vale, h, deficit, principal/2)."""
    ea, tp = mp.mpf(ea), mp.mpf(tp)
    s2 = mp.sqrt(2)
    assert 2 * s2 * n * ea + n * tp < 1                 # polidisco de Bauer-Fike
    Ae = 2 * s2 * ea + 2 * tp
    L = 216 * Ae / tp ** 3
    E_l, E_r = mp.mpf(el), mp.mpf(er)
    r = E_r / ea
    Dw = (2 * Ae / tp) * r ** (n - 2) / (1 - r)
    dchi = 4 * Ae / tp ** 2 * r ** (n - 4) / (1 - r)
    kk = kap * E_l ** 4 - dchi
    if kk <= 0:
        return False, None, None, None
    beta = 1 / (2 * kk)
    pE1 = 2 * Ae * r ** n / (1 - r) / TAUH
    F = lambda d: Dw + (pE1 + (beta * d ** 2 + mp.mpf(3) / 5 * L * (2 * beta * d) ** 3) / TAUH) * TAUN
    d = Dw + pE1 * TAUN
    for _ in range(6):
        d = F(d)
    d = d * (1 + mp.mpf(10) ** -15)
    if not F(d) <= d:                                  # supersolución: cota válida de d
        return False, None, None, None
    x = 2 * beta * d
    h = beta ** 2 * L * d
    defE = (x * d / 2 + mp.mpf(3) / 5 * L * x ** 3) / TAUH
    if B4_INF is None:                                  # sin 4|b0|: solo el radio de Kantorovich
        return (h <= mp.mpf(1) / 2 and x <= tp / 2), h, defE, mp.inf
    princ = B4_INF * E_l ** n / (n * (mp.mpf(2) / 3 + 2 * mp.mpf(S['c2']) * E_r ** 2))
    return (h <= mp.mpf(1) / 2 and x <= tp / 2), h, defE, princ / 2


if __name__ == "__main__":
    S = carga(sys.argv[1])
    print(f"n={n} K={S['K']}: |valor|/radio en los ceros graduados de la hessiana (debe ser <= 1): {S['viol']:.2g}; "
          f"c2 <= {S['c2']:.6f}", flush=True)
    eps_a, R = EPS_A, (2e-5, 1e-3, 0.05)
    _, J00 = lam_inf(S, 1e-30, 1.01e-30, eps_a, R)
    print(f"  lambda_min(J(0)) = {np.linalg.eigvalsh(J00).min():.6e}", flush=True)
    ea, tp = z23_params()
    print(f"  parámetros de z23: eps_a = {ea:.6g}, t' = {tp:.6g}", flush=True)
    el, kmin, ult, ultD = 1e-30, mp.inf, None, None
    eK = eD = None
    while True:
        er = el * 1.01
        kap = kappa_inf(S, el, er, eps_a, R)
        ok, h, de, p2 = newton(S, ea, tp, el, er, kap)
        if ok:
            kmin = min(kmin, kap)
        if eD is None and ok and not de < p2:
            eD = el
            print(f"  déficit >= principal/2 desde {el:.4e} (déficit <= {float(de):.2e}, principal/2 >= {float(p2):.2e})")
        if not ok:
            eK = el
            break
        ult = (h, de, p2, kap)
        el = er
    h, de, p2, kap = ult
    print(f"  kappa certificado >= {float(kmin):.6e} en [1e-30, {eK:.4e}] (chi >= kappa eps^4; z23 usaba 1,337e-3)")
    print(f"  RIGUROSO: Newton-Kantorovich sin graduar vale en [1e-30, {eK:.4e}]; en el borde h = {float(h):.3f}, "
          f"déficit <= {float(de):.2e}, principal/2 >= {float(p2):.2e}; eps* = {eD if eD is None else f'{eD:.4e}'}")

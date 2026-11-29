"""Newton-Kantorovich graduado (kantorovich_series.py) con cotas rigurosas: coeficientes con radios
(serie_intervalos.py) y evaluación de las cotas con redondeo dirigido.

Diferencias con kantorovich_series.py:
  * cada coeficiente c entra como |c| + r (r: radio de serie_intervalos.py); la transformación a las
    coordenadas y (bases B0, B1) y la transformada de Fourier en Theta (DFT explícita con giros redondeados
    desde mpmath) propagan los radios;
  * los ceros que imponen los lemas (graduación, soporte, regla de corrientes) se ponen a cero (son exactos)
    y se comprueba que los valores calculados caben en sus radios;
  * las potencias de eps se calculan en mpmath y se redondean hacia fuera; los escalares (A, la cola de Cauchy,
    radios de la bola) en mpmath, redondeados hacia fuera;
  * las sumas de términos no negativos (a lo sumo ~1,2e6 términos y unas decenas de operaciones por fórmula,
    error relativo < 1e-9) se inflan por (1 + 1e-8); las cotas inferiores se desinflan por (1 - 1e-8);
  * lambda_min de la matriz en coma flotante W J(eps_l) W se acota por debajo con un LDL^T exacto en
    racionales de W J W - mu I (todas las pivotes > 0), y la diferencia con la matriz exacta (radios,
    redondeo, derivada en el intervalo, parte de Theta, cola) se resta por su norma de Frobenius (Weyl);
  * en el criterio del déficit, 4|b0| es el racional exacto y el principal se toma en su mínimo sobre el
    intervalo (eps_l en el numerador, eps_r en el denominador).
  * d, eta, la bola, h y el déficit se calculan en mpmath (con eps pequeño se subdesbordan en coma flotante),
    así que el déficit se compara con el principal desde 1e-30, sin argumento de monotonía.
Uso: python scripts/kantorovich_intervalos.py serie_intervalos.npz eps_a R_h R_m R_s w_m w_s
(si el déficit corta antes que h, sigue con Kantorovich solo e imprime los dos bordes, eps* y eps_n)
"""
import os
import sys
from fractions import Fraction as Fr

import mpmath as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv, sys.argv = sys.argv, sys.argv[:1]
import kantorovich_series as KS  # noqa: E402
import newton_graduado as NG  # noqa: E402
from serie_intervalos import gam, U, fase  # noqa: E402
sys.argv = _argv

mp.mp.prec = 120
FU, FD = 1 + 1e-8, 1 - 1e-8
MPU = 1 + mp.mpf(10) ** -25          # inflación de los resultados en mpmath (120 bits)
ub = lambda x: x * FU + 1e-300       # cota superior de una suma no negativa en coma flotante (y subdesbordamiento)
EXPO, BLOQ, CUR, TAUH = KS.EXPO, KS.BLOQ, KS.CUR, KS.TAUH
suma_ind = KS.suma_ind

# 4|b0| = 4|B(c0->c0) + 2 B(c0->c_{+-1})| exactos (Corolario b0)
B00 = {6: (Fr(-5008, 1215), Fr(-464, 81)), 9: (Fr(130564, 10935), Fr(259048, 10935)),
       12: (Fr(-6615752, 177147), Fr(-157162592, 1476225)),
       15: (Fr(2904708353, 23914845), Fr(59645375032, 119574225))}
B4 = {n: 4 * abs(a + 2 * b) for n, (a, b) in B00.items()}


def fu(x):
    """float >= x (x mpf)."""
    f = float(x)
    return f if mp.mpf(f) >= x else float(np.nextafter(f, np.inf))


def fd(x):
    f = float(x)
    return f if mp.mpf(f) <= x else float(np.nextafter(f, -np.inf))


class Pot:
    """Tabla de e^p (p entero) redondeada hacia arriba (up) o al más próximo (mid)."""
    def __init__(self, e, pmin, pmax):
        self.p0 = pmin
        E = mp.mpf(e)
        vals = [E ** p for p in range(pmin, pmax + 1)]
        self.up = np.array([fu(v) for v in vals])
        self.mid = np.array([float(v) for v in vals])

    def __call__(self, p, cual='up'):
        t = self.up if cual == 'up' else self.mid
        return t[np.asarray(p) - self.p0]


# ------------------------------------------------------------------ carga con radios
def contraer(Xm, Xr, Bm, Br, ax):
    """Contrae el eje ax de X con B (B[a, A]); radios propagados."""
    aB = np.abs(Bm)
    m = np.moveaxis(np.tensordot(Xm, Bm, axes=([ax], [0])), -1, ax)
    r = np.moveaxis(np.tensordot(Xr, aB + Br, axes=([ax], [0])) +
                    np.tensordot(np.abs(Xm), Br + gam(14) * aB, axes=([ax], [0])), -1, ax)
    return m, r * FU + 1e-300


def carga(fn):
    z = np.load(fn)
    n, K, M = int(z['n']), int(z['K']), int(z['M'])
    assert sorted(z['js'].tolist()) == list(range(M)), "faltan valores de Theta"
    orden = np.argsort(z['js'])
    B0 = NG.base_explicita(0.0); B1 = NG.base_explicita(1.0) - B0
    rB0 = np.zeros_like(B0); rB1 = 16 * U * np.abs(B1)          # B1 = (D/3) 2 sqrt2: pocos redondeos

    def a_y(X, Xr, grado):
        out_m = np.zeros_like(X); out_r = np.zeros(X.shape)
        for sel in range(2 ** grado):
            Ym, Yr = X, Xr
            for i in range(grado):
                b1 = (sel >> i) & 1
                Ym, Yr = contraer(Ym, Yr, B1 if b1 else B0, rB1 if b1 else rB0, i + 1)
            sh = bin(sel).count('1')
            out_m[..., sh:] += Ym[..., :K + 1 - sh]
            out_r[..., sh:] = (out_r[..., sh:] + Yr[..., :K + 1 - sh] + U * np.abs(out_m[..., sh:])) * FU
        return out_m, out_r

    def F(X, Xr):
        """c_w = (1/M) sum_j x_j e^{-2 pi i j w / M}: DFT explícita con giros redondeados."""
        Wt = np.array([[fase(-j * w, M, 1, 1) for j in range(M)] for w in range(M)])   # e^{-2 pi i jw/M}
        m = np.tensordot(Wt, X, axes=([1], [0])) / M
        sa = np.abs(X).sum(axis=0)
        r = (Xr.sum(axis=0) + (gam(M + 2) + 2 * U) * sa) / M
        r = np.broadcast_to(r * FU + 3 * U * np.abs(m).max(axis=0) + 1e-300, m.shape)
        return m, np.array(r)

    out = dict(n=n, K=K, M=M)
    for key, gr in (('E', 0), ('grad', 1), ('hess', 2), ('cub', 3), ('cua', 4)):
        X, Xr = z[key][orden], z[key + '_r'][orden]
        if gr:
            X, Xr = a_y(X, Xr, gr)
        k = {'E': 'E', 'grad': 'g', 'hess': 'h', 'cub': 'c', 'cua': 'q'}[key]
        out[k], out[k + 'r'] = F(X, Xr)
        out[k + '0'], out[k + '0r'] = X[0], Xr[0]
    return out


# ------------------------------------------------------------------ preparación
def preparar(S):
    n, K = S['n'], S['K']
    out = {}
    k = np.arange(K + 1)
    M = S['E'].shape[0]
    wabs = np.abs(np.where(np.arange(M) > M // 2, np.arange(M) - M, np.arange(M)))
    for key, gr in (('g', 1), ('h', 2), ('c', 3), ('q', 4)):
        X0 = np.real(S[key + '0']); X0r = S[key + '0r']
        e = KS.exponentes(gr)
        if gr == 2:
            minimo = e
        elif gr >= 3:
            nh = suma_ind((BLOQ == 0).astype(int), gr)
            nm = suma_ind((BLOQ == 1).astype(int), gr)
            minimo = np.maximum(0, 4 - 2 * nh - nm)
        else:
            minimo = np.zeros_like(e)
        mask = k[(None,) * gr] < minimo[..., None]
        out[key + '_viol'] = (np.abs(X0) * mask / (X0r + 1e-300)).max()      # debe ser <= 1
        X0 = np.where(mask, 0, X0); X0r = np.where(mask, 0, X0r)
        X, Xr = S[key], S[key + 'r']
        Xt = np.where(mask[None], 0, X); Xtr = np.where(mask[None], 0, Xr)
        Xt[0] = 0; Xtr[0] = 0
        sc = suma_ind(CUR, gr)
        perm = wabs[(slice(None),) + (None,) * gr + (None,)] * n <= k[(None,) * (gr + 1)] + sc[None, ..., None]
        out[key + '_ruido'] = (np.abs(Xt) * ~perm / (Xtr + 1e-300)).max()     # debe ser <= 1
        Xt = np.where(perm, Xt, 0); Xtr = np.where(perm, Xtr, 0)
        out[key + '0'] = X0
        out[key + '0a'] = (np.abs(X0) + X0r) * FU                             # cota de |c|
        out[key + '0r'] = X0r
        out[key + 't'] = 2 * (np.abs(Xt) + Xtr).sum(axis=0) * FU
        out[key + 'e'] = e
    out['m4'] = KS.multiplicidad(4)
    Et = np.where(wabs[:, None] * n <= k[None, :], np.abs(S['E']) + S['Er'], 0)
    out['E_ruido'] = (np.abs(S['E']) * (wabs[:, None] * n > k[None, :]) / (S['Er'] + 1e-300))[1:].max()
    out['Et'] = 2 * Et[1:].sum(axis=0) * FU
    # c2 = |Re coef. eps^2 de e_R| (cota superior), para el principal
    out['c2'] = (abs(np.real(S['E0'][2])) + S['E0r'][2]) * FU
    return out


# ------------------------------------------------------------------ lambda_min certificada
def ldl_pd(Mf, mu):
    """True si Mf - mu I (Mf, mu floats; exactos como racionales) es definida positiva."""
    n = Mf.shape[0]
    A = [[Fr(float(Mf[i, j])) - (Fr(float(mu)) if i == j else 0) for j in range(n)] for i in range(n)]
    for kk in range(n):
        p = A[kk][kk]
        if p <= 0:
            return False
        for i in range(kk + 1, n):
            f = A[i][kk] / p
            if f:
                Ai, Ak = A[i], A[kk]
                for j in range(kk + 1, i + 1):
                    Ai[j] -= f * Ak[j]
        for i in range(kk + 1, n):        # simetría: copia la parte inferior
            for j in range(i + 1, n):
                A[i][j] = A[j][i]
    return True


def lmin_cert(Mf):
    lam = np.linalg.eigvalsh(Mf).min()
    nrm = np.linalg.norm(Mf)
    for f in (64, 1e3, 1e5, 1e7):
        mu = lam - f * 14 * U * nrm
        if ldl_pd(Mf, mu):
            return mu
    raise RuntimeError("lambda_min no certificada")


# ------------------------------------------------------------------ cotas rigurosas
def cotas(S, P, el, er, eps_a, R, wv):
    n, K = S['n'], S['K']
    Rv = np.array([R[0]] * 8 + [R[1]] * 2 + [R[2]] * 4)
    s2 = mp.sqrt(2)
    Amp = 2 * s2 * eps_a + 8 * mp.mpf(R[0]) / s2 + 2 * mp.mpf(R[1]) / s2 + mp.mpf(eps_a) * R[2] * (2 + mp.mpf(2) / 3)
    if n * Amp >= 1 - mp.mpf(R[2]):
        return None
    A = fu(Amp)
    rr = mp.mpf(er) / eps_a
    if rr >= 1:
        return None
    cola = fu(rr ** (K + 1) / (1 - rr))
    k = np.arange(K + 1)
    pe = Pot(el, -60, 60); pr = Pot(er, -60, 60)

    def sup_pot(p):
        p = np.asarray(p)
        return np.where(p < 0, pe(np.clip(p, -60, 60)), pr(np.clip(p, -60, 60)))

    W = wv[BLOQ]
    # --- Ĵ en el (punto medio) y su error
    e2 = P['he']
    p2 = k[None, None, :] - e2[..., None]
    J0 = -(P['h0'] * pe(p2.clip(0), 'mid')).sum(-1)
    J0 = (J0 + J0.T) / 2
    EJ = ub(((P['h0r'] + gam(K + 4) * np.abs(P['h0'])) * pe(p2.clip(0))).sum(-1)) + 2 * U * np.abs(J0)
    Mf = W[:, None] * J0 * W[None, :]
    Mf = (Mf + Mf.T) / 2
    EM = 4 * U * np.abs(Mf)
    lam_l = lmin_cert(Mf)
    dJ = ub((P['h0a'] * np.where(p2 >= 1, p2 * pr((p2 - 1).clip(0)), 0)).sum(-1))
    Jt = ub((P['ht'] * sup_pot(p2)).sum(-1))
    mult2 = 1 + np.eye(14)
    colaJ = ub(mult2 * A / np.outer(Rv, Rv) * cola * sup_pot(-e2))
    D = ub(W[:, None] * (EJ + (er - el) * dJ + Jt + colaJ) * W[None, :]) + EM
    pert = ub(np.linalg.norm(D))
    lam = (lam_l - pert) - 2 * U * (abs(lam_l) + pert)
    if lam <= 0:
        return dict(h=np.inf, lam=lam, motivo='lambda')
    beta = FU / lam
    # --- d, eta (en mpmath: con eps pequeño se subdesbordan en coma flotante)
    E_l, E_r = mp.mpf(el), mp.mpf(er)
    sup_mp = lambda p: E_l ** int(p) if p < 0 else E_r ** int(p)
    colam = rr ** (K + 1) / (1 - rr)
    Am = mp.mpf(A)
    e1 = P['ge']
    dE = (sum(mp.mpf(float(P['Et'][kk])) * E_r ** kk for kk in range(K + 1)) + 2 * Am * colam) * MPU
    pm1 = dE / mp.mpf(TAUH) * MPU
    tau0 = P['g0']; tau0r = P['g0r']
    diag9 = np.zeros(14); diag9[[10, 11, 12, 13]] = 1 / 9
    tau_f = ub(np.abs(tau0[:, 0] - diag9) + tau0r[:, 0] + 1e-16 + (P['g0a'][:, 1:] * pr(k[1:])).sum(-1))
    gv = []
    for i in range(14):
        di = sum(mp.mpf(float(P['gt'][i, kk])) * sup_mp(kk - e1[i]) for kk in range(K + 1))
        tau_i = mp.mpf(float(tau_f[i])) + Am / Rv[i] * colam
        di += (2 * Am / Rv[i] * colam + pm1 * tau_i) * sup_mp(-e1[i])
        gv.append(mp.mpf(float(W[i])) * di * MPU)
    ngv = mp.sqrt(sum(x ** 2 for x in gv)) * MPU
    eta = mp.mpf(beta) * ngv * MPU
    # --- tercera derivada en 0
    e3 = P['ce']
    p3 = k[None, None, None, :] - e3[..., None]
    T3 = ub(((P['c0a'] + P['ct']) * sup_pot(p3)).sum(-1))
    ii = np.arange(14)
    eq = (ii[:, None, None] == ii[None, :, None]).astype(int) + (ii[None, :, None] == ii[None, None, :]) + \
         (ii[:, None, None] == ii[None, None, :])
    m3 = np.where(eq == 3, 6, np.where(eq == 1, 2, 1))
    iR = 1 / Rv * FU
    colaT = ub(m3 * A * (iR[:, None, None] * iR[None, :, None] * iR[None, None, :]) * cola * sup_pot(-e3))
    W3 = W[:, None, None] * W[None, :, None] * W[None, None, :]
    L0 = ub(ub(np.linalg.norm(W3 * (T3 + colaT))))
    # --- bola
    lam_s = mp.mpf(el) / eps_a
    rho = [lam_s ** 2 * R[0], mp.mpf(el) * lam_s * R[1], mp.mpf(el) ** 2 * R[2]]
    rv = min(fd(rho[i] / mp.mpf(wv[i])) for i in range(3))
    tau_c = mp.mpf(rv) - 2 * eta
    if tau_c <= 0:
        return dict(h=np.inf, lam=lam, motivo='bola')
    lam4 = (mp.mpf(er) / eps_a) ** 4                  # lam_s^4 (er/el)^4
    e4 = P['qe']
    p4 = k[(None,) * 4] - e4[..., None]
    Q = ub((P['q0a'] + P['qt']) * sup_pot(p4)).sum(-1)
    Rprod = iR[:, None, None, None] * iR[None, :, None, None] * iR[None, None, :, None] * iR[None, None, None, :]
    Q = ub(ub(Q) + P['m4'] * A * Rprod * cola * sup_pot(-e4))
    W4 = W3[..., None] * W[None, None, None, :]
    Q4 = ub(ub(np.linalg.norm(W4 * Q)))
    C5 = 120 * 4 * Am * lam4 / tau_c ** 5 * MPU
    u2 = 2 * eta
    L = (mp.mpf(L0) + mp.mpf(Q4) * u2 + C5 * u2 ** 2 / 2) * MPU
    h = mp.mpf(beta) * L * eta * MPU
    deficit = (u2 * ngv / 2 + mp.mpf(3) / 5 * L * u2 ** 3) / mp.mpf(TAUH) * MPU
    return dict(h=h, lam=lam, beta=beta, eta=eta, L0=L0, C4term=float(mp.mpf(Q4) * u2 + C5 * u2 ** 2 / 2),
                deficit=deficit, A=A, motivo='h' if h > 0.5 else 'ok')


def principal_inf(n, c2, el, er):
    """min en [el, er] de 4|b0| eps^n / (n (2/3 + 2 c2 eps^2)) (mpmath, por debajo)."""
    v = mp.mpf(B4[n].numerator) / B4[n].denominator * mp.mpf(el) ** n / \
        (n * (mp.mpf(2) / 3 + 2 * mp.mpf(c2) * mp.mpf(er) ** 2))
    return v * (1 - mp.mpf(10) ** -25)


def recorrido(S, P, par, e0=1e-30, paso=1.01, d0=0.0, emax=0.2, informe=500):
    """Mayor eps tal que todos los intervalos [el, el*paso] desde e0 cumplen h <= 1/2 y (desde d0)
    déficit < principal/2."""
    el, ult = e0, None
    eps_a, R, wv = par[0], par[1:4], np.array([1.0, par[4], par[5]])
    i = 0
    while el < emax:
        er = el * paso
        c = cotas(S, P, el, er, eps_a, R, wv)
        if c is None or c['h'] > 0.5:
            return el, ult, 'h' if c is None else c['motivo']
        if el >= d0 and c['deficit'] >= 0.5 * principal_inf(S['n'], P['c2'], el, er):
            return el, ult, 'deficit'
        ult = c
        el = er
        i += 1
        if informe and i % informe == 0:
            print(f"    ... eps = {el:.3e}: h = {float(c['h']):.3f}, lambda = {c['lam']:.3e}", flush=True)
    return el, ult, '-'


if __name__ == "__main__":
    S = carga(sys.argv[1])
    P = preparar(S)
    n = S['n']
    print(f"n={n} K={S['K']} M={S['M']}: |valor|/radio en los ceros impuestos (debe ser <= 1): graduación "
          + ", ".join(f"{k} {P[k + '_viol']:.2g}" for k in 'ghcq') + "; regla de corrientes "
          + ", ".join(f"{k} {P[k + '_ruido']:.2g}" for k in 'ghcq') + f", E {P['E_ruido']:.2g}", flush=True)
    print(f"  4|b0| = {B4[n]} = {float(B4[n]):.6f}; c2 <= {P['c2']:.6f}")
    par = tuple(float(x) for x in sys.argv[2:8])
    d0 = float(sys.argv[8]) if len(sys.argv) > 8 else 0.0
    emax, ult, motivo = recorrido(S, P, par, d0=d0)
    print(f"  RIGUROSO: vale en [1e-30, {emax:.4e}] (razón 1,01; déficit desde {d0:g}); en el borde h = {float(ult['h']):.3f}, "
          f"lambda = {ult['lam']:.3e}, eta = {float(ult['eta']):.2e}, déficit <= {float(ult['deficit']):.1e}, "
          f"principal/2 >= {float(0.5 * principal_inf(n, P['c2'], emax / 1.01, emax)):.1e}; falla por {motivo}")
    if motivo == 'deficit':                         # eps* lo corta el déficit: Kantorovich solo, desde ahí
        ek, uk, mk = recorrido(S, P, par, e0=emax, d0=np.inf)
        print(f"  RIGUROSO, Kantorovich solo (mismos parámetros): vale hasta {ek:.4e}; en el borde "
              f"h = {float(uk['h']):.3f}; falla por {mk}")

"""Puntos fijos de Kirkwood--Thomas a epsilon finito (docs/xxz_anillo_retorcido.tex).

Los guiones xxz_ising_tamfinito.py y xxz_impar_ising.py comprueban los enunciados con
diagonalización exacta y la aritmética de las constantes. Este guion construye los objetos de las
demostraciones en anillos pequeños, con las 2^n coordenadas g(X), y comprueba que hacen lo que
dicen los lemas:
  0. la ecuación (H): U R H~ R^-1 U^-1 es, elemento a elemento, el operador de (eq:H), con y sin
     flujo; con n impar, lo mismo con U_0 y el enlace b_0 = <n,1> de (h_{b_0});
  1. Lema dk / ec. (Epm), n par, phi = 0: la iteración de F_n desde 0 converge; sus E_+- son los
     fundamentales de los dos sectores de paridad a precisión de máquina; ||g||_45 <= delta = 8/45,
     |g(X)| <= (delta/2) (45 eps)^w(X), la constante de contracción medida frente a 1/2, y, con eps
     complejo en |eps| = 0,999/45, la convergencia y |E_+-/n + 1| <= B/2 (Lema analítico);
  2. cuasi-modo (eq:cuasimodo), |phi| <= pi/n: ||(H - E) psi|| = |r| ||psi||, |r| ~ eps^{n/2}, un
     autovalor a distancia <= |r| de E, ||g||_sharp <= 8/54;
  3. el estado de prueba del Teorema teo:prueba (media en traslaciones de Psi_{n,phi}): su
     distancia en norma traza a la marginal girada de la cadena infinita, con Theta = 0, pi/2 y pi;
  4. Lema de polímeros: max |m_O(eps)| en el círculo |eps| = 0,999/232, frente a B' ~ 6,3e3, y el
     denominador lejos de 0;
  5. ecuación de Bloch de la pared (eq:blochfijo), n impar: la iteración converge, el punto fijo
     cumple H W_0 = E W_0 + sum_y t_y W_y, y los n niveles lambda_n(k) = E + sum_y t_y e^{-iky}
     (Lema blochpared) son los n autovalores más bajos de cada mitad del espectro, con el resto
     por encima en >= r_+ - T (Prop. separacion); normas frente a delta, T y C_E del Lema contrpared.
Escribe data/xxz_kt_puntofijo.csv.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from mpmath import mp

mp.dps = 30

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from neel_bethe import eps_inf  # noqa: E402

OK = True
ROWS = []


def check(cond, msg):
    global OK
    print(("OK    " if cond else "FALLO ") + msg, flush=True)
    OK &= bool(cond)


# --------------------------------------------------------------------------------------
# Operadores. Sitio i <-> bit i del índice de configuración; bit 0 <-> sigma^z = +1.
# Sitios del artículo: j = i + 1, así que "j impar" es "i par".
# --------------------------------------------------------------------------------------
I2 = np.eye(2)
SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.diag([1.0, -1.0]).astype(complex)
R1 = np.cos(np.pi / 4) * I2 + 1j * np.sin(np.pi / 4) * SY  # exp(i pi/4 sigma^y)


def local(n, ops):
    """Producto tensorial con ops = {sitio: matriz 2x2}, como matriz dispersa 2^n x 2^n."""
    out = sp.identity(1, format="csr", dtype=complex)
    for i in reversed(range(n)):
        out = sp.kron(out, sp.csr_matrix(ops.get(i, I2)), format="csr")
    return out


def frame(n):
    """u_i = (sigma^z si j = i+1 es impar) R_1: el cambio de marco U R, sitio a sitio."""
    return {i: (SZ @ R1 if i % 2 == 0 else R1) for i in range(n)}


def htilde_rot(n, eps, phi):
    """U R H~_n(phi) R^-1 U^-1 en la base de configuraciones (H~ = (4/Delta) H_n)."""
    u = frame(n)
    H = sp.csr_matrix((2 ** n, 2 ** n), dtype=complex)
    terms = [(SZ, SZ, 1.0), (SX, SX, eps * np.cos(phi)), (SY, SY, eps * np.cos(phi)),
             (SX, SY, eps * np.sin(phi)), (SY, SX, -eps * np.sin(phi))]
    for i in range(n):
        j = (i + 1) % n
        for A, B, c in terms:
            if c != 0:
                H = H + c * local(n, {i: u[i] @ A @ u[i].conj().T, j: u[j] @ B @ u[j].conj().T})
    return H.tocsr()


def rotate_op2(n, O, i):
    """Operador de dos sitios O (4x4, sitios i, i+1 en ese orden) llevado al marco girado."""
    u = frame(n)
    j = (i + 1) % n
    V = np.kron(u[i], u[j])
    Or = V @ O @ V.conj().T
    out = sp.csr_matrix((2 ** n, 2 ** n), dtype=complex)
    P = [I2, SX, SY, SZ]
    for a in range(4):
        for b in range(4):
            c = np.trace(np.kron(P[a], P[b]).conj().T @ Or) / 4
            if abs(c) > 1e-14:
                out = out + c * local(n, {i: P[a], j: P[b]})
    return out.tocsr()


def popcount(a):
    a = np.asarray(a, dtype=np.int64)
    c = np.zeros_like(a)
    while np.any(a):
        c += a & 1
        a = a >> 1
    return c


def eqH(n, eps, phi):
    """El operador de (eq:H) (n par) o de (eq:H) + (h_{b_0}) (n impar), escrito a mano."""
    N = 2 ** n
    s = np.arange(N)
    sig = 1 - 2 * ((s[:, None] >> np.arange(n)) & 1)  # sigma_i(s)
    rows, cols, vals = [], [], []

    def add(r, c, v):
        rows.append(r), cols.append(c), vals.append(v)

    for i in range(n):
        j = (i + 1) % n
        ss = sig[:, i] * sig[:, j]
        fl2 = s ^ (1 << i) ^ (1 << j)
        b0 = (n % 2 == 1 and i == n - 1)  # enlace <n,1> con n impar: los dos extremos impares
        if not b0:
            sb = (-1) ** i  # s_j = (-1)^{j+1} con j = i+1
            add(s, fl2, -np.ones(N) + eps * np.cos(phi) * ss)
            add(s, s, eps * np.cos(phi) * ss)
            add(s, s ^ (1 << i), -1j * eps * np.sin(phi) * sb * ss)
            add(s, s ^ (1 << j), -1j * eps * np.sin(phi) * sb * ss)
        else:  # (h_{b_0} psi)(sigma) con sigma^(1) = sitio j = 1 (i = 0) y sigma^(n) (i = n-1)
            add(s, fl2, np.ones(N) - eps * np.cos(phi) * ss)
            add(s, s, eps * np.cos(phi) * ss)
            add(s, s ^ (1 << 0), 1j * eps * np.sin(phi) * ss)
            add(s, s ^ (1 << (n - 1)), -1j * eps * np.sin(phi) * ss)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(N, N))


# --------------------------------------------------------------------------------------
# Caracteres: f(s) = sum_X fhat(X) sigma(X)(s), sigma(X)(s) = (-1)^{|X & s|}.
# --------------------------------------------------------------------------------------
def wht(a):
    a = np.array(a, dtype=complex)
    n = int(np.log2(a.size))
    for i in range(n):
        a = a.reshape(-1, 2, 2 ** i)
        a = np.concatenate([a[:, :1] + a[:, 1:], a[:, :1] - a[:, 1:]], axis=1)
    return a.reshape(-1)


def to_coef(f):
    return wht(f) / f.size


def to_func(c):
    return wht(c)


class Ring:
    """Combinatoria del anillo de n sitios: bordes, w(X), D(X), paridades."""

    def __init__(self, n):
        self.n = n
        N = 2 ** n
        X = np.arange(N)
        self.X = X
        bits = (X[:, None] >> np.arange(n)) & 1
        self.size = bits.sum(1)
        self.bondmask = [(1 << i) | (1 << ((i + 1) % n)) for i in range(n)]
        self.onb = np.array([popcount(X & bm) == 1 for bm in self.bondmask])  # [bond, X]
        self.bd = self.onb.sum(0)  # |dX|
        self.contains = bits.T.astype(bool)  # [site, X]
        self.w = self._w()
        self.Lam = N - 1
        if n % 2 == 1:
            self.D = self.bd - 2 * self.onb[n - 1]

    def _w(self):
        n, N = self.n, 2 ** self.n
        best = np.full(N, 10 ** 6)
        for B in range(1, N):
            ks = [k for k in range(n) if B >> k & 1]
            gaps = [(ks[(a + 1) % len(ks)] - ks[a] - 1) % n for a in range(len(ks))]
            if len(ks) == 1:
                gaps = [n - 1]
            if sum(g >= 2 for g in gaps) > 1:
                continue
            cov = 0
            for k in ks:
                cov |= self.bondmask[k]
            best[cov] = min(best[cov], len(ks))
        for i in range(n):  # mínimo sobre los superconjuntos
            b = best.reshape(-1, 2, 2 ** i)
            b[:, 0] = np.minimum(b[:, 0], b[:, 1])
            best = b.reshape(-1)
        best[0] = 0
        return best


def norm_M(ring, g, q):
    """||g||_M = sup_b sum_{X: b in dX} |g(X)| |dX| q^{-w(X)}, q = M |eps|."""
    a = np.abs(g) * ring.bd * q ** (-ring.w.astype(float))
    return max(a[ring.onb[b]].sum() for b in range(ring.n))


def norm_sharp(ring, g, q):
    a = np.abs(g) * ring.bd * q ** (-ring.w.astype(float))
    return max(a[ring.contains[s]].sum() for s in range(ring.n))


def kt_fixed_point(ring, H, tol=1e-15, itmax=400, g0=None):
    """Iteración g <- F(g), F(g)(X) = Nhat(X)/|dX| con N = H psi / psi + n + sum |dX| g sigma(X)."""
    n = ring.n
    free = (ring.X != 0) & (ring.X != ring.Lam)
    g = np.zeros(2 ** n, complex) if g0 is None else g0.copy()
    hist = []
    for it in range(itmax):
        G = to_func(g)
        psi = np.exp(-0.5 * G)
        L = (H @ psi) / psi
        Nf = L + n + to_func(ring.bd * g)
        Nh = to_coef(Nf)
        gn = np.zeros_like(g)
        gn[free] = Nh[free] / ring.bd[free]
        d = np.max(np.abs(gn - g))
        hist.append(gn - g)
        g = gn
        if d < tol:
            break
    G = to_func(g)
    psi = np.exp(-0.5 * G)
    Nh = to_coef((H @ psi) / psi + n + to_func(ring.bd * g))
    return dict(g=g, psi=psi, E=-n + Nh[0], r=Nh[ring.Lam], it=it + 1, conv=d < 1e-12, hist=hist)


def contraction_measured(ring, hist, q, norm):
    """Cocientes ||g_{k+1} - g_k|| / ||g_k - g_{k-1}|| en la norma del lema."""
    nr = [norm(ring, h, q) for h in hist]
    rat = [nr[k + 1] / nr[k] for k in range(len(nr) - 1) if nr[k] > 1e-13 and nr[k + 1] > 1e-13]
    return max(rat) if rat else 0.0


def sector_ground(H, idx, k=1):
    Hs = H[idx][:, idx]
    if Hs.shape[0] <= 2048:
        return np.linalg.eigvalsh(Hs.toarray())[:k]
    return np.sort(sla.eigsh(Hs, k=k, which="SA", tol=1e-14)[0])


def B_of(M):
    s4 = 4 / M
    return 2 * ((np.exp(s4) - 1 - s4) + (1 + np.exp(s4)) / M)


# ======================================================================================
# 0. La ecuación (H)
# ======================================================================================
print("0. Ecuación (H) frente a U R H~ R^-1 U^-1")
for n in (6, 7):
    for eps, phi in [(0.13, 0.0), (0.13, 0.41)]:
        A, Bm = htilde_rot(n, eps, phi), eqH(n, eps, phi)
        err = abs(A - Bm).max()
        check(err < 1e-12, f"n = {n}, eps = {eps}, phi = {phi}: max |U R H~ R^-1 U^-1 - (eq:H)| = {err:.1e}"
              + (" (con h_{b_0})" if n % 2 else ""))

# ======================================================================================
# 1. Punto fijo de F_n sin flujo, eps real y complejo
# ======================================================================================
print("\n1. Punto fijo de F_n (Lema dk, ec. Epm), phi = 0")
M = 45.0
delta = 8 / M
for n in (4, 6, 8, 10, 12):
    ring = Ring(n)
    par = popcount(ring.X) % 2
    for Delta in (50.0, 100.0, 400.0):
        eps = 1 / Delta
        H = eqH(n, eps, 0.0)
        fp = kt_fixed_point(ring, H)
        g = fp["g"]
        Ep, Em = (fp["E"] + fp["r"]).real, (fp["E"] - fp["r"]).real
        e0 = sector_ground(H, np.where(par == 0)[0])[0]
        e1 = sector_ground(H, np.where(par == 1)[0])[0]
        q = M * eps
        nm = norm_M(ring, g, q)
        loc = np.max(np.abs(g)[1:] / (delta / 2 * q ** ring.w[1:].astype(float)))
        Kmed = contraction_measured(ring, fp["hist"], q, norm_M)
        # E_+ en el sector sigma(Lambda) = +1: en la base de configuraciones, paridad par
        err = max(abs(Ep - e0), abs(Em - e1))
        ok = fp["conv"] and err < 1e-11 and nm <= delta and loc <= 1 and Kmed <= 0.5
        check(ok, f"n = {n:2d}, Delta = {Delta:5.0f}: {fp['it']:2d} iteraciones, |E_+- - ED| = {err:.1e}, "
              f"||g||_45 = {nm:.4f} (<= {delta:.4f}), max |g|/[(delta/2) q^w] = {loc:.3f}, "
              f"contracción medida {Kmed:.3f} (<= 1/2)")
        ROWS.append(dict(prueba="KT_par", n=n, Delta=Delta, phi=0.0, it=fp["it"], err_ED=err,
                         norma=nm, cota_norma=delta, extra=Kmed))

# Hasta dónde converge la iteración por debajo del régimen demostrado (orientación).
print("   umbral numérico de convergencia de la iteración, phi = 0:")
for n in (6, 8, 10):
    ring = Ring(n)
    par = popcount(ring.X) % 2
    lo = []
    for Delta in (20.0, 10.0, 6.0, 4.0, 3.0, 2.0, 1.5):
        H = eqH(n, 1 / Delta, 0.0)
        fp = kt_fixed_point(ring, H, itmax=3000, tol=1e-13)
        e0 = sector_ground(H, np.where(par == 0)[0])[0]
        good = fp["conv"] and np.isfinite(fp["E"]) and abs((fp["E"] + fp["r"]).real - e0) < 1e-9
        lo.append((Delta, good, fp["it"]))
    print("     n = %2d: " % n + ", ".join(f"Delta={D:g}:{'sí' if gd else 'no'}({it})" for D, gd, it in lo))

# eps complejo en el círculo |eps| = 0,999/45
print("   eps complejo, |eps| = 0,999/45 (Lema analítico):")
Bh = B_of(M) / 2
for n in (6, 8, 10):
    ring = Ring(n)
    worst_norm, worst_E, allconv = 0.0, 0.0, True
    for a in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        eps = 0.999 / M * np.exp(1j * a)
        fp = kt_fixed_point(ring, eqH(n, eps, 0.0), itmax=1000)
        allconv &= fp["conv"]
        worst_norm = max(worst_norm, norm_M(ring, fp["g"], 0.999))
        for Epm in (fp["E"] + fp["r"], fp["E"] - fp["r"]):
            worst_E = max(worst_E, abs(Epm / n + 1))
    check(allconv and worst_norm <= delta and worst_E <= Bh,
          f"n = {n:2d}: converge en 24 ángulos, max ||g||_45 = {worst_norm:.4f} (<= {delta:.4f}), "
          f"max |E_+-/n + 1| = {worst_E:.4f} (<= B/2 = {Bh:.4f})")
    ROWS.append(dict(prueba="KT_complejo", n=n, Delta=float("nan"), phi=0.0, it=0, err_ED=worst_E,
                     norma=worst_norm, cota_norma=delta, extra=Bh))

# Teorema teo:refinamiento: centro del doblete y desequilibrio de los sectores.
print("   centro del doblete (E_+ + E_-)/2 - n e^KT ~ eps^n y w_+ - w_- ~ eps^{n/2}:")


def eKT_mp(D):
    D = mp.mpf(D)
    g = mp.acosh(D)
    S = mp.nsum(lambda m: mp.exp(-2 * m * g) / (1 + mp.exp(-2 * m * g)), [1, mp.inf])
    return float(-4 / D * (mp.sinh(g) * (mp.mpf(1) / 2 + 2 * S) - D / 4))


for n in (6, 8, 10):
    ring = Ring(n)
    par = popcount(ring.X) % 2
    vals = {}
    for D in (8.0, 16.0):
        fp = kt_fixed_point(ring, eqH(n, 1 / D, 0.0))
        p = np.abs(fp["psi"]) ** 2
        vals[D] = (fp["E"].real - n * eKT_mp(D), np.sum(p * (1 - 2 * par)) / np.sum(p), fp["r"].real)
    exE = np.log(abs(vals[8.0][0] / vals[16.0][0])) / np.log(2)
    exw = np.log(abs(vals[8.0][1] / vals[16.0][1])) / np.log(2)
    check(abs(exE - n) < 0.25 and abs(exw - n / 2) < 0.15,
          f"   n = {n:2d}: exponentes {exE:.2f} (n = {n}) y {exw:.2f} (n/2 = {n // 2}); "
          f"[(E_+ + E_-)/2 - n e^KT] / r^2 = {vals[16.0][0] / vals[16.0][2] ** 2:.3f} con Delta = 16")

# ======================================================================================
# 2. Cuasi-modo con flujo
# ======================================================================================
print("\n2. Cuasi-modo con flujo (eq:cuasimodo, Lema dkflujo)")
M1 = 54.0
for n in (6, 8, 10, 12):
    ring = Ring(n)
    for Theta in (np.pi / 2, np.pi):
        phi = Theta / n
        rs = {}
        for Delta in (60.0, 120.0):
            eps = 1 / Delta
            H = eqH(n, eps, phi)
            fp = kt_fixed_point(ring, H)
            psi, E, r = fp["psi"], fp["E"], fp["r"]
            res = np.linalg.norm(H @ psi - E * psi) / np.linalg.norm(psi)
            ev = np.sort(sla.eigsh(H, k=2, which="SA", tol=1e-14)[0]) if n > 8 else \
                np.linalg.eigvalsh(H.toarray())[:2]
            dist = np.min(np.abs(ev - E))
            ns = norm_sharp(ring, fp["g"], M1 * eps)
            rs[Delta] = abs(r)
            ok = fp["conv"] and abs(res - abs(r)) <= 1e-12 + 1e-9 * abs(r) and dist <= abs(r) * (1 + 1e-6) + 1e-13 \
                and ns <= 8 / M1 and abs(E.imag) < 1e-12
            check(ok, f"n = {n:2d}, Theta = {Theta:.3f}, Delta = {Delta:3.0f}: ||(H-E)psi||/||psi|| = {res:.3e}, "
                  f"|r| = {abs(r):.3e}, dist(E, spec) = {dist:.1e}, ||g||_sharp = {ns:.4f} (<= {8 / M1:.4f})")
            ROWS.append(dict(prueba="cuasimodo", n=n, Delta=Delta, phi=phi, it=fp["it"], err_ED=dist,
                             norma=ns, cota_norma=8 / M1, extra=abs(r)))
        if Theta < np.pi - 1e-9:
            expo = np.log(rs[60.0] / rs[120.0]) / np.log(2)
            check(abs(expo - n / 2) < 0.15,
                  f"   n = {n:2d}, Theta = {Theta:.3f}: exponente de |r| en eps = {expo:.3f} (n/2 = {n // 2})")
        else:  # con flujo total pi el resto se anula: el cuasi-modo es un autovector exacto
            check(max(rs.values()) < 1e-14,
                  f"   n = {n:2d}, Theta = pi: |r| = {max(rs.values()):.1e}, el cuasi-modo es autovector exacto")


# Teorema teo:rpi: r(pi) = 0 también con Delta pequeño, donde eps^n no es despreciable.
print("   resto con flujo pi (Teorema teo:rpi):")
for n in (4, 6, 8):
    ring = Ring(n)
    for D in (3.0, 5.0):
        f0 = kt_fixed_point(ring, eqH(n, 1 / D, 0.0), itmax=5000)
        fpi = kt_fixed_point(ring, eqH(n, 1 / D, np.pi / n), itmax=5000)
        check(fpi["conv"] and abs(fpi["r"] / f0["r"]) < 1e-12,
              f"   n = {n}, Delta = {D:.0f}: |r(pi)/r(0)| = {abs(fpi['r'] / f0['r']):.0e} (eps^n = {D ** -n:.0e})")

# Lema lem:canales y la imagen de los canales: (a) e^{i Theta/2} A real salvo O(eps^n);
# (b) A' = Z A (1 + O(eps^n)) con giros arbitrarios; (c) A y A' cambian igual bajo el gauge, con el
# factor e^{i sum eta theta} (1 + O(eps^2)). Los canales se separan con un peso lam en un enlace de O'.
print("   canales del túnel (Lema lem:canales y lo que sigue):")


def eqH_tw(n, eps, phis, lam, ilam=1):
    """(eq:H) con un giro phis[i] por enlace y los términos de epsilon del enlace ilam (de O') por lam."""
    N = 2 ** n
    s = np.arange(N)
    sig = 1 - 2 * ((s[:, None] >> np.arange(n)) & 1)
    rows, cols, vals = [], [], []
    for i in range(n):
        j = (i + 1) % n
        ss = sig[:, i] * sig[:, j]
        fl2 = s ^ (1 << i) ^ (1 << j)
        e, p = eps * (lam if i == ilam else 1.0), phis[i]
        for c, v in [(fl2, -np.ones(N) + e * np.cos(p) * ss), (s, e * np.cos(p) * ss),
                     (s ^ (1 << i), -1j * e * np.sin(p) * (-1) ** i * ss),
                     (s ^ (1 << j), -1j * e * np.sin(p) * (-1) ** i * ss)]:
            rows.append(s), cols.append(c), vals.append(v)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))


def canales(ring, n, eps, phis):
    rp = kt_fixed_point(ring, eqH_tw(n, eps, phis, 1.0), itmax=5000)["r"]
    rm = kt_fixed_point(ring, eqH_tw(n, eps, phis, -1.0), itmax=5000)["r"]
    return (rp + rm) / 2, (rp - rm) / 2


rng = np.random.default_rng(3)
for n in (4, 6):
    ring = Ring(n)
    kap = {}
    for D in (8.0, 16.0):
        eps = 1 / D
        A, Ap = canales(ring, n, eps, np.full(n, np.pi / (2 * n)))
        kap[D] = np.imag(np.exp(1j * np.pi / 4) * A) / abs(A) / eps ** n
        A0, Ap0 = canales(ring, n, eps, np.full(n, 0.0))
        Api, _ = canales(ring, n, eps, np.full(n, np.pi / n))
        ph = rng.uniform(-.5, .5, n)
        th = rng.uniform(-.5, .5, n)
        B, Bp = canales(ring, n, eps, ph)
        C, Cp = canales(ring, n, eps, ph + np.roll(th, -1) - th)
        Z = np.exp(1j * ph.sum())
        k1, k2 = C / B, Cp / Bp
        gfac = np.exp(1j * ((-1.0) ** np.arange(n) * th).sum())
        check(abs(np.imag(A0)) / abs(A0) < 1e-12 and abs(np.imag(np.exp(1j * np.pi / 2) * Api)) / abs(Api) < 1e-12
              and abs(Bp - Z * B) / abs(B) < 20 * eps ** n and abs(k1 / k2 - 1) < 20 * eps ** n
              and abs(k1 / gfac - 1) < 5 * eps ** 2,
              f"   n = {n}, Delta = {D:.0f}: Im(e^(i Th/2)A)/|A| = {kap[D]:+.2f} eps^n en Th = pi/2 (0 en Th = 0, pi); "
              f"|A' - Z A|/|A| = {abs(Bp - Z * B) / abs(B):.0e}; gauge: |k/k' - 1| = {abs(k1 / k2 - 1):.0e}, "
              f"|k/e^(i eta.theta) - 1| = {abs(k1 / gfac - 1):.0e}")
    check(abs(kap[8.0] / kap[16.0] - 1) < 0.25,
          f"   n = {n}: Im(e^(i Th/2)A)/(|A| eps^n) converge: {kap[8.0]:+.2f} y {kap[16.0]:+.2f} con Delta = 8 y 16")

# Teorema teo:canales (i) y (iii), con los coeficientes formales y giros por enlace:
# A'^(m) = Z A^(m) y la cota L <= m - n en la clase O valen exactamente para m < 3n/2 y fallan en 3n/2.
print("   coeficientes formales con giros por enlace (Teorema teo:canales):")


def kt_r(n, MMAX, phis, lamb, ilam=1):
    """Coeficientes formales r^(m), con giro phis[k] por enlace y los factores epsilon del enlace ilam por lamb."""
    bond = [frozenset({k, (k + 1) % n}) for k in range(n)]
    Lam = frozenset(range(n))
    c = [np.cos(q) * (lamb if k == ilam else 1) for k, q in enumerate(phis)]
    sn = [np.sin(q) * (lamb if k == ilam else 1) for k, q in enumerate(phis)]

    def mul(P, Q):
        C = {}
        for x, a in P.items():
            for y, b in Q.items():
                C[x ^ y] = C.get(x ^ y, 0) + a * b
        return C

    def add(P, Q, f=1):
        C = dict(P)
        for k, v in Q.items():
            C[k] = C.get(k, 0) + f * v
        return C

    g = [dict() for _ in range(MMAX + 1)]
    QB = [[{frozenset(): 1}] for _ in range(n)]
    QS = [[{frozenset(): 1}] for _ in range(n)]

    def nextQ(Q, sel, j, m, upto):
        R = {}
        for l in range(1, upto + 1):
            R = add(R, mul(sel(l, j), Q[j][m - l]), l / m)
        return R
    selB = lambda l, j: {X: v for X, v in g[l].items() if len(X & bond[j]) == 1}
    selS = lambda l, j: {X: v for X, v in g[l].items() if j in X}
    r = []
    for m in range(1, MMAX + 1):
        N = {}
        for j in range(n):
            N = add(N, nextQ(QB, selB, j, m, m - 1), -1)
            N = add(N, mul({bond[j]: c[j]}, add(QB[j][m - 1], {frozenset(): 1} if m == 1 else {})))
            N = add(N, mul({bond[j]: -1j * sn[j] * (-1) ** j}, add(QS[j][m - 1], QS[(j + 1) % n][m - 1])))
        r.append(N.get(Lam, 0))
        g[m] = {X: v / sum(len(bb & X) == 1 for bb in bond) for X, v in N.items()
                if X and X != Lam and abs(v) > 1e-14}
        for j in range(n):
            QB[j].append(nextQ(QB, selB, j, m, m))
            QS[j].append(nextQ(QS, selS, j, m, m))
    return np.array(r)


rngf = np.random.default_rng(5)
for n, MM in ((4, 6), (6, 9)):
    ph = rngf.uniform(-.6, .6, n)
    Z = np.exp(1j * ph.sum())
    rp, rm = kt_r(n, MM, ph, 1.0), kt_r(n, MM, ph, -1.0)
    A, Ap = (rp + rm) / 2, (rp - rm) / 2
    viol = [m for m in range(n // 2, MM + 1) if abs(Ap[m - 1] - Z * A[m - 1]) > 1e-10]
    # cota de grado: z_k = w u_k, transformada en w separa el grado total L
    u = np.exp(1j * rngf.uniform(-1, 1, n))
    P = 2 * MM + 3
    RA = np.array([(kt_r(n, MM, -1j * np.log(w * u), 1.0) + kt_r(n, MM, -1j * np.log(w * u), -1.0)) / 2
                   for w in np.exp(2j * np.pi * np.arange(P) / P)])
    LA = np.fft.fft(RA, axis=0) / P
    Ls = np.fft.fftfreq(P, 1 / P).astype(int)
    badL = [m for m in range(n // 2, MM + 1)
            if any(abs(v) > 1e-9 and L > m - n for L, v in zip(Ls, LA[:, m - 1]))]
    # regla de signo enlace a enlace, d_k a_k >= 0 con d_k = -s_k: para cada enlace k0 se sustituye
    # z_k0 -> w^{d_k0} z_k0, y el grado en w de cada monomio es d_k0 a_k0, que no debe ser negativo.
    badS = []
    for k0 in range(n):
        Pk = 2 * MM + 3
        dk = -(-1) ** k0
        RS = []
        for w in np.exp(2j * np.pi * np.arange(Pk) / Pk):
            zz = u.copy()
            zz[k0] = zz[k0] * w ** dk
            RS.append(kt_r(n, MM, -1j * np.log(zz), 1.0))
        LS = np.fft.fft(np.array(RS), axis=0) / Pk
        LsS = np.fft.fftfreq(Pk, 1 / Pk).astype(int)
        badS += [m for m in range(n // 2, MM + 1) if any(abs(v) > 1e-9 and L < 0 for L, v in zip(LsS, LS[:, m - 1]))]
    check(min(viol) == 3 * n // 2 and min(badL) == 3 * n // 2 and min(badS) == 3 * n // 2,
          f"   n = {n}: A'^(m) = Z A^(m), L <= m - n en la clase O y d_k a_k >= 0 en r para m < {3 * n // 2}; "
          f"primeras violaciones en m = {min(viol)}, {min(badL)} y {min(badS)}")

# Vestido local de r en el primer orden (Observación tras el Teorema teo:canales):
# r^(n/2+2) / r^(n/2) = alpha_n - (1/4) sum_k z_k^{2 d_k}, d_k = -s_k, con giros arbitrarios: la parte que
# depende de los giros es local y aditiva por enlace; solo la constante alpha_n depende de n.
for n in (4, 6, 8):
    dk = np.array([-(-1) ** k for k in range(n)])
    alphas = []
    for _ in range(3):
        ph = rngf.uniform(-.6, .6, n)
        rr = kt_r(n, n // 2 + 2, ph, 1.0)
        alphas.append(rr[n // 2 + 1] / rr[n // 2 - 1] + 0.25 * np.sum(np.exp(2j * dk * ph)))
    spread = max(abs(a - alphas[0]) for a in alphas)
    check(spread < 1e-12 and abs(alphas[0].imag) < 1e-12,
          f"   n = {n}: r^(n/2+2)/r^(n/2) + (1/4) sum_k z_k^(2 d_k) = {alphas[0].real:+.4f}, constante en los giros a {spread:.0e}")

# Identidad auxiliar (no está en el texto): r = Cov_psi(sigma(Lambda), N) / (1 - <sigma(Lambda)>_psi^2).
for n in (6, 8):
    ring = Ring(n)
    sL = 1 - 2 * (popcount(ring.X) % 2)
    for D, Th in ((10.0, 0.0), (10.0, 1.3), (20.0, 2.5)):
        Hm = eqH(n, 1 / D, Th / n)
        fpc = kt_fixed_point(ring, Hm)
        mu = fpc["psi"] / fpc["psi"].sum()
        Nf = (Hm @ fpc["psi"]) / fpc["psi"]
        mL = (mu * sL).sum()
        cov = (mu * sL * Nf).sum() - mL * (mu * Nf).sum()
        check(abs(cov / (1 - mL ** 2) - fpc["r"]) < 1e-12 * max(1, abs(fpc["r"])) + 1e-16,
              f"   n = {n}, Delta = {D:.0f}, Theta = {Th}: r = Cov/(1 - <sigma(Lambda)>^2) a "
              f"{abs(cov / (1 - mL ** 2) - fpc['r']):.0e}")

# Segundo orden del vestido (n = 6): r^(n/2+4)/r^(n/2) es un polinomio cuadrático en los w_k, y los pares de
# enlaces a distancia 3 llevan el coeficiente 1/16 de la exponencial del primer orden.
import itertools  # noqa: E402
n = 6
dk = np.array([-(-1) ** k for k in range(n)])
pares = list(itertools.combinations(range(n), 2))
filas, lados = [], []
for _ in range(45):
    ph = rngf.uniform(-.7, .7, n)
    rr = kt_r(n, n // 2 + 4, ph, 1.0)
    w = np.exp(2j * dk * ph)
    filas.append([1] + list(w) + list(w ** 2) + [w[a] * w[b] for a, b in pares])
    lados.append(rr[n // 2 + 3] / rr[n // 2 - 1])
Xf = np.array(filas)
sol = np.linalg.lstsq(Xf, np.array(lados), rcond=None)[0]
resid = np.abs(Xf @ sol - np.array(lados)).max()
lejos = [sol[1 + 2 * n + i] for i, (a, b) in enumerate(pares) if min(b - a, n - b + a) == 3]
check(resid < 1e-10 and max(abs(c - 1 / 16) for c in lejos) < 1e-10,
      f"   n = 6: segundo orden del vestido cuadrático en w (residuo {resid:.0e}); pares a distancia 3: "
      f"{np.round(np.real(lejos), 6)} = 1/16")

# Teorema teo:canales: r m_21 = h_21 + O(eps^{3n/2}), con h y m las matrices de H y P F en la base
# e_1 = P N, e_2 = P Nbar (en el marco girado, N es la función 1 y Nbar = sigma(Lambda)), y los canales de
# h_21 en razón Z, con giros por enlace aleatorios.
for n in (4, 6):
    ring = Ring(n)
    sLc = (1 - 2 * (popcount(ring.X) % 2)).astype(complex)
    ph = rngf.uniform(-.5, .5, n)
    Zc = np.exp(1j * ph.sum())
    for D in (16.0, 32.0):
        datos = {}
        for lam in (1.0, -1.0):
            Hm = eqH_tw(n, 1 / D, ph, lam)
            Hd = Hm.toarray()
            V = np.linalg.eigh(Hd)[1][:, :2]
            Pm = V @ V.conj().T
            e1, e2 = Pm @ np.ones(2 ** n, complex), Pm @ sLc
            Bm = np.stack([e1, e2], 1)
            h21 = np.linalg.lstsq(Bm, Hd @ e1, rcond=None)[0][1]
            m21 = np.linalg.lstsq(Bm, Pm @ (sLc * e1), rcond=None)[0][1]
            datos[lam] = (kt_fixed_point(ring, Hm)["r"], h21, m21)
        rr, hh, mm = datos[1.0]
        hA, hAp = (datos[1.0][1] + datos[-1.0][1]) / 2, (datos[1.0][1] - datos[-1.0][1]) / 2
        e_red, e_can = abs(rr * mm / hh - 1), abs(hAp / (Zc * hA) - 1)
        check(e_red < 20 * D ** -n and e_can < 20 * D ** -n,
              f"   n = {n}, Delta = {D:.0f}: |r m21/h21 - 1| = {e_red:.0e}, canales de h21: |h'/(Z h) - 1| = {e_can:.0e} "
              f"(eps^n = {D ** -n:.0e})")

# Corolario cor:signo: con n = 8 la regla de signo d_k a_k >= 0 falla en el orden n/2 + 6 = 10 < 3n/2. Se mira
# el exponente -2 de z_k en un enlace de O' (sentido natural d = +1): su peso relativo en r debe ir como eps^6.
n, k0, Pk = 8, 3, 33
ring8 = Ring(n)
u8 = np.exp(1j * rngf.uniform(-.5, .5, n))
pesos = {}
for D in (8.0, 12.0):
    rs = []
    for w in np.exp(2j * np.pi * np.arange(Pk) / Pk):
        zz = u8.copy()
        zz[k0] *= w
        rs.append(kt_fixed_point(ring8, eqH_tw(n, 1 / D, -1j * np.log(zz), 1.0), itmax=3000)["r"])
    Fw = np.fft.fft(np.array(rs)) / Pk
    pesos[D] = abs(Fw[-2]) / np.abs(Fw).max()
pend = np.log(pesos[8.0] / pesos[12.0]) / np.log(12 / 8)
check(pesos[12.0] > 1e-11 and abs(pend - 6) < 0.4,
      f"   n = 8: exponente -2 de z_k (enlace de O') en r, peso {pesos[8.0]:.1e} y {pesos[12.0]:.1e} con Delta = 8 y 12; "
      f"pendiente {pend:.2f} (eps^6: la regla de signo falla en el orden n/2 + 6)")

# Teorema teo:canalesunif: |r| <= n b_M y |A' - Z A| <= 2 n b_M (M eps)^{3n/2}, con M = 54, cerca del borde
# del disco, giro uniforme Theta = pi/2 y el enlace k0 = 1 (de O') con giro + pi.
Mu = 54.0
bM = (np.exp(8 / Mu) - 1 - 8 / Mu) + (1 + np.exp(8 / Mu)) / Mu + np.pi / (2 * Mu) * np.exp(4 / Mu)
for n in (6, 8, 10):
    ringu = Ring(n)
    for D in (55.0, 80.0):
        ph = np.full(n, np.pi / (2 * n))
        pht = ph.copy()
        pht[1] += np.pi
        r1 = kt_fixed_point(ringu, eqH_tw(n, 1 / D, ph, 1.0))["r"]
        r2 = kt_fixed_point(ringu, eqH_tw(n, 1 / D, pht, 1.0))["r"]
        Au, Apu = (r1 + r2) / 2, (r1 - r2) / 2
        cota = 2 * n * bM * (Mu / D) ** (3 * n / 2)
        check(max(abs(r1), abs(r2)) <= n * bM and abs(Apu - np.exp(1j * ph.sum()) * Au) <= cota,
              f"   n = {n:2d}, Delta = {D:.0f}: |r| = {max(abs(r1), abs(r2)):.1e} <= n b_M = {n * bM:.2f}; "
              f"|A' - Z A| = {abs(Apu - np.exp(1j * ph.sum()) * Au):.1e} <= {cota:.1e}")

# Lema lem:catalan y Proposición prop:catalan: sum_pi prod_t 1/b_t = k C_{k-1}, y
# r^(k) = (-1)^{k-1} 4 k C_{k-1} 2^{-k} z^{f0} (1 + Z), con f0 = -1 en O (enlaces de índice par) y giros por enlace.
import itertools as _it  # noqa: E402
from fractions import Fraction as _Fr  # noqa: E402
from math import comb as _comb  # noqa: E402
for kk in range(1, 8):
    tot = _Fr(0)
    for perm in _it.permutations(range(kk)):
        w, Sset = _Fr(1), set()
        for t in range(kk - 1):
            Sset.add(perm[t])
            w /= sum(1 for i in Sset if (i - 1) % kk not in Sset)
        tot += w
    assert tot == _comb(2 * kk - 2, kk - 1), kk
check(True, "   Lema lem:catalan: sum_pi prod_t 1/b_t = binom(2k-2, k-1) para k = 1..7 (aritmética exacta)")
for n in (4, 6, 8):
    kk = n // 2
    ph = rngf.uniform(-.6, .6, n)
    zv = np.exp(1j * ph)
    pred = (-1) ** (kk - 1) * 4 * kk * (_comb(2 * kk - 2, kk - 1) // kk) * 2.0 ** (-kk) \
        * np.prod(zv[0::2] ** -1) * (1 + np.prod(zv))
    rk = kt_r(n, kk, ph, 1.0)[kk - 1]
    check(abs(rk - pred) < 1e-12 * abs(pred),
          f"   Prop. prop:catalan, n = {n}: r^(n/2) = {rk:.6f}, fórmula {pred:.6f}")

# Proposición prop:saltos: la solución formal de nu = sum_s (2u)^s A_s(nu) es 2 (sqrt(1 + 2u) - 1) hasta u^6
# (aritmética exacta), es decir, los saltos de la pared son de Catalan en orden principal.
import sympy as _sp  # noqa: E402
_nu, _u = _sp.symbols("nu u")


def _A_irr(sm):
    tot = 0
    for perm in _it.permutations(range(1, sm + 1)):
        w, Sset, ok = 1, set(), True
        for t in range(sm - 1):
            Sset.add(perm[t])
            cc = sum(1 for j in range(1, sm) if j not in Sset and (j + 1) in Sset)
            if cc == 0:
                ok = False
                break
            w *= 1 / (_nu - 4 * cc)
        if ok:
            tot += w
    return _sp.together(tot)


SM = 6
_As = {sm: _A_irr(sm) for sm in range(1, SM + 1)}
_sol = 0
for _ in range(SM + 1):
    _sol = _sp.series(sum((2 * _u) ** sm * _As[sm].subs(_nu, _sol) for sm in range(1, SM + 1)), _u, 0, SM + 1).removeO()
_dif = _sp.simplify(_sp.expand(_sol) - _sp.series(2 * (_sp.sqrt(1 + 2 * _u) - 1), _u, 0, SM + 1).removeO())
check(_dif == 0, f"   Prop. prop:saltos: nu_+ = 2(sqrt(1+2u) - 1) hasta u^{SM}; coeficientes "
      f"{[_sp.nsimplify(_sp.expand(_sol).coeff(_u, sm)) for sm in range(1, SM + 1)]}")

# Teorema teo:saltos, paso 4: la solución explícita F_h(b) cumple F = 1 + x K_h F, con núcleo e^{-4(a-b)_+}.
from scipy import integrate as _integ  # noqa: E402
_errF = 0.0
for xv, hv, bv in [(0.1, 2.0, 0.7), (0.3, 5.0, 4.1), (0.05, 1.0, 0.0), (0.2, 8.0, 8.0)]:
    rv = np.sqrt(1 - xv)
    mmv, mpv = 2 * (1 - rv), 2 * (1 + rv)
    alv = 2 * (1 + rv) / ((1 + rv) ** 2 - (1 - rv) ** 2 * np.exp(-4 * rv * hv))
    Fh = lambda t: alv * (np.exp(mmv * t) - mmv / mpv * np.exp(mmv * hv) * np.exp(mpv * (t - hv)))  # noqa: E731
    rhs = 1 + xv * (_integ.quad(Fh, 0, bv)[0] + _integ.quad(lambda a_: Fh(a_) * np.exp(-4 * (a_ - bv)), bv, hv)[0])
    _errF = max(_errF, abs(Fh(bv) - rhs))
check(_errF < 1e-12, f"   Teorema teo:saltos: la solución de F'' - 4F' + 4xF = 0 cumple la ecuación integral a {_errF:.0e}")

# Teorema teo:doblete: ley del coseno del doblete exacto y degeneración en Theta = pi.
print("   doblete exacto (Teorema teo:doblete):")
for D in (6.0, 10.0):
    for n in (6, 8, 10):
        def low2(Th):
            Hm = eqH(n, 1 / D, Th / n)
            ev = np.linalg.eigvalsh(Hm.toarray()) if n <= 8 else \
                np.sort(sla.eigsh(Hm, k=2, which="SA", tol=1e-15)[0])
            return ev[0], ev[1]
        a0, b0 = low2(0.0)
        d0 = (b0 - a0) ** 2
        res = max(abs(((b - a) ** 2 - d0 * np.cos(Th / 2) ** 2) / d0)
                  for Th in (np.pi / 3, np.pi / 2, 2 * np.pi / 3) for a, b in [low2(Th)])
        api, bpi = low2(np.pi)
        check(res <= 2e-4 and (bpi - api) ** 2 / d0 <= 1e-18,
              f"   Delta = {D:3.0f}, n = {n:2d}: max |D(Theta) - D(0) cos^2(Theta/2)| / D(0) = {res:.1e}, "
              f"D(pi)/D(0) = {(bpi - api) ** 2 / d0:.0e}")

# ======================================================================================
# 3. El estado de prueba del Teorema teo:prueba
# ======================================================================================
def apply_site(vec, n, i, u):
    t = vec.reshape([2] * n)
    ax = n - 1 - i
    t = np.moveaxis(np.tensordot(u, t, axes=([1], [ax])), 0, ax)
    return t.reshape(-1)


def to_original(psi, n):
    u = frame(n)
    v = psi.copy()
    for i in range(n):
        v = apply_site(v, n, i, u[i].conj().T)
    return v / np.linalg.norm(v)


def rdm2(v, n, i):
    j = (i + 1) % n
    t = v.reshape([2] * n)
    ai, aj = n - 1 - i, n - 1 - j
    rest = [a for a in range(n) if a not in (ai, aj)]
    t = np.transpose(t, [ai, aj] + rest).reshape(4, -1)
    return t @ t.conj().T


SZ2 = np.diag([0.5, -0.5])
SP = np.array([[0, 1], [0, 0]], float)


def eps_inf_mp(D):
    """-E0/N de Yang--Yang con Delta > 1, en mpmath (la diferencia finita en doble precisión pierde
    ~1e-8 en Delta e_inf' con Delta = 30)."""
    g = mp.acosh(D)
    S = mp.nsum(lambda m: mp.exp(-2 * m * g) / (1 + mp.exp(-2 * m * g)), [1, mp.inf])
    return mp.sinh(g) * (mp.mpf(1) / 2 + 2 * S) - D / 4


def rho_inf(Delta):
    D = mp.mpf(Delta)
    e, de = float(eps_inf_mp(D)), float(mp.diff(eps_inf_mp, D))
    assert abs(e - eps_inf(Delta)) < 1e-12
    z, t = -de, -e + Delta * de
    return 0.25 * np.eye(4) + 4 * z * np.kron(SZ2, SZ2) + t * (np.kron(SP, SP.T) + np.kron(SP.T, SP))


def tracenorm(A):
    return np.sum(np.abs(np.linalg.eigvalsh((A + A.conj().T) / 2)))


print("\n3. Estado de prueba (Teorema teo:prueba): media en traslaciones de Psi_{n,phi}")
TRIAL = {}
for Delta in (5.0, 8.0, 12.0, 30.0):
    ri = rho_inf(Delta)
    for n in (6, 8, 10, 12):
        ring = Ring(n)
        dl = {}
        for Theta in (0.0, np.pi / 2, np.pi):
            phi = Theta / n
            fp = kt_fixed_point(ring, eqH(n, 1 / Delta, phi), itmax=2000)
            v = to_original(fp["psi"], n)
            rho = sum(rdm2(v, n, i) for i in range(n)) / n
            V = np.kron(np.eye(2), np.diag([np.exp(-1j * phi / 2), np.exp(1j * phi / 2)]))
            dl[Theta] = tracenorm(rho - V @ ri @ V.conj().T) if fp["conv"] else np.nan
        TRIAL[(Delta, n)] = dl
        if Delta == 30.0 and n >= 8:  # Teorema teo:refinamiento: exponente n - 1
            for t in dl:
                ex = np.log(TRIAL[(12.0, n)][t] / dl[t]) / np.log(30 / 12)
                check(abs(ex - (n - 1)) < 0.2,
                      f"   n = {n:2d}, Theta = {t:.3f}: exponente de delta_n entre Delta = 12 y 30 = {ex:.2f} (n - 1 = {n - 1})")
        cota = 2 * (2 / Delta) ** (n / 2)
        unif = max(abs(dl[t] / dl[0.0] - 1) for t in dl)
        check(all(np.isfinite(list(dl.values()))) and max(dl.values()) <= cota,
              f"Delta = {Delta:4.0f}, n = {n:2d}: delta_n(0, pi/2, pi) = {dl[0.0]:.3e}, {dl[np.pi / 2]:.3e}, "
              f"{dl[np.pi]:.3e} <= 2 (2/Delta)^(n/2) = {cota:.2e}; variación en Theta {unif:.1%}")
        for t, d in dl.items():
            ROWS.append(dict(prueba="estado_prueba", n=n, Delta=Delta, phi=t / n, it=0, err_ED=d,
                             norma=float("nan"), cota_norma=cota, extra=float("nan")))

# ======================================================================================
# 4. Lema de polímeros: |m_O(eps)| en el disco complejo
# ======================================================================================
print("\n4. Lema de polímeros: max |m_O| en |eps| = 0,999/232, O unidades matriciales de una arista")
th = 64 / (3 * 85)
Bprime = 128 * np.exp(10 * th) / th
units = []
for a in range(4):
    for b in range(4):
        Eab = np.zeros((4, 4))
        Eab[a, b] = 1
        units.append(Eab)
for n in (6, 8, 10):
    ring = Ring(n)
    Ops = [[rotate_op2(n, O, i) for O in units] for i in range(n)]
    for Theta in (0.0, np.pi):
        phi = Theta / n
        mmax, zmin, realerr = 0.0, np.inf, 0.0
        for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            eps = 0.999 / 232 * np.exp(1j * a)
            psi = kt_fixed_point(ring, eqH(n, eps, phi))["psi"]
            psit = np.conj(kt_fixed_point(ring, eqH(n, np.conj(eps), phi))["psi"])
            Z = np.sum(psit * psi)
            zmin = min(zmin, abs(Z) / np.sum(np.abs(psit * psi)))
            for i in range(n):
                for O in Ops[i]:
                    mmax = max(mmax, abs(np.sum(psit * (O @ psi)) / Z))
        check(mmax <= Bprime and zmin > 0.5,
              f"n = {n:2d}, Theta = {Theta:.3f}: max |m_O| = {mmax:.4f} (B' = {Bprime:.0f}), "
              f"min |Z| / sum |psi~ psi| = {zmin:.4f}")
        ROWS.append(dict(prueba="polimeros", n=n, Delta=232 / 0.999, phi=phi, it=0, err_ED=zmin,
                         norma=mmax, cota_norma=Bprime, extra=float("nan")))


# ======================================================================================
# 5. Ecuación de Bloch de la pared, n impar
# ======================================================================================
def tprime(n):
    N = 2 ** n
    s = np.arange(N)
    perm = ((s << 1) | (s >> (n - 1))) & (N - 1)
    evenmask = sum(1 << i for i in range(0, n, 2))
    u0 = 1 - 2 * (popcount(s & evenmask) % 2)
    sign = u0[perm] * u0

    def apply(f):
        out = np.empty_like(f)
        out[perm] = sign * f
        return out
    return apply


def bloch_fixed_point(ring, H, Tp, tol=1e-15, itmax=500):
    n, N = ring.n, 2 ** ring.n
    # posiciones de la pared: T'^y 1 = sigma(A_y)
    A, f = [None], np.ones(N, complex)
    for y in range(1, n):
        f = Tp(f)
        c = to_coef(f)
        k = int(np.argmax(np.abs(c)))
        assert abs(c[k] - 1) < 1e-12 and np.sum(np.abs(c) > 1e-12) == 1, "T'^y 1 no es +sigma(A_y)"
        A.append(k)
    A = np.array(A[1:])
    even = ring.size % 2 == 0
    Xset = even & (ring.X != 0)
    Xset[A] = False
    D = ring.D
    g = np.zeros(N, complex)
    t = np.zeros(n, complex)  # t[y], y = 1..n-1
    for it in range(itmax):
        W0 = np.exp(-0.5 * to_func(g))
        L = (H @ W0) / W0
        N0h = to_coef(L + (n - 2) + to_func(D * g))
        Rh = np.zeros((n, N), complex)
        W = W0
        for y in range(1, n):
            W = Tp(W)
            Rh[y] = to_coef(W / W0)
        gn = np.zeros_like(g)
        gn[Xset] = (N0h[Xset] - t[1:] @ Rh[1:, Xset]) / D[Xset]
        tn = np.zeros_like(t)
        tn[1:] = N0h[A] - (Rh[1:, A].T @ t[1:]) + t[1:]
        E = -(n - 2) + N0h[0] - t[1:] @ Rh[1:, 0]
        d = max(np.max(np.abs(gn - g)), np.max(np.abs(tn - t)))
        g, t = gn, tn
        if d < tol:
            break
    W0 = np.exp(-0.5 * to_func(g))
    Ws, W = [W0], W0
    for y in range(1, n):
        W = Tp(W)
        Ws.append(W)
    res = np.linalg.norm(H @ W0 - E * W0 - sum(t[y] * Ws[y] for y in range(1, n))) / np.linalg.norm(W0)
    oddc = np.max(np.abs(N0h[~even]))
    return dict(g=g, t=t, E=E, A=A, Xset=Xset, it=it + 1, conv=d < 1e-12, res=res, odd=oddc)


def even_block(H, n):
    N = 2 ** n
    reps = np.arange(N // 2)  # bit n-1 = 0
    comp = reps ^ (N - 1)
    P = sp.csr_matrix((np.full(N, 2 ** -0.5), (np.concatenate([reps, reps]), np.concatenate([reps, comp]))),
                      shape=(N // 2, N))
    return (P @ H @ P.T).toarray()


print("\n5. Ecuación de Bloch de la pared (eq:blochfijo), n impar")
M3 = 2000.0
for n in (5, 7, 9, 11):
    ring = Ring(n)
    Tp = tprime(n)
    for Delta in (60.0, 2500.0):
        eps = 1 / Delta
        for Phi in (0.0, np.pi / 2, np.pi):
            phi = Phi / n
            H = eqH(n, eps, phi)
            bp = bloch_fixed_point(ring, H, Tp)
            ks = 2 * np.pi * np.arange(n) / n
            y = np.arange(1, n)
            lam = np.array([bp["E"] + np.sum(bp["t"][1:] * np.exp(-1j * k * y)) for k in ks])
            ev = np.linalg.eigvalsh(even_block(H, n))
            err = np.max(np.abs(np.sort(lam.real) - ev[:n]))
            gap = ev[n] - bp["E"].real
            Dmin = np.min(ring.D[bp["Xset"]])
            half = np.all(ring.D[bp["Xset"]] >= ring.bd[bp["Xset"]] / 2)
            txt = (f"n = {n:2d}, Delta = {Delta:4.0f}, Phi = {Phi:.3f}: {bp['it']:2d} it., "
                   f"||H W0 - E W0 - sum t W_y|| = {bp['res']:.1e}, |lambda_n(k) - ED| = {err:.1e}, "
                   f"hueco (n+1)-ésimo - E = {gap:.3f}, max |Im lambda| = {np.max(np.abs(lam.imag)):.0e}")
            ok = bp["conv"] and bp["res"] < 1e-11 and err < 1e-10 and np.max(np.abs(lam.imag)) < 1e-10 \
                and bp["odd"] < 1e-12 and Dmin >= 2 and half
            extra = gap
            if Delta > M3:
                q = M3 * eps
                ns = norm_sharp(ring, bp["g"], q)
                tn = np.sum(np.abs(bp["t"][1:]) * q ** (-popcount(bp["A"]) / 2))
                CE = abs(bp["E"] + n - 2) / n
                txt += f"; ||g||_sharp = {ns:.4f} (<= {30 / M3:.4f}), ||t|| = {tn:.5f} (<= {6.2 / M3:.5f}), " \
                       f"|E+n-2|/n = {CE:.1e} (<= 8e-4), hueco >= r_+ - T = {3.86 - 6.2 / M3:.3f}"
                ok &= ns <= 30 / M3 and tn <= 6.2 / M3 and CE <= 8e-4 and gap >= 3.86 - 6.2 / M3
                ROWS.append(dict(prueba="bloch", n=n, Delta=Delta, phi=phi, it=bp["it"], err_ED=err,
                                 norma=ns, cota_norma=30 / M3, extra=extra))
            else:
                ROWS.append(dict(prueba="bloch", n=n, Delta=Delta, phi=phi, it=bp["it"], err_ED=err,
                                 norma=float("nan"), cota_norma=float("nan"), extra=extra))
            check(ok, txt)

out = ROOT / "data" / "xxz_kt_puntofijo.csv"
with open(out, "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(ROWS[0]))
    wr.writeheader()
    wr.writerows(ROWS)
print(f"\nescrito {out.relative_to(ROOT)}")
sys.exit(0 if OK else 1)

"""Series de serie_respuesta.py con radios de error rigurosos (aritmética punto medio-radio).

Cada cantidad se guarda como (m, r): m es exactamente lo que calcula serie_respuesta.py (mismas operaciones, en
el mismo orden) y r >= |valor exacto - m| componente a componente. Los radios se propagan con las cotas
estándar de redondeo en IEEE doble con redondeo al más próximo (u = 2^-53):
  * suma/resta: |fl(a + b) - (a + b)| <= u |fl(a + b)| (por componentes reales; vale para complejos);
  * producto complejo: <= sqrt(5) u |a||b| <= 3u |a||b|;
  * producto escalar o matriz-vector de N términos (cualquier orden de suma, con o sin FMA):
    <= gam(N) sum |a_i||b_i|, gam(N) = 2 (N + 3) u / (1 - 2 (N + 3) u);
  * división por un real exacto: <= u |cociente| (por componente);
y los propios radios, calculados en coma flotante con sumas de términos no negativos (error relativo
<= gam(N) < 1e-9 para N <= 2e6), se inflan por (1 + 2e-8) en cada paso, más 1e-300 por el subdesbordamiento.
Los operadores: entradas exactas 2 e^{i Theta/n} sqrt(|o_c|/|o_r|), 1, 1/sqrt2, +-i/sqrt2 por fases exactas
e^{2 pi i j q/(M n)}; las fases se calculan en mpmath (30 cifras) y se redondean, y las entradas en coma
flotante tienen error relativo <= 16u. Los duplicados (sumas de varias entradas en la misma posición) se acotan
con la matriz de valores absolutos de los sumandos.
Uso: python scripts/serie_intervalos.py n K salida.npz [M] [cubica] [cuarta] [k0] [js=0,1,...] [verbose] [D=..]\n(D: solo Theta = 0 y la hessiana, en la base truncada a D >= K + 2 saltos de los patrones, en momento 0)
(js: solo esos valores de Theta = 2 pi j/M; junta.py une las partes).
"""
import sys

import mpmath as mp
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, '/home/alex/fisica/holonomy/scripts')
from celda_k_flujo import sector
_argv, sys.argv = sys.argv, sys.argv[:1]
from k1_racional import base
import newton_graduado as NG
from serie_respuesta import momento0
sys.argv = _argv

B = base()
W = NG.W
U = 2.0 ** -53
UP = 1 + 2e-8
TINY = 1e-300


def gam(N):
    return 2 * (N + 3) * U / (1 - 2 * (N + 3) * U)


def up(x):
    return x * UP + TINY


class MR:
    """Array punto medio-radio."""
    __slots__ = ('m', 'r')

    def __init__(self, m, r=None):
        self.m = np.asarray(m)
        self.r = np.zeros(self.m.shape) if r is None else np.asarray(r, float)

    @property
    def a(self):
        return np.abs(self.m)

    def __getitem__(self, i):
        return MR(self.m[i], self.r[i])

    def __setitem__(self, i, v):
        if isinstance(v, MR):
            self.m[i] = v.m; self.r[i] = v.r
        else:                                       # valor exacto
            self.m[i] = v; self.r[i] = 0.0

    @property
    def shape(self):
        return self.m.shape

    def copy(self):
        return MR(self.m.copy(), self.r.copy())

    def conj(self):
        return MR(self.m.conj(), self.r)

    def transpose(self, *ax):
        return MR(self.m.transpose(*ax), self.r.transpose(*ax))

    @property
    def T(self):
        return MR(self.m.T, self.r.T)

    def reshape(self, *s):
        return MR(self.m.reshape(*s), self.r.reshape(*s))

    def __neg__(self):
        return MR(-self.m, self.r)

    def __add__(self, o):
        if isinstance(o, MR):
            m = self.m + o.m
            return MR(m, up(self.r + o.r + U * np.abs(m)))
        m = self.m + o
        return MR(m, up(self.r + U * np.abs(m)))
    __radd__ = __add__

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if isinstance(o, MR):
            m = self.m * o.m
            aa, ab = self.a, o.a
            return MR(m, up(aa * o.r + self.r * (ab + o.r) + 3 * U * aa * ab))
        ab = np.abs(o)                               # factor exacto
        return MR(self.m * o, up(self.r * ab + 3 * U * self.a * ab))
    __rmul__ = __mul__

    def __truediv__(self, d):
        """División por un real exacto (escalar o array)."""
        assert not isinstance(d, MR) and np.isrealobj(d)
        m = self.m / d
        return MR(m, up(self.r / np.abs(d) + 2 * U * np.abs(m)))


def stack(lst):
    return MR(np.array([x.m for x in lst]), np.array([x.r for x in lst]))


def mm(X, Y):
    """X @ Y con X: (p, N), Y: (N, q) (MR)."""
    N = X.shape[-1]
    aY = Y.a
    m = X.m @ Y.m
    r = X.r @ (aY + Y.r) + X.a @ (Y.r + gam(N) * aY)
    return MR(m, up(r))


def dotc(x, y):
    """sum conj(x) y para vectores MR."""
    N = x.shape[0]
    ay = y.a
    m = np.vdot(x.m, y.m)
    r = x.r @ (ay + y.r) + x.a @ (y.r + gam(N) * ay)
    return MR(m, up(r))


class Op:
    """Operador disperso: A (complejo), Aabs >= |A exacto| (entrada a entrada), d = error relativo de las
    entradas y del producto, de modo que |A_exacto x_exacto - fl(A x)| <= Aabs (r + d |x|)."""

    def __init__(self, A, Aabs, delta):
        self.A = A.tocsr(); self.Aabs = Aabs.tocsr()
        nnz = np.diff(self.A.indptr).max() if self.A.nnz else 0
        self.d = delta + gam(int(nnz))

    def __matmul__(self, x):
        m = self.A @ x.m
        r = self.Aabs @ (x.r + self.d * x.a)
        return MR(m, up(r))


def fase(j, M, q, n):
    """e^{2 pi i j q / (M n)} redondeada (error <= u |.| por componente)."""
    z = mp.expjpi(mp.mpf(2 * j * q) / (M * n))
    return complex(float(z.real), float(z.imag))


DEL = 16 * U       # error relativo de cada entrada en coma flotante


def operadores(n, j, M, k0=False):
    codes, dig = sector(n, 0)
    pw = 3 ** np.arange(n, dtype=np.int64)
    if k0:
        R, ridx, orb = momento0(n, codes)
        sq = np.sqrt(orb.astype(float))
        codes_all = codes
        fila = lambda new: ridx[np.searchsorted(codes_all, new)]
        peso = lambda r, c: sq[c] / sq[r]
        codes, dig = codes[R], dig[:, R]
    else:
        codes_all = codes
        fila = lambda new: np.searchsorted(codes_all, new)
        peso = lambda r, c: np.ones(np.size(r))
    N = codes.size
    ph = {q: fase(j, M, q, n) for q in range(-2 * n, 2 * n + 1)}
    H0 = np.zeros(N)
    filas, cols = [], []
    for s in range(n):
        k = (s + 1) % n
        a, b = dig[s], dig[k]
        H0 -= ((b - a) % 3 == 1)
        msk = (a < 2) & (b > 0)
        new = codes[msk] + pw[s] - pw[k]
        filas.append(fila(new)); cols.append(np.nonzero(msk)[0])
    r = np.concatenate(filas); c = np.concatenate(cols)
    vals = 2.0 * ph[1] * peso(r, c)
    A = sp.coo_matrix((vals, (r, c)), shape=(N, N)).tocsr()
    Aabs = sp.coo_matrix((np.abs(vals) * (1 + DEL), (r, c)), shape=(N, N)).tocsr()
    T = Op(A + A.getH(), (Aabs + Aabs.T) * (1 + 4 * U), DEL + gam(2 * n))
    def construir(w):
        Mw = NG.mat9(B[w])
        rows, cs, vs = [], [], []
        for s in range(n):
            k = (s + 1) % n
            col = dig[s] * 3 + dig[k]
            for row in range(9):
                coef = Mw[row, col]
                msk = np.abs(coef) > 0
                if not msk.any():
                    continue
                q = row // 3 - dig[s][msk]
                new = codes[msk] + (row // 3 - dig[s][msk]) * pw[s] + (row % 3 - dig[k][msk]) * pw[k]
                rr, cc = fila(new), np.nonzero(msk)[0]
                rows.append(rr); cs.append(cc)
                phq = np.array([ph[int(x)] for x in range(-2, 3)])[q + 2]
                vs.append(coef[msk] * phq * peso(rr, cc))
        vv = np.concatenate(vs); rr = np.concatenate(rows); cc = np.concatenate(cs)
        O = sp.coo_matrix((vv, (rr, cc)), shape=(N, N))
        Oa = sp.coo_matrix((np.abs(vv) * (1 + DEL), (rr, cc)), shape=(N, N))
        Os.append(Op(O, Oa * (1 + 4 * U), DEL + gam(4 * n)))
    pats = np.array(sorted(int(np.dot(np.array([(s + c) % 3 for s in range(n)]), pw)) for c in range(3)))
    if k0:
        P = np.unique(ridx[np.searchsorted(codes_all, pats)])
        assert P.size == 1
    else:
        P = np.searchsorted(codes, pats)
        assert np.array_equal(codes[P], pats)
    return H0, T, Os, P


def operadores_trunc(n, D):
    """Como operadores(..., k0=True) con Theta = 0, pero solo sobre las órbitas a <= D saltos de los patrones
    (BFS de radio_F.conjunto_k). Los términos que salen del conjunto se descartan: la serie es exacta hasta
    el orden K si D >= K + 2 para la hessiana (psi_m a <= m saltos, xi_m a <= m + 2)."""
    import radio_F as RF
    R, pw, pats = RF.conjunto_k(n, D)
    per = RF.canon(R, n)[2]
    sq = np.sqrt(per.astype(float))
    N = R.size
    dig = (R[:, None] // pw[None, :]) % 3
    dig = dig.T                                     # dig[s] = dígito del sitio s

    def fila(new):
        rep = RF.canon(new, n)[0]
        idx = np.searchsorted(R, rep)
        ok = (idx < N) & (R[np.minimum(idx, N - 1)] == rep)
        return idx, ok
    H0 = np.zeros(N)
    filas, cols = [], []
    for s_ in range(n):
        k = (s_ + 1) % n
        a, b = dig[s_], dig[k]
        H0 -= ((b - a) % 3 == 1)
        msk = (a < 2) & (b > 0)
        idx, ok = fila(R[msk] + pw[s_] - pw[k])
        filas.append(idx[ok]); cols.append(np.nonzero(msk)[0][ok])
    r = np.concatenate(filas); c = np.concatenate(cols)
    vals = 2.0 * sq[c] / sq[r]
    A = sp.coo_matrix((vals.astype(complex), (r, c)), shape=(N, N)).tocsr()
    Aabs = sp.coo_matrix((np.abs(vals) * (1 + DEL), (r, c)), shape=(N, N)).tocsr()
    T = Op(A + A.getH(), (Aabs + Aabs.T) * (1 + 4 * U), DEL + gam(2 * n))
    def construir(w):
        Mw = NG.mat9(B[w])
        rows, cs, vs = [], [], []
        for s_ in range(n):
            k = (s_ + 1) % n
            col = dig[s_] * 3 + dig[k]
            for row in range(9):
                coef = Mw[row, col]
                msk = np.abs(coef) > 0
                if not msk.any():
                    continue
                new = R[msk] + (row // 3 - dig[s_][msk]) * pw[s_] + (row % 3 - dig[k][msk]) * pw[k]
                idx, ok = fila(new)
                rr, cc = idx[ok], np.nonzero(msk)[0][ok]
                rows.append(rr); cs.append(cc)
                vs.append(coef[msk][ok] * sq[cc] / sq[rr])
        vv = np.concatenate(vs); rr = np.concatenate(rows); cc = np.concatenate(cs)
        O = sp.coo_matrix((vv, (rr, cc)), shape=(N, N)).tocsr()
        Oa = sp.coo_matrix((np.abs(vv) * (1 + DEL), (rr, cc)), shape=(N, N)).tocsr()
        return Op(O, Oa * (1 + 4 * U), DEL + gam(4 * n))
    Os = [(lambda w=w: construir(w)) for w in W]      # perezosos: se construyen de uno en uno en serie()
    P = np.unique(np.searchsorted(R, RF.canon(pats, n)[0]))
    assert P.size == 1 and R[P[0]] == RF.canon(pats, n)[0][0]
    print(f"  base truncada: {N} órbitas a <= {D} saltos", flush=True)
    return H0, T, Os, P


# ---------------------------------------------------------------- series (último eje = orden)
def conv_abs(a, b, K):
    out = np.zeros(np.broadcast_shapes(a.shape, b.shape))
    for m in range(K + 1):
        out[..., m] = sum(a[..., i] * b[..., m - i] for i in range(m + 1))
    return out


def smul(a, b, K):
    m = np.zeros(np.broadcast_shapes(a.shape, b.shape), complex)
    for k in range(K + 1):
        m[..., k] = sum(a.m[..., i] * b.m[..., k - i] for i in range(k + 1))
    aa, ab = a.a, b.a
    r = conv_abs(aa, b.r, K) + conv_abs(a.r, ab + b.r, K) + gam(K + 2) * conv_abs(aa, ab, K)
    return MR(m, up(r))


def sinv(a, K):
    """1/a como serie; a[0] con radio < |a[0]|."""
    a0, ra0 = a.m[0], a.r[0]
    assert ra0 < 0.5 * abs(a0)
    m = np.zeros(K + 1, complex); r = np.zeros(K + 1)
    m[0] = 1 / a0
    d0 = ra0 / (abs(a0) * (abs(a0) - ra0))           # |1/a0_exacto - 1/a0|
    r[0] = up(d0 + 2 * U * abs(m[0]))
    ia = 1 / (abs(a0) - ra0)                          # >= |1/a0_exacto|
    for k in range(1, K + 1):
        s = sum(a.m[i] * m[k - i] for i in range(1, k + 1))
        rs = sum(abs(a.m[i]) * r[k - i] + a.r[i] * (abs(m[k - i]) + r[k - i]) for i in range(1, k + 1)) + \
            gam(k + 2) * sum(abs(a.m[i]) * abs(m[k - i]) for i in range(1, k + 1))
        rs = up(rs)
        m[k] = -s / a0
        # s_e / a0_e - s / a0 = (s_e - s)/a0_e + s (1/a0_e - 1/a0)
        r[k] = up(rs * ia + abs(s) * d0 + 3 * U * abs(m[k]))
    return MR(m, r)


def conv_diag(G, K):
    """sum_{i + j = m} G[..., i, j] (G MR, dos últimos ejes de órdenes)."""
    m = np.array([sum(G.m[..., i, k - i] for i in range(k + 1)) for k in range(K + 1)])
    r = np.array([sum(G.r[..., i, k - i] for i in range(k + 1)) + gam(k + 1) *
                  sum(np.abs(G.m[..., i, k - i]) for i in range(k + 1)) for k in range(K + 1)])
    m = np.moveaxis(m, 0, -1); r = np.moveaxis(r, 0, -1)
    return MR(m, up(r))


def braket(X, Y, K):
    return conv_diag(mm(X.conj(), Y.T), K)


def comb(ex, V, K):
    """sum_k ex[k] V[m-k] para m <= K (ex: serie MR, V: (K+1) x N MR)."""
    return stack([sum((V[m - k] * ex[k] for k in range(m + 1)), MR(np.zeros(V.shape[1], complex)))
                  for m in range(K + 1)])


def resolver(rhs_s, T, E, den, P, Psi, K, Kmin_norm=1):
    """x_m = -R (rhs_m - T x_{m-1} + sum_k E_k x_{m-k}), con x[P] por la normalización."""
    xs = []
    for m in range(K + 1):
        rhs = rhs_s[m].copy()
        if m >= 1:
            rhs = rhs - T @ xs[m - 1]
        for k in range(1, m + 1):
            rhs = rhs + xs[m - k] * E[k]
        x = (-rhs) / den
        x[P] = 0.0
        if m >= Kmin_norm:
            s = sum((dotc(Psi[i], xs[m - i]) for i in range(1, m + 1)), MR(np.zeros((), complex)))
            x[P] = (-s) / float(len(P))
        xs.append(x)
    return stack(xs)


def serie(n, K, j, M, cubica=True, cuarta=False, verbose=False, k0=False, ops=None):
    H0, T, Os, P = operadores(n, j, M, k0) if ops is None else ops
    N = H0.size
    E0 = H0[P[0]]
    den = E0 - H0
    deg = den == 0
    assert np.array_equal(np.nonzero(deg)[0], np.sort(P))
    den[deg] = 1.0
    psi = [MR(np.zeros(N, complex))]
    psi[0].m[P] = 1.0
    E = [MR(np.array(E0 + 0j))]
    for m in range(1, K + 1):
        rhs = T @ psi[m - 1]
        E.append(rhs[P[0]])
        for k in range(1, m + 1):
            rhs = rhs - psi[m - k] * E[k]
        v = rhs / den
        v[P] = 0.0
        psi.append(v)
    E = stack(E)
    Psi = stack(psi)
    if verbose:
        print(f"  psi: radio relativo máximo de E_k = {(E.r / (1e-300 + E.a)).max():.1e}", flush=True)

    Nn = braket(Psi, Psi, K)
    iN = sinv(Nn, K)
    nb = len(W)
    perezoso = callable(Os[0])
    getO = (lambda a: Os[a]()) if perezoso else (lambda a: Os[a])
    guarda_phi = not perezoso or cubica or cuarta

    def phi_de(a):
        Ua = (getO(a) @ Psi.T).T
        ex = smul(braket(Psi, Ua, K), iN, K)
        return ex, Ua - comb(ex, Psi, K)
    grad, Phi, Xi = [], [], []
    for a in range(nb):
        ex, ph = phi_de(a)
        grad.append(ex / float(n))
        xi = resolver(ph, T, E, den, P, Psi, K)
        if guarda_phi:
            Phi.append(ph)
        Xi.append(xi)
        if verbose:
            print(f"  xi a = {a}", flush=True)
    grad = stack(grad)
    Xi = stack(Xi)                                            # nb x (K+1) x N
    if guarda_phi:
        Phi = stack(Phi)
    if verbose:
        print(f"  xi: radio relativo máximo {(Xi.r.max(axis=2) / (1e-300 + Xi.a.max(axis=2))).max():.1e}", flush=True)
    if guarda_phi:
        S = stack([stack([braket(Phi[a], Xi[b], K) for b in range(nb)]) for a in range(nb)])
    else:                                                     # Phi_a se reconstruye (igual, determinista)
        S = stack([stack([braket(phi_de(a)[1], Xi[b], K) for b in range(nb)]) for a in range(nb)])
    S = smul(S, iN, K)
    hess = -(S + S.transpose(1, 0, 2).conj()) / float(n)
    out = dict(E=E / float(n), grad=grad, hess=hess, N=Nn)
    X2 = Xi.reshape(nb * (K + 1), N)
    XX = None
    if cubica or cuarta:
        G0 = mm(X2.conj(), X2.T).reshape(nb, K + 1, nb, K + 1).transpose(0, 2, 1, 3)
        XX = conv_diag(G0, K)                                 # nb x nb x (K+1)
    if cubica:
        t = MR(np.zeros((nb, nb, nb, K + 1), complex))
        for b in range(nb):
            Y = (Os[b] @ X2.T).T
            Gb = mm(X2.conj(), Y.T).reshape(nb, K + 1, nb, K + 1).transpose(0, 2, 1, 3)
            t[:, b, :, :] = conv_diag(Gb, K) - smul(XX, grad[b] * float(n), K)
            if verbose:
                print("  cubica b =", b, flush=True)
        t = smul(t, iN, K)
        s = t + t.transpose(1, 0, 2, 3) + t.transpose(0, 2, 1, 3)
        out['cub'] = (s + s.conj()) / float(n)
    if cuarta:
        ex = grad * float(n)
        X2c = X2.conj()

        def zeta(c, d):
            OX = (Os[c] @ Xi[d].T).T
            rhs_s = OX - comb(ex[c], Xi[d], K)
            pr = smul(braket(Psi, rhs_s, K), iN, K)
            rhs_s = rhs_s - comb(pr, Psi, K)
            return resolver(rhs_s, T, E, den, P, Psi, K)

        Uq = MR(np.zeros((nb, nb, nb, nb, K + 1), complex))
        for c in range(nb):
            for d in range(c, nb):
                zs = zeta(c, c) * 2.0 if d == c else zeta(c, d) + zeta(d, c)
                xz = conv_diag(mm(X2c, zs.T).reshape(nb, K + 1, K + 1), K)
                for b in range(nb):
                    Gb = conv_diag(mm(X2c, (Os[b] @ zs.T)).reshape(nb, K + 1, K + 1), K) - smul(xz, ex[b], K)
                    Uq[:, b, c, d] = Gb
                    Uq[:, b, d, c] = Gb
            if verbose:
                print("  cuarta: c =", c, flush=True)
        E2 = hess * (n / 2)                                   # n/2 exacto si n par; si no, redondeo cubierto
        Tq = smul(Uq * (-0.5) - smul(E2[:, :, None, None, :], XX[None, None, :, :, :], K), iN, K)
        import itertools
        s4 = None
        for p in itertools.permutations(range(4)):
            tp = Tq.transpose(p + (4,))
            s4 = tp if s4 is None else s4 + tp
        out['cua'] = (s4 + s4.conj()) / float(2 * n)
    return out


if __name__ == "__main__":
    n, K = int(sys.argv[1]), int(sys.argv[2])
    M = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4].isdigit() else 1
    js = list(range(M))
    for a in sys.argv:
        if a.startswith('js='):
            js = [int(x) for x in a[3:].split(',')]
    Dt = None
    for a in sys.argv:
        if a.startswith('D='):
            Dt = int(a[2:])
    if Dt is not None:
        assert M == 1 and Dt >= K + 2 and 'cubica' not in sys.argv and 'cuarta' not in sys.argv
    out = {}
    for j in js:
        r = serie(n, K, j, M, cubica=((j == 0) or ('cubica' in sys.argv)) and Dt is None,
                  cuarta='cuarta' in sys.argv, k0='k0' in sys.argv, verbose='verbose' in sys.argv,
                  ops=operadores_trunc(n, Dt) if Dt is not None else None)
        for key, v in r.items():
            out.setdefault(key, []).append(v.m)
            out.setdefault(key + '_r', []).append(v.r)
        rel = max((v.r / (1e-300 + np.abs(v.m))).max() for v in r.values())
        print(f"Theta_j = {j}/{M}: E/n = {np.real(r['E'].m[:4])} ...; radio relativo máximo {rel:.1e}", flush=True)
    np.savez(sys.argv[3], **{k: np.array(v) for k, v in out.items()}, M=M, K=K, n=n, js=np.array(js))

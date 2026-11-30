"""Lema D, D2: cota rigurosa de las paredes de un par (celda_k_notas.md, 9.39).

Evento con vuelta (J = n) y un par extra = esqueleto (los saltos mínimos: 1 a la derecha en cada enlace A = 3k, 2 en
cada C = 3k+2, ninguno en B) + una excursión e = +-1 en un enlace j durante un tramo. Todo evento de un par se obtiene
así (eligiendo cuál de los saltos a la derecha del enlace j es el extra: sobrecuenta <= F_j + 1).
Alturas: el enlace i es pared si h_{i-1} + h_i + h_{i+1} != 0 (mod 3). Mientras dura la excursión,
    W_real >= W' := max(2, W_esq + 3 - 2M),   M = paredes del esqueleto en j-1, j, j+1,
porque la excursión cambia solo esos tres enlaces: borra como mucho M y pone una pared en cada uno de los otros 3 - M.
Fuera de la excursión W_real = W_esq. Así, con las mismas sumas de caminos (peso 2 por salto, 1/W por intermedio),
    B(n) = sum_{esqueleto, excursión conexa} 2^{n+2} prod 1/W'   >=   (eventos de un par, con su W real).
"Conexa": durante la excursión el esqueleto tiene una pared en j-2..j+2 o un salto en j-3..j+3 (condición permisiva:
cota superior). Sin conexión la excursión es vacío (otro contorno), no parte del evento.
A'(n) es la misma suma con el W real (y la capacidad del estado real): mide lo que se pierde con la cota.
Se dividen por U_n (vuelta mínima, con capacidad). Uso: python scripts/paredes_un_par.py n_max
"""
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tunel_signo import patrones  # noqa: E402
from orden_theta import energia  # noqa: E402
from vuelta_minima import U  # noqa: E402


def paredes(h):
    n = len(h)
    return [1 if (h[i - 1] + h[i] + h[(i + 1) % n]) % 3 else 0 for i in range(n)]


def capacidad_ok(h):
    n = len(h)
    return all(0 <= (i % 3) + h[i - 1] - h[i] <= 2 for i in range(n))


def suma(n, real):
    F = [1 if i % 3 == 0 else (2 if i % 3 == 2 else 0) for i in range(n)]
    m = n + 2
    # estado: (h esqueleto, exc) con exc = None (sin empezar), (j, e, tocado) activa, 'fin'
    fr = {(tuple([0] * n), None): 1.0}
    for paso in range(1, m + 1):
        nu = defaultdict(float)
        for (h, exc), w in fr.items():
            # saltos del esqueleto
            for i in range(n):
                if h[i] < F[i]:
                    h2 = list(h); h2[i] += 1
                    nu[(tuple(h2), exc)] += 2 * w
            if exc is None:
                for j in range(n):
                    for e in (1, -1):
                        nu[(h, (j, e, False))] += 2 * w
            elif exc != 'fin' and exc[2]:
                nu[(h, 'fin')] += 2 * w
        if paso == m:
            return nu.get((tuple(F), 'fin'), 0.0)
        fr = {}
        for (h, exc), w in nu.items():
            Pe = paredes(h)
            We = sum(Pe)
            if exc is None or exc == 'fin':
                if We == 0:
                    continue  # patrón intermedio
                if real and not capacidad_ok(h):
                    continue
                fr[(h, exc)] = fr.get((h, exc), 0.0) + w / We
                continue
            j, e, toc = exc
            if not toc:
                toc = any(Pe[(j + d) % n] for d in range(-2, 3))
            if real:
                hr = list(h); hr[j] += e
                if not capacidad_ok(hr):
                    continue
                W = sum(paredes(hr))
                if W == 0:
                    continue
            else:
                M = Pe[(j - 1) % n] + Pe[j] + Pe[(j + 1) % n]
                W = max(2, We + 3 - 2 * M)
            k = (h, (j, e, toc))
            fr[k] = fr.get(k, 0.0) + w / W
    return 0.0


if __name__ == "__main__":
    prev = None
    for n in range(6, int(sys.argv[1]) + 1, 3):
        u = abs(U(n))
        B = suma(n, False) / u
        A = suma(n, True) / u
        d = '' if prev is None else f"; por celda: B +{B - prev[0]:.3f}, A' +{A - prev[1]:.3f}"
        print(f"n={n}: B/U = {B:.4f} (cota), A'/U = {A:.4f} (W real, sobrecontado){d}", flush=True)
        prev = (B, A)

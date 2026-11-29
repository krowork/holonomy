"""Une las partes (js=...) de serie_intervalos.py en un solo npz.
Uso: python scripts/junta_intervalos.py salida.npz parte1.npz parte2.npz ..."""
import sys

import numpy as np

partes = [np.load(f) for f in sys.argv[2:]]
fijo = ('M', 'K', 'n')
for k in fijo:
    assert len({int(p[k]) for p in partes}) == 1
out = {k: partes[0][k] for k in fijo}
for k in partes[0].files:
    if k not in fijo:
        out[k] = np.concatenate([p[k] for p in partes], axis=0)
assert sorted(out['js'].tolist()) == list(range(int(out['M']))), "faltan o sobran valores de Theta"
np.savez(sys.argv[1], **out)
print("unidos:", sorted(out['js'].tolist()))

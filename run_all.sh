#!/usr/bin/env bash
# Ejecuta todas las comprobaciones y regenera datos y figuras.
# Uso: ./run_all.sh [--rapido]   (--rapido omite los guiones de más de ~5 min)
set -u
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

FAST=(delta_inf_kappa xxz_ising_tamfinito xxz_impar_ising umbrales_pares doblete_par kohn_paso cota_derivada verify_sym verify_step3 verify_unique tri witness_check xxz sec ba verify_holonomia diamond_single diamond_ring diamond_numeros diamond_punto_a rigidez_diamantes diamond_igualdad escalera_testigo_fijo rigidez_qudit_limite rigidez_qudit_asint rigidez_numeros holonomia_numeros ladder_flujo)
SLOW=(table62 xxz_kt_puntofijo edge phistar primalU1 rank cusp certify_h witness_n chk baedge2 ladder sphere_series sphere_casquetes sphere_solape sphere_ambiente sphere_cmi rigidez_anillos xi_tunel testigo_limite espinon_giro neel_bethe_negativo monotonia_theta aklt_lanczos mps_aleatorio mps_su2)

scripts=("${FAST[@]}")
[[ "${1:-}" == "--rapido" ]] || scripts+=("${SLOW[@]}")

failed=()
for s in "${scripts[@]}"; do
    echo "=== $s"
    start=$SECONDS
    if ! "$PY" "scripts/$s.py"; then failed+=("$s"); fi
    echo "--- $s: $((SECONDS - start)) s"
done
"$PY" scripts/bafit.py
"$PY" scripts/figures.py

if ((${#failed[@]})); then
    echo "FALLAN: ${failed[*]}"
    exit 1
fi
echo "Todas las comprobaciones correctas."

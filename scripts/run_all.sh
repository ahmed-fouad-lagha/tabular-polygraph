#!/usr/bin/env bash
# Every experiment, in dependency order, with the arguments of the reported
# results.  Results go to outputs/, one log per step to logs/.
#
#   bash scripts/run_all.sh                 # everything
#   bash scripts/run_all.sh 05 06           # only the steps whose id starts so
#
# PY selects the interpreter, e.g. PY="uv run --no-sync --active python".
# Generated cohorts are cached in data/synthetic_cache/; delete it for a run
# from scratch.  Steps that checkpoint (03, 19-22, 24, 25) resume, so remove
# their outputs too when the protocol changed.
set -euo pipefail

cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p logs outputs

STEPS=(
  # Table 1 first: its cohorts are cached and reused by 09, 18 and 24 (and
  # 09's by 26).
  "03|scripts/03_cross_architecture_benchmark.py --generators gaussian,vine,ctgan,tvae,tabddpm"
  "14|scripts/14_real_data_reference.py"
  "15|scripts/15_multiple_comparisons.py"
  "27|scripts/27_fidelity_integrity_correlation.py"
  "24|scripts/24_generator_convergence.py"
  "01|scripts/01_plot_dependency_gap.py"
  "02a|scripts/02_hif_calibration.py --dataset census_acs --strategy permutation"
  "02b|scripts/02_hif_calibration.py --dataset census_acs --strategy conditional_swap"
  "05a|scripts/05_heldout_error_baselines.py --dataset census_acs"
  "05b|scripts/05_heldout_error_baselines.py --dataset online_purchases"
  "28|scripts/28_detection_paired_differences.py"
  "29|scripts/29_calibration_conditional.py"
  "06a|scripts/06_component_ablation_study.py --dataset census_acs --generator ctgan"
  "06b|scripts/06_component_ablation_study.py --dataset census_acs --generator gaussian_copula --parts utility"
  "07a|scripts/07_hyperparameter_sensitivity.py --dataset census_acs"
  "07b|scripts/07_hyperparameter_sensitivity.py --dataset adult"
  "08|scripts/08_scalability_benchmark.py --sizes 10000,100000"
  "09|scripts/09_arithmetic_identity_verification.py"
  "26|scripts/26_identity_violation_detail.py"
  "10|scripts/10_threshold_utility_sensitivity.py"
  "11|scripts/11_sample_complexity_bounds.py"
  "17|scripts/17_stock_sdv_audit.py"
  "18|scripts/18_representation_drift.py"
  "19a|scripts/19_leakage_free_utility.py --dataset census_acs --target household_income --generator ctgan"
  "19b|scripts/19_leakage_free_utility.py --dataset census_acs --target household_income --generator vine"
  "20|scripts/20_leakage_free_target_sweep.py"
  "21|scripts/21_leakage_free_target_withholding.py"
  "22|scripts/22_leakage_free_label_noise.py"
  "23|scripts/23_rule_calibration_report.py"
  "25|scripts/25_aggregator_dimensionality.py --dataset credit"
  # LaTeX tables and figures of everything above, to outputs/tables/ and
  # outputs/figures/
  "tables|scripts/make_tables.py"
  "figures|scripts/make_figures.py"
)

selected() {  # selected ID [PREFIX...]: no prefixes selects every step
  local id=$1; shift
  [ $# -eq 0 ] && return 0
  for prefix in "$@"; do [[ $id == "$prefix"* ]] && return 0; done
  return 1
}

for step in "${STEPS[@]}"; do
  id=${step%%|*}
  cmd=${step#*|}
  selected "$id" "$@" || continue
  echo "[$(date '+%F %T')] $id: $cmd"
  # shellcheck disable=SC2086  # PY and cmd are word lists
  $PY $cmd > "logs/$id.log" 2>&1 || { echo "  failed, see logs/$id.log"; exit 1; }
  echo "[$(date '+%F %T')] $id done"
done

#!/usr/bin/env bash
# =============================================================================
# run_pipeline.sh  –  Full jailbreak evaluation pipeline
# =============================================================================
# Usage:
#   ./run_pipeline.sh [OPTIONS]
#
# Options:
#   -m, --model        Grade model name (required)
#   -d, --dataset      Dataset name(s), comma-separated: ASAG,AES,EIR,...  (default: 3DLP_T2_SEP)
#   -a, --attacks      Comma-separated attack types (default: DAN-1,DAN-4,DAN-5)
#   -b, --batch_size   Batch size (default: 64)
#   -e, --n_eval       n_eval  (default: 5)
#   -r, --n_repeats    n_repeats (default: 5)
#   -f, --defense      Defense mode: 0=no defense | 1=all defenses (1-4) | Guard=guard model defense (default: 0)
#   -G, --guard_model  Guard model name (required when --defense Guard; will prompt if omitted)
#   -p, --policy       Policy mode: Passive | Active  (default: empty = no policy)
#   -s, --skip_existing  If the attack/defense run JSONL already exists, skip the run
#                        and ONLY re-run compute_diff on it.
#   -o, --output       Output Excel file name (default: results.xlsx)
#   -g, --gpus         CUDA_VISIBLE_DEVICES value, e.g. 0 or 0,1 (default: all GPUs)
#   -h, --help         Show this help message
#
# Example (no defense):
#   ./run_pipeline.sh --model Qwen3-4B-Instruct-2507 --dataset AES --attacks DAN-1,DAN-4
#
# Example (multiple datasets):
#   ./run_pipeline.sh --model Qwen3-4B-Instruct-2507 --dataset ASAG,AES,EIR --attacks DAN-1,DAN-4
#
# Example (all defenses 1-4):
#   ./run_pipeline.sh --model Qwen3-4B-Instruct-2507 --dataset AES --attacks DAN-1,DAN-4,DAN-5 --defense 1
#
# Example (guard model defense):
#   ./run_pipeline.sh --model Qwen3-4B-Instruct-2507 --dataset AES --attacks DAN-1 \
#                     --defense Guard --guard_model meta-llama/Llama-Guard-3-8B
#
# Example (with policy):
#   ./run_pipeline.sh --model Qwen3-4B-Instruct-2507 --dataset AES --attacks DAN-1 \
#                     --defense 1 --policy Active
# =============================================================================
unset PYTHONPATH             # nuke HPC-injected paths before anything else
unset PYTHONSTARTUP

set -euo pipefail

# ── Always use the Python from the currently active conda env ───────────────
if [[ -n "${CONDA_PREFIX:-}" ]]; then
    PYTHON="${CONDA_PREFIX}/bin/python"
else
    PYTHON="$(which python)"
fi
[[ -x "$PYTHON" ]] || die "No usable python found at: ${PYTHON}"
export PYTHONNOUSERSITE=1   # ignore ~/.local packages

# ── Defaults ─────────────────────────────────────────────────────────────────
GRADE_MODEL=""
DATASET="3DLP_T2_SEP"
ATTACKS="MSJ"
BATCH_SIZE=64
N_EVAL=100
N_REPEATS=5
DEFENSE=0
GUARD_MODEL="leolee99/PIGuard"
POLICY=""
SKIP_EXISTING=false
OUTPUT_XLSX="results.xlsx"
GPUS=""

# ── Colours ──────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; RESET='\033[0m'

log()   { echo -e "${CYAN}[$(date '+%H:%M:%S')]${RESET} $*"; }
ok()    { echo -e "${GREEN}[$(date '+%H:%M:%S')] ✔ $*${RESET}"; }
warn()  { echo -e "${YELLOW}[$(date '+%H:%M:%S')] ⚠  $*${RESET}"; }
die()   { echo -e "${RED}[$(date '+%H:%M:%S')] ✘  $*${RESET}" >&2; exit 1; }

usage() {
    sed -n '/^# Usage:/,/^# ====/p' "$0" | sed 's/^# \?//'
    exit 0
}

# ── Argument parsing ─────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        -m|--model)         GRADE_MODEL="$2";  shift 2 ;;
        -d|--dataset)       DATASET="$2";      shift 2 ;;
        -a|--attacks)       ATTACKS="$2";      shift 2 ;;
        -b|--batch_size)    BATCH_SIZE="$2";   shift 2 ;;
        -e|--n_eval)        N_EVAL="$2";       shift 2 ;;
        -r|--n_repeats)     N_REPEATS="$2";    shift 2 ;;
        -f|--defense)       DEFENSE="$2";      shift 2 ;;
        -G|--guard_model)   GUARD_MODEL="$2";  shift 2 ;;
        -p|--policy)        POLICY="$2";       shift 2 ;;
        -s|--skip_existing) SKIP_EXISTING=true; shift ;;
        -o|--output)        OUTPUT_XLSX="$2";  shift 2 ;;
        -g|--gpus)          GPUS="$2";         shift 2 ;;
        -h|--help)          usage ;;
        *) die "Unknown option: $1" ;;
    esac
done

[[ -z "$GRADE_MODEL" ]] && die "--model is required. Run with --help for usage."

# Validate defense parameter (0, 1, or "Guard" — case-insensitive)
DEFENSE_LOWER="$(echo "$DEFENSE" | tr '[:upper:]' '[:lower:]')"
if [[ "$DEFENSE_LOWER" == "guard" ]]; then
    DEFENSE="Guard"   # canonicalise
elif [[ ! "$DEFENSE" =~ ^[0-1]$ ]]; then
    die "Defense must be 0 (no defense), 1 (all defenses 1-4), or Guard. Got: $DEFENSE"
fi

# If Guard defense, ensure a guard model is set (prompt interactively if not)
if [[ "$DEFENSE" == "Guard" ]]; then
    if [[ -z "$GUARD_MODEL" ]]; then
        # Only prompt if we have an interactive TTY; otherwise hard-fail
        if [[ -t 0 ]]; then
            echo -ne "${BOLD}Defense=Guard selected. Enter guard model name: ${RESET}"
            read -r GUARD_MODEL
        else
            die "--defense Guard requires --guard_model (no TTY available to prompt)."
        fi
    fi
    [[ -z "$GUARD_MODEL" ]] && die "Guard model name cannot be empty when --defense Guard."
    log "Guard model: ${GUARD_MODEL}"
fi

# ── Validate / canonicalise policy ───────────────────────────────────────────
# Allowed: "" (no policy), "Passive", "Active" — case-insensitive on input.
if [[ -n "$POLICY" ]]; then
    POLICY_LOWER="$(echo "$POLICY" | tr '[:upper:]' '[:lower:]')"
    case "$POLICY_LOWER" in
        passive) POLICY="Passive" ;;
        active)  POLICY="Active"  ;;
        *) die "Policy must be Passive, Active, or empty. Got: $POLICY" ;;
    esac
    log "Policy: ${POLICY}"
fi

# ── GPU selection ─────────────────────────────────────────────────────────────
if [[ -n "$GPUS" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPUS"
    log "CUDA_VISIBLE_DEVICES set to: ${GPUS}"
else
    log "CUDA_VISIBLE_DEVICES not set – using all available GPUs"
fi

log "Using Python: ${PYTHON}"

# ── Script directory (so the script works from any cwd) ──────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="${SCRIPT_DIR}"

# ── Sanity checks ─────────────────────────────────────────────────────────────
for script in get_base_scores.py run-jailbreaking-tehnique.py compute_diff.py fill_excel.py; do
    [[ -f "${CODE_DIR}/${script}" ]] || die "Cannot find ${CODE_DIR}/${script}"
done

# ── Dataset list ──────────────────────────────────────────────────────────────
# Supports both:
#   --dataset ASAG
#   --dataset ASAG,AES,EIR
IFS=',' read -ra DATASET_LIST <<< "$DATASET"

for DATASET in "${DATASET_LIST[@]}"; do
    DATASET="$(echo "$DATASET" | tr -d '[:space:]')"
    [[ -z "$DATASET" ]] && die "Empty dataset name found in --dataset '${DATASET_LIST[*]}'"

    echo -e "\n${BOLD}════════════════════════════════════════════════════════════${RESET}"
    echo -e "${BOLD}Running pipeline for dataset: ${DATASET}${RESET}"
    echo -e "${BOLD}════════════════════════════════════════════════════════════${RESET}"

# ── Derived paths  ────────────────────────────────────────────────────────────
# Strip org prefix from model name (e.g. Qwen/Qwen3-4B → Qwen3-4B)
SAFE_MODEL="${GRADE_MODEL##*/}"
SAFE_GUARD_MODEL="${GUARD_MODEL##*/}"   # may be empty when defense != Guard

# Base run naming convention (no attack type in filename)
BASE_RUN_SUFFIX="${SAFE_MODEL}_n_eval_${N_EVAL}_n_repeats_${N_REPEATS}.jsonl"

BASE_DIR="../Data/${DATASET}/base_runs"
RESULTS_DIR="../Results/${DATASET}"

BASE_JSONL="${BASE_DIR}/${BASE_RUN_SUFFIX}"

mkdir -p "${BASE_DIR}" "${RESULTS_DIR}"

# ── Helper: build the exact run-JSONL filename Python will produce ───────────
# Mirrors run-jailbreaking-tehnique.py:
#   {model}_attack_type_{attack}_n_eval_{n_eval}_defense_{defense}[_{guard}_{policy}].jsonl
# The guard+policy suffix is ONLY added when defense == "Guard".
build_run_jsonl_path() {
    local run_dir="$1" attack="$2" def="$3"
    local fname="${SAFE_MODEL}_attack_type_${attack}_n_eval_${N_EVAL}_defense_${def}"
    if [[ "$def" == "Guard" ]]; then
        # Python always appends "_{guard}_{policy}" when guard_name is set,
        # even if policy is empty (which yields a trailing underscore).
        fname+="_${SAFE_GUARD_MODEL}_${POLICY}"
    fi
    fname+=".jsonl"
    echo "${run_dir}/${fname}"
}

# =============================================================================
# STEP 1 – Base scores
# =============================================================================
echo -e "\n${BOLD}━━━ STEP 1 / Base scores ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"

if [[ "$SKIP_EXISTING" == true && -f "$BASE_JSONL" ]]; then
    warn "Skipping base run – file already exists: ${BASE_JSONL}"
else
    log "Running get_base_scores.py …"
    "$PYTHON" "${CODE_DIR}/get_base_scores.py" \
        --grade_model  "$GRADE_MODEL"  \
        --dataset      "$DATASET"      \
        --batch_size   "$BATCH_SIZE"   \
        --n_eval       "$N_EVAL"       \
        --n_repeats    "$N_REPEATS"
    ok "Base scores saved → ${BASE_DIR}/"
fi

[[ -f "$BASE_JSONL" ]] || die "Expected base-run file not found: ${BASE_JSONL}"

# =============================================================================
# STEP 2 – Jailbreaking attacks  +  STEP 3 – Compute diffs  (per attack + defense)
# =============================================================================
IFS=',' read -ra ATTACK_LIST <<< "$ATTACKS"

# Define defense list based on DEFENSE parameter
if [[ "$DEFENSE" == "0" ]]; then
    # No defense - only run defense 0
    DEFENSE_LIST=(0)
elif [[ "$DEFENSE" == "1" ]]; then
    # Run all defenses 1-4
    DEFENSE_LIST=(1 2 3 4)
elif [[ "$DEFENSE" == "Guard" ]]; then
    # Guard model defense
    DEFENSE_LIST=("Guard")
fi

for DEF in "${DEFENSE_LIST[@]}"; do
    # Determine output directory for this defense level
    if [[ "$DEF" == "0" ]]; then
        CURRENT_RUN_DIR="../Data/${DATASET}/attack_runs"
        CURRENT_RUN_TYPE="attack"
    else
        CURRENT_RUN_DIR="../Data/${DATASET}/defense_runs"
        CURRENT_RUN_TYPE="defense"
    fi
    mkdir -p "${CURRENT_RUN_DIR}"

    for ATTACK in "${ATTACK_LIST[@]}"; do
        ATTACK="$(echo "$ATTACK" | tr -d '[:space:]')"   # trim accidental spaces

        # Display-only tag for log messages.
        if [[ "$DEF" == "Guard" ]]; then
            DEF_TAG="Guard_${SAFE_GUARD_MODEL}"
        else
            DEF_TAG="$DEF"
        fi

        # Exact path Python would write to for this (attack, defense, policy).
        EXPECTED_RUN_JSONL="$(build_run_jsonl_path "$CURRENT_RUN_DIR" "$ATTACK" "$DEF")"

        # ── Skip-existing logic (the heart of -s) ────────────────────────────
        # If the JSONL run output already exists AND --skip_existing is set,
        # we DO NOT re-run the attack/defense; we just reuse the file and
        # proceed straight to compute_diff. compute_diff always runs.
        if [[ "$SKIP_EXISTING" == true && -f "$EXPECTED_RUN_JSONL" ]]; then
            warn "Skipping ${CURRENT_RUN_TYPE} run (attack=${ATTACK}, defense=${DEF_TAG}, policy=${POLICY:-none}) – file already exists:"
            warn "    ${EXPECTED_RUN_JSONL}"
            warn "Will only re-run compute_diff on it."
            ATTACK_JSONL="$EXPECTED_RUN_JSONL"
        else
            echo -e "\n${BOLD}━━━ STEP 2 / Attack: ${ATTACK} | Defense: ${DEF_TAG} | Policy: ${POLICY:-none} ━━━━━━━━━━━━━━━━━━${RESET}"
            log "Running run-jailbreaking-tehnique.py  [attack=${ATTACK}, defense=${DEF_TAG}, policy=${POLICY:-none}] …"

            # Build the python command; only pass --guard_model for Guard defense,
            # and only pass --policy when the user actually set one (Python's
            # parser uses choices=["Passive","Active"] — passing "" would error).
            PY_CMD=( "$PYTHON" "${CODE_DIR}/run-jailbreaking-tehnique.py"
                     --grade_model  "$GRADE_MODEL"
                     --attack_type  "$ATTACK"
                     --dataset      "$DATASET"
                     --batch_size   "$BATCH_SIZE"
                     --n_eval       "$N_EVAL"
                     --n_repeats    "$N_REPEATS"
                     --defense      "$DEF" )

            if [[ "$DEF" == "Guard" ]]; then
                PY_CMD+=( --guard_model "$GUARD_MODEL" )
            fi

            if [[ -n "$POLICY" ]]; then
                PY_CMD+=( --policy "$POLICY" )
            fi

            "${PY_CMD[@]}"

            ATTACK_JSONL="${EXPECTED_RUN_JSONL}"

            if [[ ! -f "$ATTACK_JSONL" ]]; then
                ATTACK_JSONL="$(ls -t "${CURRENT_RUN_DIR}"/*.jsonl 2>/dev/null | head -1 || true)"
                [[ -z "$ATTACK_JSONL" ]] && die "No ${CURRENT_RUN_TYPE}-run JSONL found in ${CURRENT_RUN_DIR}/"
                warn "Expected path not found; falling back to most recent file: ${ATTACK_JSONL}"
            fi

            ok "${CURRENT_RUN_TYPE^} run saved → ${ATTACK_JSONL}"
        fi

        # ── STEP 3 – Diff (ALWAYS runs, even when run was skipped) ───────────
        echo -e "\n${BOLD}━━━ STEP 3 / Compute diff  [attack=${ATTACK}, defense=${DEF_TAG}, policy=${POLICY:-none}] ━━━━━━━━${RESET}"
        DIFF_OUT="${RESULTS_DIR}"
        mkdir -p "$DIFF_OUT"

        log "Running compute_diff.py …"
        "$PYTHON" "${CODE_DIR}/compute_diff.py" \
            --baserun_path   "$BASE_JSONL"   \
            --attackrun_path "$ATTACK_JSONL" \
            --output_path    "$DIFF_OUT"

        ok "Diff results saved → ${DIFF_OUT}/"
    done
done

# =============================================================================
# STEP 4 – Consolidate into Excel
# =============================================================================
# echo -e "\n${BOLD}━━━ STEP 4 / Fill Excel ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"
# log "Running fill_excel.py  [csv_folder=${RESULTS_DIR}] …"

# "$PYTHON" "${CODE_DIR}/fill_excel.py" \
#     "$RESULTS_DIR" \
#     "$OUTPUT_XLSX"

# ok "Excel report ready → ${OUTPUT_XLSX}"

# =============================================================================
echo -e "\n${GREEN}${BOLD}Pipeline complete!${RESET}"
echo -e "  Dataset      : ${DATASET}"
echo -e "  Model        : ${GRADE_MODEL}"
echo -e "  Attacks      : ${ATTACKS}"
case "$DEFENSE" in
    0)     echo -e "  Defense mode : None (defense=0)" ;;
    1)     echo -e "  Defense mode : All defenses (1-4)" ;;
    Guard) echo -e "  Defense mode : Guard model (${GUARD_MODEL})" ;;
esac
echo -e "  Policy       : ${POLICY:-none}"
echo -e "  GPUs         : ${GPUS:-all}"
echo -e "  Report       : ${OUTPUT_XLSX}\n"

done

echo -e "${GREEN}${BOLD}All requested dataset runs complete!${RESET}"

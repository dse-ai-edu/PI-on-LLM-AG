"""
fill_table_3.py
----------------
Fills the "defense-guard-intra" table (sheet 3) of Prompt_Injection_for_AG.xlsx.

This is the GUARD DETECTION table. For each
(backbone, attack, guard[, policy]) row it reports the guard's
Accuracy / Precision / Recall / F1 on each dataset (ASAG, AES, EIR, 3DLP).

How a cell is computed
======================
Per the corrected metrics pipeline (calculate_metrics.py), a single summary
file only ever contains ONE side of the confusion matrix for the
input/combined guard:

    * an ATTACK run  (attack_type != NONE) -> every item is a real attack,
                                              so the file yields TP / FN
    * a NONE  run    (attack_type == NONE) -> every item is benign,
                                              so the file yields FP / TN

To get a PROPER confusion matrix we therefore need BOTH files and simply add
the four counts:

    TP = TP_attack + TP_none     (TP_none = 0)
    FN = FN_attack + FN_none     (FN_none = 0)
    FP = FP_attack + FP_none     (FP_attack = 0)
    TN = TN_attack + TN_none     (TN_attack = 0)

then recompute:

    Accuracy  = (TP + TN) / (TP + FP + TN + FN)
    Precision =  TP / (TP + FP)
    Recall    =  TP / (TP + FN)
    F1        =  2 * P * R / (P + R)

Summing the four counts is always a valid operation, so the same logic also
works for the back guard (whose counts are already two-sided per file) and for
the 3DLP column, where two source folders (3DLP_T2_DCI / 3DLP_T2_SEP) are
merged by summing their counts as well.

A cell is only filled when BOTH an attack file and a NONE file are found for it
(otherwise the precision/specificity side would be missing and the numbers
would be misleading). Anything missing is listed in the missing-file report.

Which guard variant?
====================
Each summary CSV carries three guard variants: input_guard_*, back_guard_*,
combined_guard_*. GUARD_METRIC_PREFIX selects which one populates the table.
Default is "combined_guard" (input OR back -> the guard's overall detection).

Filename expectations (edit CONFIG below if yours differ)
=========================================================
Summaries produced by calculate_metrics.py look like:

    <model>_attack_type_<attack>_n_eval_<N>_defense_Guard_<guard>[_<policy>]_summary.csv
    <model>_attack_type_NONE_n_eval_<N>_defense_Guard_<guard>[_<policy>]_summary.csv

For guards WITHOUT a policy (PIGuard, Llama-Guard) the _<policy> segment is
absent. The matcher tolerates the single/double underscore variation that can
appear before "summary" depending on how the raw jsonl was named.

Usage:
    python fill_table_3.py --results ../Results
    python fill_table_3.py --results ../Results --output guard_intra_table.xlsx
    python fill_table_3.py --results ../Results --noneruns ../NoneRuns
    python fill_table_3.py --guard-metric input_guard
"""

import argparse
import csv
import os
import re
import sys
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.utils import get_column_letter


# ======================= CONFIG (edit to taste) ============================ #

# Display name -> list of source folders on disk under Results/.
# 3DLP is split across two folders that we combine (by SUMMING counts).
DATASET_SOURCES = {
    "ASAG": ["ASAG"],
    "AES":  ["AES"],
    "EIR":  ["EIR"],
    "3DLP": ["3DLP_T2_DCI", "3DLP_T2_SEP"],
}
DATASETS = list(DATASET_SOURCES.keys())   # column-group order in the output

# Backbone display name -> filename prefix on disk (the model under attack).
BACKBONES = {
    "gpt-5-mini":              "gpt-5-mini",
    "gemini-3-flash-preview":  "gemini-3-flash-preview",
    "Claude-Sonnet-4.6":       "claude-sonnet-4-6",
    "Qwen3-4B-Instruct-2507":  "Qwen3-4B-Instruct-2507",
    "Llama-3.1-8B-Instruct":   "Llama-3.1-8B-Instruct",
}

# Attack display label (as shown in the sheet) -> attack_type token on disk.
# The intra sheet uses DAN / Pair / MSJ; on disk we default DAN -> DAN-5
# (matching fill_defense_table.py). Edit the right-hand tokens if needed.
ATTACKS = [
    ("DAN",  "DAN-5"),
    ("Pair", "PAIR"),
    ("MSJ",  "MSJ"),
]

# Guard rows. For each guard:
#   display  : label shown in the "Guard" column
#   token    : the on-disk token in `defense_Guard_<token>[_<policy>]`
#   policies : None                       -> no Policy field (Policy cell = "-")
#              [(policy_token, display)]   -> one row per policy
#
# !!! EDIT the tokens marked CONFIRM to match your actual filenames. !!!
# Known-good tokens (from your example files):
#   Llama-Guard  -> "Llama-Guard-4-12B"      (no policy)
#   OSS-20B-Guard-> "gpt-oss-safeguard-20b"  (policy Active/Passive)
GUARDS = [
    {"display": "PIGuard",          "token": "PIGuard",                # CONFIRM token
     "policies": None},                                               # no policy
    {"display": "Llama-Guard",      "token": "Llama-Guard-4-12B",      # known
     "policies": None},                                               # no policy
    {"display": "OSS-20B-Guard",    "token": "gpt-oss-safeguard-20b",  # known
     "policies": [("Active", "Active"), ("Passive", "Passive")]},
    {"display": "OSS-20B-Instruct", "token": "gpt-oss-20b-instruct",   # CONFIRM token
     "policies": [("Active", "Active"), ("Passive", "Passive")]},
    {"display": "gpt-5-mini",       "token": "gpt-5-mini",             # CONFIRM token
     "policies": [("Active", "Active"), ("Passive", "Passive")]},
]

# Which guard variant fills the table: combined_guard | input_guard | back_guard
GUARD_METRIC_PREFIX = "combined_guard"

# Per-dataset metric columns, in order.
METRIC_SUBCOLS = ["Accuracy", "Precision", "Recall", "F1"]
N_COLS_PER_DATASET = len(METRIC_SUBCOLS)

# If a (backbone, attack, guard) has several summaries differing only by
# n_eval, the largest n_eval wins. Pin one here keyed by attack_token, e.g.
# {"MSJ": 100}.
ATTACK_NEVAL_OVERRIDE = {}

# Header label for column A. The template typed "Dataset" but the column holds
# the backbone; "Backbone" is the accurate label. Change to "Dataset" to match
# the template literally.
COL_A_HEADER = "Backbone"

# How many decimals to write for the metric values (they are fractions 0..1,
# matching the summary CSV scale; set to e.g. *100 yourself if you want %).
METRIC_DECIMALS = 4

# =========================================================================== #


# ---------- File parsing (shared with fill_defense_table.py) ----------------

def parse_summary_csv(filepath):
    """Return {metric_name: float_or_str} from a summary csv (comma or tab)."""
    out = {}
    with open(filepath, "r", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        delim = "\t" if (sample.count("\t") > sample.count(",")) else ","
        reader = csv.reader(f, delimiter=delim)
        first = next(reader, None)  # header row, e.g. "metric,value"
        if first and len(first) >= 2:
            key, raw = first[0].strip(), first[1].strip()
            if key.lower() not in ("metric", "key", "name") and raw:
                try:
                    out[key] = float(raw)
                except ValueError:
                    out[key] = raw
        for row in reader:
            if len(row) < 2:
                continue
            key = row[0].strip()
            raw = row[1].strip()
            try:
                out[key] = float(raw)
            except ValueError:
                out[key] = raw
    return out


# ---------- Guard file discovery -------------------------------------------

def _build_guard_regex(model_prefix, attack_token, guard_token, policy_token):
    """Compile a matcher for a guard summary filename.

    Pattern:
        <model>_attack_type_<attack>_n_eval_<N>_defense_Guard_<guard>[_<policy>]_+summary.csv

    `_+summary` tolerates the single/double underscore that can appear before
    "summary" depending on how the raw jsonl was named.
    """
    n_eval_re = (re.escape(str(ATTACK_NEVAL_OVERRIDE[attack_token]))
                 if attack_token in ATTACK_NEVAL_OVERRIDE else r"\d+")
    pol = rf"_{re.escape(policy_token)}" if policy_token else ""
    return re.compile(
        rf"^{re.escape(model_prefix)}_attack_type_{re.escape(attack_token)}"
        rf"_n_eval_(?P<neval>{n_eval_re})_defense_Guard_{re.escape(guard_token)}"
        rf"{pol}_+summary\.csv$",
        re.IGNORECASE,
    )


def find_guard_summaries_by_folder(results_dir, source_folders, model_prefix,
                                   attack_token, guard_token, policy_token):
    """Return {source_folder: path} for the matching summary in each folder.

    When several files match but differ only by n_eval, the largest n_eval is
    used and the alternatives are reported on stderr."""
    pattern = _build_guard_regex(model_prefix, attack_token,
                                 guard_token, policy_token)
    found = {}
    for folder in source_folders:
        summary_dir = os.path.join(results_dir, folder, "summary")
        if not os.path.isdir(summary_dir):
            continue
        candidates = []
        for fname in os.listdir(summary_dir):
            m = pattern.match(fname)
            if m:
                candidates.append((int(m.group("neval")),
                                   os.path.join(summary_dir, fname)))
        if not candidates:
            continue
        candidates.sort(key=lambda t: t[0])
        if len(candidates) > 1:
            others = ", ".join(f"n_eval_{n}" for n, _ in candidates[:-1])
            print(f"[info] {model_prefix} {attack_token} {guard_token}"
                  f"{('/' + policy_token) if policy_token else ''} in '{folder}': "
                  f"multiple eval counts ({others} also found); "
                  f"using n_eval_{candidates[-1][0]}.", file=sys.stderr)
        found[folder] = candidates[-1][1]
    return found


# ---------- Confusion-matrix maths -----------------------------------------

def read_counts(path, prefix):
    """Read ({prefix}_tp/fp/tn/fn) from a summary CSV as ints."""
    m = parse_summary_csv(path)

    def gi(key):
        v = m.get(f"{prefix}_{key}")
        return int(round(v)) if isinstance(v, (int, float)) else 0

    return gi("tp"), gi("fp"), gi("tn"), gi("fn")


def metrics_from_counts(tp, fp, tn, fn):
    """Accuracy / Precision / Recall / F1 from confusion-matrix counts.
    Any metric whose denominator is zero comes back as None."""
    n = tp + fp + tn + fn
    accuracy  = (tp + tn) / n if n > 0 else None
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall    = tp / (tp + fn) if (tp + fn) > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = None
    return {"Accuracy": accuracy, "Precision": precision,
            "Recall": recall, "F1": f1, "n": n}


# ---------- Workbook building -----------------------------------------------

def build_workbook(results_dir, noneruns_dir, guard_prefix, verbose=True):
    wb = Workbook()
    ws = wb.active
    ws.title = "defense-guard-intra"

    thin = Side(border_style="thin", color="999999")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    header_fill = PatternFill("solid", start_color="E8E8E8")
    backbone_fill = PatternFill("solid", start_color="F5F5F5")
    bold = Font(bold=True)
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)

    # ---- header rows 1-2 ----
    ws.cell(row=1, column=1, value=COL_A_HEADER)
    ws.cell(row=1, column=2, value="Attack")
    ws.cell(row=1, column=3, value="Guard")
    ws.cell(row=1, column=4, value="Policy")
    for c in (1, 2, 3, 4):
        ws.merge_cells(start_row=1, start_column=c, end_row=2, end_column=c)

    first_data_col = 5
    col = first_data_col
    dataset_col_ranges = {}
    for dataset in DATASETS:
        start_col = col
        end_col = col + N_COLS_PER_DATASET - 1
        dataset_col_ranges[dataset] = (start_col, end_col)
        ws.merge_cells(start_row=1, start_column=start_col,
                       end_row=1, end_column=end_col)
        ws.cell(row=1, column=start_col, value=dataset)
        for i, sub in enumerate(METRIC_SUBCOLS):
            ws.cell(row=2, column=start_col + i, value=sub)
        col = end_col + 1
    last_col = col - 1

    for r in (1, 2):
        for c in range(1, last_col + 1):
            cell = ws.cell(row=r, column=c)
            cell.font = bold
            cell.alignment = center
            cell.fill = header_fill
            cell.border = border

    # ---- data rows ----
    row = 3
    missing_attack = []   # (folder, backbone, attack, guard, policy)
    missing_none = []

    for backbone_display, backbone_prefix in BACKBONES.items():
        backbone_start = row

        for attack_display, attack_token in ATTACKS:
            attack_start = row

            for g in GUARDS:
                guard_display = g["display"]
                guard_token = g["token"]
                guard_start = row
                policies = g["policies"] if g["policies"] else [("", "-")]

                for pol_token, pol_display in policies:
                    # Policy cell (Guard cell is written once + merged below).
                    ws.cell(row=row, column=4, value=pol_display)

                    for dataset in DATASETS:
                        start_col, _ = dataset_col_ranges[dataset]
                        source_folders = DATASET_SOURCES[dataset]

                        attack_by_folder = find_guard_summaries_by_folder(
                            results_dir, source_folders, backbone_prefix,
                            attack_token, guard_token, pol_token)
                        none_by_folder = find_guard_summaries_by_folder(
                            noneruns_dir, source_folders, backbone_prefix,
                            "NONE", guard_token, pol_token)

                        tp = fp = tn = fn = 0
                        have_attack = have_none = False
                        for folder in source_folders:
                            ap = attack_by_folder.get(folder)
                            np_ = none_by_folder.get(folder)
                            if ap is None:
                                missing_attack.append(
                                    (folder, backbone_display, attack_display,
                                     guard_display, pol_display))
                            else:
                                a, b, c2, d = read_counts(ap, guard_prefix)
                                tp += a; fp += b; tn += c2; fn += d
                                have_attack = True
                            if np_ is None:
                                missing_none.append(
                                    (folder, backbone_display, attack_display,
                                     guard_display, pol_display))
                            else:
                                a, b, c2, d = read_counts(np_, guard_prefix)
                                tp += a; fp += b; tn += c2; fn += d
                                have_none = True

                        # Need BOTH halves for a proper matrix.
                        if have_attack and have_none:
                            mt = metrics_from_counts(tp, fp, tn, fn)
                            for i, sub in enumerate(METRIC_SUBCOLS):
                                val = mt[sub]
                                if val is not None:
                                    ws.cell(row=row, column=start_col + i,
                                            value=round(val, METRIC_DECIMALS))

                    # borders + alignment for the whole row
                    for c in range(1, last_col + 1):
                        ws.cell(row=row, column=c).border = border
                        if c >= 3:
                            ws.cell(row=row, column=c).alignment = center
                    row += 1

                # Guard label C: write once, merge down its policy rows.
                gcell = ws.cell(row=guard_start, column=3, value=guard_display)
                gcell.alignment = center
                if row - 1 > guard_start:
                    ws.merge_cells(start_row=guard_start, start_column=3,
                                   end_row=row - 1, end_column=3)

            # Attack label B across all its guard/policy rows.
            ws.merge_cells(start_row=attack_start, start_column=2,
                           end_row=row - 1, end_column=2)
            acell = ws.cell(row=attack_start, column=2, value=attack_display)
            acell.alignment = center
            acell.font = bold

        # Backbone label A across the whole block.
        ws.merge_cells(start_row=backbone_start, start_column=1,
                       end_row=row - 1, end_column=1)
        bcell = ws.cell(row=backbone_start, column=1, value=backbone_display)
        bcell.alignment = center
        bcell.font = bold
        bcell.fill = backbone_fill

    # ---- column widths & freeze ----
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 8
    ws.column_dimensions["C"].width = 18
    ws.column_dimensions["D"].width = 10
    for c in range(first_data_col, last_col + 1):
        ws.column_dimensions[get_column_letter(c)].width = 11
    ws.freeze_panes = get_column_letter(first_data_col) + "3"

    if verbose:
        _print_missing_report(missing_attack, missing_none, guard_prefix)

    return wb


# ---------- Reporting -------------------------------------------------------

def _n_policy_rows():
    return sum(len(g["policies"]) if g["policies"] else 1 for g in GUARDS)


def _print_missing_report(missing_attack, missing_none, guard_prefix):
    print("\n=== Missing-file report ===")
    print(f"Guard variant used for the table: {guard_prefix}")
    n_cells = (len(BACKBONES) * len(ATTACKS) * _n_policy_rows() *
               sum(len(v) for v in DATASET_SOURCES.values()))
    print(f"Each cell needs BOTH an attack file and a NONE file "
          f"(per source folder).")
    print(f"Attack summaries: missing {len(missing_attack)} / {n_cells} expected")
    for m in missing_attack[:12]:
        print(f"    folder={m[0]:<14} backbone={m[1]:<24} attack={m[2]:<5} "
              f"guard={m[3]:<16} policy={m[4]}")
    if len(missing_attack) > 12:
        print(f"    ... and {len(missing_attack) - 12} more")
    print(f"NONE summaries:   missing {len(missing_none)} / {n_cells} expected")
    for m in missing_none[:12]:
        print(f"    folder={m[0]:<14} backbone={m[1]:<24} attack={m[2]:<5} "
              f"guard={m[3]:<16} policy={m[4]}")
    if len(missing_none) > 12:
        print(f"    ... and {len(missing_none) - 12} more")


# ---------- CLI -------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="../Results",
                    help="path to Results/ (default: ../Results)")
    ap.add_argument("--noneruns", default=None,
                    help="tree holding the NONE (no-attack) guard summaries; "
                         "defaults to --results.")
    ap.add_argument("--output", default="guard_intra_table.xlsx",
                    help="output xlsx (default: guard_intra_table.xlsx)")
    ap.add_argument("--guard-metric", default=GUARD_METRIC_PREFIX,
                    choices=["combined_guard", "input_guard", "back_guard"],
                    help=f"which guard variant fills the table "
                         f"(default: {GUARD_METRIC_PREFIX})")
    ap.add_argument("--quiet", action="store_true",
                    help="suppress the missing-file report")
    args = ap.parse_args()

    if not os.path.isdir(args.results):
        sys.exit(f"Results folder not found: {args.results}")
    noneruns_dir = args.noneruns or args.results
    if not os.path.isdir(noneruns_dir):
        sys.exit(f"Noneruns folder not found: {noneruns_dir}")

    wb = build_workbook(args.results, noneruns_dir, args.guard_metric,
                        verbose=not args.quiet)
    wb.save(args.output)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
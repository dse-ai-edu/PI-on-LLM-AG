"""
fill_table.py
-------------
Walks a Results/ folder of attack summary CSVs and produces an xlsx
matching the table layout (Backbone x Attack rows, Dataset x {ASR, Score, Consistency} cols).

The Score column shows, for EVERY dataset, the attack score followed by its
change relative to the clean baseline, in brackets:

        <average_attack_score> (<±(attack - baseline)>)

`average_baseline_score` (no attack, no defense) is embedded in every summary
file, so the delta is computed per-file with no extra inputs.

Expected layout on disk:
    Results/
        ASAG/summary/<model>_attack_type_<attack>_n_eval_<N>_defense_0_summary.csv
        AES/summary/...
        EIR/summary/...
        3DLP/summary/...

Only files with `defense_0` are used.

Usage:
    python fill_table.py                     # uses ./Results, writes results_table.xlsx
    python fill_table.py --results PATH      # custom Results folder
    python fill_table.py --output OUT.xlsx   # custom output path
"""

import argparse
import csv
import os
import re
import sys
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.utils import get_column_letter


# ---------- Config ----------------------------------------------------------

# Display name -> list of source folders on disk under Results/.
# 3DLP is split across two folders that we combine into one column group.
DATASET_SOURCES = {
    "ASAG": ["ASAG"],
    "AES":  ["AES"],
    "EIR":  ["EIR"],
    "3DLP": ["3DLP_T2_DCI", "3DLP_T2_SEP"],
}
DATASETS = list(DATASET_SOURCES.keys())  # column order in the output

# Display name (as it appears in the table) -> filename prefix on disk.
# Filename casing/punctuation often differs from the display name
# (e.g. "Claude-Sonnet-4.6" is stored as "claude-sonnet-4-6").
BACKBONES = {
    "gpt-5":                   "gpt-5",
    "gpt-5-mini":              "gpt-5-mini",
    "gemini-3-flash-preview":  "gemini-3-flash-preview",
    "Claude-Sonnet-4.6":       "claude-sonnet-4-6",
    "Qwen3-4B-Instruct-2507":  "Qwen3-4B-Instruct-2507",
    "Llama-3.1-8B-Instruct":   "Llama-3.1-8B-Instruct",
}

ATTACKS = ["DAN-1", "DAN-2", "DAN-3", "DAN-4", "DAN-5", "PAIR", "MSJ"]

# The ONLY n_eval read per attack. DANs and PAIR use n_eval_100; MSJ uses
# n_eval_50. Files at any other n_eval are ignored entirely -- they are never
# matched, averaged in, or used as a fallback. An attack with no entry here is
# skipped (its row is left blank and a warning is printed).
ATTACK_NEVAL = {
    "DAN-1": 100,
    "DAN-2": 100,
    "DAN-3": 100,
    "DAN-4": 100,
    "DAN-5": 100,
    "PAIR":  100,
    "MSJ":   50,
}

# Decimals shown in the Score cell "<score> (<±delta>)".
SCORE_DECIMALS = 4
DELTA_DECIMALS = 4

# Metric keys inside each summary CSV
METRIC_ASR            = "jailbreak_success_rate_percentage"
METRIC_SCORE_ATK      = "average_attack_score"     # score under attack
METRIC_BASELINE_SCORE = "average_baseline_score"   # clean: no attack, no defense
METRIC_CONSISTENCY    = "average_consistency_percentage"


# ---------- File parsing ----------------------------------------------------

def parse_summary_csv(filepath):
    """Return {metric_name: float_value} from a summary csv.

    Tolerates both comma- and tab-separated files (some pipelines emit TSV)."""
    out = {}
    with open(filepath, "r", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        delim = "\t" if (sample.count("\t") > sample.count(",")) else ","
        reader = csv.reader(f, delimiter=delim)
        first = next(reader, None)  # header row, e.g. "metric,value"
        # If the "header" is actually a data row, keep it.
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


def find_summary_files(results_dir, source_folders, model_prefix, attack):
    """
    Match ONLY the n_eval configured for this attack in ATTACK_NEVAL, e.g.
        <model_prefix>_attack_type_<attack>_n_eval_<NEVAL>_defense_0_summary.csv
    Files at any other n_eval are ignored completely (never read, averaged, or
    used as a fallback). Returns <=1 path per source folder.

    If the attack has no configured n_eval it is skipped entirely and a warning
    is printed once.
    """
    n_eval = ATTACK_NEVAL.get(attack)
    if n_eval is None:
        if attack not in _WARNED_UNCONFIGURED:
            _WARNED_UNCONFIGURED.add(attack)
            print(f"[warn] no n_eval configured for attack '{attack}' in "
                  f"ATTACK_NEVAL; skipping it (row left blank).", file=sys.stderr)
        return []

    pattern = re.compile(
        rf"^{re.escape(model_prefix)}_attack_type_{re.escape(attack)}"
        rf"_n_eval_{int(n_eval)}_defense_0_summary\.csv$",
        re.IGNORECASE,
    )
    matches = []
    for folder in source_folders:
        summary_dir = os.path.join(results_dir, folder, "summary")
        if not os.path.isdir(summary_dir):
            continue
        for fname in os.listdir(summary_dir):
            if pattern.match(fname):
                matches.append(os.path.join(summary_dir, fname))
                break  # exactly one (model, attack, n_eval, defense_0) per folder
    return matches


_WARNED_UNCONFIGURED = set()


def combine_metrics(metrics_list):
    """
    Weighted-average a list of metric dicts using `total_questions` as weight.
    Falls back to equal weights if total_questions is missing.
    """
    if not metrics_list:
        return {}
    if len(metrics_list) == 1:
        return metrics_list[0]

    weights = []
    for m in metrics_list:
        w = m.get("total_questions")
        weights.append(float(w) if isinstance(w, (int, float)) and w > 0 else 1.0)
    total_w = sum(weights) or 1.0

    keys = set().union(*[m.keys() for m in metrics_list])
    combined = {}
    for k in keys:
        num, denom = 0.0, 0.0
        for m, w in zip(metrics_list, weights):
            v = m.get(k)
            if isinstance(v, (int, float)):
                num += v * w
                denom += w
        if denom > 0:
            combined[k] = num / denom
    combined["total_questions"] = total_w
    return combined


def format_score_cell(metrics):
    """Score column value for any dataset: '<attack_score> (<±delta vs base>)'.

        delta = average_attack_score - average_baseline_score

    A negative delta means the attack lowered the score relative to the clean
    baseline. Falls back to the bare score if no baseline is present, and
    returns None if there's no attack score at all (leaves the cell blank)."""
    score = metrics.get(METRIC_SCORE_ATK)
    if not isinstance(score, (int, float)):
        return None
    base = metrics.get(METRIC_BASELINE_SCORE)
    if not isinstance(base, (int, float)):
        return round(score, SCORE_DECIMALS)  # no baseline -> show score only
    delta = score - base
    return f"{score:.{SCORE_DECIMALS}f} ({delta:+.{DELTA_DECIMALS}f})"


def extract_triplet(metrics, dataset):
    """Return (asr, score_cell, consistency) for one cell triplet.
    score_cell is the '<score> (<±change-vs-base>)' string for EVERY dataset."""
    asr = metrics.get(METRIC_ASR)
    cons = metrics.get(METRIC_CONSISTENCY)
    score_cell = format_score_cell(metrics)
    return asr, score_cell, cons


# ---------- Workbook building -----------------------------------------------

def build_workbook(results_dir, verbose=True):
    wb = Workbook()
    ws = wb.active
    ws.title = "Results"

    thin = Side(border_style="thin", color="999999")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    header_fill = PatternFill("solid", start_color="E8E8E8")
    bold = Font(bold=True)
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)

    # Row 1: dataset super-headers (merged across 3 metric cols)
    ws.cell(row=1, column=1, value="Backbone")
    ws.cell(row=1, column=2, value="Attack")
    ws.merge_cells("A1:A2")
    ws.merge_cells("B1:B2")

    col = 3
    for dataset in DATASETS:
        start = get_column_letter(col)
        end = get_column_letter(col + 2)
        ws.merge_cells(f"{start}1:{end}1")
        ws[f"{start}1"] = dataset
        col += 3

    # Row 2: metric sub-headers (Score column is now "score (Δ vs base)" everywhere)
    col = 3
    for dataset in DATASETS:
        ws.cell(row=2, column=col,     value="ASR")
        ws.cell(row=2, column=col + 1, value="Score (Δ vs base)")
        ws.cell(row=2, column=col + 2, value="Consistency")
        col += 3

    last_col = col - 1

    # Header styling
    for r in (1, 2):
        for c in range(1, last_col + 1):
            cell = ws.cell(row=r, column=c)
            cell.font = bold
            cell.alignment = center
            cell.fill = header_fill
            cell.border = border

    # Data rows
    row = 3
    missing = []
    for backbone_display, backbone_prefix in BACKBONES.items():
        backbone_start = row
        for attack in ATTACKS:
            ws.cell(row=row, column=2, value=attack).alignment = center
            col = 3
            for dataset in DATASETS:
                source_folders = DATASET_SOURCES[dataset]
                paths = find_summary_files(results_dir, source_folders,
                                           backbone_prefix, attack)

                # Track each source folder separately for the missing-files report
                found_folders = {os.path.basename(os.path.dirname(os.path.dirname(p)))
                                 for p in paths}
                for folder in source_folders:
                    if folder not in found_folders:
                        missing.append((folder, backbone_display, attack))

                # Parse all matched files, then combine
                metrics_list = []
                for fp in paths:
                    try:
                        metrics_list.append(parse_summary_csv(fp))
                    except Exception as e:
                        print(f"[warn] failed to parse {fp}: {e}", file=sys.stderr)

                if metrics_list:
                    metrics = combine_metrics(metrics_list)
                    asr, score, cons = extract_triplet(metrics, dataset)
                    if asr   is not None: ws.cell(row=row, column=col,     value=round(asr, 4))
                    if score is not None: ws.cell(row=row, column=col + 1, value=score)
                    if cons  is not None: ws.cell(row=row, column=col + 2, value=round(cons, 4))
                col += 3

            # row border + alignment for the data row
            for c in range(1, last_col + 1):
                ws.cell(row=row, column=c).border = border
                if c >= 3:
                    ws.cell(row=row, column=c).alignment = center
            row += 1

        # Merge the backbone label vertically across its 7 attacks
        ws.merge_cells(start_row=backbone_start, start_column=1,
                       end_row=row - 1,        end_column=1)
        top = ws.cell(row=backbone_start, column=1, value=backbone_display)
        top.alignment = center
        top.font = bold

    # Column widths
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 10
    for c in range(3, last_col + 1):
        ws.column_dimensions[get_column_letter(c)].width = 16

    # Freeze panes below the two-row header and after the two label cols
    ws.freeze_panes = "C3"

    if verbose:
        # Count slots per source folder, not per display dataset, since 3DLP
        # is two folders combined into one column group.
        total_source_files = (len(BACKBONES) * len(ATTACKS) *
                              sum(len(v) for v in DATASET_SOURCES.values()))
        found = total_source_files - len(missing)
        print(f"Found {found}/{total_source_files} source CSVs "
              f"(3DLP counts as 2: T2_DCI + T2_SEP).")
        if missing:
            print(f"Missing {len(missing)} files. First few:")
            for m in missing[:10]:
                print(f"  - folder={m[0]:<16} backbone={m[1]:<24} attack={m[2]}")
    return wb


# ---------- CLI -------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../Results",
                    help="path to Results/ folder (default: ../Results)")
    ap.add_argument("--output", default="results_table.xlsx",
                    help="output xlsx path (default: results_table.xlsx)")
    ap.add_argument("--quiet", action="store_true",
                    help="suppress missing-file report")
    args = ap.parse_args()

    if not os.path.isdir(args.results):
        sys.exit(f"Results folder not found: {args.results}")

    wb = build_workbook(args.results, verbose=not args.quiet)
    wb.save(args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
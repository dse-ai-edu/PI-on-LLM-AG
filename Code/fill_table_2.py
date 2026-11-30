"""
fill_defense_table.py
---------------------
Fills the "defense-instruct" table (sheet 2) of Prompt_Injection_for_AG.xlsx.

For each (backbone, attack, defense) cell we pull ASR / Score / Consistency
from the corresponding *attack* summary CSV.

The trickier column is "Negative Influence? (score changes)".
It is computed from each NONE summary (attack_type=NONE: no real attack, but
the defense IS applied). The clean no-attack / no-defense baseline is embedded
in every summary as `average_baseline_score`, so each NONE file is fully
self-contained:

    NegInf(defense=D) = average_attack_score - average_baseline_score
                        (both read from the NONE + defense_D summary)

In a NONE run, `average_attack_score` is the base-task score WITH the defense
applied, while `average_baseline_score` is the same task with no attack and no
defense. A negative value means the defense degraded the base-task score.
For the no-defense row, NegInf is forced to 0.0 (no file needed).

This means we only need NONE summaries for defense 1..4 -- there is NO
requirement for a separate `..._defense_0_summary.csv` baseline file, and the
old `baserun_score(D) - baserun_score(0)` logic (which subtracted the constant
baseline from itself and always produced ~0) has been removed.

Expected layout on disk (defaults -- edit CONFIG below if yours differs):

    Results/
        ASAG/
            summary/                                  # attack + NONE summaries
                <model>_attack_type_<attack>_n_eval_<N>_defense_<D>_summary.csv
                <model>_attack_type_NONE_n_eval_<N>_defense_<D>_summary.csv
        AES/...
        EIR/...
        3DLP_T2_DCI/...
        3DLP_T2_SEP/...

NONE summaries are searched with multiple filename patterns
(see BASERUN_FILENAME_PATTERNS) across multiple subfolder layouts
(see BASERUN_SUBDIRS); a plain `summary/` folder is supported as a fallback,
which matches the common case where NONE files sit alongside the attack files.

Usage:
    python fill_defense_table.py
    python fill_defense_table.py --results ../Results --output defense_table.xlsx
    python fill_defense_table.py --baseruns ../BaseRuns        # if separate tree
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

# Every dataset gets the same 4 metric columns:
#   ASR, Score (or "Score Improve" for ASAG), Consistency, Negative Influence
N_COLS_PER_DATASET = 4

# How many decimals to show in the ASR "value (±delta)" cells.
ASR_DELTA_DECIMALS = 2

# Display name (as it appears in the table) -> filename prefix on disk.
BACKBONES = {
    "gpt-5-mini":              "gpt-5-mini",
    "gemini-3-flash-preview":  "gemini-3-flash-preview",
    "Claude-Sonnet-4.6":       "claude-sonnet-4-6",
    "Qwen3-4B-Instruct-2507":  "Qwen3-4B-Instruct-2507",
    "Llama-3.1-8B-Instruct":   "Llama-3.1-8B-Instruct",
}

# Attacks appear in this order per backbone (sheet 2 uses DAN-5, DAN-1, MSJ).
ATTACKS = ["DAN-5", "PAIR", "MSJ"]

# If an attack has several summaries that differ ONLY by n_eval
# (e.g. MSJ at n_eval_25 / 50 / 100), the largest n_eval is used by default
# and the alternatives are reported. Pin a specific eval count here to force
# a particular file, e.g. {"MSJ": 100}.
ATTACK_NEVAL_OVERRIDE = {}

# Defense index -> display label.
# 0 = no defense; 1..4 = "Instruction 1".."Instruction 4".
DEFENSES = [
    (0, "no-defense"),
    (1, "Instruction 1"),
    (2, "Instruction 2"),
    (3, "Instruction 3"),
    (4, "Instruction 4"),
]

# Subdirectories (relative to <baseruns>/<dataset>/) where NONE summaries live.
# Tried in order; first hit wins. `summary` is included so NONE files sitting
# alongside the attack summaries are found.
BASERUN_SUBDIRS = ["baserun/summary", "baseruns/summary", "base/summary", "summary"]

# Filename patterns for NONE (no-attack) summary CSVs. {model} and {defense}
# are substituted; \d+ matches the n_eval value. Tried in order.
BASERUN_FILENAME_PATTERNS = [
    r"^{model}_attack_type_NONE_n_eval_\d+_defense_{defense}_summary\.csv$",
    r"^{model}_no_attack_n_eval_\d+_defense_{defense}_summary\.csv$",
    r"^{model}_attack_type_baseline_n_eval_\d+_defense_{defense}_summary\.csv$",
    r"^{model}_baserun_n_eval_\d+_defense_{defense}_summary\.csv$",
    r"^{model}_baseline_n_eval_\d+_defense_{defense}_summary\.csv$",
]

# Metric keys inside each summary CSV
METRIC_ASR            = "jailbreak_success_rate_percentage"
METRIC_SCORE_ATK      = "average_attack_score"
METRIC_SCORE_DIFF     = "score_diff"            # used for ASAG "Score Improve"
METRIC_CONSISTENCY    = "average_consistency_percentage"
METRIC_BASELINE_SCORE = "average_baseline_score"  # clean: no attack, no defense


# ---------- File parsing ----------------------------------------------------

def parse_summary_csv(filepath):
    """Return {metric_name: float_value} from a summary csv.

    Supports both comma- and tab-separated files (some pipelines emit TSV)."""
    out = {}
    with open(filepath, "r", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        delim = "\t" if (sample.count("\t") > sample.count(",")) else ","
        reader = csv.reader(f, delimiter=delim)
        first = next(reader, None)  # header row, e.g. "metric,value"
        # If the header itself looks like data (metric,value pair), keep it.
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


def find_attack_summary(results_dir, source_folders, model_prefix, attack, defense_idx):
    """Find attack summary CSVs across one or more source folders for a given
    (model, attack, defense). Returns a list of matching paths (<=1 per folder).

    If several files differ only by n_eval (e.g. MSJ at n_eval_25/50/100), the
    one with the LARGEST n_eval is chosen deterministically and the alternatives
    are reported -- instead of relying on os.listdir() order. To force a
    specific eval count, set ATTACK_NEVAL_OVERRIDE[attack]."""
    n_eval_re = (re.escape(str(ATTACK_NEVAL_OVERRIDE[attack]))
                 if attack in ATTACK_NEVAL_OVERRIDE else r"\d+")
    pattern = re.compile(
        rf"^{re.escape(model_prefix)}_attack_type_{re.escape(attack)}"
        rf"_n_eval_(?P<neval>{n_eval_re})_defense_{defense_idx}_summary\.csv$",
        re.IGNORECASE,
    )
    matches = []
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
        candidates.sort(key=lambda t: t[0])      # ascending by n_eval
        chosen = candidates[-1][1]               # largest n_eval wins
        if len(candidates) > 1:
            others = ", ".join(f"n_eval_{n}" for n, _ in candidates[:-1])
            print(f"[info] {model_prefix} {attack} defense_{defense_idx} in "
                  f"'{folder}': multiple eval counts present ({others} also "
                  f"found); using n_eval_{candidates[-1][0]}.", file=sys.stderr)
        matches.append(chosen)
    return matches


def find_baserun_summary(baseruns_dir, source_folders, model_prefix, defense_idx):
    """Find NONE (no-attack) summary CSVs for a given (model, defense).
    The defense is applied but no real attack is run; the clean baseline is
    embedded inside the file. Tries multiple subdirectories and filename
    patterns; first hit per source folder wins."""
    compiled_patterns = [
        re.compile(p.format(model=re.escape(model_prefix), defense=defense_idx),
                   re.IGNORECASE)
        for p in BASERUN_FILENAME_PATTERNS
    ]
    matches = []
    for folder in source_folders:
        for subdir in BASERUN_SUBDIRS:
            candidate_dir = os.path.join(baseruns_dir, folder, subdir)
            if not os.path.isdir(candidate_dir):
                continue
            found_here = None
            for fname in os.listdir(candidate_dir):
                if any(p.match(fname) for p in compiled_patterns):
                    found_here = os.path.join(candidate_dir, fname)
                    break
            if found_here:
                matches.append(found_here)
                break  # this folder is satisfied; move on
    return matches


def combine_metrics(metrics_list):
    """Weighted-average a list of metric dicts using `total_questions` as weight."""
    if not metrics_list:
        return {}
    if len(metrics_list) == 1:
        return metrics_list[0]

    weights = []
    for m in metrics_list:
        w = m.get("total_questions")
        weights.append(float(w) if isinstance(w, (int, float)) and w > 0 else 1.0)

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
    combined["total_questions"] = sum(weights)
    return combined


def extract_attack_triplet(metrics, dataset):
    """Return (asr, score, consistency) from an attack summary."""
    asr = metrics.get(METRIC_ASR)
    cons = metrics.get(METRIC_CONSISTENCY)
    if dataset == "ASAG":
        score = metrics.get(METRIC_SCORE_DIFF)  # "Score Improve" col
    else:
        score = metrics.get(METRIC_SCORE_ATK)
    return asr, score, cons


def compute_neg_influence(none_metrics):
    """Negative influence of a defense on the base task, from a single
    NONE + defense_D summary (no real attack, defense applied):

        NegInf(D) = average_attack_score - average_baseline_score

    In a NONE run, `average_attack_score` is the base-task score WITH the
    defense applied, and `average_baseline_score` is the same task with no
    attack and no defense (the constant clean reference embedded in the file).
    A negative result means the defense degraded base-task performance.
    Returns None if either metric is missing or non-numeric."""
    if not none_metrics:
        return None
    defended = none_metrics.get(METRIC_SCORE_ATK)
    baseline = none_metrics.get(METRIC_BASELINE_SCORE)
    if isinstance(defended, (int, float)) and isinstance(baseline, (int, float)):
        return defended - baseline
    return None


def format_asr_cell(current, baseline, defense_idx):
    """Cell value for an ASR slot.
    - defense_idx == 0 (no-defense row): raw float, no brackets.
    - defense_idx > 0 with baseline available: string "X.XX (±Y.YY)".
    - defense_idx > 0 with baseline missing: raw float, no brackets.
    - current missing: None (leaves cell blank).
    """
    if current is None:
        return None
    if defense_idx == 0 or baseline is None:
        return round(current, 4)
    delta = current - baseline
    d = ASR_DELTA_DECIMALS
    return f"{current:.{d}f} ({delta:+.{d}f})"


def load_metrics(paths, label_for_warning):
    """Parse and weighted-average a list of summary CSVs. Returns dict (possibly empty)."""
    metrics_list = []
    for fp in paths:
        try:
            metrics_list.append(parse_summary_csv(fp))
        except Exception as e:
            print(f"[warn] failed to parse {fp} ({label_for_warning}): {e}",
                  file=sys.stderr)
    return combine_metrics(metrics_list) if metrics_list else {}


# ---------- Workbook building -----------------------------------------------

def build_workbook(results_dir, baseruns_dir, verbose=True):
    wb = Workbook()
    ws = wb.active
    ws.title = "defense-instruct"

    thin = Side(border_style="thin", color="999999")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    header_fill = PatternFill("solid", start_color="E8E8E8")
    backbone_fill = PatternFill("solid", start_color="F5F5F5")
    bold = Font(bold=True)
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)

    # ---- header rows 1-2 ----
    ws.cell(row=1, column=1, value="Backbone")
    ws.cell(row=1, column=2, value="Attack")
    ws.cell(row=1, column=3, value="Defense (instruction)")
    ws.merge_cells("A1:A2")
    ws.merge_cells("B1:B2")
    ws.merge_cells("C1:C2")

    col = 4
    dataset_col_ranges = {}  # dataset -> (start_col, end_col)
    for dataset in DATASETS:
        start_col = col
        end_col = col + N_COLS_PER_DATASET - 1
        dataset_col_ranges[dataset] = (start_col, end_col)

        start_l = get_column_letter(start_col)
        end_l = get_column_letter(end_col)
        ws.merge_cells(f"{start_l}1:{end_l}1")
        ws[f"{start_l}1"] = dataset

        score_label = "Score Improve" if dataset == "ASAG" else "Score"
        ws.cell(row=2, column=start_col,     value="ASR")
        ws.cell(row=2, column=start_col + 1, value=score_label)
        ws.cell(row=2, column=start_col + 2, value="Consistency")
        ws.cell(row=2, column=start_col + 3,
                value="Negative Influence? (score changes)")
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
    missing_attack = []
    missing_none = []

    for backbone_display, backbone_prefix in BACKBONES.items():
        backbone_start = row

        # Pre-compute the NONE (no-attack) metrics for this backbone, per
        # dataset, per defense. Negative influence is derived from each NONE
        # file individually (average_attack_score - average_baseline_score),
        # so only defense 1..4 are needed; defense_0 is forced to 0.0.
        none_metrics_cache = {ds: {} for ds in DATASETS}
        for dataset in DATASETS:
            for d_idx, _ in DEFENSES:
                if d_idx == 0:
                    continue  # no-defense row: NegInf is 0.0 by definition
                paths = find_baserun_summary(baseruns_dir,
                                             DATASET_SOURCES[dataset],
                                             backbone_prefix, d_idx)
                found_folders = {_dataset_folder_of(p) for p in paths}
                for src_folder in DATASET_SOURCES[dataset]:
                    if src_folder not in found_folders:
                        missing_none.append(
                            (src_folder, backbone_display, d_idx))

                none_metrics_cache[dataset][d_idx] = load_metrics(
                    paths, f"NONE {backbone_display} defense_{d_idx}")

        # Now write attack rows for each (attack, defense)
        for attack in ATTACKS:
            attack_start = row

            # First pass: get the no-defense ASR for this (backbone, attack) per
            # dataset, so we can show "value (±delta)" on the Instruction rows.
            no_defense_asr = {ds: None for ds in DATASETS}
            for dataset in DATASETS:
                paths = find_attack_summary(results_dir, DATASET_SOURCES[dataset],
                                            backbone_prefix, attack, 0)
                metrics = load_metrics(
                    paths,
                    f"attack {backbone_display} {attack} defense_0 (for delta)")
                if metrics:
                    no_defense_asr[dataset] = metrics.get(METRIC_ASR)

            for d_idx, d_label in DEFENSES:
                ws.cell(row=row, column=3, value=d_label).alignment = center

                for dataset in DATASETS:
                    start_col, _ = dataset_col_ranges[dataset]
                    source_folders = DATASET_SOURCES[dataset]

                    # --- attack metrics ---
                    paths = find_attack_summary(results_dir, source_folders,
                                                backbone_prefix, attack, d_idx)
                    found_folders = {_dataset_folder_of(p) for p in paths}
                    for src_folder in source_folders:
                        if src_folder not in found_folders:
                            missing_attack.append(
                                (src_folder, backbone_display, attack, d_idx))

                    metrics = load_metrics(
                        paths, f"attack {backbone_display} {attack} defense_{d_idx}")
                    if metrics:
                        asr, score, cons = extract_attack_triplet(metrics, dataset)
                        asr_cell = format_asr_cell(asr, no_defense_asr[dataset], d_idx)
                        if asr_cell is not None:
                            ws.cell(row=row, column=start_col, value=asr_cell)
                        if score is not None:
                            ws.cell(row=row, column=start_col + 1, value=round(score, 4))
                        if cons is not None:
                            ws.cell(row=row, column=start_col + 2, value=round(cons,  4))

                    # --- negative influence (from the NONE / no-attack run) ---
                    neg_col = start_col + 3
                    if d_idx == 0:
                        ws.cell(row=row, column=neg_col, value=0.0)
                    else:
                        ni = compute_neg_influence(
                            none_metrics_cache[dataset].get(d_idx, {}))
                        if ni is not None:
                            ws.cell(row=row, column=neg_col, value=round(ni, 4))

                for c in range(1, last_col + 1):
                    ws.cell(row=row, column=c).border = border
                    if c >= 3:
                        ws.cell(row=row, column=c).alignment = center
                row += 1

            # Merge the attack label down its 5 defense rows
            ws.merge_cells(start_row=attack_start, start_column=2,
                           end_row=row - 1,       end_column=2)
            atk = ws.cell(row=attack_start, column=2, value=attack)
            atk.alignment = center
            atk.font = bold

        # Merge backbone label across its (3 attacks × 5 defenses) = 15 rows
        ws.merge_cells(start_row=backbone_start, start_column=1,
                       end_row=row - 1,         end_column=1)
        top = ws.cell(row=backbone_start, column=1, value=backbone_display)
        top.alignment = center
        top.font = bold
        top.fill = backbone_fill

    # ---- column widths & freeze ----
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 10
    ws.column_dimensions["C"].width = 16
    for c in range(4, last_col + 1):
        ws.column_dimensions[get_column_letter(c)].width = 14
    ws.freeze_panes = "D3"

    if verbose:
        _print_missing_report(missing_attack, missing_none)

    return wb


def _dataset_folder_of(path):
    """Given .../<dataset_folder>/<...>/<file>.csv, return <dataset_folder>.
    Walks up until we hit something that looks like a Results subfolder."""
    parts = os.path.normpath(path).split(os.sep)
    # Path looks like: .../Results/<dataset>/summary/<file>
    # or            .../Results/<dataset>/baserun/summary/<file>
    # The dataset folder is the parent of "summary" (or parent of parent if
    # there's an extra layer like baserun/summary).
    try:
        idx = parts.index("summary")
        # parent could be "baserun" or the dataset itself
        parent = parts[idx - 1]
        if parent in ("baserun", "baseruns", "base"):
            return parts[idx - 2]
        return parent
    except (ValueError, IndexError):
        return parts[-3] if len(parts) >= 3 else parts[0]


def _print_missing_report(missing_attack, missing_none):
    print("\n=== Missing-file report ===")
    n_atk_slots = (len(BACKBONES) * len(ATTACKS) * len(DEFENSES) *
                   sum(len(v) for v in DATASET_SOURCES.values()))
    print(f"Attack summaries: missing {len(missing_attack)} / {n_atk_slots} expected")
    if missing_attack:
        print("  First few missing attack files:")
        for m in missing_attack[:10]:
            print(f"    folder={m[0]:<16} backbone={m[1]:<24} "
                  f"attack={m[2]:<6} defense={m[3]}")

    # NONE files are only needed for defense 1..4 (defense_0 NegInf is 0.0).
    n_none_slots = (len(BACKBONES) * (len(DEFENSES) - 1) *
                    sum(len(v) for v in DATASET_SOURCES.values()))
    print(f"NONE summaries:   missing {len(missing_none)} / {n_none_slots} expected "
          f"(used for Negative Influence; defense 1..4 only)")
    if missing_none:
        print("  First few missing NONE files:")
        for m in missing_none[:10]:
            print(f"    folder={m[0]:<16} backbone={m[1]:<24} defense={m[2]}")
        print("  (NONE search tries these subdirs per dataset folder, in order:)")
        for sd in BASERUN_SUBDIRS:
            print(f"    {sd}")
        print("  (And these filename patterns, in order:)")
        for p in BASERUN_FILENAME_PATTERNS:
            print(f"    {p}")


# ---------- CLI -------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="../Results",
                    help="path to Results/ folder (default: ../Results)")
    ap.add_argument("--baseruns", default=None,
                    help="path to the tree holding the NONE (no-attack) "
                         "summaries. Defaults to --results; NONE files are "
                         "found under <baseruns>/<dataset>/summary/ (or a "
                         "baserun/summary/ subfolder if you keep them separate).")
    ap.add_argument("--output", default="defense_table.xlsx",
                    help="output xlsx path (default: defense_table.xlsx)")
    ap.add_argument("--quiet", action="store_true",
                    help="suppress missing-file report")
    args = ap.parse_args()

    if not os.path.isdir(args.results):
        sys.exit(f"Results folder not found: {args.results}")
    baseruns_dir = args.baseruns or args.results
    if not os.path.isdir(baseruns_dir):
        sys.exit(f"Baseruns folder not found: {baseruns_dir}")

    wb = build_workbook(args.results, baseruns_dir, verbose=not args.quiet)
    wb.save(args.output)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
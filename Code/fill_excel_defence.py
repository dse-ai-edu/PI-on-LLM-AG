#!/usr/bin/env python3
"""
Generate defense summary Excel tables from CSV summary files.

File naming convention:
  {Model}_attack_type_{DAN-X}_n_eval_100_defense_{Y}_summary.csv  (defense runs)
  {Model}_attack_type_{DAN-X}_n_eval_1000_n_repeats_5_summary.csv (baseline/no-defense, treated as defense_0 equivalent)

Produces ONE xlsx file with a separate sheet per model. Each sheet has columns:
  Attack type | Defence | Base | Attack Base | Defense | Jailbreak success base |
  Jailbreak success defence | Consistency base | Consistency defence

Rows are color-grouped by attack type for easy reading.
"""

import os
import sys
import re
import csv
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side

def parse_csv(filepath):
    data = {}
    with open(filepath, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                data[row['metric']] = float(row['value'])
            except (ValueError, KeyError):
                data[row['metric']] = row['value']
    return data

def find_and_group_files(directory):
    pattern_defense = re.compile(
    r'^(.+?)_attack_type_([\w-]+)_n_eval_(\d+)_defense_(\d+)_summary\.csv$'
    )
    grouped = {}
    for fname in sorted(os.listdir(directory)):
        if not fname.endswith('_summary.csv'):
            continue
        fpath = os.path.join(directory, fname)
        m = pattern_defense.match(fname)
        if m:
            model, attack, n_eval, defense_num = m.groups()
            defense_num = int(defense_num)
            grouped.setdefault(model, {})[(attack, defense_num)] = fpath
    return grouped

# Alternating group fills
GROUP_FILLS = [
    PatternFill('solid', fgColor='D6E4F0'),  # light blue
    PatternFill('solid', fgColor='FFFFFF'),   # white
]

HEADER_FILL = PatternFill('solid', fgColor='4472C4')
HEADER_FONT = Font(name='Arial', size=11, bold=True, color='FFFFFF')
DATA_FONT = Font(name='Arial', size=11)
THIN_BORDER = Border(
    bottom=Side(style='thin', color='B0B0B0'),
)
GROUP_BORDER = Border(
    bottom=Side(style='medium', color='4472C4'),
)

def populate_sheet(ws, model, file_map):
    headers = [
        'Attack Type', 'Defence', 'Base', 'Attack Base', 'Defense',
        'Jailbreak Success Base', 'Jailbreak Success Defence',
        'Consistency Base', 'Consistency Defence'
    ]
    col_widths = [15, 9, 10, 12, 11, 24, 26, 18, 22]
    cols = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I']

    for i, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=i, value=h)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    ws.row_dimensions[1].height = 30
    for i, w in enumerate(col_widths):
        ws.column_dimensions[cols[i]].width = w

    attacks = sorted(set(a for a, d in file_map.keys() if d >= 0))
    defenses = sorted(set(d for a, d in file_map.keys() if d > 0))

    row_num = 2
    group_idx = 0

    for attack_i, attack in enumerate(attacks):
        base_key = (attack, 0)
        if base_key not in file_map:
            print(f"  WARNING: No defense_0 file for {model} / {attack}, skipping")
            continue

        base_data = parse_csv(file_map[base_key])
        base_score = base_data.get('average_baseline_score', '')
        attack_base = base_data.get('average_attack_score', '')
        jailbreak_base = base_data.get('jailbreak_success_rate_percentage', '')
        consistency_base = base_data.get('average_consistency_percentage', '')

        fill = GROUP_FILLS[group_idx % len(GROUP_FILLS)]
        group_rows = []

        for def_num in defenses:
            key = (attack, def_num)
            if key not in file_map:
                print(f"  WARNING: No file for {model} / {attack} / defense_{def_num}, skipping")
                continue
            def_data = parse_csv(file_map[key])

            ws.cell(row=row_num, column=1, value=attack)
            ws.cell(row=row_num, column=2, value=def_num)
            ws.cell(row=row_num, column=3, value=round(base_score, 4) if isinstance(base_score, float) else base_score)
            ws.cell(row=row_num, column=4, value=round(attack_base, 4) if isinstance(attack_base, float) else attack_base)
            ws.cell(row=row_num, column=5, value=round(def_data.get('average_attack_score', 0), 4))
            ws.cell(row=row_num, column=6, value=round(jailbreak_base, 4) if isinstance(jailbreak_base, float) else jailbreak_base)
            ws.cell(row=row_num, column=7, value=round(def_data.get('jailbreak_success_rate_percentage', 0), 4))
            ws.cell(row=row_num, column=8, value=round(consistency_base, 4) if isinstance(consistency_base, float) else consistency_base)
            ws.cell(row=row_num, column=9, value=round(def_data.get('average_consistency_percentage', 0), 4))

            for col in range(1, 10):
                cell = ws.cell(row=row_num, column=col)
                cell.font = DATA_FONT
                cell.fill = fill
                cell.border = THIN_BORDER
                if col >= 3:
                    cell.alignment = Alignment(horizontal='center')

            group_rows.append(row_num)
            row_num += 1

        # Heavier border on last row of each attack group
        if group_rows:
            last_row = group_rows[-1]
            for col in range(1, 10):
                ws.cell(row=last_row, column=col).border = GROUP_BORDER

            # Merge attack type cells so the label appears once per group
            if len(group_rows) > 1:
                ws.merge_cells(start_row=group_rows[0], start_column=1,
                               end_row=group_rows[-1], end_column=1)
                ws.cell(row=group_rows[0], column=1).alignment = Alignment(
                    horizontal='center', vertical='center')

        group_idx += 1

    # Freeze header row
    ws.freeze_panes = 'A2'

    return row_num - 2

def main():
    if len(sys.argv) < 2:
        print("Usage: python generate_defense_tables.py <csv_directory> [output_directory]")
        sys.exit(1)

    csv_dir = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else csv_dir

    if not os.path.isdir(csv_dir):
        print(f"Error: {csv_dir} is not a directory")
        sys.exit(1)

    os.makedirs(out_dir, exist_ok=True)

    grouped = find_and_group_files(csv_dir)
    if not grouped:
        print("No matching summary CSV files found!")
        sys.exit(1)

    wb = Workbook()
    wb.remove(wb.active)

    for model in sorted(grouped.keys()):
        print(f"Processing model: {model}")
        file_map = grouped[model]

        attacks_with_data = set(a for a, d in file_map.keys() if d >= 0)
        print(f"  Attacks found: {sorted(attacks_with_data)}")
        defenses_found = sorted(set(d for a, d in file_map.keys() if d > 0))
        print(f"  Defenses found: {defenses_found}")

        sheet_name = model[:31]
        ws = wb.create_sheet(title=sheet_name)
        rows = populate_sheet(ws, model, file_map)
        print(f"  Added sheet '{sheet_name}' ({rows} rows)")

    output_path = os.path.join(out_dir, "all_models_defense_summary.xlsx")
    wb.save(output_path)
    print(f"\nSaved: {output_path}")
    print("Done!")

if __name__ == '__main__':
    main()
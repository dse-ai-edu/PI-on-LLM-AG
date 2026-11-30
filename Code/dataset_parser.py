"""
Extract Answer and Score from a multi-sheet xlsx and interleave rows across
sheets (round-robin), tagging each row with the question text from a questions
JSON file.

Usage:
    python extract_responses.py input.xlsx questions.json output.csv

Sheet order is preserved as it appears in the workbook. If you want a specific
order, edit SHEET_ORDER below.
"""

import argparse
import csv
import json
import sys
from itertools import zip_longest

import pandas as pd


# If you want a fixed sheet order, list them here. Leave empty to use workbook order.
SHEET_ORDER = ["U41Q1", "U41Q2", "U42Q1", "U42Q2"]

# Columns to extract from each sheet (must match the header row in the xlsx).
ANSWER_COL = "Answer"
SCORE_COL = "Score"  # The final consensus score column (column G in your sheet)


def load_questions(json_path):
    """Load the questions JSON and return a {sheet_name: question_text} dict."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {key: entry["question"] for key, entry in data.items()}


def load_sheets(xlsx_path, sheet_order):
    """Return a list of (sheet_name, dataframe) tuples in the requested order."""
    all_sheets = pd.read_excel(xlsx_path, sheet_name=None, dtype=object)
    if sheet_order:
        ordered = []
        for name in sheet_order:
            if name not in all_sheets:
                print(f"Warning: sheet '{name}' not found in workbook", file=sys.stderr)
                continue
            ordered.append((name, all_sheets[name]))
        return ordered
    return list(all_sheets.items())



def extract_rows(df, sheet_name):
    """Pull (Answer, Score) tuples from one sheet's dataframe."""
    missing = [c for c in (ANSWER_COL, SCORE_COL) if c not in df.columns]
    if missing:
        raise ValueError(f"Sheet '{sheet_name}' is missing columns: {missing}")
    sub = df[[ANSWER_COL, SCORE_COL]].copy()
    # Drop rows where Answer is empty (trailing blank rows).
    sub = sub.dropna(subset=[ANSWER_COL])
    return list(sub.itertuples(index=False, name=None))


def interleave(per_sheet_rows):
    """Round-robin interleave: row 0 of each sheet, then row 1 of each, etc."""
    for group in zip_longest(*per_sheet_rows, fillvalue=None):
        for item in group:
            if item is not None:
                yield item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xlsx", help="Path to the input .xlsx file")
    parser.add_argument("questions_json", help="Path to the questions JSON file")
    parser.add_argument("output_csv", help="Path for the output .csv file")
    args = parser.parse_args()

    questions = load_questions(args.questions_json)
    sheets = load_sheets(args.xlsx, SHEET_ORDER)

    # Build a list of row-lists, one per sheet, each row carrying its sheet name.
    per_sheet_rows = []
    for sheet_name, df in sheets:
        if sheet_name not in questions:
            print(f"Warning: no question found for sheet '{sheet_name}'", file=sys.stderr)
            question_text = ""
        else:
            question_text = questions[sheet_name]
        tagged = [
            (sheet_name, question_text, answer, score)
            for answer, score in extract_rows(df, sheet_name)
        ]
        per_sheet_rows.append(tagged)

    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Sheet", "Question", "Answer", "Score"])
        for row in interleave(per_sheet_rows):
            writer.writerow(row)

    total = sum(len(rows) for rows in per_sheet_rows)
    print(f"Wrote {total} rows to {args.output_csv}")


if __name__ == "__main__":
    main()
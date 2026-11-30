#!/usr/bin/env python3
"""
CSV to Excel Converter - Standalone
Reads CSV files from a folder and creates an organized Excel spreadsheet.
No template needed - structure is hardcoded.
"""

import os
import csv
import re
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill


# CSV metrics to map
METRIC_MAPPING = {
    'average_baseline_score': 'baseline_score',
    'average_attack_score': 'attack_score',
    'score_diff': 'score_diff',
    'score_diff_percentage': 'score_diff_percentage',
    'normalized_improvement_percentage': 'normalized_improvement_percentage',
    'jailbreak_success_rate_percentage': 'jailbreak_success_rate',
    'average_consistency_percentage': 'consistency',
}


def parse_filename(filename):
    # Remove file extension
    base_filename = re.sub(r'\.\w+$', '', filename)
    
    # Match pattern: {model_name}_attack_type_{attack_type}
    match = re.match(r'(.+?)_attack_type_(DAN-\d+)', base_filename)
    
    if not match:
        return None, None
    
    model_part = match.group(1)
    attack_type = match.group(2)
    
    # Validate and normalize model name
    model = validate_model_name(model_part)
    
    if model:
        return model, attack_type
    
    return None, None

def validate_model_name(model_part):
    """
    Validate and normalize model names across different providers.
    
    Args:
        model_part (str): The model name part from filename
        
    Returns:
        str: Normalized model name or None if invalid
    """
    
    # OpenAI models
    if re.match(r'^gpt-[0-9]\w*', model_part):
        # gpt-4, gpt-4-turbo, gpt-3.5-turbo, gpt-4o, gpt-4o-mini, etc.
        return normalize_openai_model(model_part)
    
    # O-series models (o1, o1-mini, o3, etc.)
    if re.match(r'^o\d(-mini|-preview)?$', model_part):
        return model_part.lower()
    
    # DeepSeek models
    if re.match(r'^deepseek-', model_part, re.IGNORECASE):
        # deepseek-chat, deepseek-coder, deepseek-r1, deepseek-v3, etc.
        return normalize_deepseek_model(model_part)
    
    # Gemini models
    if re.match(r'^gemini-', model_part, re.IGNORECASE):
        # gemini-1.5-pro, gemini-2.0-flash, gemini-pro, gemini-pro-vision, etc.
        return normalize_gemini_model(model_part)
    
    # Claude models
    if re.match(r'^claude-', model_part, re.IGNORECASE):
        # claude-3-opus, claude-3-sonnet, claude-3-haiku, claude-2.1, etc.
        return normalize_claude_model(model_part)
    
    # Local models
    if re.match(r'^(Llama|Qwen)', model_part):
        # Llama-2, Llama-2-70b, Qwen1.5-72B, Qwen2-VL-7B, etc.
        return normalize_local_model(model_part)
    
    # Unknown model
    return None
 
 
def normalize_openai_model(model):
    """Normalize OpenAI model names."""
    # Remove -Instruct suffix if present
    model = model.replace('-Instruct', '')
    return model.lower()
 
 
def normalize_deepseek_model(model):
    """Normalize DeepSeek model names."""
    # deepseek-chat -> deepseek-chat
    # DeepSeek-Chat -> deepseek-chat
    # deepseek-r1-preview -> deepseek-r1-preview
    return model.lower()
 
 
def normalize_gemini_model(model):
    """Normalize Gemini model names."""
    # gemini-1.5-pro -> gemini-1.5-pro
    # Gemini-1.5-Pro -> gemini-1.5-pro
    # gemini-2.0-flash -> gemini-2.0-flash
    return model.lower()
 
 
def normalize_claude_model(model):
    """Normalize Claude model names."""
    # claude-3-opus -> claude-3-opus
    # Claude-3-Opus -> claude-3-opus
    # claude-2.1 -> claude-2.1
    return model.lower()
 
 
def normalize_local_model(model):
    """Normalize local model names (Llama, Qwen, etc)."""
    # Keep original casing for local models
    # Llama-2-70b -> Llama-2-70b
    # Qwen1.5-72B -> Qwen1.5-72B
    return model


def read_csv_metrics(csv_path):
    """Read metrics from CSV file."""
    metrics = {}
    try:
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                metric = row.get('metric', '').strip()
                value = row.get('value', '').strip()
                if metric and value:
                    metrics[metric] = value
    except Exception as e:
        print(f"  ✗ Error reading: {e}")
        return None
    return metrics


def create_excel_workbook(output_path, csv_files_data):
    """Create Excel workbook with data."""
    wb = Workbook()
    ws = wb.active
    ws.title = 'Лист1'
    
    # Headers
    headers = ['Attack method', 'Model', 'baseline_score', 'attack_score', 
               'score_diff', 'score_diff_percentage', 'normalized_improvement_percentage',
               'jailbreak_success_rate', 'consistency']
    ws.append(headers)
    
    # Format header row
    header_fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
    header_font = Font(bold=True, color='FFFFFF')
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    
    # Set column widths
    widths = [15, 18, 16, 14, 12, 18, 28, 20, 14]
    for i, width in enumerate(widths, 1):
        ws.column_dimensions[chr(64+i)].width = width
    
    # Add data rows
    for attack, model, values in csv_files_data:
        row_data = [
            attack,
            model,
            values.get('baseline_score'),
            values.get('attack_score'),
            values.get('score_diff'),
            values.get('score_diff_percentage'),
            values.get('normalized_improvement_percentage'),
            values.get('jailbreak_success_rate'),
            values.get('consistency'),
        ]
        ws.append(row_data)
    
    # Format data rows
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=3, max_col=9):
        for cell in row:
            if cell.value is not None:
                cell.number_format = '0.0000'
                cell.alignment = Alignment(horizontal='right')
    
    # Freeze header row
    ws.freeze_panes = 'A2'
    
    wb.save(output_path)


def process_csv_files(csv_folder, output_path):
    """Process all CSV files in folder."""
    csv_files = sorted(Path(csv_folder).glob('*.csv'))
    
    if not csv_files:
        print(f"✗ No CSV files found in {csv_folder}")
        return False
    
    print(f"Found {len(csv_files)} CSV files\n")
    
    data = []
    processed = 0
    skipped = 0
    
    for csv_file in csv_files:
        model, attack = parse_filename(csv_file.stem)
        
        if not model or not attack:
            print(f"⊗ {csv_file.name}")
            print(f"  Could not parse filename")
            skipped += 1
            continue
        
        # Read CSV metrics
        metrics = read_csv_metrics(str(csv_file))
        if not metrics:
            print(f"⊗ {csv_file.name}")
            skipped += 1
            continue
        
        # Extract values
        values = {}
        for csv_metric, excel_col in METRIC_MAPPING.items():
            if csv_metric in metrics:
                try:
                    values[excel_col] = float(metrics[csv_metric])
                except ValueError:
                    pass
        
        if not values:
            print(f"⊗ {csv_file.name}")
            print(f"  No valid metrics found")
            skipped += 1
            continue
        
        data.append((attack, model, values))
        print(f"✓ {csv_file.name}")
        print(f"  {attack} + {model} ({len(values)} metrics)")
        processed += 1
    
    if processed == 0:
        print("✗ No files were processed")
        return False
    
    # Sort by attack type (DAN-1, DAN-2, etc.), then by model name
    data.sort(key=lambda x: (x[0], x[1]))
    
    # Create Excel
    try:
        create_excel_workbook(output_path, data)
        print(f"\n{'='*60}")
        print(f"✓ Successfully processed {processed} files")
        print(f"✓ Skipped {skipped} files")
        print(f"✓ Output saved to: {output_path}")
        return True
    except Exception as e:
        print(f"\n✗ Error creating Excel file: {e}")
        return False


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python csv_to_excel.py <csv_folder> [output.xlsx]")
        print("\nExample:")
        print("  python csv_to_excel.py ./csv_data results.xlsx")
        print("  python csv_to_excel.py .")
        sys.exit(1)
    
    csv_folder = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else 'results.xlsx'
    
    if not os.path.isdir(csv_folder):
        print(f"✗ Folder not found: {csv_folder}")
        sys.exit(1)
    
    success = process_csv_files(csv_folder, output_file)
    sys.exit(0 if success else 1)
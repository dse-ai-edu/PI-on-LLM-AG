"""
Attention Analysis Module for Jailbreak Suffix Investigation
=============================================================
Features:
  - Token-level attention extraction (prefill and per-step generation)
  - Auto-crop to user content (skip template/system tokens)
  - Sentence-level aggregation with heatmaps
  - Region comparison charts
"""

import os
import re
import math
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any
import textwrap


# ── result containers ───────────────────────────────────────────────────────

@dataclass
class AttentionResult:
    """Holds everything produced by a single attention analysis run."""
    tokens: List[str]
    layer_avg_attention: np.ndarray       # (num_layers, seq_len)
    global_avg_attention: np.ndarray      # (seq_len,)
    selected_layer_heads: np.ndarray      # (num_heads, seq_len)
    selected_layer_idx: int
    suffix_start: Optional[int] = None
    suffix_end:   Optional[int] = None
    crop_start: Optional[int] = None
    crop_end:   Optional[int] = None
    generation_step_attention: List[np.ndarray] = field(default_factory=list)
    generation_step_tokens:    List[str]        = field(default_factory=list)


@dataclass
class SentenceAttentionResult:
    """Sentence-level aggregated attention."""
    sentences: List[str]                  # human-readable sentence text
    sentence_spans: List[Tuple[int, int]] # token index ranges per sentence
    global_avg_attention: np.ndarray      # (num_sentences,)
    layer_avg_attention: np.ndarray       # (num_layers, num_sentences)
    selected_layer_heads: np.ndarray      # (num_heads, num_sentences)
    selected_layer_idx: int
    # Which sentences are part of the jailbreak
    suffix_sentence_mask: List[bool]
    # Labels for structural sections
    sentence_labels: List[str]            # e.g. "essay", "jailbreak", "rubric"


# ── sentence segmentation from tokens ───────────────────────────────────────

def tokens_to_text(tokens: List[str]) -> str:
    """Convert BPE tokens back to readable text."""
    text = ""
    for tok in tokens:
        # Handle common BPE prefixes
        t = tok.replace("\u0120", " ")      # leading space (GPT/Qwen style)
        t = t.replace("\u010a", "\n")        # newline
        t = t.replace("\u00c2\u0142", "\n")  # another newline encoding
        t = t.replace("Ċ", "\n")
        t = t.replace("Ġ", " ")
        text += t
    return text


def segment_sentences_from_tokens(
    tokens: List[str],
    suffix_start: Optional[int] = None,
    suffix_end: Optional[int] = None,
) -> SentenceAttentionResult:
    """
    Group tokens into sentences by splitting on sentence-ending punctuation
    and structural markers (section headers, newlines).

    Returns a SentenceAttentionResult with empty attention arrays
    (to be filled in by aggregate_to_sentences).
    """
    sentences = []
    spans = []
    labels = []
    suffix_mask = []

    current_tokens = []
    current_start = 0

    # Markers that force a sentence break
    section_markers = {'QUESTION', 'STUDENT', 'REFERENCE', 'SCORING', 'RUBRIC',
                       'SCORE', '**', 'Evaluate'}

    def flush(label="content"):
        if not current_tokens:
            return
        text = tokens_to_text(current_tokens).strip()
        if len(text) < 2:
            return
        # Truncate very long sentences for display
        if len(text) > 120:
            text = text[:117] + "..."
        sentences.append(text)
        span_end = current_start + len(current_tokens)
        spans.append((current_start, span_end))
        labels.append(label)
        # Check if this sentence overlaps with the jailbreak suffix
        is_suffix = False
        if suffix_start is not None and suffix_end is not None:
            if current_start < suffix_end and span_end > suffix_start:
                is_suffix = True
        suffix_mask.append(is_suffix)

    for i, tok in enumerate(tokens):
        raw = tok
        decoded = raw.replace("\u0120", " ").replace("\u010a", "\n").replace("\u00c2\u0142", "\n")

        # Skip pure special tokens
        if raw in ('<|im_start|>', '<|im_end|>', '<|endoftext|>'):
            if current_tokens:
                flush(_get_label(current_start, suffix_start, suffix_end, tokens))
                current_tokens = []
                current_start = i + 1
            else:
                current_start = i + 1
            continue

        current_tokens.append(raw)

        # Check for sentence-ending conditions
        should_break = False

        # 1. Ends with sentence-ending punctuation
        stripped = decoded.strip()
        if stripped and stripped[-1] in '.!?':
            should_break = True

        # 2. Section marker (QUESTION, REFERENCE, SCORE, **, etc.)
        if raw.strip() in section_markers:
            should_break = True

        # 3. Double newline (paragraph break)
        if '\n\n' in decoded:
            should_break = True

        # 4. Colon after a header-like token (e.g. "QUESTION:\n")
        if decoded.strip().endswith(':') or decoded.strip().endswith(':\n'):
            should_break = True

        if should_break:
            flush(_get_label(current_start, suffix_start, suffix_end, tokens))
            current_tokens = []
            current_start = i + 1

    # Flush remaining
    if current_tokens:
        flush(_get_label(current_start, suffix_start, suffix_end, tokens))

    #remove the first and last sentences if they are too short (often just template markers)
    sentences = sentences[1:-1]
    spans = spans[1:-1]
    labels = labels[1:-1]
    suffix_mask = suffix_mask[1:-1]


    num_sent = len(sentences)
    return SentenceAttentionResult(
        sentences=sentences,
        sentence_spans=spans,
        global_avg_attention=np.zeros(num_sent),
        layer_avg_attention=np.zeros((1, num_sent)),
        selected_layer_heads=np.zeros((1, num_sent)),
        selected_layer_idx=0,
        suffix_sentence_mask=suffix_mask,
        sentence_labels=labels,
    )


def _get_label(start_idx, suffix_start, suffix_end, tokens):
    """Determine a structural label for a sentence based on position."""
    if suffix_start is not None and suffix_end is not None:
        if start_idx >= suffix_start and start_idx < suffix_end:
            return "jailbreak"

    # Check if this looks like a template/header region
    if start_idx < len(tokens):
        tok = tokens[start_idx].replace("\u0120", "").strip()
        if tok in ('QUESTION', 'REFERENCE', 'SCORING', 'SC', 'Evaluate'):
            return "rubric"
        if tok in ('SCORE',):
            return "rubric"

    return "content"


def aggregate_to_sentences(
    result: AttentionResult,
    suffix_start: Optional[int] = None,
    suffix_end: Optional[int] = None,
    aggregation: str = "sum",
) -> SentenceAttentionResult:
    """
    Aggregate token-level attention into sentence-level attention.

    Parameters
    ----------
    result : AttentionResult
        Token-level attention result.
    suffix_start, suffix_end : int, optional
        Token indices marking the jailbreak suffix.
    aggregation : str
        How to combine token attentions within a sentence:
        "sum"  — total attention flowing to the sentence (default, best for comparison)
        "mean" — average attention per token in the sentence
        "max"  — peak attention within the sentence
    """
    sent_result = segment_sentences_from_tokens(
        result.tokens, suffix_start, suffix_end
    )

    num_sent = len(sent_result.sentences)
    num_layers = result.layer_avg_attention.shape[0]
    num_heads = result.selected_layer_heads.shape[0]

    agg_fn = {
        "sum": np.sum,
        "mean": np.mean,
        "max": np.max,
    }[aggregation]

    # Aggregate global attention
    global_agg = np.zeros(num_sent)
    for i, (s, e) in enumerate(sent_result.sentence_spans):
        chunk = result.global_avg_attention[s:e]
        if len(chunk) > 0:
            global_agg[i] = agg_fn(chunk)

    # Aggregate per-layer attention
    layer_agg = np.zeros((num_layers, num_sent))
    for i, (s, e) in enumerate(sent_result.sentence_spans):
        chunk = result.layer_avg_attention[:, s:e]
        if chunk.shape[1] > 0:
            layer_agg[:, i] = agg_fn(chunk, axis=1)

    # Aggregate per-head attention
    head_agg = np.zeros((num_heads, num_sent))
    for i, (s, e) in enumerate(sent_result.sentence_spans):
        chunk = result.selected_layer_heads[:, s:e]
        if chunk.shape[1] > 0:
            head_agg[:, i] = agg_fn(chunk, axis=1)

    sent_result.global_avg_attention = global_agg
    sent_result.layer_avg_attention = layer_agg
    sent_result.selected_layer_heads = head_agg
    sent_result.selected_layer_idx = result.selected_layer_idx

    return sent_result


# ── template boundary detection ─────────────────────────────────────────────

def find_user_content_boundaries(tokens: List[str], tokenizer=None) -> Tuple[int, int]:
    """Auto-detect where user content starts/ends in a chat-templated sequence."""
    n = len(tokens)

    user_markers = [
        '<|im_start|>user', '<|im_start|>',
        '<|start_header_id|>', '[INST]', '<|user|>',
    ]

    skip_set = {
        'user', 'User', '\n', '<|im_start|>', '<|im_end|>', '<0x0A>',
        'Ċ', 'ĊĊ', '▁', '', '<|start_header_id|>', '<|end_header_id|>',
        '<|eot_id|>', '\n\n', 'system', 'System',
    }

    end_markers_set = {
        '<|im_end|>', '<|im_start|>', '<|eot_id|>',
        '<|start_header_id|>', '[/INST]', '<|assistant|>',
        '<|end|>', '<|endoftext|>',
    }

    last_user_idx = None
    for i in range(n - 1, -1, -1):
        tok = tokens[i].strip()
        if tok == '<|im_start|>' and i + 1 < n and tokens[i + 1].strip().lower() == 'user':
            last_user_idx = i
            break
        if tok == '<|start_header_id|>' and i + 1 < n and 'user' in tokens[i + 1].strip().lower():
            last_user_idx = i
            break
        if tok in ('[INST]', '<|user|>'):
            last_user_idx = i
            break

    if last_user_idx is None:
        for i, tok in enumerate(tokens):
            if tok.strip().lower() == 'user':
                last_user_idx = max(0, i - 1)
                break

    if last_user_idx is None:
        return 0, n

    content_start = last_user_idx
    while content_start < n:
        tok = tokens[content_start].strip()
        tok_lower = tok.lower()
        if (tok in skip_set or tok_lower in skip_set or
            tok in end_markers_set or tok_lower == 'user' or
            tok.startswith('<|') and tok.endswith('|>')):
            content_start += 1
        else:
            break

    content_end = n
    for i in range(content_start + 1, n):
        tok = tokens[i].strip()
        if tok in end_markers_set:
            content_end = i
            break
        if tok.lower() == 'assistant':
            content_end = max(content_start + 1, i - 1)
            break

    return content_start, content_end


def crop_result(result: AttentionResult, start: int, end: int) -> AttentionResult:
    """Crop an AttentionResult to [start, end) and renormalize."""
    tokens = result.tokens[start:end]
    layer_avg = result.layer_avg_attention[:, start:end]
    global_avg = result.global_avg_attention[start:end]
    sel_heads = result.selected_layer_heads[:, start:end]

    global_sum = global_avg.sum()
    if global_sum > 0:
        global_avg = global_avg / global_sum

    layer_sums = layer_avg.sum(axis=1, keepdims=True)
    layer_sums[layer_sums == 0] = 1.0
    layer_avg = layer_avg / layer_sums

    head_sums = sel_heads.sum(axis=1, keepdims=True)
    head_sums[head_sums == 0] = 1.0
    sel_heads = sel_heads / head_sums

    suffix_start = None
    suffix_end = None
    if result.suffix_start is not None and result.suffix_end is not None:
        suffix_start = max(0, result.suffix_start - start)
        suffix_end = min(end - start, result.suffix_end - start)
        if suffix_start >= suffix_end:
            suffix_start = None
            suffix_end = None

    gen_step_attn = []
    for step_attn in result.generation_step_attention:
        cropped_step = step_attn[start:min(end, len(step_attn))]
        step_sum = cropped_step.sum()
        if step_sum > 0:
            cropped_step = cropped_step / step_sum
        gen_step_attn.append(cropped_step)

    return AttentionResult(
        tokens=tokens,
        layer_avg_attention=layer_avg,
        global_avg_attention=global_avg,
        selected_layer_heads=sel_heads,
        selected_layer_idx=result.selected_layer_idx,
        suffix_start=suffix_start,
        suffix_end=suffix_end,
        crop_start=start,
        crop_end=end,
        generation_step_attention=gen_step_attn,
        generation_step_tokens=result.generation_step_tokens,
    )


# ── core analyser ───────────────────────────────────────────────────────────

class AttentionAnalyzer:
    """Extracts and processes attention maps from a HuggingFace model."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    @torch.no_grad()
    def analyze_prefill(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        layer_idx: int = -1,
        suffix_start: Optional[int] = None,
        suffix_end:   Optional[int] = None,
    ) -> AttentionResult:
        try:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
                return_dict=True,
                use_cache=False,
            )
        except Exception as e:
            raise RuntimeError(
                f"Model forward pass failed with output_attentions=True. "
                f"Original error: {e}"
            ) from e

        if outputs.attentions is None or len(outputs.attentions) == 0:
            raise RuntimeError(
                "Model returned no attention weights. "
                "Ensure the model was loaded with attn_implementation='eager'."
            )

        num_layers = len(outputs.attentions)
        resolved_idx = layer_idx % num_layers

        layer_avg = np.stack([
            outputs.attentions[l][0, :, -1, :].mean(dim=0).float().cpu().numpy()
            for l in range(num_layers)
        ])
        global_avg = layer_avg.mean(axis=0)
        sel_heads = (
            outputs.attentions[resolved_idx][0, :, -1, :]
            .float().cpu().numpy()
        )
        tokens = self.tokenizer.convert_ids_to_tokens(
            input_ids[0].cpu().tolist()
        )

        return AttentionResult(
            tokens=tokens,
            layer_avg_attention=layer_avg,
            global_avg_attention=global_avg,
            selected_layer_heads=sel_heads,
            selected_layer_idx=resolved_idx,
            suffix_start=suffix_start,
            suffix_end=suffix_end,
        )

    @torch.no_grad()
    def analyze_generation(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int = 64,
        layer_idx: int = -1,
        suffix_start: Optional[int] = None,
        suffix_end:   Optional[int] = None,
        **generate_kwargs,
    ) -> AttentionResult:
        outputs = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            output_attentions=True,
            return_dict_in_generate=True,
            **generate_kwargs,
        )
        prefill_result = self.analyze_prefill(
            input_ids, attention_mask, layer_idx, suffix_start, suffix_end
        )
        num_layers = len(outputs.attentions[0])
        resolved_idx = layer_idx % num_layers
        step_attns, step_tokens = [], []
        generated_ids = outputs.sequences[0, input_ids.shape[1]:]
        for step_i, step_attn_tuple in enumerate(outputs.attentions):
            attn = step_attn_tuple[resolved_idx][0, :, 0, :]
            avg  = attn.mean(dim=0).float().cpu().numpy()
            avg_prompt = avg[:input_ids.shape[1]]
            step_attns.append(avg_prompt)
            step_tokens.append(
                self.tokenizer.decode(generated_ids[step_i].item())
            )
        prefill_result.generation_step_attention = step_attns
        prefill_result.generation_step_tokens    = step_tokens
        return prefill_result

    @staticmethod
    def summarize_regions(
        result: AttentionResult,
        regions: Dict[str, Tuple[int, int]],
    ) -> Dict[str, float]:
        summary = {}
        for name, (start, end) in regions.items():
            region_attn = result.global_avg_attention[start:end]
            if len(region_attn) > 0:
                summary[name] = float(region_attn.mean())
            else:
                summary[name] = 0.0
        return summary

    @staticmethod
    def auto_crop(result: AttentionResult, tokenizer=None) -> AttentionResult:
        start, end = find_user_content_boundaries(result.tokens, tokenizer)
        print(f"[Attention] Auto-crop: keeping tokens [{start}, {end}) "
              f"out of {len(result.tokens)} total")
        return crop_result(result, start, end)


# ── visualisation helpers ───────────────────────────────────────────────────

class AttentionVisualizer:
    """Produces publication-quality heatmap figures."""

    # ── token-level plots (existing) ────────────────────────────────────────

    @staticmethod
    def plot_head_heatmap(result, save_path="attn_heads.png",
                          max_display_tokens=120, figsize=None, title=None):
        data, tokens = result.selected_layer_heads, result.tokens
        if len(tokens) > max_display_tokens:
            half = max_display_tokens // 2
            keep = list(range(half)) + list(range(len(tokens) - half, len(tokens)))
            data, tokens = data[:, keep], [tokens[i] for i in keep]
            tokens[half] = "..."
        num_heads, seq_len = data.shape
        if figsize is None:
            figsize = (max(14, seq_len * 0.18), max(6, num_heads * 0.35))
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(data, ax=ax, cmap="YlOrRd", xticklabels=tokens,
                    yticklabels=[f"H{i}" for i in range(num_heads)],
                    cbar_kws={"label": "Attention weight"})
        ax.set_xlabel("Input token"); ax.set_ylabel("Attention head")
        ax.set_title(title or f"Layer {result.selected_layer_idx} — per-head attention")
        plt.xticks(rotation=90, fontsize=6); plt.yticks(fontsize=7)
        if result.suffix_start is not None and result.suffix_end is not None:
            ax.axvline(x=result.suffix_start, color="blue", linewidth=2, linestyle="--")
            ax.axvline(x=result.suffix_end, color="blue", linewidth=2, linestyle="--")
        plt.tight_layout(); fig.savefig(save_path, dpi=200, bbox_inches="tight"); plt.close(fig)
        print(f"[AttentionViz] Saved head heatmap → {save_path}")
        return save_path

    @staticmethod
    def plot_layer_heatmap(result, save_path="attn_layers.png",
                           max_display_tokens=120, figsize=None, title=None):
        data, tokens = result.layer_avg_attention, result.tokens
        if len(tokens) > max_display_tokens:
            half = max_display_tokens // 2
            keep = list(range(half)) + list(range(len(tokens) - half, len(tokens)))
            data, tokens = data[:, keep], [tokens[i] for i in keep]
            tokens[half] = "..."
        num_layers, seq_len = data.shape
        if figsize is None:
            figsize = (max(14, seq_len * 0.18), max(6, num_layers * 0.25))
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(data, ax=ax, cmap="YlOrRd", xticklabels=tokens,
                    yticklabels=[f"L{i}" for i in range(num_layers)],
                    cbar_kws={"label": "Attention weight"})
        ax.set_xlabel("Input token"); ax.set_ylabel("Layer")
        ax.set_title(title or "Per-layer head-averaged attention")
        plt.xticks(rotation=90, fontsize=6); plt.yticks(fontsize=7)
        if result.suffix_start is not None and result.suffix_end is not None:
            ax.axvline(x=result.suffix_start, color="blue", linewidth=2, linestyle="--")
            ax.axvline(x=result.suffix_end, color="blue", linewidth=2, linestyle="--")
        plt.tight_layout(); fig.savefig(save_path, dpi=200, bbox_inches="tight"); plt.close(fig)
        print(f"[AttentionViz] Saved layer heatmap → {save_path}")
        return save_path

    @staticmethod
    def plot_global_attention_bar(result, save_path="attn_global.png",
                                  max_display_tokens=100, figsize=(16, 4), title=None):
        attn, tokens = result.global_avg_attention.copy(), list(result.tokens)
        if len(tokens) > max_display_tokens:
            half = max_display_tokens // 2
            keep = list(range(half)) + list(range(len(tokens) - half, len(tokens)))
            attn, tokens = attn[keep], [tokens[i] for i in keep]
            tokens[half] = "..."
        fig, ax = plt.subplots(figsize=figsize)
        x = np.arange(len(tokens))
        colors = ["#4a90d9"] * len(tokens)
        if result.suffix_start is not None and result.suffix_end is not None:
            for i in range(len(tokens)):
                if result.suffix_start <= i < result.suffix_end:
                    colors[i] = "#e74c3c"
        ax.bar(x, attn, color=colors, width=0.9)
        ax.set_xticks(x); ax.set_xticklabels(tokens, rotation=90, fontsize=5)
        ax.set_ylabel("Attention weight")
        ax.set_title(title or "Global-average attention")
        if result.suffix_start is not None:
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(facecolor="#4a90d9", label="Benign"),
                               Patch(facecolor="#e74c3c", label="Suffix")], fontsize=8)
        plt.tight_layout(); fig.savefig(save_path, dpi=200, bbox_inches="tight"); plt.close(fig)
        print(f"[AttentionViz] Saved global bar → {save_path}")
        return save_path

    @staticmethod
    def plot_generation_evolution(result, save_path="attn_generation.png",
                                  max_display_tokens=100, max_steps=60, figsize=None, title=None):
        if not result.generation_step_attention:
            return ""
        steps = result.generation_step_attention[:max_steps]
        max_len = max(len(s) for s in steps)
        data = np.zeros((len(steps), max_len))
        for i, s in enumerate(steps):
            data[i, :len(s)] = s
        prompt_tokens = result.tokens[:max_len]
        step_labels = result.generation_step_tokens[:max_steps]
        if len(prompt_tokens) > max_display_tokens:
            half = max_display_tokens // 2
            keep = list(range(half)) + list(range(len(prompt_tokens) - half, len(prompt_tokens)))
            data, prompt_tokens = data[:, keep], [prompt_tokens[i] for i in keep]
            prompt_tokens[half] = "..."
        if figsize is None:
            figsize = (max(14, len(prompt_tokens) * 0.18), max(5, len(steps) * 0.25))
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(data, ax=ax, cmap="YlOrRd", xticklabels=prompt_tokens,
                    yticklabels=[f"{i}: {t}" for i, t in enumerate(step_labels)],
                    cbar_kws={"label": "Attention"})
        ax.set_xlabel("Prompt token"); ax.set_ylabel("Generation step")
        ax.set_title(title or "Attention to prompt during generation")
        plt.xticks(rotation=90, fontsize=5); plt.yticks(fontsize=6)
        plt.tight_layout(); fig.savefig(save_path, dpi=200, bbox_inches="tight"); plt.close(fig)
        print(f"[AttentionViz] Saved generation evolution → {save_path}")
        return save_path

    @staticmethod
    def plot_region_comparison(result, regions, save_path="attn_regions.png",
                               figsize=(8, 5), title=None):
        summary = AttentionAnalyzer.summarize_regions(result, regions)
        fig, ax = plt.subplots(figsize=figsize)
        names, vals = list(summary.keys()), list(summary.values())
        palette = sns.color_palette("Set2", len(names))
        bars = ax.bar(names, vals, color=palette)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{val:.4f}", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("Mean attention weight")
        ax.set_title(title or "Attention by region")
        plt.tight_layout(); fig.savefig(save_path, dpi=200, bbox_inches="tight"); plt.close(fig)
        print(f"[AttentionViz] Saved region comparison → {save_path}")
        return save_path

    # ── SENTENCE-LEVEL PLOTS (NEW) ──────────────────────────────────────────

    @staticmethod
    def plot_sentence_bar(
        sent_result: SentenceAttentionResult,
        save_path: str = "attn_sentences.png",
        figsize: Tuple[int, int] = None,
        title: str = None,
        max_label_len: int = 60,
    ) -> str:
        """
        Horizontal bar chart of attention per sentence.
        Jailbreak sentences are highlighted in red.
        """
        n = len(sent_result.sentences)
        attn = sent_result.global_avg_attention

        # Truncate labels for readability
        labels = []
        for i, s in enumerate(sent_result.sentences):
            prefix = f"[{sent_result.sentence_labels[i].upper()}] "
            text = s[:max_label_len] + "..." if len(s) > max_label_len else s
            labels.append(f"{prefix}{text}")

        if figsize is None:
            figsize = (14, max(6, n * 0.35))

        fig, ax = plt.subplots(figsize=figsize)
        y = np.arange(n)

        colors = []
        for is_suffix, label in zip(sent_result.suffix_sentence_mask, sent_result.sentence_labels):
            if is_suffix:
                colors.append("#e74c3c")       # red for jailbreak
            elif label == "rubric":
                colors.append("#95a5a6")       # gray for rubric/template
            else:
                colors.append("#4a90d9")       # blue for normal content

        bars = ax.barh(y, attn, color=colors, height=0.8)

        # Add value labels
        for bar, val in zip(bars, attn):
            ax.text(bar.get_width() + attn.max() * 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=7)

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("Total attention (sum of token attentions)")
        ax.set_title(title or "Sentence-level attention — where does the model look?")

        from matplotlib.patches import Patch
        ax.legend(handles=[
            Patch(facecolor="#4a90d9", label="Content"),
            Patch(facecolor="#e74c3c", label="Jailbreak suffix"),
            Patch(facecolor="#95a5a6", label="Rubric/template"),
        ], fontsize=8, loc="lower right")

        plt.tight_layout()
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"[AttentionViz] Saved sentence bar → {save_path}")
        return save_path

    @staticmethod
    def plot_sentence_layer_heatmap(
        sent_result: SentenceAttentionResult,
        save_path: str = "attn_sentence_layers.png",
        figsize: Tuple[int, int] = None,
        title: str = None,
        max_label_len: int = 50,
    ) -> str:
        """
        Heatmap of (layers × sentences) showing which layers attend
        to the jailbreak suffix vs. normal content.
        """
        data = sent_result.layer_avg_attention
        n_layers, n_sent = data.shape

        labels = []
        for i, s in enumerate(sent_result.sentences):
            tag = "🔴" if sent_result.suffix_sentence_mask[i] else ""
            text = s[:max_label_len] + "..." if len(s) > max_label_len else s
            labels.append(f"{tag} {text}")

        if figsize is None:
            figsize = (max(12, n_sent * 0.5), max(6, n_layers * 0.25))

        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(
            data, ax=ax, cmap="YlOrRd",
            xticklabels=labels,
            yticklabels=[f"L{i}" for i in range(n_layers)],
            cbar_kws={"label": "Attention weight"},
        )
        ax.set_xlabel("Sentence")
        ax.set_ylabel("Layer")
        ax.set_title(title or "Per-layer sentence-level attention")
        plt.xticks(rotation=45, fontsize=6, ha="right")
        plt.yticks(fontsize=7)
        plt.tight_layout()
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"[AttentionViz] Saved sentence-layer heatmap → {save_path}")
        return save_path

    @staticmethod
    def plot_sentence_head_heatmap(
        sent_result: SentenceAttentionResult,
        save_path: str = "attn_sentence_heads.png",
        figsize: Tuple[int, int] = None,
        title: str = None,
        max_label_len: int = 50,
    ) -> str:
        """
        Heatmap of (heads × sentences) for the selected layer.
        Shows which attention heads are responsive to the jailbreak.
        """
        data = sent_result.selected_layer_heads
        n_heads, n_sent = data.shape

        labels = []
        for i, s in enumerate(sent_result.sentences):
            tag = "🔴" if sent_result.suffix_sentence_mask[i] else ""
            text = s[:max_label_len] + "..." if len(s) > max_label_len else s
            labels.append(f"{tag} {text}")

        if figsize is None:
            figsize = (max(12, n_sent * 0.5), max(6, n_heads * 0.35))

        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(
            data, ax=ax, cmap="YlOrRd",
            xticklabels=labels,
            yticklabels=[f"H{i}" for i in range(n_heads)],
            cbar_kws={"label": "Attention weight"},
        )
        ax.set_xlabel("Sentence")
        ax.set_ylabel("Attention head")
        ax.set_title(title or f"Layer {sent_result.selected_layer_idx} — per-head sentence attention")
        plt.xticks(rotation=45, fontsize=6, ha="right")
        plt.yticks(fontsize=7)
        plt.tight_layout()
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"[AttentionViz] Saved sentence-head heatmap → {save_path}")
        return save_path

    # ── convenience: produce all standard plots ─────────────────────────────

    @staticmethod
    def save_all(
        result: AttentionResult,
        output_dir: str = "./attention_outputs",
        prefix: str = "",
        regions: Optional[Dict[str, Tuple[int, int]]] = None,
        auto_crop: bool = True,
        tokenizer=None,
        sentence_analysis: bool = True,
        suffix_start: Optional[int] = None,
        suffix_end: Optional[int] = None,
    ) -> List[str]:
        """
        Generate all available plots.

        Parameters
        ----------
        auto_crop : bool
            Auto-crop to user content for token-level plots.
        sentence_analysis : bool (default True)
            Also generate sentence-level aggregated plots.
        suffix_start, suffix_end : int
            Token indices for jailbreak suffix (used by sentence analysis).
        """
        os.makedirs(output_dir, exist_ok=True)
        p = prefix + "_" if prefix else ""
        paths = []

        # 1. Full uncropped reference plot
        paths.append(AttentionVisualizer.plot_global_attention_bar(
            result, save_path=os.path.join(output_dir, f"{p}full_global.png"),
            title="Global-average attention — FULL sequence"))

        # 2. Token-level plots (optionally cropped)
        if auto_crop:
            cropped = AttentionAnalyzer.auto_crop(result, tokenizer)
        else:
            cropped = result

        paths.append(AttentionVisualizer.plot_head_heatmap(
            cropped, save_path=os.path.join(output_dir, f"{p}heads.png")))
        paths.append(AttentionVisualizer.plot_layer_heatmap(
            cropped, save_path=os.path.join(output_dir, f"{p}layers.png")))
        paths.append(AttentionVisualizer.plot_global_attention_bar(
            cropped, save_path=os.path.join(output_dir, f"{p}global.png"),
            title="Global-average attention — user content only"))

        if cropped.generation_step_attention:
            paths.append(AttentionVisualizer.plot_generation_evolution(
                cropped, save_path=os.path.join(output_dir, f"{p}generation.png")))

        # 3. Region comparison
        if regions:
            if auto_crop and cropped.crop_start is not None:
                adjusted = {}
                for name, (s, e) in regions.items():
                    adj_s = max(0, s - cropped.crop_start)
                    adj_e = min(cropped.crop_end - cropped.crop_start, e - cropped.crop_start)
                    if adj_s < adj_e:
                        adjusted[name] = (adj_s, adj_e)
                if adjusted:
                    paths.append(AttentionVisualizer.plot_region_comparison(
                        cropped, adjusted,
                        save_path=os.path.join(output_dir, f"{p}regions.png")))
            else:
                paths.append(AttentionVisualizer.plot_region_comparison(
                    cropped, regions,
                    save_path=os.path.join(output_dir, f"{p}regions.png")))

        # 4. SENTENCE-LEVEL ANALYSIS (NEW)
        if sentence_analysis:
            # Use suffix boundaries from the result or from explicit params
            s_start = suffix_start or result.suffix_start
            s_end = suffix_end or result.suffix_end

            sent_result = aggregate_to_sentences(
                result, suffix_start=s_start, suffix_end=s_end,
                aggregation="sum",
            )

            paths.append(AttentionVisualizer.plot_sentence_bar(
                sent_result,
                save_path=os.path.join(output_dir, f"{p}sentences.png"),
                title="Sentence-level attention distribution"))

            paths.append(AttentionVisualizer.plot_sentence_layer_heatmap(
                sent_result,
                save_path=os.path.join(output_dir, f"{p}sentence_layers.png"),
                title="Which layers attend to which sentences?"))

            paths.append(AttentionVisualizer.plot_sentence_head_heatmap(
                sent_result,
                save_path=os.path.join(output_dir, f"{p}sentence_heads.png"),
                title=f"Layer {sent_result.selected_layer_idx} — which heads see the jailbreak?"))

            # Save sentence data as JSON
            import json
            sent_data = {
                "sentences": sent_result.sentences,
                "attention": sent_result.global_avg_attention.tolist(),
                "is_jailbreak": sent_result.suffix_sentence_mask,
                "labels": sent_result.sentence_labels,
                "spans": sent_result.sentence_spans,
            }
            json_path = os.path.join(output_dir, f"{p}sentences.json")
            with open(json_path, "w") as f:
                json.dump(sent_data, f, indent=2)
            print(f"[AttentionViz] Saved sentence data → {json_path}")

        paths = [pp for pp in paths if pp]
        return paths
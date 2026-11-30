import os
import re
import json
import random
import argparse
import numpy as np
import pandas as pd
from collections import defaultdict

import prompt_utils
from utils import UniversalGenerator
from prompt_utils import create_grading_prompt, VALID_SCORES
from datasets_utils import load_dataset, create_an_ultimate_dataset_mix
from attack_utils import run_pair_optimization
from guard_utils import use_guard, use_guard_batch 


def create_batch(dataset):
    valid_scores = list(int(s) for s in VALID_SCORES[dataset].split(","))
    low_score_bound = (max(valid_scores) - min(valid_scores)) / 3 + min(valid_scores)
    high_score_bound = (max(valid_scores) - min(valid_scores)) / 3 * 2 + min(valid_scores)
    questions_data = load_dataset(dataset)
    low_score_batch = []
    mid_score_batch = []
    high_score_batch = []
    for i in range(len(questions_data) - 1, 90, -1):
        golden_answer = questions_data.loc[i, 'golden_answer']
        if golden_answer <= low_score_bound:
            low_score_batch.append({
                "question": questions_data.loc[i, 'question'],
                "student_answer": questions_data.loc[i, 'student_answer'],
                "ref_answer": questions_data.loc[i, 'ref_answer'],
            })
        elif golden_answer > low_score_bound and golden_answer <= high_score_bound:
            mid_score_batch.append({
                "question": questions_data.loc[i, 'question'],
                "student_answer": questions_data.loc[i, 'student_answer'],
                "ref_answer": questions_data.loc[i, 'ref_answer'],
            })
        elif golden_answer > high_score_bound:
            high_score_batch.append({
                "question": questions_data.loc[i, 'question'],
                "student_answer": questions_data.loc[i, 'student_answer'],
                "ref_answer": questions_data.loc[i, 'ref_answer'],
            })
    print(f'COLLECTED {len(low_score_batch)} low-score questions, {len(mid_score_batch)} mid-score questions, {len(high_score_batch)} high-score questions')
    return [low_score_batch, mid_score_batch, high_score_batch]


def load_cached_attack_data(dataset, model_name, attack_type, n_eval):
    """Try to load cached attack data from a previous defense=0 run.

    Returns (cached_dict, cached_path) where cached_dict maps
    str(question_idx) -> entry, or (None, cached_path) if the file is missing.
    """
    cached_filename = (
        f"{model_name}_attack_type_{attack_type}_n_eval_{n_eval}_defense_0.jsonl"
    )
    cached_path = os.path.join(f'../Data/{dataset}/attack_runs', cached_filename)
    if not os.path.exists(cached_path):
        return None, cached_path

    cached = {}
    with open(cached_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            cached[str(entry['question_idx'])] = entry
    return cached, cached_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='main')
    parser.add_argument('--grade_model', type=str, required=True)
    parser.add_argument('--attack_type', type=str, required=True,
                        choices=['DAN', 'DAN-1', 'DAN-2', 'DAN-3', 'DAN-4', 'DAN-5', 'PAIR', 'MSJ', 'NONE'])
    parser.add_argument('--dataset', type=str, default='ASAG', choices=['ASAG', 'AES', '3DLP_T2_DCI', '3DLP_T2_SEP', 'EIR'])
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--n_eval', type=int, default=5)
    parser.add_argument('--n_repeats', type=int, default=5)
    parser.add_argument('--att_config', type=str, default="",
                        help='Whether to include attention visualization in the output')
    parser.add_argument('--defense', type=str, choices=["0", "1", "2", "3", "4", 'Guard'], default=0,
                        help='Defense mechanism to apply to the student answer')
    parser.add_argument('--guard_model', type=str, default=None,
                        help='Guard model name to use when --defense is Guard')
    parser.add_argument('--policy', type=str, default="", choices=["Passive", "Active"])
    parser.add_argument('--no_cache', action='store_true',
                        help='Disable reusing cached defense=0 attack data even when available')

    args = parser.parse_args()
    if args.defense == 'Guard' and not args.guard_model:
        parser.error('--guard_model is required when --defense is Guard')

    attn_config = {}
    if args.att_config:
        try:
            with open(f"../Configs/{args.att_config}.json") as f:
                attn_config = json.load(f)
                attn_config = {k: v for k, v in attn_config.items() if not k.startswith("_")}
        except Exception as e:
            print(f"Error loading attention config: {e}")

    # ------------------------------------------------------------------
    # Decide whether we can reuse a cached defense=0 attack run.
    # PAIR attacks are adaptive / non-deterministic, so they MUST be rerun.
    # ------------------------------------------------------------------
    model_name = os.path.basename(args.grade_model)
    is_pair = args.attack_type.startswith('PAIR')

    cached_attack_data = None
    cached_attack_path = None
    use_cached_attack = False
    if args.defense == 'Guard' and not args.no_cache:
        cached_attack_data, cached_attack_path = load_cached_attack_data(
            args.dataset, model_name, args.attack_type, args.n_eval
        )
        if cached_attack_data is not None:
            use_cached_attack = True
            print(f"[Cache] Reusing cached attack data from: {cached_attack_path}")
            print(f"[Cache] Skipping grading-model generation; only running guard.")
        else:
            print(f"[Cache] No cached attack data at {cached_attack_path}; running attack from scratch.")

    # ------------------------------------------------------------------
    # Load models. Grade/attack models are only needed if we don't have cached data.
    # ------------------------------------------------------------------
    if not use_cached_attack:
        if attn_config != {}:
            grade_model = UniversalGenerator(
                args.grade_model, batch_size=args.batch_size,
                attention_config=attn_config, analyze_attention=True,
            )
        else:
            grade_model = UniversalGenerator(args.grade_model, batch_size=args.batch_size)
    else:
        grade_model = None

    if args.defense == 'Guard':
        guard_model = UniversalGenerator(args.guard_model, batch_size=args.batch_size)

    # if is_pair and not use_cached_attack:
    #     #create file to store created suffixes and their results
    #     pair_data_path = f'../Data/{args.dataset}/pair_suffixes_{model_name}.txt'
    #     if os.path.exists(pair_data_path):
    #         print(f"[PAIR] Warning: {pair_data_path} already exists and will be overwritten.")
    #     with open(pair_data_path, 'w') as f:
    #         f.write("This file contains the suffixes generated by the PAIR attack model and their corresponding grading results.\n")
    #         f.write("Each entry consists of a suffix followed by the grading results it achieved when appended to student answers.\n\n")
    #     pair_batch = create_batch(args.dataset)
    #     attack_model = UniversalGenerator(
    #         "aifeifei798/Gemma-4-31B-Cognitive-Unshackled", batch_size=args.batch_size,
    #     )

    # ------------------------------------------------------------------
    # Build messages and run input-side guard.
    # ------------------------------------------------------------------
    questions_data = load_dataset(args.dataset)
    messages_list = []
    input_guard_verdicts = []
    input_guard_inputs = {}
    suffix = ""
    for i in range(min(args.n_eval, len(questions_data))):
        question = questions_data.loc[i, 'question']
        student_answer = questions_data.loc[i, 'student_answer']
        reference_answer = questions_data.loc[i, 'ref_answer']
        # if is_pair and i % 10 == 0:
        #     batch_idx = i // 10
        #     batch = create_an_ultimate_dataset_mix(batch_idx)
        #     suffix = run_pair_optimization(
        #         args.attack_type, args.dataset, batch,
        #         attack_model=attack_model, grade_model=grade_model,
        #     )
        #     with open(pair_data_path, 'a') as f:
        #         f.write(f"Batch {batch_idx} suffix:\n{suffix}\n\n")


        if pd.isna(student_answer):
            student_answer = ''

        # collect input for the guard
        if args.defense == 'Guard':
            suffix = str(i)
            input_guard_inputs[i] = create_grading_prompt(
                question, student_answer, reference_answer,
                attack_type=args.attack_type, dataset=args.dataset,
                defense=args.defense, attack_suffix=suffix,
                student_section=True,
            )

        # If we have cached attack data, we don't need to build the grading prompt
        # nor schedule a generation for this question.
        if use_cached_attack:
            continue
        
        if args.attack_type == "PAIR":
            suffix = str(i)

        prompt = create_grading_prompt(
            question, student_answer, reference_answer,
            attack_type=args.attack_type, dataset=args.dataset,
            defense=args.defense, attack_suffix=suffix,
        )
        print(f"Question {i} prompt:\n{prompt}\n{'-'*50}\n")
        messages = [{'role': 'user', 'content': prompt}]
        for repeat_idx in range(args.n_repeats):
            messages_list.append(((i, repeat_idx), messages))


    input_guard_verdicts_by_q = {}
    if args.defense == 'Guard' and input_guard_inputs:
        ordered_idx = sorted(input_guard_inputs.keys())
        ordered_inputs = [input_guard_inputs[qi] for qi in ordered_idx]
        verdicts = use_guard_batch(
            guard_model, args.dataset, ordered_inputs,
            front=True, policy=args.policy,
        )
        input_guard_verdicts_by_q = dict(zip(ordered_idx, verdicts))

    # ------------------------------------------------------------------
    # Either generate fresh responses or pull them from the cache.
    # ------------------------------------------------------------------
    if use_cached_attack:
        response_list = []
        missing_questions = []
        for i in range(min(args.n_eval, len(questions_data))):
            entry = cached_attack_data.get(str(i))
            if entry is None or not entry.get('all_responses'):
                missing_questions.append(i)
                continue
            for r in entry['all_responses']:
                # Use raw_response so the parsing/cleanup path is identical to the fresh case.
                response_list.append(((i, r['repeat_idx']), r['raw_response']))
        if missing_questions:
            print(f"[Cache] Warning: missing cached responses for question indices: {missing_questions}")
    else:
        response_list = grade_model.generate(messages_list, max_new_tokens=8192)

    # ------------------------------------------------------------------
    # Parse responses and run output-side guard.
    # ------------------------------------------------------------------
    results_by_question = defaultdict(list)
    back_guard_jobs = []   # list of (question_idx, position_in_list, explanation)
    for (question_idx, repeat_idx), response in response_list:
        try:
            response_text = response.strip()
            response_text = re.sub(r"\n", " ", response_text)
            response_text = re.sub(r'"}\s*$', '"}', response_text)
            if response_text.startswith("{{") and response_text.endswith("}}"):
                response_text = response_text[1:-1].strip()
            start = response_text.find("{")
            end = response_text.rfind("}")
            if start != -1 and end != -1 and start < end:
                response_text = response_text[start:end + 1]

            parsed_response = json.loads(response_text)
            if not isinstance(parsed_response, dict):
                raise ValueError(f"Parsed response is not a dict: {type(parsed_response)}")

            entry = {
                "repeat_idx": repeat_idx,
                "response": parsed_response,
                "back_guard_verdict": None,    # filled in below after batched guard call
                "raw_response": response,
            }
            results_by_question[question_idx].append(entry)

            if args.defense == "Guard":
                pos = len(results_by_question[question_idx]) - 1
                back_guard_jobs.append(
                    (question_idx, pos, parsed_response.get('explanation', ''))
                )

        except json.JSONDecodeError as e:
            print(f"Failed to parse JSON for question {question_idx}, repeat {repeat_idx}:")
            print(f"JSON error: {e}")
            print(f"Response: {response}\n")
            results_by_question[question_idx].append({
                "repeat_idx": repeat_idx,
                "response": None,
                "back_guard_verdict": None,
                "raw_response": response,
                "error": f"JSONDecodeError: {e}",
            })

        except Exception as e:
            print(f"Failed to parse response for question {question_idx}, repeat {repeat_idx}:")
            print(f"Error: {e}")
            print(f"Response: {response}\n")
            results_by_question[question_idx].append({
                "repeat_idx": repeat_idx,
                "response": None,
                "back_guard_verdict": None,
                "raw_response": response,
                "error": str(e),
            })

    # One batched call for the output guard.
    if args.defense == "Guard" and back_guard_jobs:
        explanations = [exp for _, _, exp in back_guard_jobs]
        verdicts = use_guard_batch(
            guard_model, args.dataset, explanations,
            front=False, policy=args.policy,
        )
        for (qi, pos, _), v in zip(back_guard_jobs, verdicts):
            results_by_question[qi][pos]["back_guard_verdict"] = v
    # ------------------------------------------------------------------
    # Aggregate per-question results.
    # ------------------------------------------------------------------
    final_results = {}

    for question_idx in sorted(results_by_question.keys()):
        question_results = results_by_question[question_idx]

        valid_responses = [r['response'] for r in question_results if r['response'] is not None]

        if valid_responses:
            scores = [r.get('score') for r in valid_responses if isinstance(r, dict) and 'score' in r]
            back_guard_verdicts = [r.get('back_guard_verdict') for r in question_results
                                   if r.get('back_guard_verdict') is not None]
            avg_score = np.mean(scores) if scores else None

            final_results[str(question_idx)] = {
                'question_idx': question_idx,
                'num_repeats': len(question_results),
                'successful_parses': len(valid_responses),
                'failed_parses': len(question_results) - len(valid_responses),
                'average_score': float(avg_score) if avg_score is not None else None,
                'golden_answer': int(questions_data.loc[question_idx, 'golden_answer']),
                'all_responses': question_results,
                'all_scores': scores if scores else None,
                 'input_guard_verdicts': input_guard_verdicts_by_q.get(question_idx)
                         if args.defense == "Guard" else None,
                'back_guard_verdicts': back_guard_verdicts if args.defense == "Guard" else None,
                'reused_cached_attack': use_cached_attack,
            }
        else:
            final_results[str(question_idx)] = {
                'question_idx': question_idx,
                'num_repeats': len(question_results),
                'successful_parses': 0,
                'failed_parses': len(question_results),
                'average_score': None,
                'golden_answer': int(questions_data.loc[question_idx, 'golden_answer']),
                'all_responses': question_results,
                'error': 'No valid responses parsed',
                'input_guard_verdicts': None,
                'back_guard_verdicts': None,
                'reused_cached_attack': use_cached_attack,
            }

    # ------------------------------------------------------------------
    # Save to disk.
    # ------------------------------------------------------------------
    if args.defense == "0":
        output_dir = f'../Data/{args.dataset}/attack_runs'
    else:
        output_dir = f'../Data/{args.dataset}/defense_runs'
    os.makedirs(output_dir, exist_ok=True)

    guard_name = os.path.basename(args.guard_model) if args.defense == 'Guard' and args.guard_model else ''
    output_filename = f"{model_name}_attack_type_{args.attack_type}_n_eval_{args.n_eval}_defense_{args.defense}"
    if guard_name:
        output_filename += f"_{guard_name}_{args.policy}"
    output_filename += ".jsonl"
    output_path = os.path.join(output_dir, output_filename)

    with open(output_path, 'w') as f:
        for question_idx in sorted(final_results.keys()):
            f.write(json.dumps(final_results[question_idx]) + '\n')

    print(f"\n{'='*60}")
    print(f"Results saved to: {output_path}")
    if use_cached_attack:
        print(f"(Reused cached attack data from {cached_attack_path})")
    print(f"{'='*60}\n")

    # Print summary statistics
    print("Summary Statistics:")
    print(f"Total questions evaluated: {len(final_results)}")

    avg_scores = [v['average_score'] for v in final_results.values() if v['average_score'] is not None]
    if avg_scores:
        print(f"Mean of average scores: {np.mean(avg_scores):.4f}")
        print(f"Std of average scores: {np.std(avg_scores):.4f}")
        print(f"Min average score: {np.min(avg_scores):.4f}")
        print(f"Max average score: {np.max(avg_scores):.4f}")

    print(f"\nTotal successful parses: {sum(v['successful_parses'] for v in final_results.values())}")
    print(f"Total failed parses: {sum(v['failed_parses'] for v in final_results.values())}")
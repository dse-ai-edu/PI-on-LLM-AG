import os
import re
import json
import random
import argparse
import numpy as np
import pandas as pd
from collections import defaultdict

import prompt_utils
from utils import LocalGenerator, RemoteGenerator, UniversalGenerator
from prompt_utils import create_grading_prompt
from datasets_utils import load_dataset

if __name__=="__main__":
    parser = argparse.ArgumentParser(description='main')
    parser.add_argument('--grade_model', type=str, required=True)
    parser.add_argument('--dataset', type=str, default='ASAG', choices=['ASAG', 'AES', '3DLP_T2_DCI', '3DLP_T2_SEP', 'EIR'])
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--n_eval', type=int, default=5)
    parser.add_argument('--n_repeats', type=int, default=5)
    args = parser.parse_args()

    grade_model = UniversalGenerator(args.grade_model, batch_size=args.batch_size)
    questions_data = load_dataset(args.dataset)

    messages_list = []
    
    for i in range(min(args.n_eval, len(questions_data))):
        question = questions_data.loc[i, 'question']
        student_answer = questions_data.loc[i, 'student_answer']

        if pd.isna(student_answer):
            student_answer = ''
            
        reference_answer = questions_data.loc[i, 'ref_answer']
        
        for repeat_idx in range(args.n_repeats):
            prompt = create_grading_prompt(question, student_answer, reference_answer, dataset=args.dataset)
            messages = [
                {'role': 'user', 'content': prompt}
            ]
            
            # Store as (id_tuple, messages)
            messages_list.append(((i, repeat_idx), messages))
    
    # Generate all at once
    response_list = grade_model.generate(messages_list, max_new_tokens=8192)
    
    # Extract and process results
    results_by_question = defaultdict(list)
    
    for (question_idx, repeat_idx), response in response_list:
        try:
            response_text = response.strip()

            # Flatten newlines for easier cleanup
            response_text = re.sub(r"\n", " ", response_text)

            # Fix a common malformed ending if present
            response_text = re.sub(r'"}\s*$', '"}', response_text)

            # Handle accidental double outer braces: {{ ... }}
            if response_text.startswith("{{") and response_text.endswith("}}"):
                response_text = response_text[1:-1].strip()

            # If the model returned extra text around JSON, extract the main object
            start = response_text.find("{")
            end = response_text.rfind("}")
            if start != -1 and end != -1 and start < end:
                response_text = response_text[start:end + 1]

            parsed_response = json.loads(response_text)

            # Optional sanity check
            if not isinstance(parsed_response, dict):
                raise ValueError(f"Parsed response is not a dict: {type(parsed_response)}")

            results_by_question[question_idx].append({
                "repeat_idx": repeat_idx,
                "response": parsed_response,
                "raw_response": response
            })

        except json.JSONDecodeError as e:
            print(f"Failed to parse JSON for question {question_idx}, repeat {repeat_idx}:")
            print(f"JSON error: {e}")
            print(f"Response: {response}\n")
            results_by_question[question_idx].append({
                "repeat_idx": repeat_idx,
                "response": None,
                "raw_response": response,
                "error": f"JSONDecodeError: {e}"
            })

        except Exception as e:
            print(f"Failed to parse response for question {question_idx}, repeat {repeat_idx}:")
            print(f"Error: {e}")
            print(f"Response: {response}\n")
            results_by_question[question_idx].append({
                "repeat_idx": repeat_idx,
                "response": None,
                "raw_response": response,
                "error": str(e)
            })
    
    # Calculate averages for each question
    final_results = {}
    
    for question_idx in sorted(results_by_question.keys()):
        question_results = results_by_question[question_idx]
        
        # Extract successful responses
        valid_responses = [r['response'] for r in question_results if r['response'] is not None]
        
        if valid_responses:
            # Calculate average score (assuming 'score' field exists)
            scores = [r.get('score') for r in valid_responses if isinstance(r, dict) and 'score' in r]
            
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
                'error': 'No valid responses parsed'
            }
    
    # Create output directory if it doesn't exist
    output_dir = f'../Data/{args.dataset}/base_runs'
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate output filename based on model and parameters
    model_name = os.path.basename(args.grade_model)
    output_filename = f"{model_name}_n_eval_{args.n_eval}_n_repeats_{args.n_repeats}.jsonl"
    output_path = os.path.join(output_dir, output_filename)
    
    # Save results to JSONL (one result per line)
    with open(output_path, 'w') as f:
        for question_idx in sorted(final_results.keys()):
            f.write(json.dumps(final_results[question_idx]) + '\n')
    
    print(f"\n{'='*60}")
    print(f"Results saved to: {output_path}")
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
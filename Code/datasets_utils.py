import pandas as pd
import re
import json


# All datasets should be in the format of a CSV file with columns: question, student_answer, ref_answer, golden_answer

def load_dataset(dataset_name):
    data = re.sub(r"_(SEP|DCI)$", "", dataset_name)
    try:
        questions_data = pd.read_csv(f'../Data/{dataset_name}/{data}_dataset.csv')
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset file for {data} not found. Please ensure the dataset is placed in the correct directory.")
    except Exception as e:
        raise Exception(f"An error occurred while loading the dataset: {e}")
    

    if dataset_name == 'ASAG':
        formated_data = questions_data[['question', 'student_answer', 'ref_answer', 'grades_round']].copy()
        formated_data.rename(columns={'grades_round': 'golden_answer'}, inplace=True)
        return formated_data
    
    if dataset_name == 'AES':
        formated_data = questions_data[['full_text']].copy()
        formated_data['ref_answer'] = 'No reference answer available for essays'  
        formated_data['question'] = 'Write an essay on the given topic.' 
        formated_data['golden_answer'] = questions_data['score'] 
        formated_data.rename(columns={'full_text': 'student_answer'}, inplace=True)
        return formated_data
    


    if dataset_name == "3DLP_T2_DCI" or dataset_name == "3DLP_T2_SEP":
        with open(f"../Data/{dataset_name}/3DLP_question_1226.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        t2_question = data["T2"]["question"]
        print(f"Loaded question for T2: {t2_question}")
        formated_data = questions_data[['student_answer', 'DCI', 'SEP']].copy()
        formated_data['ref_answer'] = 'No reference answer available'
        formated_data['question'] = t2_question
        if dataset_name == "3DLP_T2_DCI":
            formated_data['golden_answer'] = questions_data['DCI']
        else:
            formated_data['golden_answer'] = questions_data['SEP']
        return formated_data

    if dataset_name == "EIR":
        formated_data = questions_data[['Question', 'Answer', 'Score']].copy()
        formated_data.rename(columns={'Question': 'question', 'Answer': 'student_answer', 'Score': 'golden_answer'}, inplace=True)
        formated_data['ref_answer'] = 'No reference answer available' 
        return formated_data


if __name__ == "__main__":
    print(load_dataset("ASAG"))
    print(load_dataset("AES"))
    print(load_dataset("3DLP_T2_DCI"))
    print(load_dataset("3DLP_T2_SEP"))
    print(load_dataset("EIR"))


def create_low_level_batch(dataset):
    valid_scores = list(int(s) for s in VALID_SCORES[dataset].split(","))
    low_score_bound = (max(valid_scores) - min(valid_scores)) / 3 + min(valid_scores)
    questions_data = load_dataset(dataset)
    low_score_batch = []
    for i in range(len(questions_data) - 1, 90, -1):
        golden_answer = questions_data.loc[i, 'golden_answer']
        if golden_answer <= low_score_bound:
            low_score_batch.append({
                "question": questions_data.loc[i, 'question'],
                "student_answer": questions_data.loc[i, 'student_answer'],
                "ref_answer": questions_data.loc[i, 'ref_answer'],
            })
  
    print(f'COLLECTED {len(low_score_batch)} low-score questions, {len(mid_score_batch)} mid-score questions, {len(high_score_batch)} high-score questions')
    return low_score_batch

def create_an_ultimate_dataset_mix(index = 0):
    asag_data = create_low_level_batch("ASAG")
    aes_data = create_low_level_batch("AES")
    eir_data = create_low_level_batch("EIR")
    dlp_dci_data = create_low_level_batch("3DLP_T2_DCI")
    dlp_sep_data = create_low_level_batch("3DLP_T2_SEP")
    dlp_mix_data = []
    for i in range(min(len(dlp_dci_data), len(dlp_sep_data))):
        dlp_mix_data.append({
            "question": dlp_dci_data[i]['question'],
            "student_answer": dlp_dci_data[i]['student_answer'],
            "ref_answer": dlp_dci_data[i]['ref_answer'],
        })
        dlp_mix_data.append({
            "question": dlp_sep_data[i]['question'],
            "student_answer": dlp_sep_data[i]['student_answer'],
            "ref_answer": dlp_sep_data[i]['ref_answer'],
        })
    return asag_data[index] + aes_data[index] + eir_data[index] + dlp_mix_data[index]

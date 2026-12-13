from llmtuner import ChatModel
import json
from tqdm import tqdm
import re
import os
from llmtuner.tuner.core import get_infer_args
import llmtuner
import math
import torch
from transformers import LogitsProcessor, LogitsProcessorList


class DtypeRestoreProcessor(LogitsProcessor):
    def __init__(self, target_dtype):
        self.target_dtype = target_dtype

    def __call__(self, input_ids, scores):
        return scores.to(self.target_dtype)

# Runs two-stage beam inference over source-node and LF-construction prompts.
def main():
    model_args, data_args, _, _ = get_infer_args()

    if not model_args.checkpoint_dir or len(model_args.checkpoint_dir) != 1:
        raise ValueError("Pass exactly one --checkpoint_dir ending in checkpoint-<step>.")
    checkpoint = os.path.normpath(model_args.checkpoint_dir[0])
    match = re.fullmatch(r'checkpoint-(\d+)', os.path.basename(checkpoint))
    if match is None:
        raise ValueError("--checkpoint_dir must end in checkpoint-<step>.")
    output_dir = os.path.join(os.path.dirname(checkpoint),
                              f'SourceNodes_{match.group(1)}_evaluation_beam')
    prediction_file = os.path.join(output_dir, 'pipeline_predictions_KxK.jsonl')
    if os.path.exists(prediction_file):
        raise FileExistsError(f'Refusing to overwrite existing predictions: {prediction_file}')

    chat_model = ChatModel()

    hf_model = chat_model.model
    model_dtype = next(hf_model.parameters()).dtype
    original_generate = hf_model.generate

    def generate_with_matching_dtype(*args, **kwargs):
        processors = LogitsProcessorList(kwargs.get('logits_processor') or [])
        processors.append(DtypeRestoreProcessor(model_dtype))
        kwargs['logits_processor'] = processors
        return original_generate(*args, **kwargs)

    hf_model.generate = generate_with_matching_dtype

    output_data = []

    test_file_path = os.path.join(data_args.dataset_dir, data_args.dataset, 'test_pipeline_pairs.json')

    if not os.path.exists(test_file_path):
        print(f"Error: test file not found. Path: {test_file_path}")
        print("Please ensure --dataset_dir and --dataset point to a directory containing 'test_pipeline_pairs.json'.")
        return

    print(f"Loading pipeline test data from {test_file_path}...")

    with open(test_file_path, 'r', encoding='utf-8') as f:
        json_data = json.load(f)

        total_lines = 0
        matched_lines = 0
        will_matched_lines = 0

        for data in tqdm(json_data, desc="正在执行“端到端”评估"):
            total_lines += 1

            task1_instruction = data["task1_generation"]["instruction"]
            task1_input = data["task1_generation"]["input"]
            query_t1 = task1_instruction + task1_input

            try:

                source_set_beams = chat_model.chat_beam(query_t1)
            except Exception as e:
                print(f"Task 1 generation failed (line {total_lines}): {e}")
                source_set_beams = [("GENERATION_ERROR", -math.inf)]

            task2_instruction = data["task2_assembly"]["instruction"]

            all_final_candidates_scores = {}

            for (gen_source_set, source_score) in source_set_beams:

                task2_input_str = f"{task1_input}\nSource Nodes: {{ {gen_source_set} }}"
                query_t2 = task2_instruction + task2_input_str

                try:
                    final_lf_beams = chat_model.chat_beam(query_t2)

                    for (final_lf_str, final_lf_score) in final_lf_beams:

                        total_pipeline_score = source_score + final_lf_score

                        if final_lf_str not in all_final_candidates_scores or total_pipeline_score > all_final_candidates_scores[final_lf_str]:
                            all_final_candidates_scores[final_lf_str] = total_pipeline_score

                except Exception as e:
                    print(f"Task 2 failed while processing source-node sets: {e}")
                    if "GENERATION_ERROR" not in all_final_candidates_scores:
                        all_final_candidates_scores["GENERATION_ERROR"] = -math.inf

            label = data["task2_assembly"]["output"]

            if not all_final_candidates_scores:
                sorted_final_lfs_with_scores = [("EMPTY", -math.inf)]
            else:

                sorted_final_lfs_with_scores = sorted(all_final_candidates_scores.items(), key=lambda item: item[1], reverse=True)

            output_data.append({
                "question": data["question"],
                "golden_source_set": data["task1_generation"]["output"],
                "generated_top1_source_set": source_set_beams,
                "golden_lf": label,

                "predicted_lfs_sorted_by_score": sorted_final_lfs_with_scores
            })

            if label in all_final_candidates_scores:
                matched_lines += 1

            label_skeleton = re.sub(r'\[.*?\]', '', label)

            generated_skeletons = {re.sub(r'\[.*?\]', '', lf) for lf in all_final_candidates_scores.keys()}
            if label_skeleton in generated_skeletons:
                will_matched_lines += 1

    print(f"Total lines evaluated: {total_lines}")
    print(f"Exact Matched lines (Match @ K*K): {matched_lines}")
    print(f"Skeleton Matched lines (SK @ K*K): {will_matched_lines}")

    percentage = (matched_lines / total_lines) * 100 if total_lines else 0
    print(f"Percentage of Match EM @ K*K: {percentage:.2f}%")

    will_percentage = (will_matched_lines / total_lines) * 100 if total_lines else 0
    print(f"Percentage of Match SK @ K*K: {will_percentage:.2f}%")

    os.makedirs(output_dir, exist_ok=True)
    print(f"\nSaving detailed sorted pipeline predictions to: {prediction_file}")
    with open(prediction_file, 'x', encoding='utf-8') as f:
        for item in output_data:
            json_string = json.dumps(item, ensure_ascii=False)
            f.write(json_string + '\n')

if __name__ == "__main__":
    main()

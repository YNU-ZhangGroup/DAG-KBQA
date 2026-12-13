import os
import json
import random
import argparse
from tqdm import tqdm

# Loads an instruction-data JSON file with basic error reporting.
def load_json_file(file_path):
    print(f"Loading: {file_path}")
    if not os.path.exists(file_path):
        print(f"Error: file not found: {file_path}")
        return None
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except json.JSONDecodeError:
        print(f"Error: failed to parse JSON file: {file_path}")
        return None

# Writes generated instruction data to disk as JSON.
def save_json_file(data, file_path):
    print(f"Saving to: {file_path}")
    try:

        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
    except IOError as e:
        print(f"Error: failed to write file: {file_path} \n{e}")

# Merges and shuffles Task 1 and Task 2 training examples.
def process_training_set(base_path, output_filename, seed):
    print("\n" + "="*50)
    print("     Start processing the training set...")
    print("="*50)

    task1_train_file = os.path.join(base_path, "examples_task1_source.json")
    task2_train_file = os.path.join(base_path, "examples_task2_assembly.json")
    output_train_file = os.path.join(base_path, output_filename)

    data_t1_train = load_json_file(task1_train_file)
    data_t2_train = load_json_file(task2_train_file)

    if data_t1_train is None or data_t2_train is None:
        print("Error: missing one or more training files; skipping training-set processing.")
        return

    print(f" -> Task 1 training samples: {len(data_t1_train)}")
    print(f" -> Task 2 training samples: {len(data_t2_train)}")

    merged_train = data_t1_train + data_t2_train
    print(f" -> Total samples after merging: {len(merged_train)}")

    print(f" -> Shuffling with seed {seed}...")
    random.seed(seed)
    random.shuffle(merged_train)

    save_json_file(merged_train, output_train_file)
    print(f"Successfully created mixed training set: {output_train_file}")

# Pairs Task 1 and Task 2 test examples for pipeline inference.
def process_test_set(base_path, output_filename):
    print("\n" + "="*50)
    print("     Start processing the test set...")
    print("="*50)

    task1_test_file = os.path.join(base_path, "examples_task1_source.json")
    task2_test_file = os.path.join(base_path, "examples_task2_assembly.json")
    output_test_file = os.path.join(base_path, output_filename)

    data_t1_test = load_json_file(task1_test_file)
    data_t2_test = load_json_file(task2_test_file)

    if data_t1_test is None or data_t2_test is None:
        print("Error: missing one or more test files; skipping test-set processing.")
        return

    print(f" -> Task 1 test samples: {len(data_t1_test)}")
    print(f" -> Task 2 test samples: {len(data_t2_test)}")

    if len(data_t1_test) != len(data_t2_test):
        print(f"Warning: test file lengths do not match! T1: {len(data_t1_test)}, T2: {len(data_t2_test)}")
        print(" -> Pairing by the shortest length.")

    merged_test_pairs = []

    total_pairs = min(len(data_t1_test), len(data_t2_test))
    for t1_sample, t2_sample in tqdm(zip(data_t1_test, data_t2_test), total=total_pairs, desc="正在配对测试样本"):

        try:
            question = t1_sample["input"].split("Question: { ")[1].split(" }")[0]
        except Exception:
            question = "Unknown (解析问题失败)"

        pair = {
            "question": question,
            "task1_generation": t1_sample,
            "task2_assembly": t2_sample
        }
        merged_test_pairs.append(pair)

    save_json_file(merged_test_pairs, output_test_file)
    print(f"Successfully created paired test set: {output_test_file}")
    print(f" -> Total pairs created: {len(merged_test_pairs)}")

# Builds mixed training data and paired test data for one dataset.
def main():
    parser = argparse.ArgumentParser(description="Merge and process the datasets for Task 1 and Task 2.")
    parser.add_argument('--dataset_name', default="WebQSP", type=str, help="Dataset Name (WebQSP, CWQ)")
    parser.add_argument('--base_dir', default="LLMs/data", type=str, help="Data root directory")
    parser.add_argument('--seed', default=666, type=int, help="Random seed used to shuffle the training set.")

    args = parser.parse_args()

    train_path = f"{args.dataset_name}_Freebase_NQ_train"
    test_path = f"{args.dataset_name}_Freebase_NQ_test"

    full_train_path = os.path.join(args.base_dir, train_path)
    full_test_path = os.path.join(args.base_dir, test_path)

    process_training_set(full_train_path, "train_multitask_mixed.json", args.seed)

    process_test_set(full_test_path, "test_pipeline_pairs.json")

if __name__ == "__main__":
    main()


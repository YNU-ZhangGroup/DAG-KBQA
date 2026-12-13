import os
import json
import argparse
from components.utils import load_json
from tqdm import tqdm

import sys
try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    lf2dag_dir = os.path.join(script_dir, "LF2DAG")
    if lf2dag_dir not in sys.path:
        sys.path.append(lf2dag_dir)

    from parse_LF2DAG_for_task1 import LFSourceExtractor

except ImportError:
    print(f"Error: failed to import LFSourceExtractor from {lf2dag_dir}.")
    print("Please ensure 'parse_LF2DAG_for_task1.py' exists in 'LF2DAG' and defines 'LFSourceExtractor'.")
    sys.exit(1)

# Loads merged LF-generation data for the requested split.
def load_data(split, args):
    data_file_name = 'data/{}/generation/merged/{}_{}.json'.format(args.dataset_type,args.dataset_type,split)
    print('Loading data from:',data_file_name)
    data_dict = load_json(data_file_name)
    return data_dict

# Parses the dataset name for LF-assembly task construction.
def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_type', default="WebQSP", type=str, help="CWQ | WebQSP")
    args = parser.parse_args()
    return args

# Creates Task 2 examples conditioned on extracted source nodes.
def prepare_dataloader(args,split):
    assert split in ['train','test','dev','train_sample','dev_sample','test_sample']

    data = load_data(split, args)
    print(f'Origin {split} dataset len: {len(data)}')
    assert type(data)==list

    converter = LFSourceExtractor()

    if 'train' in split or 'dev' in split:

        examples = []
        for x in data:
            if x['sexpr'].lower()!="null":
                examples.append(x)
    else:
        examples = [x for x in data]
    print(f'Real {split} dataset len: {len(examples)}')

    json_data=[]

    instruction = 'You are a KBQA expert specializing in semantic parsing with DAGs. Given the "Question" and its corresponding "Source Nodes", use the question context to infer the necessary logical structure, and progressively build upon and combine these "Source Nodes" to generate the final, complete Logical Form.\n'

    for i, item in tqdm(enumerate(examples), desc=f"Processing {split} split"):
        question=item['question']

        task2_output_lf = item['normed_sexpr']

        if not task2_output_lf or task2_output_lf.lower() == "null":

            leaf_set_for_input = "null"
        else:

            try:
                leaf_set_for_input = converter.convert(task2_output_lf)
            except Exception as e:

                print("\n" + "="*50)
                print(f"Source node extraction failed at item {i+1}; cannot create task-two input.")
                print(f"Error type: {type(e).__name__}")
                print(f"Error message: {e}")
                print(f"Question: {question}")
                print(f"LF (normed_sexpr): {task2_output_lf}")
                print("="*50 + "\n")
                continue

        input_str = f"Question: {{ {question} }}\nSource Nodes: {{ {leaf_set_for_input} }}"

        output_string = "null" if task2_output_lf.lower() == "null" else task2_output_lf

        json_data.append({"instruction":instruction,"input":input_str,"output":output_string,"history":[]})

    output_filename = 'examples_task2_assembly.json'
    output_dir = 'LLMs/data/{}_Freebase_NQ_{}/{}'.format(args.dataset_type, split, output_filename)

    if not os.path.exists(os.path.dirname(output_dir)):
        os.makedirs(os.path.dirname(output_dir), exist_ok=True)

    print(f"\nWriting converted data to: {output_dir}")
    with open(output_dir, "w", encoding="utf-8") as file:
        json.dump(json_data, file, indent=4, ensure_ascii=False)
    print(f"Successfully finished processing {split} split.")

if __name__=='__main__':

    args = _parse_args()
    print(args)
    prepare_dataloader(args,'train')
    prepare_dataloader(args, 'test')
    print('Finished')

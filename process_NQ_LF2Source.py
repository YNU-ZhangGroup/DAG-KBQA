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

# Parses the dataset name for source-node task construction.
def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_type', default="WebQSP", type=str, help="CWQ | WebQSP")
    args = parser.parse_args()
    return args

# Creates Task 1 examples for DAG source-node identification.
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

    instruction = 'You are a KBQA expert specializing in semantic parsing with Directed Acyclic Graphs (DAGs). Given a question, extract the set of all "Source Nodes" from the question.\n'

    for i, item in tqdm(enumerate(examples), desc=f"Processing {split} split"):
        question=item['question']
        input_str = 'Question: { '+question+' }'

        lf_string = item['normed_sexpr']

        if not lf_string or lf_string.lower() == "null":

            output_string = "null"
        else:

            try:

                output_string = converter.convert(lf_string)
            except Exception as e:

                print("\n" + "="*50)
                print(f"Conversion failed at item {i+1}; output has been set to 'null'.")
                print(f"Error type: {type(e).__name__}")
                print(f"Error message: {e}")
                print(f"Question: {question}")
                print(f"LF (normed_sexpr): {lf_string}")
                print("="*50 + "\n")
                output_string = "null"

        json_data.append({"instruction":instruction,"input":input_str,"output":output_string,"history":[]})

    output_filename = 'examples_task1_source.json'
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

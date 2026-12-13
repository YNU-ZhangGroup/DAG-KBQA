import os
import argparse
import json


def dump_json(data, path, indent=4):
    with open(path, 'w', encoding='utf8') as stream:
        json.dump(data, stream, indent=indent, ensure_ascii=False)


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def extract_predictions(record):
    if 'predicted_lfs_sorted_by_score' in record:
        candidates = record['predicted_lfs_sorted_by_score']
        label = record['golden_lf']
    else:
        candidates = record['predict']
        label = record['label']
    predictions = [item if isinstance(item, str) else item[0] for item in candidates]
    if not isinstance(label, str) or any(not isinstance(item, str) for item in predictions):
        raise TypeError('Gold LF and prediction candidates must be strings.')
    return predictions, label

# Loads pipeline JSONL predictions for post-processing.
def prepare_dataloader(args):
    print('Loading data from:',args.data_file_name)
    with open(args.data_file_name, 'r', encoding='utf-8') as f:

        data = [json.loads(line) for line in f]
    print(f'Dataset len: {len(data)}')
    return data

# Parses the prediction file path for generator post-processing.
def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_file_name', required=True)

    args = parser.parse_args()
    return args

# Converts sorted pipeline LF candidates into top-k prediction records.
def run_prediction(args,dataloader,output_dir,output_predictions=True):
    print()
    print('Start predicting ')

    ex_cnt = 0
    contains_ex_cnt = 0
    output_list = []
    real_total = 0
    for i,pred in enumerate(dataloader):
        predictions, gen_label = extract_predictions(pred)

        output_list.append({
            'predictions':predictions,
            'gen_label':gen_label,
        })

        if predictions and predictions[0].lower()==gen_label.lower():
            ex_cnt+=1

        if any([x.lower()==gen_label.lower() for x in predictions]):
            contains_ex_cnt+=1

        if gen_label.lower()!='null':
            real_total+=1

    print(f"""total:{len(output_list)},
                    ex_cnt:{ex_cnt},
                    ex_rate:{safe_ratio(ex_cnt, len(output_list))},
                    real_ex_rate:{safe_ratio(ex_cnt, real_total)},
                    contains_ex_cnt:{contains_ex_cnt},
                    contains_ex_rate:{safe_ratio(contains_ex_cnt, len(output_list))}
                    real_contains_ex_rate:{safe_ratio(contains_ex_cnt, real_total)}
                    """)

    if output_predictions:
        file_path = os.path.join(output_dir,f'beam_test_top_k_predictions.json')

        gen_statistics_file_path = os.path.join(output_dir,f'beam_test_gen_statistics.json')
        gen_statistics = {
            'total':len(output_list),
            'exmatch_num': ex_cnt,
            'exmatch_rate': safe_ratio(ex_cnt, len(output_list)),
            'real_exmatch_rate':safe_ratio(ex_cnt, real_total),
            'contains_ex_num':contains_ex_cnt,
            'contains_ex_rate':safe_ratio(contains_ex_cnt, len(output_list)),
            'real_contains_ex_rate':safe_ratio(contains_ex_cnt, real_total)
        }
        dump_json(output_list, file_path, indent=4)
        dump_json(gen_statistics, gen_statistics_file_path,indent=4)

if __name__=='__main__':

    args = _parse_args()
    print(args)

    test_dataloader = prepare_dataloader(args)
    run_prediction(args,test_dataloader,output_dir=os.path.dirname(args.data_file_name),output_predictions=True)

    print('Prediction Finished')

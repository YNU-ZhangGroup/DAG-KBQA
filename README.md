# DAG-KBQA

Official code for **DAG-KBQA: Generating and Retrieving Logical Forms for Knowledge Base Question Answering via Directed Acyclic Graph Topology**. Accepted at **AAAI 2027**.

Xiaopeng Li, Kunpeng Du, Jishu Wang, Yuhang Zheng, Shaoheng Xie, and Xuan Zhang.

The paper has been submitted to arXiv and is awaiting moderation. The appendix is available below.

**[Appendix](Appendix/appendix.pdf)**

## Overview

DAG-KBQA uses logical-form (LF) topology in two stages:

1. **DAG-Guided LF Generation** jointly learns source node identification and LF structure construction. Cascade beam search ranks candidate LFs using the combined scores of both stages.
2. **DAG-Guided LF Retrieval** grounds entities and relations against Freebase. Its Topological Relation Retrieval follows LF execution dependencies and grounds relations using local one-hop neighborhoods.

![Overview of DAG-KBQA](figures/framework.png)

## Repository structure

```text
DAG-KBQA/
├── Appendix/
│   └── appendix.pdf
├── data/
│   └── data.zip
├── figures/
│   └── framework.png
├── LLMs/
│   ├── LLaMA/
│   │   └── src/
│   │       ├── train_bash.py
│   │       └── beam_output_eva_sourceNodes_pipeline.py
│   └── data/
│       └── dataset_info.json
├── LF2DAG/
├── entity_retrieval/
├── executor/
├── generation/
├── ontology/
├── parse_sparql_webqsp.py
├── parse_sparql_cwq.py
├── data_process.py
├── process_NQ_LF2Source.py
├── process_NQ_Source2LF.py
├── process_NQ_merge_source_LF.py
├── run_generator_final.py
└── eval_final_dag.py
```

## Environment

Python 3.8.

```bash
pip install -r requirements.txt
pip install simcse==0.4 \
  --no-deps
python -m nltk.downloader punkt punkt_tab
```

## Freebase Setup

Follow [Freebase Virtuoso Setup](https://github.com/dki-lab/Freebase-Setup) to set up the Freebase database and Virtuoso service, then configure the endpoints and ODBC driver:

```bash
export FREEBASE_SPARQL_URL=http://localhost:8890/sparql
export FREEBASE_ODBC_PORT=13001
export FREEBASE_ODBC_DRIVER=/absolute/path/to/virtodbc.so
```

## Entity retrieval resources

Following [ChatKBQA](https://github.com/LHRLAB/ChatKBQA), download the processed FACC1 mentions and Freebase aliases from [OneDrive](https://1drv.ms/u/s!AuJiG47gLqTznjl7VbnOESK6qPW2?e=HDy2Ye) or [Baidu Netdisk](https://pan.baidu.com/s/1qbKP2DV1lo9jlYoBxpyTHA?pwd=qzb7), and place them under:

```text
data/
└── common_data/
    └── facc1/
        ├── entity_list_file_freebase_complete_all_mention
        └── surface_map_file_freebase_complete_all_mention
```

For relation retrieval, we use [princeton-nlp/unsup-simcse-roberta-large](https://huggingface.co/princeton-nlp/unsup-simcse-roberta-large) from Hugging Face.

## Prepare data

Extract the raw datasets:

```bash
unzip data/data.zip -d data
```

### WebQSP

```bash
python parse_sparql_webqsp.py

python data_process.py \
  --action merge_all \
  --dataset WebQSP \
  --split train

python data_process.py \
  --action merge_all \
  --dataset WebQSP \
  --split test

python data_process.py \
  --action get_type_label_map \
  --dataset WebQSP \
  --split train

python process_NQ_LF2Source.py \
  --dataset_type WebQSP

python process_NQ_Source2LF.py \
  --dataset_type WebQSP

python process_NQ_merge_source_LF.py \
  --dataset_name WebQSP
```

### CWQ

```bash
python parse_sparql_cwq.py

python data_process.py \
  --action merge_all \
  --dataset CWQ \
  --split train

python data_process.py \
  --action merge_all \
  --dataset CWQ \
  --split test

python data_process.py \
  --action get_type_label_map \
  --dataset CWQ \
  --split train

python process_NQ_LF2Source.py \
  --dataset_type CWQ

python process_NQ_Source2LF.py \
  --dataset_type CWQ

python process_NQ_merge_source_LF.py \
  --dataset_name CWQ
```

## Fine-tune

### WebQSP / Llama-2-7B

```bash
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 nohup python -u LLMs/LLaMA/src/train_bash.py \
  --stage sft \
  --model_name_or_path ../LLMs/Llama-2-7b-hf \
  --do_train \
  --dataset_dir LLMs/data \
  --dataset WebQSP_Freebase_NQ_train_DAG_SourceNodes \
  --template llama2 \
  --finetuning_type lora \
  --lora_target all \
  --output_dir Reading/LLaMA2-7b/WebQSP_DAG_SourceNodes_epoch35/checkpoint \
  --per_device_train_batch_size 4 \
  --gradient_accumulation_steps 4 \
  --lr_scheduler_type cosine \
  --logging_steps 10 \
  --save_steps 1000 \
  --learning_rate 5e-5 \
  --num_train_epochs 35 \
  --plot_loss \
  --fp16 \
  > logs/webqsp_train.log 2>&1 &

tail -f logs/webqsp_train.log
```

### CWQ / Llama-2-13B

```bash
mkdir -p logs
CUDA_VISIBLE_DEVICES=1 nohup python -u LLMs/LLaMA/src/train_bash.py \
  --stage sft \
  --model_name_or_path ../LLMs/Llama-2-13b-hf \
  --do_train \
  --dataset_dir LLMs/data \
  --dataset CWQ_Freebase_NQ_train_DAG_SourceNodes \
  --template llama2 \
  --finetuning_type lora \
  --lora_target all \
  --output_dir Reading/LLaMA2-13b/CWQ_DAG_SourceNodes_epoch8/checkpoint \
  --per_device_train_batch_size 4 \
  --gradient_accumulation_steps 4 \
  --lr_scheduler_type cosine \
  --logging_steps 10 \
  --save_steps 1000 \
  --learning_rate 5e-5 \
  --num_train_epochs 8 \
  --plot_loss \
  --fp16 \
  > logs/cwq_train.log 2>&1 &

tail -f logs/cwq_train.log
```

## Generate logical forms

### WebQSP

```bash
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 nohup python -u LLMs/LLaMA/src/beam_output_eva_sourceNodes_pipeline.py \
  --model_name_or_path ../LLMs/Llama-2-7b-hf \
  --dataset_dir LLMs/data \
  --dataset WebQSP_Freebase_NQ_test \
  --template llama2 \
  --finetuning_type lora \
  --checkpoint_dir Reading/LLaMA2-7b/WebQSP_DAG_SourceNodes_epoch35/checkpoint/checkpoint-12000 \
  --num_beams 8 \
  > logs/webqsp_generate.log 2>&1 &

tail -f logs/webqsp_generate.log
```

### CWQ

```bash
mkdir -p logs
CUDA_VISIBLE_DEVICES=1 nohup python -u LLMs/LLaMA/src/beam_output_eva_sourceNodes_pipeline.py \
  --model_name_or_path ../LLMs/Llama-2-13b-hf \
  --dataset_dir LLMs/data \
  --dataset CWQ_Freebase_NQ_test \
  --template llama2 \
  --finetuning_type lora \
  --checkpoint_dir Reading/LLaMA2-13b/CWQ_DAG_SourceNodes_epoch8/checkpoint/checkpoint-25000 \
  --num_beams 8 \
  > logs/cwq_generate.log 2>&1 &

tail -f logs/cwq_generate.log
```

## Convert LF predictions

### WebQSP

```bash
python run_generator_final.py \
  --data_file_name Reading/LLaMA2-7b/WebQSP_DAG_SourceNodes_epoch35/checkpoint/SourceNodes_12000_evaluation_beam/pipeline_predictions_KxK.jsonl
```

### CWQ

```bash
python run_generator_final.py \
  --data_file_name Reading/LLaMA2-13b/CWQ_DAG_SourceNodes_epoch8/checkpoint/SourceNodes_25000_evaluation_beam/pipeline_predictions_KxK.jsonl
```

## Retrieval and evaluation

### WebQSP

```bash
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 nohup python -u eval_final_dag.py \
  --dataset WebQSP \
  --split test \
  --pred_file Reading/LLaMA2-7b/WebQSP_DAG_SourceNodes_epoch35/checkpoint/SourceNodes_12000_evaluation_beam/beam_test_top_k_predictions.json \
  --golden_ent \
  > logs/webqsp_eval.log 2>&1 &

tail -f logs/webqsp_eval.log
```

### CWQ

```bash
mkdir -p logs
CUDA_VISIBLE_DEVICES=1 nohup python -u eval_final_dag.py \
  --dataset CWQ \
  --split test \
  --pred_file Reading/LLaMA2-13b/CWQ_DAG_SourceNodes_epoch8/checkpoint/SourceNodes_25000_evaluation_beam/beam_test_top_k_predictions.json \
  --golden_ent \
  > logs/cwq_eval.log 2>&1 &

tail -f logs/cwq_eval.log
```

## Citation

The citation will be added once the proceedings or arXiv entry is available.

## Acknowledgements

This repository was developed with reference to [ChatKBQA](https://github.com/LHRLAB/ChatKBQA) and [AMAR](https://github.com/Applied-Machine-Learning-Lab/AMAR). We thank their authors for their excellent work and open-source contributions.

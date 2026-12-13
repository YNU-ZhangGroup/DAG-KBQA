# DAG-KBQA

Official code for **DAG-KBQA: Generating and Retrieving Logical Forms for Knowledge Base Question Answering via Directed Acyclic Graph Topology**. Accepted at **AAAI 2027**.

Xiaopeng Li, Kunpeng Du, Jishu Wang, Yuhang Zheng, Shaoheng Xie, and Xuan Zhang.

**[Appendix (PDF)](docs/appendix.pdf)** | **[Code](https://github.com/YNU-ZhangGroup/DAG-KBQA)**

## Overview

DAG-KBQA uses logical-form (LF) topology in two stages:

1. **DAG-Guided LF Generation** jointly learns source node identification and LF structure construction. Cascade beam search ranks candidate LFs using the combined scores of both stages.
2. **DAG-Guided LF Retrieval** grounds entities and relations against Freebase. Its Topological Relation Retrieval follows LF execution dependencies and grounds relations using local one-hop neighborhoods.

This repository contains the WebQSP/CWQ submission code, bundled datasets, and the appendix. Release fixes connect the preprocessing, generation, and evaluation interfaces; see [release notes](docs/release_notes.md). Model weights, Freebase databases, and FACC1 indexes are external resources.

## Repository structure

```text
DAG-KBQA/
├── docs/appendix.pdf                    # Paper appendix
├── data/data.zip                        # Raw WebQSP/CWQ data
├── LLMs/data/data_for_training_and_testing.zip
├── LLMs/data/dataset_info.json          # Instruction dataset registry
├── LLMs/LLaMA/src/train_bash.py         # LoRA training
├── LLMs/LLaMA/src/beam_output_eva_sourceNodes_pipeline.py
├── LF2DAG/                             # Source node extraction
├── executor/                           # LF-to-SPARQL and Freebase execution
├── entity_retrieval/                    # Entity surface index
├── generation/                         # Answer evaluation
├── ontology/                           # Freebase relation/type metadata
├── scripts/prepare_data.py
├── parse_sparql_webqsp.py
├── parse_sparql_cwq.py
├── data_process.py
├── process_NQ_LF2Source.py
├── process_NQ_Source2LF.py
├── process_NQ_merge_source_LF.py
├── run_generator_final.py
└── eval_final_dag.py
```

Run all commands below from the repository root on Linux. Select an available GPU using `CUDA_VISIBLE_DEVICES`.

## 1. Environment

Use a separate Python **3.8** environment. The generator uses the bundled `llmtuner` implementation; installing a current `llamafactory` package is not required.

```bash
git clone https://github.com/YNU-ZhangGroup/DAG-KBQA.git
cd DAG-KBQA
conda create -n dagkbqa python=3.8
conda activate dagkbqa
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install --no-deps simcse==0.4
python -m nltk.downloader punkt punkt_tab
```

Install SimCSE separately to retain its embedding interface without allowing its old NumPy/SciPy bounds to downgrade the scientific packages used here. `requirements-submitted.txt` preserves the submitted snapshot for reference; it includes unrelated packages and inconsistent Torch/torchvision/torchaudio pins, so use the CLI recipe above for a fresh installation. The core versions match the existing GPU environment used for the small-sample release tests (Transformers 4.46.1, PEFT 0.12.0, Accelerate 1.0.1, and TRL 0.9.6). A fresh environment installation has not yet been validated.

The paper uses an NVIDIA A800 with 80 GB memory. Memory requirements depend on model size and batch size. The optional Web UI/API are outside this CLI recipe.

### Freebase

Prepare a Freebase Virtuoso database and Linux Virtuoso ODBC driver using the [Freebase setup instructions](https://github.com/dki-lab/Freebase-Setup). The database and driver are not bundled. Install the system unixODBC runtime if necessary.

Point these variables to **your own** running service and driver:

```bash
export FREEBASE_SPARQL_URL=http://localhost:8890/sparql
export FREEBASE_ODBC_HOST=localhost
export FREEBASE_ODBC_PORT=13001
export FREEBASE_ODBC_DRIVER=/absolute/path/to/virtodbc.so
export FREEBASE_ODBC_USER=dba
export FREEBASE_ODBC_PASSWORD=dba
```

Use the credentials configured for your instance. HTTP and ODBC ports are different endpoints. [.env.example](.env.example) lists the variables; export them in the shell, since the file is not auto-loaded.

### Entity retrieval resources

Download processed entity mentions and aliases from [OneDrive](https://1drv.ms/u/s!AuJiG47gLqTznjl7VbnOESK6qPW2?e=HDy2Ye) or [Baidu Netdisk](https://pan.baidu.com/s/1qbKP2DV1lo9jlYoBxpyTHA?pwd=qzb7), and place them at:

```text
data/common_data/facc1/entity_list_file_freebase_complete_all_mention
data/common_data/facc1/surface_map_file_freebase_complete_all_mention
```

The evaluator creates surface-index caches in this directory on first use. It currently loads these resources even when `--golden_ent` is selected.

### Models

Obtain Llama-2-7B and Llama-2-13B models in Hugging Face format under their original access terms. The examples use local model directories:

```bash
export WEBQSP_MODEL=/absolute/path/to/Llama-2-7b-hf
export CWQ_MODEL=/absolute/path/to/Llama-2-13b-hf
export DAGKBQA_SIMCSE_MODEL=princeton-nlp/unsup-simcse-roberta-large
```

`DAGKBQA_SIMCSE_MODEL` also accepts a local directory. Ensure local model paths exist; otherwise Transformers may interpret a relative path as a model-hub identifier.

## 2. Prepare data

Extract the bundled raw and instruction datasets:

```bash
python scripts/prepare_data.py
```

This creates `data/WebQSP/origin/`, `data/CWQ/origin/`, and four train/test directories under `LLMs/data/`. It normalizes the legacy Task 2 input label to `Source Nodes:` in the extracted instruction data. The original ZIP files are preserved. Re-running accepts identical files and refuses to overwrite different data.

The test sets contain **1,639 WebQSP** and **3,531 CWQ** questions.

### Parse and merge LF annotations

These steps create the merged examples and type-label maps required by evaluation, including when using bundled instruction data. Freebase must be available.

```bash
python parse_sparql_webqsp.py
python data_process.py --action merge_all --dataset WebQSP --split train
python data_process.py --action merge_all --dataset WebQSP --split test
python data_process.py --action get_type_label_map --dataset WebQSP --split train

python parse_sparql_cwq.py
python data_process.py --action merge_all --dataset CWQ --split train
python data_process.py --action merge_all --dataset CWQ --split test
python data_process.py --action get_type_label_map --dataset CWQ --split train
```

### Rebuild instruction data, if needed

Bundled instruction data can be used directly. To recreate it from merged annotations:

```bash
python process_NQ_LF2Source.py --dataset_type WebQSP
python process_NQ_Source2LF.py --dataset_type WebQSP
python process_NQ_merge_source_LF.py --dataset_name WebQSP --seed 666

python process_NQ_LF2Source.py --dataset_type CWQ
python process_NQ_Source2LF.py --dataset_type CWQ
python process_NQ_merge_source_LF.py --dataset_name CWQ --seed 666
```

Outputs for each dataset:

- `examples_task1_source.json`: question to source nodes.
- `examples_task2_assembly.json`: question and source nodes to LF.
- `train_multitask_mixed.json`: shuffled joint training data.
- `test_pipeline_pairs.json`: paired inputs for two-stage inference.

`LLMs/data/dataset_info.json` registers both joint training datasets. Its test entries represent the standalone source-node task. **Pipeline inference reads paired test files directly**, using a test directory name rather than a registry alias.

## 3. Fine-tune

These examples use the paper's selected epoch counts: **35 for WebQSP**, **6 for CWQ**, with learning rate `5e-5`, batch size `4`, gradient accumulation `4`, and LoRA on all supported linear modules. Bundled defaults are rank `8`, alpha `16`, and dropout `0.1`.

### WebQSP / Llama-2-7B

```bash
CUDA_VISIBLE_DEVICES=0 python -u LLMs/LLaMA/src/train_bash.py \
  --stage sft --do_train --model_name_or_path "$WEBQSP_MODEL" \
  --dataset_dir LLMs/data --dataset WebQSP_Freebase_NQ_train_DAG_SourceNodes \
  --template llama2 --finetuning_type lora --lora_target all \
  --output_dir Reading/LLaMA2-7b/WebQSP_DAG_SourceNodes_epoch35/checkpoint \
  --per_device_train_batch_size 4 --gradient_accumulation_steps 4 \
  --lr_scheduler_type cosine --learning_rate 5e-5 \
  --logging_steps 10 --save_steps 1000 --num_train_epochs 35 \
  --plot_loss --fp16
```

### CWQ / Llama-2-13B

```bash
CUDA_VISIBLE_DEVICES=1 python -u LLMs/LLaMA/src/train_bash.py \
  --stage sft --do_train --model_name_or_path "$CWQ_MODEL" \
  --dataset_dir LLMs/data --dataset CWQ_Freebase_NQ_train_DAG_SourceNodes \
  --template llama2 --finetuning_type lora --lora_target all \
  --output_dir Reading/LLaMA2-13b/CWQ_DAG_SourceNodes_epoch6/checkpoint \
  --per_device_train_batch_size 4 --gradient_accumulation_steps 4 \
  --lr_scheduler_type cosine --learning_rate 5e-5 \
  --logging_steps 10 --save_steps 1000 --num_train_epochs 6 \
  --plot_loss --fp16
```

Use a new output directory for each run. These commands omit an explicit training seed, so the Transformers training default applies; optionally add `--seed` for independent runs. Data shuffle seed `666` is separate. The paper reports averages over five runs; one run does not reproduce that aggregation.

## 4. Generate logical forms

Set each variable to an **existing** `checkpoint-<step>` directory. The step numbers shown are examples, not a requirement to select those checkpoints.

```bash
export WEBQSP_CHECKPOINT=Reading/LLaMA2-7b/WebQSP_DAG_SourceNodes_epoch35/checkpoint/checkpoint-12000
export CWQ_CHECKPOINT=Reading/LLaMA2-13b/CWQ_DAG_SourceNodes_epoch6/checkpoint/checkpoint-20000

CUDA_VISIBLE_DEVICES=0 python -u LLMs/LLaMA/src/beam_output_eva_sourceNodes_pipeline.py \
  --model_name_or_path "$WEBQSP_MODEL" \
  --dataset_dir LLMs/data --dataset WebQSP_Freebase_NQ_test \
  --template llama2 --finetuning_type lora \
  --checkpoint_dir "$WEBQSP_CHECKPOINT" --num_beams 8

CUDA_VISIBLE_DEVICES=1 python -u LLMs/LLaMA/src/beam_output_eva_sourceNodes_pipeline.py \
  --model_name_or_path "$CWQ_MODEL" \
  --dataset_dir LLMs/data --dataset CWQ_Freebase_NQ_test \
  --template llama2 --finetuning_type lora \
  --checkpoint_dir "$CWQ_CHECKPOINT" --num_beams 8
```

The generator extracts `<step>` and writes:

```text
<checkpoint-parent>/SourceNodes_<step>_evaluation_beam/pipeline_predictions_KxK.jsonl
```

It refuses to overwrite existing predictions. Generation exact/skeleton match scores measure LFs; answer metrics require retrieval and execution.

## 5. Convert LF predictions

Derive output directories from the checkpoint variables:

```bash
WEBQSP_STEP="${WEBQSP_CHECKPOINT##*/checkpoint-}"
CWQ_STEP="${CWQ_CHECKPOINT##*/checkpoint-}"
export WEBQSP_PRED_DIR="${WEBQSP_CHECKPOINT%/*}/SourceNodes_${WEBQSP_STEP}_evaluation_beam"
export CWQ_PRED_DIR="${CWQ_CHECKPOINT%/*}/SourceNodes_${CWQ_STEP}_evaluation_beam"

python run_generator_final.py --data_file_name "$WEBQSP_PRED_DIR/pipeline_predictions_KxK.jsonl"
python run_generator_final.py --data_file_name "$CWQ_PRED_DIR/pipeline_predictions_KxK.jsonl"
```

Each directory receives `beam_test_top_k_predictions.json` and `beam_test_gen_statistics.json`.

## 6. Retrieval and answer evaluation

The submitted `eval_final_dag.py` supports both datasets. Freebase must remain available.

### Golden entities

```bash
CUDA_VISIBLE_DEVICES=0 python -u eval_final_dag.py \
  --dataset WebQSP --split test \
  --pred_file "$WEBQSP_PRED_DIR/beam_test_top_k_predictions.json" --golden_ent

CUDA_VISIBLE_DEVICES=1 python -u eval_final_dag.py \
  --dataset CWQ --split test \
  --pred_file "$CWQ_PRED_DIR/beam_test_top_k_predictions.json" --golden_ent
```

### Entity and relation retrieval

```bash
CUDA_VISIBLE_DEVICES=0 python -u eval_final_dag.py \
  --dataset WebQSP --split test \
  --pred_file "$WEBQSP_PRED_DIR/beam_test_top_k_predictions.json"

CUDA_VISIBLE_DEVICES=1 python -u eval_final_dag.py \
  --dataset CWQ --split test \
  --pred_file "$CWQ_PRED_DIR/beam_test_top_k_predictions.json"
```

The evaluator uses early stopping under its staged execution/retrieval procedure. This release does not expose `--all_candidate_pool`. Golden-entity runs write under `golden_ent_predict/`; other runs write beside the predictions. Keep separate prediction directories when comparing settings.

For **WebQSP F1**, report `F1 of average recall and average precision`, rather than the separately printed mean of per-question F1. For **CWQ**, use `AVGF` from its evaluator. Both evaluators report answer Accuracy and Hits@1. LF exact match is a separate metric.

For long runs, create `logs/` and append `> logs/<unique-run-name>.log 2>&1`, or use `nohup` with a unique log. Monitor with `tail -f logs/<unique-run-name>.log`.

## Citation

```bibtex
@inproceedings{li2027dagkbqa,
  title     = {DAG-KBQA: Generating and Retrieving Logical Forms for Knowledge Base Question Answering via Directed Acyclic Graph Topology},
  author    = {Li, Xiaopeng and Du, Kunpeng and Wang, Jishu and Zheng, Yuhang and Xie, Shaoheng and Zhang, Xuan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

Proceedings pagination and DOI will be added when available.

## Licensing

Third-party components retain their original licenses; see [third-party notices](THIRD_PARTY_NOTICES.md). Dataset and model access is subject to the respective providers' terms. No additional project license is specified for the authors' original contributions.

## Acknowledgements

We thank [ChatKBQA](https://github.com/LHRLAB/ChatKBQA) and [AMAR](https://github.com/Applied-Machine-Learning-Lab/AMAR) for making their code and resources available.

# Public release notes

This tree is prepared from the paper-review source package. Original file hashes are recorded in `submitted_source_sha256.json`. The supplied source directory is preserved separately.

## Compatibility and packaging changes

- `process_NQ_Source2LF.py`: match the `Source Nodes:` input label used in inference.
- `scripts/prepare_data.py`: safely unpack datasets, normalize only legacy Task 2 input labels, preserve archives, and refuse conflicting overwrites.
- `LLMs/data/dataset_info.json`: register joint training and standalone source-node test datasets; pipeline inference reads paired test files directly.
- `LLMs/LLaMA/src/beam_output_eva_sourceNodes_pipeline.py`: repair the Task 2 newline, derive output directories from checkpoint names, protect existing predictions, and restore logits dtype for group beam search.
- `run_generator_final.py`: accept actual scored pipeline output fields, retain full LF strings, and handle empty predictions/zero denominators.
- `eval_final_dag.py`: handle string/scored candidates without reducing strings to their first character, check prediction counts, honor the selected split, and configure/defer SimCSE model loading.
- `generation/webqsp_evaluate_offcial.py`: return aggregate F1 zero when both average precision and recall are zero.
- `config.py` and `executor/sparql_executor.py`: expose Freebase endpoints, driver, and credentials through environment variables.
- `LLMs/LLaMA/src/llmtuner/__init__.py`: make API/Web UI imports optional for the CLI workflow. This file was modified for release packaging.
- `requirements.txt`: provide a focused CLI recipe with core versions matched to the tested GPU environment; preserve the submitted environment snapshot as `requirements-submitted.txt`.
- Add the author-approved appendix PDF and upstream license notices. No license for the authors' original contributions is assigned at this stage.

The submission's retrieval/search procedure is retained. Later reproduction evaluator variants and all-candidate-pool evaluation are outside this release.

## Validation

See [validation_report.md](validation_report.md) for the completed local checks.
Two-step LoRA training, single-question model inference, small-sample raw-data preprocessing, and live Freebase retrieval/official answer scoring have now been executed in the existing GPU environment. The retrieval tests cover both golden entities and entity retrieval, plus a deliberately damaged relation to exercise DAG correction. Fresh dependency installation and full-dataset Freebase evaluation have not been rerun for this public-release copy. The README does not claim independently reproduced published numbers for the release edits.

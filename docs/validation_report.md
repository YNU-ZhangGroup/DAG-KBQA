# Release validation report

Date: 2026-12-13

## Completed local checks

- Parsed/compiled all 93 Python source files without importing the GPU, model, or Freebase dependencies.
- Verified CRC integrity of both submitted dataset archives.
- Unpacked the raw and instruction datasets with the release preparation script.
- Verified normalized Task 2 prompts and exact pairing of both tasks in pipeline test files.
- Verified every dataset registry entry resolves to an extracted JSON file.
- Exercised LF post-processing using scored pipeline records, legacy records, empty candidate lists, and an empty input file. Full LF strings were preserved and statistics handled zero denominators.
- Verified local Markdown document links resolve.
- Scanned release text for private server addresses/paths, local account identifiers, private keys, and common access-token formats. No matching private values were found. Documented localhost endpoints and default `dba` example credentials are intentional.
- Compared all 102 submitted source-file hashes to the original source directory after preparing the release: the original files were unchanged.
- Verified the released appendix PDF is byte-identical to the author-approved source PDF.

## Instruction data counts

| Dataset | Split | Task 1 | Task 2 | Final mixed/paired file |
|---|---|---:|---:|---:|
| WebQSP | Train | 2,991 | 2,991 | 5,982 |
| WebQSP | Test | 1,639 | 1,639 | 1,639 |
| CWQ | Train | 30,416 | 30,416 | 60,832 |
| CWQ | Test | 3,531 | 3,531 | 3,531 |

The final training file concatenates two tasks; the final test file pairs them by question. Training counts reflect valid LF annotations in the bundled submission data.

## Not rerun for this release

- A clean environment installation.
- Full-dataset LF generation and retrieval/answer evaluation.
- Multi-seed experiments or a fresh reproduction of the paper's result tables.
- External model/data download availability beyond the referenced project documentation.

## Publication status

The package is prepared locally. Public repository creation/push requires an authenticated GitHub connection with appropriate organization access. No additional license is assigned to the authors' original contributions; third-party licenses are retained separately.

## GPU and live preprocessing tests

Small-sample tests ran on the existing Python 3.8.20 / CUDA 12.1 environment using Torch 2.4.1, Transformers 4.46.1, tokenizers 0.20.3, PEFT 0.12.0, Accelerate 1.0.1, and TRL 0.9.6. The CLI requirements now pin these tested core versions. This is not a fresh installation test.

| Check | WebQSP / Llama-2-7B | CWQ / Llama-2-13B |
|---|---|---|
| Two-step LoRA training, four examples | Exit 0; loss 1.1119, 0.8387 | Exit 0; loss 1.8982, 1.2625 |
| Save and reload new checkpoint | Passed | Passed |
| New-checkpoint generation, one question, beam 8 | Exit 0 | Exit 0 |
| Convert new-checkpoint predictions | Exit 0 | Exit 0 |
| Existing trained-checkpoint generation, one question, beam 8 | Exit 0; gold LF present in candidates | Exit 0; gold LF present in candidates |
| Convert trained-checkpoint predictions | Exit 0 | Exit 0 |
| Raw SPARQL parsing, merge, type map, Task 1, Task 2, mixed/paired data | All seven commands exited 0 | All seven commands exited 0 |

The raw-data tests used two train and two test questions for WebQSP, and two train, two dev, and two test questions for CWQ. The CWQ submission parser combines train and dev before building training annotations. The first test fixture omitted the required CWQ dev file; it was corrected and the CWQ test rerun in a new directory without changing the parser.

Freebase ODBC execution returned real query results. The configured HTTP endpoint was not running; the bundled CWQ test annotations already contain gold answers, so its answer evaluator did not need the HTTP fallback.

The two-step checkpoints are for interface validation and do not produce reliable LFs. The meaningful-LF check reused existing trained checkpoints with isolated output directories. These small tests do not establish full-dataset accuracy or reproduce multi-run paper results.

## Live retrieval and official scoring

Both datasets were tested against the running Freebase database with the actual SimCSE model and FACC1 index. Each fixture contains one question and its matching official annotation. All results were written to new test directories. Existing models and experiment outputs were preserved.

| Case | WebQSP | CWQ |
|---|---|---|
| Gold LF, golden entities | Exit 0; correct answer | Exit 0; correct answer |
| Trained-model generated LF, golden entities | Exit 0; correct answer | Exit 0; correct answer |
| Trained-model generated LF, entity retrieval without golden entities | Exit 0; correct answer | Exit 0; correct answer |

The trained-model tests used WebQSP checkpoint 12000 and CWQ checkpoint 25000. They retained the first two candidates from actual generation output (WebQSP had only one candidate). Both answered correctly using their first candidate, with and without golden entities. WebQSP aggregate precision/recall F1, Accuracy, and Hits@1 were 1.0; CWQ AVGF, Accuracy, and Hits@1 were 1.0. These are single-question integration results, not benchmark scores.

A separate negative test replaced one relation with `nonexistent.relation.slot`. Both commands exited 0 and entered DAG correction, including Freebase neighborhood retrieval and SimCSE encoding/ranking. Neither recovered the correct answer: WebQSP selected an executable but incorrect relation; CWQ returned no final answer. This checks branch execution and empty-result scoring; it does not establish relation-recovery accuracy.

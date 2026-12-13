# Third-party notices

No additional project license is assigned to the authors' original contributions.
This does not replace or restrict licenses already granted for third-party code.

## Shared KBQA infrastructure

The submission incorporates preprocessing, entity-retrieval, execution, and evaluation infrastructure derived from [ChatKBQA](https://github.com/LHRLAB/ChatKBQA), copyright (c) 2023 Haoran Luo, under the MIT License. The original notice is reproduced in [third_party/ChatKBQA-LICENSE](third_party/ChatKBQA-LICENSE).

## Bundled LLM fine-tuning framework

`LLMs/LLaMA/src/llmtuner/` originates from LLaMA-Efficient-Tuning / [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory). Its Apache License 2.0 text is included in [third_party/LLaMA-Factory-LICENSE](third_party/LLaMA-Factory-LICENSE). This submission copy contains project-specific beam decoding changes; the public release additionally makes API/Web UI imports optional. Changed files are documented in [release notes](docs/release_notes.md).

## Other resources

- [AMAR](https://github.com/Applied-Machine-Learning-Lab/AMAR) informed the experimental workflow. No separate AMAR model weights are bundled.
- WebQSP and CWQ are third-party datasets; the ZIP files retain their original contents and their providers' terms apply.
- Freebase, FACC1, the Virtuoso driver/database, Llama weights, and SimCSE weights are not distributed here. Obtain them from their providers under the applicable terms.
- The appendix is an author-provided paper supplement; its inclusion does not assign it any third-party software license.

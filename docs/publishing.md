# Publishing this repository

Target: https://github.com/YNU-ZhangGroup/DAG-KBQA

1. Sign in to GitHub with an account permitted to create repositories in `YNU-ZhangGroup`.
2. Create a **public**, empty repository named `DAG-KBQA` under that organization. Do not initialize another README, `.gitignore`, or license; this tree supplies the first two and no additional project license is assigned.
3. Review `README.md`, `docs/appendix.pdf`, and `docs/release_notes.md` locally.
4. From this directory, commit and push the prepared tree:

```bash
git add .
git commit -m "Release DAG-KBQA code and appendix"
git remote add origin https://github.com/YNU-ZhangGroup/DAG-KBQA.git
git push -u origin main
```

Git must have an authenticated GitHub connection with write access to the organization. Use your normal GitHub authentication flow; do not put tokens in the repository, remote URL, or README.

Suggested repository description:

```text
[AAAI 2027] Official code and appendix for DAG-KBQA: topology-aware logical form generation and retrieval for KBQA.
```

Suggested topics: `knowledge-base-question-answering`, `semantic-parsing`, `knowledge-graph`, `large-language-models`, `freebase`, `aaai2027`.

After publishing, confirm that both the repository URL and `docs/appendix.pdf` are accessible while signed out. The paper's existing Code and Appendix link can continue pointing to the repository root.

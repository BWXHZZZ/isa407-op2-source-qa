# ISA 407 Option 2: source-grounded Q&A

This project reads the two supplied Markdown archives locally. It never modifies
the source articles. The corpus, API key, and model cache are not included.

## Setup

Python 3.12 is recommended. Install `requirements.txt` into a virtual environment.
Set `DEEPSEEK_API_KEY` in the process environment for answer generation.
For isolated execution environments, set `ISA407_KEY_FILE` to a local key file
outside the deliverable directory. Delete it after use. Never commit or package it.

## Build and run

```powershell
python -m src.cli ingest --articles "PATH_TO_RAW_ARTICLES" --sdg "PATH_TO_MARKDOWN_SDG" --db data/corpus.db
python -m src.cli search --db data/corpus.db --query "西浦2026年硕士开放日什么时候举行？" --mode lexical
python -m src.cli build-vectors --db data/corpus.db --out data/vectors --unit article
python -m src.cli ask --db data/corpus.db --vectors data/vectors --query "西浦2026年硕士开放日什么时候举行？" --mode hybrid
python -m src.cli evaluate --db data/corpus.db --questions data/test_locked.jsonl --mode hybrid --out results/eval.json
python -m src.cli evaluate-answers --db data/corpus.db --vectors data/vectors --questions data/test_locked.jsonl --mode hybrid --out results/answers.json
python -m src.cli diagnose --db data/corpus.db --out results/corpus_report.json
python -m src.cli probe --db data/corpus.db --vectors data/vectors --sample-size 100 --out results/title_probe.json
python -m src.cli filter-probe --db data/corpus.db --mode lexical --codes SDG4.7 SDG17.17 SDG11.3 --out results/filter_probe.json
python -m src.cli label-missing --db data/corpus.db --articles "PATH_TO_RAW_ARTICLES" --out results/missing_labels.jsonl
python -m src.cli validate-reviews --suggestions results/missing_labels.jsonl --reviews "PATH_TO_HUMAN_REVIEWS" --articles "PATH_TO_RAW_ARTICLES"
python -m src.cli validate-split --dev data/dev.jsonl --test "PATH_TO_NEW_HELD_OUT_TEST"
python -m src.web --db data/corpus.db --vectors data/vectors --port 8074
```

The default dense model is BAAI/bge-small-zh-v1.5 (512-d, Chinese-focused).
Set HF_ENDPOINT=https://hf-mirror.com if huggingface.co is unreachable; the cache
goes to ISA407_MODEL_CACHE. Report English-query performance separately, or pass a
multilingual model to --model. The `ask` command sends the question and retrieved
article excerpts to DeepSeek. A cited answer also triggers a second model call
to screen citation support; this increases API cost and does not replace human
review of factual accuracy or source support.
Set `ISA407_MODEL_CACHE` to share a downloaded model cache across runs.
Check article reuse permission before sharing the corpus or evaluation excerpts.
Use `--limit` during ingestion and vector building for a smoke test. `build-vectors`
embeds at the article level; after retrieval, passage search finds citations within
the selected articles. The model name, truncation, and index coverage are recorded
in `manifest.json`. The default model is optional and should be changed only before
benchmarking. No model is trained.

## Evaluation protocol

`data/questions_template.jsonl` documents the required annotation schema. A human
must write and review reference answers and evidence IDs. Keep a development set
separate from a held-out test set. The script refuses questions without evidence
for answerable cases. Do not report results from example questions as test scores.
Use the same corpus snapshot, question set, model, and generation settings when
comparing modes. Report indexing time and memory separately from query latency.

The project does not reproduce ACORN or DYLAN. Its label filter uses a SQLite
posting table. It is a measured pre-filter comparison, not a graph index.
`data/sdg_targets.json` was obtained from the [UNESCO DataHub SDG framework](https://data.unesco.org/explore/dataset/sdg001/)
on 2026-11-25 and contains all 169 distinct target codes. The new labels from
`label-missing` remain separate pending human review. This command invokes
DeepSeek and can incur charges.

Re-running `ingest` now compares hashes of both source and SDG files and replaces
changed articles, chunks, labels and FTS rows together. The first run against an
older database refreshes rows that have derived files, because their hashes were
not previously stored. Back up the database before that migration. Rebuild the
vector index after ingest changes any articles; the index is not updated in place.
The new labeling pass samples the beginning, middle and end of long articles,
but still cannot read text embedded in images when no OCR file exists. Previously
generated suggestions remain pending review; they are not silently regenerated.
See `data/evaluation_protocol.md` and `data/review_template.jsonl` for the human
review process. The current 30-question file was used for development diagnosis
and must not be reported as an independent held-out test.


## bge-small-zh-v1.5 分支说明（2026-12-03）

本分支把稠密检索模型从 multilingual MiniLM（384 维）换成 BAAI/bge-small-zh-v1.5（512 维），并补充独立 CLI、精确扫描索引与可复现评测。

- 新增 src/vector_index.py：索引构建、语料指纹校验、DenseIndex；
- src/retrieval.py 更新为年份约束 + 同题同文去重版本（DenseIndex/build_vectors 仍从 retrieval 导出，原 cli.py 无需改动）；
- 新增 vector_cli.py：最小检索入口；
- 新增 tools/eval_retrieval.py：article/chunk/window x lexical/dense/hybrid 单变量评测，重复感知口径；
- results/ 内含 18 道可答题的评测报告与逐题明细。

索引规模（bge，512 维）：article 40,770；chunk 225,544；window 288,864。

数据文件（corpus.db 1.36 GB 与三份索引约 3.3 GB）超过 GitHub 单文件限制，不在仓库中。重建方式：

```powershell
python -m vector_cli build --db data/corpus.db --out data/vectors --unit article
python -m vector_cli build --db data/corpus.db --out data/chunk_vectors --unit chunk --backend usearch
python -m vector_cli build --db data/corpus.db --out data/window_vectors --unit window --backend usearch --reuse-chunks data/chunk_vectors
```

评测：

```powershell
python -m tools.eval_retrieval --db data/corpus.db --questions data/test_locked.jsonl --indexes article,chunk,window --ks 5,10,20,100
```

注意：test_locked.jsonl 的 30 题已被开发使用，指标是诊断值，不是留出集分数。
模型缓存：设置环境变量 HF_ENDPOINT=https://hf-mirror.com 后首次构建会自动下载 BAAI/bge-small-zh-v1.5（约 91 MB）；也可把已有缓存放到 data/vectors/model_cache。

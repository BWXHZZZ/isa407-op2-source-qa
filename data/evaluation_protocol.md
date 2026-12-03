# Human review and final evaluation

The 30 questions in `test_locked.jsonl` were used during development. Treat their
existing scores as diagnostic results, not as a held-out final test. No human
review or user study result has been fabricated here.

1. Copy `review_template.jsonl` to a separate review file. For each suggestion,
   inspect the complete source article, including images when the text is sparse.
   Record a reviewer code, date, decision, reason, final tags and exact supporting
   quotes. Empty tags also need an explicit reason. Do not merge suggestions until
   all records pass `validate-reviews` and disagreements are resolved by humans.
2. Create a new test set independently of the development questions. Record the
   corpus snapshot, authors, annotation dates, evidence IDs and reference answers.
   Freeze the set before running retrieval or answer evaluation. Use `validate-split`
   for structural and duplicate-question checks. It cannot prove independence.
3. Run each retrieval mode and answer configuration against the same frozen corpus
   and question set. Record model name, prompt version, top-k, index manifest,
   latency and API usage. Preserve raw outputs. Two reviewers should score answer
   correctness and citation support; resolve disagreements and report the rule.
4. Report retrieval recall/MRR/NDCG separately from action accuracy, answer
   correctness and citation support. Report the number of unanswerable and
   ambiguous questions. Label quality needs its own reviewed sample and agreement
   measure. User questionnaire responses must be collected from real participants.

After any article or SDG file changes, rerun `ingest`, rebuild vectors, and rerun
evaluations. The article index embeds title plus summary or first passage with
BAAI/bge-small-zh-v1.5 (512-d); the optional chunk and window indexes embed title
plus passage and token-bounded windows. None of them is updated automatically by
ingestion. When same-story duplicates are merged during retrieval, report
duplicate-aware recall (an alternate source ID counts as a hit) and state which
convention was used.

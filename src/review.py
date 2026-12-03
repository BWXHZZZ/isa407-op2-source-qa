from __future__ import annotations

import json
from pathlib import Path

from .corpus import plain_text, read_markdown


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def validate_reviews(suggestions: Path, reviews: Path, raw_root: Path,
                     vocabulary: Path) -> dict:
    proposed = {row["article_id"]: row for row in records(suggestions)
                if row.get("status") != "failed"}
    approved_codes = {f"SDG{i}" for i in range(1, 18)}
    approved_codes.update(f"SDG{item['code']}" for item in
                          json.loads(vocabulary.read_text(encoding="utf-8"))["targets"])
    reviewed = records(reviews)
    seen = set()
    errors = []
    for row in reviewed:
        article_id = row.get("article_id")
        if article_id in seen or article_id not in proposed:
            errors.append(f"Unknown or duplicate article_id: {article_id}")
            continue
        seen.add(article_id)
        if not row.get("reviewer") or not row.get("reviewed_at") or not row.get("reason"):
            errors.append(f"{article_id}: reviewer, reviewed_at and reason are required")
        if row.get("decision") not in {"accept", "revise", "reject"}:
            errors.append(f"{article_id}: invalid decision")
        tags = row.get("tags")
        if not isinstance(tags, list) or len(tags) > 3:
            errors.append(f"{article_id}: tags must be a list of at most three")
            continue
        if row.get("decision") == "reject" and tags:
            errors.append(f"{article_id}: rejected suggestion must have no tags")
        article = raw_root / proposed[article_id]["relpath"]
        if not article.is_file():
            errors.append(f"{article_id}: source article is missing")
            continue
        _, body = read_markdown(article)
        full_text = plain_text(body)
        codes = set()
        for tag in tags:
            if not isinstance(tag, dict):
                errors.append(f"{article_id}: tag must be an object")
                continue
            code = tag.get("code")
            quote = tag.get("evidence_quote")
            if code not in approved_codes or code in codes:
                errors.append(f"{article_id}: invalid or duplicate code {code}")
            codes.add(code)
            if not isinstance(quote, str) or not quote.strip() or quote.strip() not in full_text:
                errors.append(f"{article_id}: evidence_quote for {code} is absent from source")
        if row.get("decision") == "accept" and codes != {
                tag["code"] for tag in proposed[article_id].get("tags", [])}:
            errors.append(f"{article_id}: accepted codes differ from suggestion")
    missing = sorted(set(proposed) - seen)
    return {"valid": not errors and not missing, "suggestions": len(proposed),
            "reviewed": len(seen), "missing_reviews": missing, "errors": errors}


def validate_split(dev: Path, test: Path) -> dict:
    sets = {"dev": records(dev), "test": records(test)}
    errors = []
    ids = set()
    questions = set()
    for name, rows in sets.items():
        for row in rows:
            qid = row.get("qid")
            question = " ".join(str(row.get("question") or "").casefold().split())
            if not qid or qid in ids:
                errors.append(f"{name}: missing or duplicate qid {qid}")
            ids.add(qid)
            if not question or question in questions:
                errors.append(f"{name}: missing or duplicate question {qid}")
            questions.add(question)
            if row.get("type") in {"factual", "paraphrase", "multi_doc"}:
                if not row.get("reference_answer") or not row.get("evidence_article_ids"):
                    errors.append(f"{name}: answer or evidence missing for {qid}")
    return {"valid": not errors, "dev": len(sets["dev"]), "test": len(sets["test"]),
            "errors": errors,
            "warning": "Structural checks cannot prove that the test set was held out or human verified."}

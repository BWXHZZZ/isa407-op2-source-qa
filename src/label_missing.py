from __future__ import annotations

import json
import re
from pathlib import Path

from .corpus import connect, plain_text, read_markdown
from .qa import deepseek


GOAL_PROMPT = """Classify an XJTLU WeChat article against the UN Sustainable Development Goals.
Use evidence from the article body, not the title alone. Return JSON only:
{"goals": [integer goal numbers, at most three], "summary": "one factual sentence"}.
Return an empty goals array when no SDG connection is explicitly supported.
University news, recruitment, and general research announcements are not
automatically SDG-related. Do not infer contributions from broad slogans.
"""

TARGET_PROMPT = """Given the article and allowed SDG targets, assign at most three
labels. Use a target only when a specific fact in the article supports it.
Otherwise use the broader goal code, or return no labels. Return JSON only:
{"tags": [{"code": "SDG4.4", "reason": "short article quote or fact"}]}.
Use only allowed codes. Do not assign a goal and its child target together.
"""


def parse_json(content: str) -> dict:
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    result = json.loads(content)
    if not isinstance(result, dict):
        raise ValueError("Expected JSON object")
    return result


def article_excerpt(body: str, max_chars: int = 7000) -> tuple[str, int]:
    text = plain_text(body)
    if len(text) <= max_chars:
        return text, len(text)
    width = max_chars // 3
    middle = (len(text) - width) // 2
    excerpt = "\n[Middle section]\n".join((text[:width], text[middle:middle + width]))
    excerpt += "\n[Final section]\n" + text[-(max_chars - 2 * width):]
    return excerpt, len(text)


def run(db_path: Path, raw_root: Path, vocabulary: Path, output: Path,
        limit: int = 38, model: str = "deepseek-chat") -> dict:
    vocab = json.loads(vocabulary.read_text(encoding="utf-8"))["targets"]
    goals = {int(item["goal"]): item["goal_title"] for item in vocab}
    con = connect(db_path)
    missing = con.execute("SELECT id,relpath,title,date FROM articles WHERE sdg_state='unavailable' ORDER BY relpath LIMIT ?",
                          (limit,)).fetchall()
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = 0
    done = {json.loads(line)["article_id"] for line in output.read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line).get("status") != "failed"} if output.exists() else set()
    with output.open("a", encoding="utf-8") as stream:
        for row in missing:
            if row["id"] in done:
                continue
            _, body = read_markdown(raw_root / row["relpath"])
            text, body_chars = article_excerpt(body)
            result = {"article_id": row["id"], "relpath": row["relpath"], "model": model,
                      "pipeline": "sampled_body_no_ocr", "status": "needs_review", "tags": [],
                      "body_chars": body_chars, "excerpt_chars": len(text),
                      "truncated": body_chars > 7000, "ocr_included": False}
            try:
                if len(text) < 100:
                    result["status"] = "insufficient_text"
                else:
                    first = deepseek([{"role": "system", "content": GOAL_PROMPT},
                                      {"role": "user", "content": json.dumps({"goals": goals, "article": text}, ensure_ascii=False)}],
                                     model, 400)
                    first_data = parse_json(first["choices"][0]["message"]["content"])
                    selected = [int(g) for g in first_data.get("goals", []) if str(g).isdigit() and int(g) in goals][:3]
                    result["summary"] = str(first_data.get("summary") or "")
                    if selected:
                        permitted = {f"SDG{g}" for g in selected}
                        candidates = [item for item in vocab if int(item["goal"]) in selected]
                        permitted.update(f"SDG{item['code']}" for item in candidates)
                        second = deepseek([{"role": "system", "content": TARGET_PROMPT},
                                           {"role": "user", "content": json.dumps({"allowed": candidates,
                                                                                   "goals": goals,
                                                                                   "article": text}, ensure_ascii=False)}],
                                          model, 600)
                        data = parse_json(second["choices"][0]["message"]["content"])
                        for tag in data.get("tags", [])[:3]:
                            code = str(tag.get("code") or "").upper()
                            if code in permitted and code not in {x["code"] for x in result["tags"]}:
                                result["tags"].append({"code": code, "reason": str(tag.get("reason") or "")[:100]})
                    result["usage"] = first.get("usage", {})
                    result["status"] = "needs_review"
            except (ValueError, KeyError, RuntimeError, OSError) as exc:
                result["status"] = "failed"
                result["error"] = str(exc)[:300]
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            completed += 1
    con.close()
    return {"attempted": completed, "output": str(output),
            "note": "New labels require human review and are not merged into original SDG data."}

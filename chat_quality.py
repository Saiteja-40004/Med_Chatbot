import re
import ast
from typing import Any, Dict, List, Optional


_SCORED_EVIDENCE_RE = re.compile(
    r"^\[dataset=(?P<dataset>[^\]\s]+)(?:\s+score=(?P<score>\d+(?:\.\d+)?))?\]\s*(?P<text>.*)$"
)


def _truncate_at_boundary(text: str, limit: int, suffix: str = " ...") -> str:
    value = str(text or "").strip()
    if limit <= 0 or len(value) <= limit:
        return value
    budget = max(1, limit - len(suffix))
    min_keep = max(1, int(limit * 0.55))
    for sep in (". ", "; ", ", ", " | ", " "):
        idx = value.rfind(sep, min_keep, budget + 1)
        if idx >= min_keep:
            cut = value[:idx].rstrip(" ,;|.")
            return (cut + suffix).strip()
    return (value[:budget].rstrip() + suffix).strip()


def parse_evidence_lines(context: str, max_items: int = 10) -> List[Dict[str, Any]]:
    """Extract structured evidence from retrieval context lines."""
    items: List[Dict[str, Any]] = []
    for raw in str(context or "").splitlines():
        line = raw.strip()
        if not line:
            continue

        match = _SCORED_EVIDENCE_RE.match(line)
        if match:
            score_raw = match.group("score")
            score = float(score_raw) if score_raw else None
            items.append(
                {
                    "dataset": match.group("dataset"),
                    "score": score,
                    "text": match.group("text").strip(),
                }
            )
        elif line.startswith("[dataset="):
            items.append({"dataset": "unknown", "score": None, "text": line})

        if len(items) >= max_items:
            break
    return items


def _clean_fact_line(text: str, max_chars: int = 220) -> str:
    value = str(text or "").strip()
    value = re.sub(r"\s+", " ", value).strip()
    value = re.sub(r"\.{4,}", "...", value)
    value = _strip_truncated_fragment(value)
    return _truncate_at_boundary(value, max_chars, suffix="")


def _strip_truncated_fragment(value: str) -> str:
    text = str(value or "").strip().replace("…", "...")
    if not text:
        return ""
    if "..." in text:
        head = text.split("...", 1)[0].rstrip(" ,;:-")
        if len(head) >= 10:
            text = head
    text = re.sub(r"\s+", " ", text).strip(" ,;:-")
    return text


def _is_incomplete_fragment(value: str) -> bool:
    text = str(value or "").strip().lower()
    if not text:
        return True
    if "..." in text or text.endswith(("..", "…")):
        return True
    if re.search(r"\b(and|or|with|for|to|of|in|on|at|from)$", text):
        return True
    return False


def _query_terms(query: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9_\-]+", str(query or "").lower()) if len(t) > 2]


def _query_focus_terms(query: str) -> List[str]:
    return _query_terms(query)


def _query_is_list_like(query: str) -> bool:
    q = str(query or "").lower()
    return bool(re.search(r"\b(list|show all|top|unique|distinct|all values|distribution)\b", q))


def _normalize_field_name(name: str) -> str:
    key = str(name or "").strip().lower()
    key = re.sub(r"[^a-z0-9_]+", "_", key)
    key = re.sub(r"_+", "_", key).strip("_")
    return key


def _is_noise_field(field: str) -> bool:
    noise_tokens = (
        "location",
        "confidence_score",
        "confidence_score_justification",
        "justification",
        "source",
        "page",
        "page_number",
        "text_para",
        "content_type",
        "evidence",
        "run_id",
        "batch_id",
        "document_id",
        "manual_upload_id",
        "chunk_id",
        "row_index",
        "top_values_in",
        "matches_in",
    )
    return any(tok in field for tok in noise_tokens)


def _extract_display_value(raw_value: str, max_chars: int = 170) -> str:
    text = str(raw_value or "").strip()
    if not text:
        return ""
    # Pull value from malformed json-ish fragments first.
    value_match = re.search(r"['\"]value['\"]\s*:\s*['\"]([^'\"]+)['\"]", text, flags=re.IGNORECASE)
    if value_match:
        text = value_match.group(1).strip()

    # Parse dict-like payloads and keep only useful value-bearing keys.
    if text.startswith("{") and text.endswith("}"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, dict):
                for preferred in ("value", "name", "title", "label", "id"):
                    if preferred in parsed and str(parsed[preferred]).strip():
                        text = str(parsed[preferred]).strip()
                        break
                else:
                    for k, v in parsed.items():
                        k_norm = _normalize_field_name(k)
                        if _is_noise_field(k_norm):
                            continue
                        if str(v).strip():
                            text = str(v).strip()
                            break
        except Exception:
            pass

    # Remove trailing metadata fragments even when payload is not valid dict.
    text = re.split(r",\s*['\"]?(location|page_number|content_type|confidence_score)['\"]?\s*:", text, maxsplit=1)[0]
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^[\[\(\{'\"]+", "", text)
    text = re.sub(r"[\]\)\}'\"]+$", "", text)
    text = _strip_truncated_fragment(text)
    if not text:
        return ""
    return _truncate_at_boundary(text, max_chars, suffix="")


def _extract_fact_pairs(text: str) -> List[Dict[str, str]]:
    """
    Extract key/value facts from evidence text.
    Handles payloads like:
    - trial_acronym: IST-06 | inclusion_exclusion_criteria: ...
    - complete_treatment_arm_info: {'value': '(placebo_0mg_Q2W)', ...}
    """
    parts = [p.strip() for p in str(text or "").split("|") if p.strip()]
    facts: List[Dict[str, str]] = []
    for part in parts:
        if ":" not in part:
            continue
        left, right = part.split(":", 1)
        field = _normalize_field_name(left)
        if not field or _is_noise_field(field):
            continue
        value = _extract_display_value(right)
        if not value:
            continue
        facts.append({"field": field, "value": value})
    return facts


def _extract_record_fields(text: str) -> Dict[str, str]:
    """Parse `a: b | c: d` row lines into field map."""
    record: Dict[str, str] = {}
    for part in [p.strip() for p in str(text or "").split("|") if p.strip()]:
        if ":" not in part:
            continue
        left, right = part.split(":", 1)
        field = _normalize_field_name(left)
        if not field:
            continue
        value = _extract_display_value(right, max_chars=170)
        if not value:
            continue
        if _is_noise_field(field):
            # Keep the semantic payload from noisy wrapper fields.
            field = "value"
        record[field] = value
    return record


def _is_placeholder_value(value: str) -> bool:
    v = str(value or "").strip().lower()
    return (not v) or (v in {"select", "na", "n/a", "none", "null", "unknown", "-", "--"})


def _infer_query_mode(query: str) -> str:
    q = str(query or "").lower()
    if re.search(r"\b(how many|count|number of|total)\b", q):
        return "count"
    if re.search(r"\b(list|show all|all trials|all studies|which)\b", q):
        return "list"
    if re.search(r"\b(info|information|detail|details|about|profile|brief|summary)\b", q):
        return "detail"
    return "general"


def _extract_list_target(query: str) -> str:
    """Best-effort entity target for list queries (generic)."""
    q = str(query or "").lower()
    patterns = [
        r"\blist\s+(?:all\s+)?(?:the\s+)?([a-z_]+)",
        r"\bshow\s+(?:all\s+)?(?:the\s+)?([a-z_]+)",
        r"\bwhich\s+([a-z_]+)",
    ]
    for pattern in patterns:
        m = re.search(pattern, q)
        if not m:
            continue
        token = _normalize_field_name(m.group(1))
        if token and token not in {"all", "the", "matching", "records", "entries", "rows"}:
            # naive singularization for plurals
            if token.endswith("s") and len(token) > 3:
                token = token[:-1]
            return token
    terms = _query_terms(query)
    for term in terms:
        if term in {"trial", "study", "sponsor", "outcome", "arm", "treatment"}:
            return term
    return ""


def _infer_focus_fields(query: str) -> List[str]:
    terms = _query_terms(query)
    fields: List[str] = []
    for term in terms:
        token = _normalize_field_name(term)
        if token and token not in fields:
            fields.append(token)
    return fields


def _extract_match_stats(context: str) -> List[Dict[str, Any]]:
    stats: List[Dict[str, Any]] = []
    pattern = re.compile(
        r"^\[dataset=(?P<dataset>[^\]]+)\]\s*(?:matches in|filter)\s+"
        r"(?P<sheet>[^.\s]+)\.(?P<column>[^\s]+).*?->\s*(?P<rows>\d+)\s+rows",
        flags=re.IGNORECASE,
    )
    for raw in str(context or "").splitlines():
        line = str(raw or "").strip()
        if not line:
            continue
        match = pattern.match(line)
        if not match:
            continue
        stats.append(
            {
                "dataset": match.group("dataset").strip(),
                "sheet": match.group("sheet").strip(),
                "column": match.group("column").strip(),
                "rows": int(match.group("rows")),
            }
        )
    return stats


def _render_count_answer(stats: List[Dict[str, Any]], max_lines: int) -> str:
    if not stats:
        return ""
    stats = sorted(stats, key=lambda x: int(x.get("rows", 0)), reverse=True)
    total_candidates = len(stats)
    top = stats[: max(1, min(4, max_lines - 1))]
    lines = [f"I found matches in {total_candidates} dataset/column combinations."]
    for item in top:
        lines.append(
            f"- {item['dataset']} -> {item['sheet']}.{item['column']}: {item['rows']} rows"
        )
    return "\n".join(lines[:max_lines])


def _extract_literal_values(context: str, max_items: int = 20) -> List[str]:
    """Extract literal 'value' payloads from noisy evidence fragments."""
    matches = re.findall(r"['\"]value['\"]\s*:\s*['\"]([^'\"]+)['\"]", str(context or ""), flags=re.IGNORECASE)
    seen = set()
    values: List[str] = []
    for raw in matches:
        value = _extract_display_value(raw, max_chars=120)
        if _is_placeholder_value(value):
            continue
        if _is_incomplete_fragment(value):
            continue
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        values.append(value)
        if len(values) >= max_items:
            break
    return values


def _collect_candidate_fields(records: List[Dict[str, Any]]) -> List[str]:
    fields: List[str] = []
    seen = set()
    for rec in records:
        row = rec.get("fields", {}) or {}
        for field in row.keys():
            if not field or _is_noise_field(field):
                continue
            if field in seen:
                continue
            seen.add(field)
            fields.append(field)
    return fields


def _field_stats(records: List[Dict[str, Any]], field: str) -> Dict[str, float]:
    values: List[str] = []
    for rec in records:
        row = rec.get("fields", {}) or {}
        value = str(row.get(field, "")).strip()
        if _is_placeholder_value(value):
            continue
        values.append(value)

    if not values:
        return {
            "non_empty": 0.0,
            "unique": 0.0,
            "avg_len": 0.0,
            "numeric_ratio": 0.0,
            "alpha_ratio": 0.0,
        }

    uniq = {v.lower() for v in values}
    avg_len = sum(len(v) for v in values) / max(1, len(values))
    numeric_like = 0
    alpha_like = 0
    for value in values:
        token = str(value).strip().replace(",", "")
        if re.fullmatch(r"[-+]?\d+(\.\d+)?", token):
            numeric_like += 1
        if re.search(r"[a-zA-Z]", token):
            alpha_like += 1
    return {
        "non_empty": float(len(values)),
        "unique": float(len(uniq)),
        "avg_len": float(avg_len),
        "numeric_ratio": float(numeric_like / max(1, len(values))),
        "alpha_ratio": float(alpha_like / max(1, len(values))),
    }


def _score_primary_field(
    field: str,
    stats: Dict[str, float],
    query_terms: List[str],
    focus_fields: List[str],
    list_target: str = "",
) -> float:
    field_low = field.lower()
    overlap = sum(1 for t in query_terms if t in field_low)
    score = (stats.get("unique", 0.0) * 1.2) + (stats.get("non_empty", 0.0) * 0.2)
    score += overlap * 2.2
    if field in focus_fields:
        score += 2.5
    if field_low.endswith("_id"):
        if any("id" in t for t in query_terms):
            score += 0.8
        else:
            score -= 1.1
    numeric_ratio = stats.get("numeric_ratio", 0.0)
    alpha_ratio = stats.get("alpha_ratio", 0.0)
    if numeric_ratio > 0.8 and not any(t in {"id", "value", "score", "amount"} for t in query_terms):
        score -= 1.6
    if alpha_ratio > 0.6:
        score += 0.5
    if list_target:
        if list_target in field_low:
            score += 2.4
        elif field_low.endswith("_id") and list_target not in {"id"}:
            score -= 0.6
    avg_len = stats.get("avg_len", 0.0)
    if avg_len > 80:
        score -= 0.8
    if avg_len < 2:
        score -= 1.0
    return score


def _render_list_answer(
    records: List[Dict[str, Any]],
    query_terms: List[str],
    focus_fields: List[str],
    list_target: str,
    max_lines: int,
) -> str:
    fields = _collect_candidate_fields(records)
    if not fields:
        return ""

    scored_fields: List[Dict[str, Any]] = []
    for field in fields:
        stats = _field_stats(records, field)
        if stats["non_empty"] <= 0:
            continue
        score = _score_primary_field(field, stats, query_terms, focus_fields, list_target=list_target)
        scored_fields.append({"field": field, "score": score, "stats": stats})
    if not scored_fields:
        return ""
    scored_fields.sort(key=lambda item: item["score"], reverse=True)
    primary = str(scored_fields[0]["field"])

    # Hard preference for explicit list target (generic): if query says list X,
    # prefer fields containing X over metric/value fields when available.
    if list_target:
        target_candidates = [
            item for item in scored_fields
            if list_target in str(item.get("field", "")).lower()
            and float((item.get("stats") or {}).get("alpha_ratio", 0.0)) >= 0.2
        ]
        if target_candidates:
            target_candidates.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
            primary = str(target_candidates[0]["field"])
        else:
            semantic_candidates = [
                item for item in scored_fields
                if not str(item.get("field", "")).lower().endswith("_id")
                and "value" not in str(item.get("field", "")).lower()
                and "score" not in str(item.get("field", "")).lower()
                and float((item.get("stats") or {}).get("alpha_ratio", 0.0)) >= 0.4
            ]
            if semantic_candidates:
                semantic_candidates.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
                primary = str(semantic_candidates[0]["field"])

    # Avoid misleading list outputs where only metric/value columns are available.
    if list_target and list_target not in primary.lower():
        if any(tok in primary.lower() for tok in ("value", "score", "amount", "count", "number")):
            return ""

    secondary = []
    for item in scored_fields[1:]:
        f = str(item["field"])
        if f.endswith("_id") and f != primary:
            secondary.append(f)
        if len(secondary) >= 2:
            break

    seen = set()
    items: List[str] = []
    specific_terms = [t for t in query_terms if any(ch.isdigit() for ch in t) or "-" in t]
    for rec in records:
        row = rec.get("fields", {}) or {}
        dataset = str(rec.get("dataset") or "").strip()
        row_text = " ".join(str(v).lower() for v in row.values())
        if specific_terms:
            if not any(t in row_text for t in specific_terms):
                continue
        main_val = str(row.get(primary, "")).strip()
        if _is_placeholder_value(main_val):
            continue
        dedup_key = main_val.lower()
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        parts = [main_val]
        for sec in secondary:
            sec_val = str(row.get(sec, "")).strip()
            if _is_placeholder_value(sec_val):
                continue
            if sec_val.lower() in dedup_key:
                continue
            parts.append(f"{sec}: {sec_val}")
        if dataset and dataset != "unknown":
            parts.append(f"source: {dataset}")
        items.append(" | ".join(parts))
        if len(items) >= max(2, max_lines - 1):
            break

    if not items:
        return ""
    header = f"Here are the matching results by {_humanize_field(primary).lower()}:"
    lines = [header] + [f"- {item}" for item in items]
    return "\n".join(lines[:max_lines])


def _render_detail_answer(
    records: List[Dict[str, Any]],
    query_terms: List[str],
    focus_fields: List[str],
    max_lines: int,
) -> str:
    best_rec: Optional[Dict[str, Any]] = None
    best_score = -1.0
    for rec in records:
        row = rec.get("fields", {}) or {}
        joined = " ".join(str(v).lower() for v in row.values())
        score = float(sum(1 for t in query_terms if t in joined))
        if score > best_score:
            best_score = score
            best_rec = rec

    if not best_rec:
        return ""

    row = best_rec.get("fields", {}) or {}
    dataset = str(best_rec.get("dataset") or "").strip()
    keys = list(row.keys())
    scored: List[Dict[str, Any]] = []
    for key in keys:
        if _is_noise_field(key):
            continue
        value = _strip_truncated_fragment(str(row.get(key, "")).strip())
        if _is_placeholder_value(value):
            continue
        fragmented = _is_incomplete_fragment(value)
        rel = sum(1 for t in query_terms if t in key.lower() or t in value.lower())
        if key in focus_fields:
            rel += 3
        if key.endswith("_id"):
            rel += 1
        if fragmented:
            rel -= 1
        scored.append({"field": key, "value": value, "score": float(rel), "fragmented": fragmented})

    if not scored:
        return ""
    complete = [item for item in scored if not bool(item.get("fragmented"))]
    if complete:
        scored = complete
    scored.sort(key=lambda item: item["score"], reverse=True)
    picked = scored[: max(2, max_lines - 2)]
    lines = ["Here is the most relevant record:"]
    for item in picked:
        lines.append(f"- {_humanize_field(str(item['field']))}: {item['value']}")
        if len(lines) >= max_lines:
            break
    if dataset and dataset != "unknown" and len(lines) < max_lines:
        lines.append(f"- Source: {dataset}")
    return "\n".join(lines[:max_lines])


def _render_detail_from_facts(
    fact_rows: List[Dict[str, Any]],
    query_terms: List[str],
    max_lines: int,
) -> str:
    """Generic narrative detail renderer when row records are unavailable."""
    if not fact_rows:
        return ""

    # Highest-ranked unique fields first.
    ranked = sorted(fact_rows, key=lambda row: float(row.get("rank", 0.0)), reverse=True)
    unique_by_field: Dict[str, Dict[str, Any]] = {}
    for row in ranked:
        field = str(row.get("field", ""))
        if not field or field in unique_by_field:
            continue
        unique_by_field[field] = row
        if len(unique_by_field) >= 8:
            break
    items = list(unique_by_field.values())
    if not items:
        return ""

    def is_identifier_field(field: str) -> bool:
        low = field.lower()
        return low.endswith("_id") or low in {"id", "identifier", "code", "key"}

    cleaned_items: List[Dict[str, Any]] = []
    for item in items:
        value = _strip_truncated_fragment(str(item.get("value", "")).strip())
        if not value or _is_placeholder_value(value):
            continue
        enriched = dict(item)
        enriched["value"] = value
        enriched["fragmented"] = _is_incomplete_fragment(value)
        cleaned_items.append(enriched)
    if not cleaned_items:
        return ""

    anchor_pool = [it for it in cleaned_items if not bool(it.get("fragmented"))]
    if not anchor_pool:
        anchor_pool = cleaned_items
    anchor = anchor_pool[0]
    title_like = next(
        (
            it
            for it in anchor_pool
            if not is_identifier_field(str(it.get("field", "")))
            and len(str(it.get("value", "")).split()) >= 3
        ),
        anchor,
    )
    anchor_label = _humanize_field(str(anchor.get("field", "")))
    anchor_value = str(anchor.get("value", "")).strip()
    title_value = str(title_like.get("value", "")).strip()

    lines: List[str] = []
    if anchor_value:
        if title_like is not anchor and title_value:
            lines.append(f"Summary: {anchor_label} is {anchor_value}. {title_value}.")
        else:
            lines.append(f"Summary: {anchor_label} is {anchor_value}.")

    lines.append("Key details:")
    added = 0
    for it in cleaned_items:
        field = str(it.get("field", ""))
        value = str(it.get("value", "")).strip()
        if not value:
            continue
        if bool(it.get("fragmented")) and added >= 2:
            continue
        label = _humanize_field(field)
        # Avoid repeating the same anchor sentence as first bullet.
        if value == anchor_value and field == str(anchor.get("field", "")):
            continue
        overlap = sum(1 for t in query_terms if t in f"{field} {value}".lower())
        if overlap <= 0 and added >= 3:
            continue
        lines.append(f"- {label}: {value}")
        added += 1
        if len(lines) >= max_lines - 1:
            break

    sources = []
    seen_src = set()
    for it in cleaned_items:
        src = str(it.get("dataset", "")).strip()
        if not src or src == "unknown" or src in seen_src:
            continue
        seen_src.add(src)
        sources.append(src)
        if len(sources) >= 2:
            break
    if sources and len(lines) < max_lines:
        lines.append(f"Sources: {', '.join(sources)}")

    return "\n".join(lines[:max_lines])


def _humanize_field(field: str) -> str:
    parts = [p for p in _normalize_field_name(field).split("_") if p]
    if not parts:
        return str(field or "").strip()
    acronym_like = {"id", "url", "uri", "api", "sql", "db", "uuid"}
    rendered: List[str] = []
    for part in parts:
        if part in acronym_like or (len(part) <= 3 and part.isalpha() and part.upper() == part):
            rendered.append(part.upper())
        elif part.isdigit():
            rendered.append(part)
        else:
            rendered.append(part.capitalize())
    return " ".join(rendered).strip()


def _rank_fact(field: str, value: str, q_terms: List[str]) -> float:
    field_low = _normalize_field_name(field)
    val = _strip_truncated_fragment(str(value or "").strip())
    low = f"{field_low} {val.lower()}"
    score = 1.0

    # Query relevance (generic)
    overlap = sum(1 for t in q_terms if t in low)
    score += overlap * 0.45

    # Prefer semantic/text fields over technical/logging fields
    if _is_noise_field(field_low):
        score -= 2.5
    if field_low.endswith("_id"):
        if any("id" in t for t in q_terms):
            score += 0.8
        else:
            score -= 0.6

    # Value quality
    if _is_placeholder_value(val):
        score -= 2.0
    if _is_incomplete_fragment(val):
        score -= 1.3
    value_len = len(val)
    if 2 <= value_len <= 120:
        score += 0.4
    elif value_len > 180:
        score -= 0.8

    # Favor entries with mixed alnum tokens when query has codes/identifiers
    if any(any(ch.isdigit() for ch in t) for t in q_terms):
        has_mixed = any(ch.isalpha() for ch in val) and any(ch.isdigit() for ch in val)
        if has_mixed:
            score += 0.35

    return score


def context_to_fast_answer(context: str, query: str = "", max_lines: int = 10) -> str:
    """
    Build a deterministic, readable short answer from retrieval context.
    Keeps speed by avoiding extra LLM calls.
    """
    evidence = parse_evidence_lines(context, max_items=40)
    q_terms = _query_focus_terms(query)
    allow_top_values = _query_is_list_like(query)
    brief_mode = bool(re.search(r"\b(brief|short|concise|summary|quick)\b", str(query or "").lower()))

    # First choice: render structured key facts for readability.
    fact_rows: List[Dict[str, Any]] = []
    seen_facts = set()
    line_sources: List[Dict[str, str]] = []
    records: List[Dict[str, Any]] = []
    current_dataset = ""
    for raw in str(context or "").splitlines():
        line = str(raw or "").strip()
        if not line or line.startswith("---"):
            continue
        match = _SCORED_EVIDENCE_RE.match(line)
        if match:
            current_dataset = str(match.group("dataset") or "")
            line_sources.append({"dataset": current_dataset, "text": str(match.group("text") or "").strip()})
            continue
        if line.startswith("[dataset="):
            current_dataset = current_dataset or "unknown"
            continue
        line_sources.append({"dataset": current_dataset, "text": line})
        rec = _extract_record_fields(line)
        if rec:
            records.append({"dataset": current_dataset, "fields": rec})

    mode = _infer_query_mode(query)
    focus_fields = _infer_focus_fields(query)
    list_target = _extract_list_target(query)
    list_like = _query_is_list_like(query)
    stats = _extract_match_stats(context)

    if mode == "count":
        count_answer = _render_count_answer(stats, max_lines=max_lines)
        if count_answer:
            return count_answer

    if mode == "list" or list_like:
        if records:
            list_answer = _render_list_answer(
                records=records,
                query_terms=q_terms,
                focus_fields=focus_fields,
                list_target=list_target,
                max_lines=max_lines,
            )
            if list_answer:
                return list_answer
        literal_values = _extract_literal_values(context, max_items=max(4, max_lines - 1))
        if literal_values:
            header = "Here are the matching values:"
            if list_target:
                header = f"Here are the matching {list_target} values:"
            lines = [header] + [f"- {val}" for val in literal_values[: max(2, max_lines - 1)]]
            return "\n".join(lines[:max_lines])

    if records and mode in {"detail", "general"}:
        detail_answer = _render_detail_answer(
            records=records,
            query_terms=q_terms,
            focus_fields=focus_fields,
            max_lines=max_lines,
        )
        if detail_answer:
            return detail_answer

    for item in (evidence + line_sources):
        dataset = str(item.get("dataset") or "")
        text = _clean_fact_line(str(item.get("text", "")), max_chars=400)
        if not text:
            continue
        if text.lower().startswith("matches in ") or text.lower().startswith("filter "):
            continue
        for fact in _extract_fact_pairs(text):
            field = fact["field"]
            value = fact["value"]
            if _is_incomplete_fragment(value):
                continue
            key = f"{field}|{value.lower()}"
            if key in seen_facts:
                continue
            seen_facts.add(key)
            fact_rows.append(
                {
                    "dataset": dataset,
                    "field": field,
                    "value": value,
                    "rank": _rank_fact(field, value, q_terms),
                }
            )

    if fact_rows:
        fact_rows.sort(key=lambda row: row["rank"], reverse=True)
        if mode in {"detail", "general"}:
            detail_from_facts = _render_detail_from_facts(
                fact_rows=fact_rows,
                query_terms=q_terms,
                max_lines=max_lines,
            )
            if detail_from_facts:
                return detail_from_facts
        limit = 5 if brief_mode else max(4, min(7, max_lines - 1))
        chosen: List[Dict[str, Any]] = []
        field_counts: Dict[str, int] = {}
        for row in fact_rows:
            field = row["field"]
            count = field_counts.get(field, 0)
            if count >= (1 if brief_mode else 2):
                continue
            chosen.append(row)
            field_counts[field] = count + 1
            if len(chosen) >= limit:
                break
        lines = ["Here is a brief summary:" if brief_mode else "Here is what I found:"]
        for row in chosen:
            label = _humanize_field(row["field"])
            value = row["value"]
            dataset = row["dataset"]
            if dataset and dataset != "unknown":
                lines.append(f"- {label}: {value} (source: {dataset})")
            else:
                lines.append(f"- {label}: {value}")
        return "\n".join(lines[:max_lines])

    ranked: List[Dict[str, Any]] = []
    seen = set()
    for item in evidence:
        text = _clean_fact_line(str(item.get("text", "")))
        if not text:
            continue
        lower = text.lower()
        if lower.startswith("top values in") and not allow_top_values:
            continue
        if "top values in" in lower and not allow_top_values:
            continue

        overlap = sum(1 for t in q_terms if t in lower)
        base = float(item.get("score") or 0.0)
        rank = (base * 1.6) + (overlap * 0.3)
        key = re.sub(r"[^a-z0-9]+", " ", lower)
        if key in seen:
            continue
        seen.add(key)
        ranked.append(
            {
                "dataset": str(item.get("dataset") or ""),
                "text": text,
                "rank": rank,
            }
        )

    ranked.sort(key=lambda x: x["rank"], reverse=True)
    facts = ranked[: max(2, min(6, max_lines // 2))]

    if facts:
        lines = ["Here is what I found:"]
        for item in facts:
            dataset = item["dataset"]
            if dataset and dataset != "unknown":
                lines.append(f"- {item['text']} (source: {dataset})")
            else:
                lines.append(f"- {item['text']}")
        return "\n".join(lines[:max_lines])

    # Final fallback: never dump raw evidence lines.
    return (
        "I found matching records, but I need one more hint to format the answer clearly.\n"
        "Try: 'list trial names and study_id' or 'list treatment arms only'."
    )


def compute_confidence(
    *,
    methods: str = "",
    deterministic_method: Optional[str] = None,
    evidence: Optional[List[Dict[str, Any]]] = None,
    llm_timeout: bool = False,
    answer_text: str = "",
) -> float:
    """
    Heuristic confidence score in [0.05, 0.99].
    This is not ground-truth accuracy; it is response reliability confidence.
    """
    score = 0.25
    method_text = str(methods or "")

    if deterministic_method:
        score += 0.40
    if "GlobalStructuredEvidence" in method_text:
        score += 0.12
    if "Deterministic" in method_text:
        score += 0.10
    if "NoRelevantRetrieval" in method_text:
        score -= 0.20

    ev = evidence or []
    scored = [float(item["score"]) for item in ev if isinstance(item.get("score"), (int, float))]
    if scored:
        top = max(scored)
        avg = sum(scored) / len(scored)
        score += min(0.18, (top * 0.10) + (avg * 0.08))
    elif ev:
        score += 0.04

    if llm_timeout:
        score -= 0.18
    if not str(answer_text or "").strip():
        score -= 0.25

    score = max(0.05, min(0.99, score))
    return round(score, 2)


def score_answer_accuracy(expected: str, predicted: str) -> Dict[str, Any]:
    """
    Lightweight lexical scoring for expected vs predicted response.
    Useful for offline benchmarking and trend tracking.
    """
    exp = str(expected or "").strip().lower()
    pred = str(predicted or "").strip().lower()

    if not exp:
        return {
            "exact_match": False,
            "contains_expected": False,
            "token_precision": 0.0,
            "token_recall": 0.0,
            "token_f1": 0.0,
            "notes": "expected answer is empty",
        }

    exact = exp == pred
    contains_expected = bool(exp and pred and exp in pred)

    exp_tokens = [t for t in re.findall(r"[a-z0-9_]+", exp) if len(t) > 1]
    pred_tokens = [t for t in re.findall(r"[a-z0-9_]+", pred) if len(t) > 1]

    exp_set = set(exp_tokens)
    pred_set = set(pred_tokens)
    overlap = len(exp_set & pred_set)

    precision = overlap / len(pred_set) if pred_set else 0.0
    recall = overlap / len(exp_set) if exp_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "exact_match": exact,
        "contains_expected": contains_expected,
        "token_precision": round(precision, 3),
        "token_recall": round(recall, 3),
        "token_f1": round(f1, 3),
    }

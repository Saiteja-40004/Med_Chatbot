import re
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd


def best_id_column(df: pd.DataFrame, normalize_key: Callable[[str], str]) -> Optional[str]:
    id_tokens = ("id", "identifier", "code", "key", "number", "ref", "record")
    id_cols = [str(c) for c in df.columns if any(tok in str(c).lower() for tok in id_tokens)]
    if not id_cols:
        return None
    ranked: List[Tuple[float, str]] = []
    row_count = max(1, len(df))
    for col in id_cols:
        key = normalize_key(col)
        score = 0.0
        if key in {"id", "identifier", "recordid", "recordidentifier"}:
            score += 2.5
        if "id" in key:
            score += 1.2
        if any(tok in key for tok in ("code", "key", "ref", "number")):
            score += 0.8
        try:
            uniq_ratio = float(df[col].astype(str).nunique(dropna=True)) / float(row_count)
            score += min(1.5, uniq_ratio * 1.5)
        except Exception:
            pass
        score += max(0.0, 0.3 - (len(col) / 200.0))
        ranked.append((score, col))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked[0][1]


def render_unique_values(series: pd.Series) -> List[str]:
    series = series.dropna()
    if series.empty:
        return []
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        return sorted(
            {str(int(v)) if float(v).is_integer() else str(v) for v in numeric.tolist()},
            key=lambda x: float(x),
        )
    return sorted(
        {str(v).strip() for v in series.astype(str).tolist() if str(v).strip()},
        key=lambda x: x.lower(),
    )


def detect_query_intent(
    query: str,
    apply_query_synonyms: Callable[[str], str],
    is_summary_like_query: Callable[[str], bool],
    wants_explanation: Callable[[str], bool],
) -> str:
    q = apply_query_synonyms(query)
    if not q:
        return "ambiguous"
    if is_summary_like_query(q):
        return "summary"
    if wants_explanation(q):
        return "explain"
    if re.search(r"\b(list|all|every|unique|distinct|present|available|show me all)\b", q):
        return "list"
    if re.search(r"\b(how many|count|sum|average|mean|min|max|minimum|maximum)\b", q):
        return "aggregate"
    if re.search(r"\bid\s*\d+\b", q) or re.search(r"\bwhat is\b.+\b(for|of)\b", q):
        return "lookup"
    return "ambiguous"


def answer_exact_intent(
    sheets: Dict[str, pd.DataFrame],
    query: str,
    *,
    apply_query_synonyms: Callable[[str], str],
    is_summary_like_query: Callable[[str], bool],
    wants_explanation: Callable[[str], bool],
    find_sheet_mentions: Callable[[str, Dict[str, pd.DataFrame]], List[str]],
    best_matching_column: Callable[[str, Dict[str, pd.DataFrame], Optional[str]], Optional[Tuple[str, str]]],
    parse_condition: Callable[[str], Optional[Tuple[str, str, str]]],
    apply_condition: Callable[[pd.DataFrame, str, str, str], pd.Series],
    normalize_key: Callable[[str], str],
) -> Tuple[Optional[str], Optional[str]]:
    q = apply_query_synonyms(query)
    intent = detect_query_intent(q, apply_query_synonyms, is_summary_like_query, wants_explanation)
    sheet_mentions = find_sheet_mentions(q, sheets)
    candidate_sheets = [sheet_mentions[0]] if sheet_mentions else list(sheets.keys())

    if intent == "list":
        if re.search(r"\b((?:[a-z_ ]*)ids?|id's|identifiers?|codes?)\b", q):
            for sheet_name in candidate_sheets:
                df = sheets[sheet_name]
                id_col = best_id_column(df, normalize_key)
                if not id_col:
                    continue
                vals = render_unique_values(df[id_col])
                if not vals:
                    continue
                max_show = 2500
                shown = vals[:max_show]
                suffix = f"\n... showing first {max_show} of {len(vals)} IDs." if len(vals) > max_show else ""
                return (
                    f"IDs from '{id_col}' in '{sheet_name}' (total {len(vals)}):\n" + ", ".join(shown) + suffix,
                    "DeterministicIDList",
                )

        unique_match = re.search(r"(?:unique|distinct|different|all)\s+values?\s+(?:in|for|of)\s+(.+)$", q)
        if unique_match:
            col_ref = unique_match.group(1).strip().rstrip("?.!")
            match = best_matching_column(col_ref, sheets, sheet_mentions[0] if sheet_mentions else None)
            if match:
                sheet_name, col_name = match
                vals = render_unique_values(sheets[sheet_name][col_name])
                if not vals:
                    return f"Column '{col_name}' in '{sheet_name}' has no non-empty values.", "DeterministicListValues"
                return (
                    f"Unique values in '{col_name}' ({sheet_name}) [{len(vals)}]: " + ", ".join(vals[:500]),
                    "DeterministicListValues",
                )

    if intent == "aggregate":
        if re.search(r"\b(how many|count|number of)\b.*\b(rows?|records?|entries?)\b", q):
            total = sum(len(sheets[s]) for s in candidate_sheets)
            parts = [f"{s}: {len(sheets[s])}" for s in candidate_sheets]
            return f"Total rows: {total}. Breakdown -> {', '.join(parts)}.", "DeterministicRowCount"

        where_match = re.search(r"\bhow many\b.*\bwhere\b\s+(.+)$", q)
        if where_match:
            cond = parse_condition(where_match.group(1))
            if cond:
                left, op, right = cond
                total = 0
                sheet_parts = []
                for sheet_name in candidate_sheets:
                    match = best_matching_column(left, {sheet_name: sheets[sheet_name]}, sheet_name)
                    if not match:
                        continue
                    _, col_name = match
                    mask = apply_condition(sheets[sheet_name], col_name, op, right)
                    count = int(mask.sum())
                    total += count
                    sheet_parts.append(f"{sheet_name}: {count}")
                if sheet_parts:
                    return f"Matching rows: {total}. Breakdown -> {', '.join(sheet_parts)}.", "DeterministicWhereCount"

        stats_match = re.search(r"(average|mean|sum|min(?:imum)?|max(?:imum)?)\s+(?:of|for)?\s+(.+)$", q)
        if stats_match:
            stat_name = stats_match.group(1)
            col_ref = stats_match.group(2).strip().rstrip("?.!")
            match = best_matching_column(col_ref, sheets, sheet_mentions[0] if sheet_mentions else None)
            if match:
                sheet_name, col_name = match
                series = pd.to_numeric(sheets[sheet_name][col_name], errors="coerce").dropna()
                if series.empty:
                    return f"Column '{col_name}' in '{sheet_name}' is not numeric.", "DeterministicNumericStats"
                if stat_name in {"average", "mean"}:
                    return f"Average of '{col_name}' ({sheet_name}) is {series.mean():.4f}.", "DeterministicNumericStats"
                if stat_name == "sum":
                    return f"Sum of '{col_name}' ({sheet_name}) is {series.sum():.4f}.", "DeterministicNumericStats"
                if stat_name.startswith("min"):
                    return f"Minimum of '{col_name}' ({sheet_name}) is {series.min():.4f}.", "DeterministicNumericStats"
                return f"Maximum of '{col_name}' ({sheet_name}) is {series.max():.4f}.", "DeterministicNumericStats"

    if intent == "lookup":
        id_match = re.search(r"\bid\s*(\d+)\b", q)
        if id_match:
            target_id = id_match.group(1)
            for sheet_name in candidate_sheets:
                df = sheets[sheet_name]
                id_col = best_id_column(df, normalize_key)
                if not id_col:
                    continue
                try:
                    if pd.api.types.is_numeric_dtype(df[id_col]):
                        rows = df[df[id_col] == int(target_id)]
                    else:
                        rows = df[df[id_col].astype(str) == target_id]
                except Exception:
                    rows = pd.DataFrame()
                if rows.empty:
                    continue
                row = rows.iloc[0]
                requested_ref = re.sub(r"\bid\s*\d+\b", " ", q)
                requested_ref = re.sub(r"\b(what|is|are|show|tell|give|me|for|of|in|with|where|details?|record|row)\b", " ", requested_ref)
                requested_ref = re.sub(r"[^a-z0-9_ ]+", " ", requested_ref)
                requested_ref = re.sub(r"\s+", " ", requested_ref).strip()
                if requested_ref:
                    col_match = best_matching_column(requested_ref, {sheet_name: df}, sheet_name)
                    if col_match:
                        _, col = col_match
                        v = row[col]
                        return f"{col} for ID {target_id} in '{sheet_name}': {'' if pd.isna(v) else str(v)}", "DeterministicIDLookup"
                row_data = [f"{c}: {row[c]}" for c in df.columns if pd.notna(row[c])]
                return f"ID {target_id} in '{sheet_name}':\n" + "\n".join(row_data[:20]), "DeterministicIDLookup"

        lookup_match = re.search(r"^(?:what is|show|tell me|give me)\s+(.+?)\s+(?:for|of)\s+(.+)$", q)
        if lookup_match:
            target_ref = lookup_match.group(1).strip()
            condition_ref = lookup_match.group(2).strip().rstrip("?.!")
            condition = parse_condition(condition_ref)
            if not condition:
                number_match = re.search(r"(.+?)\s+(\d+(?:\.\d+)?)$", condition_ref)
                if number_match:
                    condition = (number_match.group(1).strip(), "=", number_match.group(2).strip())
            if condition:
                left, op, right = condition
                for sheet_name in candidate_sheets:
                    target_match = best_matching_column(target_ref, {sheet_name: sheets[sheet_name]}, sheet_name)
                    key_match = best_matching_column(left, {sheet_name: sheets[sheet_name]}, sheet_name)
                    if not target_match or not key_match:
                        continue
                    _, target_col = target_match
                    _, key_col = key_match
                    mask = apply_condition(sheets[sheet_name], key_col, op, right)
                    rows = sheets[sheet_name][mask]
                    if not rows.empty:
                        values = rows[target_col].dropna().astype(str).unique().tolist()
                        if not values:
                            return f"Found matching row in '{sheet_name}', but '{target_col}' is empty.", "DeterministicLookup"
                        if len(values) == 1:
                            return f"{target_col} for {key_col} {op} {right} in '{sheet_name}' is {values[0]}.", "DeterministicLookup"
                        return f"{target_col} for {key_col} {op} {right} in '{sheet_name}' has multiple values: " + ", ".join(values[:20]), "DeterministicLookup"

    return None, None

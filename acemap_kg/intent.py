"""Bounded, inspectable English/Chinese literature-search intent parsing.

This is a rules/lexicon parser, not an LLM. Unknown topic qualifiers are kept.
Years, document type and entity constraints are enforced on retrieved metadata.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime

from .graph import normalize

TOPIC_ALIASES = {
    "检索增强生成": "retrieval augmented generation", "稠密段落检索": "dense passage retrieval",
    "向量空间模型": "vector space models", "相关性反馈": "relevance feedback",
    "语义检索": "semantic search", "语义搜索": "semantic search", "查询扩展": "query expansion",
    "信息检索": "information retrieval", "文本挖掘": "text mining", "文档聚类": "document clustering",
    "问答系统": "question answering", "推荐系统": "recommender systems", "搜索引擎": "search engines",
}
_NUMBER = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
           "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
           "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
           "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_YEAR = r"(?:19|20)\d{2}"


def parse_intent(query: str, graph=None, reference_year: int | None = None) -> dict:
    original = " ".join(unicodedata.normalize("NFKC", query).split())
    if not normalize(original) or len(original) > 300:
        raise ValueError("Query must contain letters/numbers and be at most 300 characters")
    year = reference_year if reference_year is not None else datetime.now().year
    if not 1900 <= year <= 2100:
        raise ValueError("reference_year must be between 1900 and 2100")
    intent = {
        "parser": "rules+cso_lexicon", "active": False, "original_query": original,
        "topic": original.lower(), "reference_year": year, "year_from": None, "year_to": None,
        "document_type": None, "sort_by": "relevance", "authors": [], "institutions": [],
        "limit": None, "recognized": [], "notes": [],
    }
    # Existing exact topic queries, including 'search engines', retain their meaning.
    if graph is not None and normalize(original) in graph.index:
        return intent
    if re.search(r"\b(?:not|excluding|except|without)\b|不要|排除|不包含|不包括", original, re.I):
        raise ValueError("Negation/exclusion is not supported by the rule parser; use explicit positive constraints or --no-intent")
    work = original

    def record(field, text, value):
        intent["recognized"].append({"field": field, "text": text, "value": value})

    def consume(pattern, field, convert, apply):
        nonlocal work
        def replace(match):
            value = convert(match)
            apply(value)
            record(field, match.group(0), value)
            return " "
        work = re.sub(pattern, replace, work, flags=re.I)

    def lower_bound(value):
        intent["year_from"] = max(intent["year_from"] or value, value)

    def upper_bound(value):
        intent["year_to"] = min(intent["year_to"] or value, value)

    def year_range(values):
        lower_bound(values[0]); upper_bound(values[1])

    def relative_years(number):
        if not 1 <= number <= 100:
            raise ValueError("Relative-year window must be between 1 and 100")
        year_range((year - number + 1, year))
        intent["sort_by"] = "publication_date_desc"

    def number(text):
        return int(text) if text.isdigit() else _NUMBER[text.casefold()]

    # Consume date constraints before interpreting 'from' as an affiliation.
    consume(rf"\b(?:between|from)\s+({_YEAR})\s+(?:and|to|through)\s+({_YEAR})\b|({_YEAR})\s*年?\s*(?:至|到|[-–—])\s*({_YEAR})\s*年?",
            "year_range", lambda m: tuple(int(x) for x in m.groups() if x is not None), year_range)
    consume(r"\b(?:(?:in|from|during|over)\s+(?:the\s+)?)?(?:last|past)\s+(\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten)\s+years?\b|(?:最近|过去|近)\s*([一二两三四五六七八九十]|\d{1,3})\s*年",
            "relative_years", lambda m: number(m.group(1) or m.group(2)), relative_years)
    consume(r"\blast year\b|去年", "year_range", lambda m: (year - 1, year - 1), year_range)
    consume(r"\bthis year\b|今年", "year_range", lambda m: (year, year), year_range)
    consume(rf"\b(?:since|from|in or after)\s+({_YEAR})\b|({_YEAR})\s*年?\s*(?:以来|起|及以后)",
            "year_from", lambda m: int(m.group(1) or m.group(2)), lower_bound)
    consume(rf"\bafter\s+({_YEAR})\b|({_YEAR})\s*年?\s*(?:之后|以后|后)",
            "year_from", lambda m: int(m.group(1) or m.group(2)) + 1, lower_bound)
    consume(rf"\b(?:until|through|in or before)\s+({_YEAR})\b|({_YEAR})\s*年?\s*及以前",
            "year_to", lambda m: int(m.group(1) or m.group(2)), upper_bound)
    consume(rf"\bbefore\s+({_YEAR})\b|({_YEAR})\s*年?\s*(?:之前|以前|前)",
            "year_to", lambda m: int(m.group(1) or m.group(2)) - 1, upper_bound)
    consume(rf"\bin\s+({_YEAR})\b|({_YEAR})\s*年(?:发表|发布|出版)(?:的)?",
            "year_range", lambda m: (int(m.group(1) or m.group(2)),) * 2, year_range)

    recent = bool(re.search(r"\b(?:recent|latest|newest)\b|最近|最新|近年", work, re.I))
    if recent:
        if intent["year_from"] is None and intent["year_to"] is None:
            relative_years(3)
            intent["notes"].append("recent/latest defaults to the last 3 calendar years, including reference_year")
        intent["sort_by"] = "publication_date_desc"
        consume(r"\b(?:most\s+)?(?:recent|latest|newest)\b|最近|最新|近年", "recency", lambda m: True, lambda v: None)

    def set_sort(value):
        intent["sort_by"] = value
    consume(r"\b(?:most[- ]cited|highly[- ]cited|sort(?:ed)? by (?:citations?|citation count))\b|(?:按)?(?:引用数|被引次数)(?:降序|排序)?|高被引",
            "sort_by", lambda m: "cited_by_count_desc", set_sort)
    consume(r"\b(?:sort(?:ed)? by (?:date|year)|newest first)\b|(?:按)?(?:发表时间|发表年份)(?:降序|排序)",
            "sort_by", lambda m: "publication_date_desc", set_sort)

    def set_limit(value):
        if not 1 <= value <= 100:
            raise ValueError("Requested result count must be between 1 and 100")
        intent["limit"] = value
    consume(r"\btop\s+(\d{1,3})\b|([一二两三四五六七八九十]|\d{1,3})\s*篇", "limit",
            lambda m: number(m.group(1) or m.group(2)), set_limit)

    # Names are explicit metadata constraints, not entity-ID resolution.
    stop = r"(?=\s+(?:since|after|before|until|between|from|at|on|about|by|published|released)\b|\s*[,;，；。]|\s*$)"
    name = r'(?:"([^"]+)"|\x27([^\x27]+)\x27|([^,;，；。]+?))'
    def consume_entity(pattern, field, explicit=False):
        nonlocal work
        def replace(match):
            value = next(value for value in match.groups() if value is not None).strip().strip("\"'“”‘’")
            quoted = match.group(1) is not None or match.group(2) is not None
            marked = explicit or bool(re.match(r"(?:written by|authored by|affiliated with)\b", match.group(0), re.I))
            if field == "authors":
                plausible = len(value.split()) >= 2 and any(char.isupper() for char in value)
            else:
                plausible = (bool(re.search(r"\b(?:university|institute|college|academy|laborator\w*|labs?)\b", value, re.I))
                             or (len(value.split()) == 1 and any(char.isupper() for char in value)))
            if not (quoted or marked or plausible):
                intent["notes"].append("Ambiguous by/from/at clause retained as topic text; quote entity names to request metadata filtering")
                return match.group(0)
            if not value:
                raise ValueError("Empty author/institution constraint")
            intent[field].append(value)
            record(field, match.group(0), value)
            return " "
        work = re.sub(pattern, replace, work, flags=re.I)
    consume_entity(r"\b(?:written by|authored by|by)\s+" + name + stop, "authors")
    consume_entity(r"(?:作者(?:为|是|:|：)|由)\s*" + name + r"(?=\s*(?:撰写|发表|关于|的论文)|\s*[,;，；。]|\s*$)", "authors", explicit=True)
    consume_entity(r"\b(?:affiliated with|from|at)\s+" + name + stop, "institutions")
    consume_entity(r"(?:机构(?:为|是|:|：)|来自)\s*" + name + r"(?=\s*(?:的论文|关于)|\s*[,;，；。]|\s*$)", "institutions", explicit=True)

    def set_type(value):
        intent["document_type"] = value
    consume(r"\b(?:a\s+)?(?:systematic\s+)?(?:survey|review|overview)s?\s+(?:papers?\s+)?(?:of|on|about)\b|\b(?:survey|review|overview)\s+(?:papers?|articles?)\b|文献综述|综述(?:性)?(?:论文|文献)?",
            "document_type", lambda m: "survey", set_type)
    # Common compact query: 'query expansion survey'. Avoid consuming 'peer review'.
    if len(work.split()) >= 3 and not re.search(r"\bpeer\s+review\s*$", work, re.I):
        consume(r"\b(?:survey|review|overview)\s*$", "document_type", lambda m: "survey", set_type)

    for alias, label in sorted(TOPIC_ALIASES.items(), key=lambda pair: -len(pair[0])):
        if alias in work:
            work = work.replace(alias, " " + label + " ")
            record("topic_alias", alias, label)
    # Strip request scaffolding repeatedly; leave substantive qualifiers intact.
    wrappers = [
        r"^\s*(?:please\s+)?(?:can you\s+|could you\s+|i\s+(?:want|need|would like)\s+to\s+)?(?:find(?:\s+me)?|show(?:\s+me)?|list|give me|search for|look for|retrieve|get)\b\s*",
        r"^\s*(?:the\s+)?(?:research\s+(?:results|papers|articles)|papers?|articles?|publications?|studies|literature|research|work)\b\s*",
        r"^\s*(?:on|about|of|regarding|related to|concerning|for)\b\s*",
        r"^\s*(?:请|帮我|给我|我想要|我想|我需要|想)?\s*(?:查找|搜索|检索|找一下|找|列出|看看|了解)\s*",
        r"^\s*(?:关于|有关|主题(?:为|是|:|：))\s*",
        r"(?:的)?(?:相关)?(?:论文|文献|研究成果|研究进展|研究工作|研究)\s*$",
        r"\b(?:papers?|articles?|publications?)\s*$",
    ]
    if intent["year_from"] is not None or intent["year_to"] is not None:
        wrappers.extend([r"^\s*(?:published|released)\b\s*", r"\b(?:published|released)\s*$",
                         r"^\s*(?:发表|出版|发布)(?:的)?\s*"])
    for _ in range(6):
        previous = work
        for pattern in wrappers:
            work = re.sub(pattern, " ", work, flags=re.I)
        work = work.strip(" ,;，；。:：?？\"' ")
        if work == previous:
            break
    work = re.sub(r"^的\s*|\s*的$", "", work.strip()).strip()
    topic = " ".join(work.split()).lower()
    if not normalize(topic):
        raise ValueError("No research topic remains after parsing; include a topic, e.g. 'papers on query expansion since 2020'")
    if intent["year_from"] is not None and intent["year_to"] is not None and intent["year_from"] > intent["year_to"]:
        raise ValueError("Conflicting year constraints: lower bound exceeds upper bound")
    intent["topic"] = topic
    intent["active"] = bool(intent["recognized"] or topic != original.lower())
    if intent["document_type"]:
        intent["notes"].append("survey is a title-keyword heuristic: survey/review/overview/综述; not a semantic document-type classifier")
    if intent["authors"] or intent["institutions"]:
        intent["notes"].append("Names match publication metadata within retrieved candidates; no global author/institution search or identity disambiguation")
    if intent["active"]:
        intent["notes"].append("Filters apply only to retrieved candidates, not the complete Acemap database")
    return intent


def _name_matches(query: str, value: str) -> bool:
    def tokens(text):
        text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
        return set(normalize(text).split())
    wanted, actual = tokens(query), tokens(value)
    return bool(wanted) and wanted <= actual


def rejection_reasons(paper: dict, intent: dict) -> list[str]:
    reasons = []
    year = paper.get("year")
    if intent["year_from"] is not None or intent["year_to"] is not None:
        if not isinstance(year, int) or isinstance(year, bool):
            reasons.append("year_missing")
        elif ((intent["year_from"] is not None and year < intent["year_from"])
              or (intent["year_to"] is not None and year > intent["year_to"])):
            reasons.append("outside_year_range")
    if intent["document_type"] == "survey" and not re.search(r"\b(?:survey|surveys|review|reviews|overview)\b|综述", paper["title"], re.I):
        reasons.append("survey_title_not_matched")
    if any(not any(_name_matches(name, author.get("name") or "") for author in paper.get("authors", [])) for name in intent["authors"]):
        reasons.append("author_not_matched")
    if any(not any(_name_matches(name, institution.get("name") or "") for institution in paper.get("institutions", [])) for name in intent["institutions"]):
        reasons.append("institution_not_matched")
    return reasons


def sort_candidates(papers: list[dict], intent: dict) -> list[dict]:
    def key(paper):
        score = paper.get("score", 0.0)
        if intent["sort_by"] == "publication_date_desc":
            year = paper.get("year")
            date = paper.get("publication_date") or ""
            month_day = int(date[5:7] + date[8:10]) if re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) else 0
            return (-year if isinstance(year, int) else 1, -month_day, -score, paper["key"])
        if intent["sort_by"] == "cited_by_count_desc":
            count = paper.get("cited_by_count")
            return (count is None, -(count or 0), -score, paper["key"])
        return (-score, paper["key"])
    return sorted(papers, key=key)

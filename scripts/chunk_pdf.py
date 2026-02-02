from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Set
from collections import Counter

import pdfplumber

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

PDF_PATH = PROJECT_ROOT / "data" / "학생자살위기대응메뉴얼(교사용).pdf"
OUT_PATH = PROJECT_ROOT / "data" / "chunks" / "chunks_v4_2_hybrid_perfect.jsonl"

EXCLUDE_PAGES = {1, 2, 3, 5}

PARA_MAX_CHARS = 1100
PARA_OVERLAP_RATIO = 0.12
PARA_OVERLAP_MIN = 120
PARA_OVERLAP_MAX = 220

REPEAT_LINE_RATIO = 0.35
DELIM = " | "

RE_ENUM_INLINE = re.compile(r"(?<!\n)\s([1-9])\.\s")
RE_KO_VERTICAL = re.compile(r"([가-힣])\n(?=[가-힣])")

RE_PAGE_NUM_LINE = re.compile(r"^\s*\d{1,3}\s*$")
RE_TWO_NUM_LINE = re.compile(r"^\s*(\d{1,3})\s+(\d{1,3})\s*$")
RE_NOISE_LINE = re.compile(r"^(?:-?\s*)?(?:www\.)|(?:http)|(?:\(\s*\))\s*$", re.IGNORECASE)
RE_MD_TABLE_SEP = re.compile(r"^\s*\|\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|\s*$")

PATCH_RULES: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\s*/\s*"), " / "),
    (re.compile(r"(일시조치)(일시)"), r"\1 \2"),
    (re.compile(r"(위의)(위기)"), r"\1 \2"),
    (re.compile(r"\b자면담기록지\b"), "면담기록지"),
    (re.compile(r"\b자자살\b"), "자살"),
    (re.compile(r"\b살자살\b"), "자살"),
    (re.compile(r"\b자살자살\b"), "자살"),
]


def apply_patch_rules(s: str) -> str:
    for pat, rep in PATCH_RULES:
        s = pat.sub(rep, s)
    return s


def normalize_text(s: str) -> str:
    if not s:
        return ""
    s = s.replace("\r", "\n")
    s = RE_KO_VERTICAL.sub(r"\1", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = RE_ENUM_INLINE.sub(r"\n\1. ", s)
    s = apply_patch_rules(s)
    return s.strip()


def clean_line(s: str) -> str:
    if not s:
        return ""
    s = s.replace("\u00a0", " ")
    s = re.sub(r"[ \t]+", " ", s).strip()
    return s


RE_SINGLE_HANGUL_SEQ = re.compile(r"(?:\b[가-힣]\b(?:\s+|$)){3,}")


def join_single_hangul_sequences(line: str) -> str:
    def repl(m: re.Match) -> str:
        seg = m.group(0)
        chars = re.findall(r"[가-힣]", seg)
        if len(chars) >= 3:
            return "".join(chars) + " "
        return seg
    out = RE_SINGLE_HANGUL_SEQ.sub(repl, line)
    return out.strip()


def strong_join_if_noisy(line: str) -> str:
    tokens = [t for t in re.split(r"\s+", line.strip()) if t]
    if not tokens:
        return line
    short = sum(1 for t in tokens if len(t) <= 2 and re.search(r"[가-힣]", t))
    ratio = short / max(1, len(tokens))
    if ratio >= 0.45:
        line = re.sub(r"(?<=[가-힣])\s+(?=[가-힣])", "", line)
    return line


def is_consecutive_page_pair_line(line: str) -> bool:
    m = RE_TWO_NUM_LINE.match(line or "")
    if not m:
        return False
    a = int(m.group(1)); b = int(m.group(2))
    return 0 < a < 400 and 0 < b < 400 and (b - a == 1)


def drop_vertical_footer(lines: List[str], min_run: int = 8) -> List[str]:
    i = len(lines) - 1
    run = 0
    while i >= 0:
        if lines[i] and len(lines[i]) == 1:
            run += 1
            i -= 1
        else:
            break
    if run >= min_run:
        return lines[: len(lines) - run]
    return lines


def drop_basic_noise(lines: List[str]) -> List[str]:
    out = []
    for ln in lines:
        if not ln:
            out.append(ln); continue
        if RE_PAGE_NUM_LINE.match(ln):
            continue
        if is_consecutive_page_pair_line(ln):
            continue
        if RE_MD_TABLE_SEP.match(ln):
            continue
        if RE_NOISE_LINE.search(ln):
            continue
        if ln in {"자", "살"}:
            continue
        out.append(ln)
    return out


def split_lines(text: str) -> List[str]:
    text = normalize_text(text)
    return [clean_line(x) for x in text.split("\n")]


def join_lines(lines: List[str]) -> str:
    return "\n".join([x for x in lines if x is not None]).strip()


def postprocess_lines(lines: List[str], strong_join: bool = False) -> List[str]:
    lines = drop_basic_noise(lines)
    if strong_join:
        lines = [strong_join_if_noisy(ln) if ln else ln for ln in lines]
    lines = [join_single_hangul_sequences(ln) if ln else ln for ln in lines]
    lines = drop_vertical_footer(lines, min_run=8)
    return lines


SECTION_RULES: List[Tuple[str, re.Pattern]] = [
    ("S1_자살의징후", re.compile(r"(1단계\s*자살의\s*징후|자살의\s*징후)")),
    ("S2_자살위험정도평가", re.compile(r"(2단계\s*자살위험\s*정도\s*평가|자살위험\s*정도\s*평가)")),
    ("S3_자살위기개입", re.compile(r"(3단계\s*자살\s*위기\s*개입|자살\s*위기\s*개입)")),
    ("S4_사후개입", re.compile(r"(사후개입|학생\s*자살사건.*사후개입)")),
    ("S5_상시관리", re.compile(r"(상시관리|학생\s*자살예방.*상시관리)")),
    ("S6_기관연락처", re.compile(r"(기관\s*연락처|도움을\s*받을\s*수\s*있는\s*기관)")),
]


def detect_section(page_text: str, current: str) -> str:
    t = page_text or ""
    for name, pat in SECTION_RULES:
        if pat.search(t):
            return name
    return current


def collect_repeated_lines(pages_lines: Dict[int, List[str]], top_n: int = 3, bottom_n: int = 3) -> Set[str]:
    counter = Counter()
    total_pages = 0
    for p, lines in pages_lines.items():
        if p in EXCLUDE_PAGES:
            continue
        if not lines:
            continue
        total_pages += 1
        tops = [ln for ln in lines[:top_n] if ln and len(ln) >= 2]
        bottoms = [ln for ln in lines[-bottom_n:] if ln and len(ln) >= 2]
        for ln in set(tops + bottoms):
            counter[ln] += 1

    repeated = set()
    if total_pages == 0:
        return repeated
    threshold = max(2, int(total_pages * REPEAT_LINE_RATIO))
    for ln, c in counter.items():
        if c >= threshold:
            repeated.add(ln)
    return repeated


def remove_repeated_header_footer(lines: List[str], repeated: Set[str]) -> List[str]:
    if not repeated:
        return lines
    return [ln for ln in lines if ln not in repeated]


def table_quality_ok(md: str) -> bool:
    if len(md) < 120:
        return False
    if re.search(r"(?:\|\s*[가-힣]\s*){12,}\|", md):
        return False
    compact = re.sub(r"[|\-\s:]", "", md)
    return len(compact) >= 60


def extract_tables_to_markdown(page) -> List[str]:
    tables = page.extract_tables()
    out = []
    for table in tables or []:
        if not table:
            continue
        cleaned = []
        for row in table:
            row2 = [clean_line(str(c or "").replace("\n", " ")) for c in row]
            row2 = [join_single_hangul_sequences(x) for x in row2]
            if any(row2):
                cleaned.append(row2)
        if not cleaned:
            continue

        header = "| " + " | ".join(cleaned[0]) + " |"
        sep = "| " + " | ".join(["---"] * len(cleaned[0])) + " |"
        body = "\n".join("| " + " | ".join(r) + " |" for r in cleaned[1:])
        md = "\n".join([header, sep, body]).strip()

        if table_quality_ok(md):
            out.append(md)
    return out


def flatten_markdown_table(md: str, max_rows: int = 10) -> str:
    lines = [ln.strip() for ln in md.splitlines() if ln.strip()]
    if len(lines) < 3:
        return re.sub(r"\s+", " ", md).strip()

    header_cells = [join_single_hangul_sequences(c.strip()) for c in lines[0].strip("|").split("|")]

    rows_out: List[str] = []
    for ln in lines[2:2 + max_rows]:
        cells = [join_single_hangul_sequences(c.strip()) for c in ln.strip("|").split("|")]

        pairs: List[str] = []
        last_idx = None

        for i, h in enumerate(header_cells):
            v = cells[i] if i < len(cells) else ""
            if not v:
                continue

            if h:
                pairs.append(f"{h}:{v}")
                last_idx = len(pairs) - 1
            else:
                if last_idx is not None:
                    pairs[last_idx] = pairs[last_idx] + f" {v}"

        if pairs:
            rows_out.append(DELIM.join(pairs))

    flat = DELIM.join(rows_out)
    flat = re.sub(r"\s{2,}", " ", flat).strip()
    return flat[:1800]


@dataclass
class CardSpec:
    type: str
    policy_id: str
    stage_hint: Optional[str]
    anchor: re.Pattern
    max_lines: int
    trigger_keywords: List[str]
    stop_anchor: Optional[re.Pattern] = None


RE_RULE_LINE = re.compile(r"(극도의\s*위기상황|심층사정평가|주기적\s*평가|상담\s*고려)", re.IGNORECASE)
RE_ITEM = re.compile(r"(?m)^\s*([1-6])\.\s+(.+)$")

CARD_SPECS: List[CardSpec] = [
    CardSpec("dont","DONT_INDIRECT_QUESTION","S2",re.compile(r"(부정문|간접적으로\s*물어보기|설마.*아니지|너\s*설마)",re.I),80,["부정문","간접","설마"],
            stop_anchor=re.compile(r"(이것만은\s*하지마세요|이것만은\s*하지\s*마세요)",re.I)),
    CardSpec("dont","DONT_BAD_INTERVENTION","S2",re.compile(r"(이것만은\s*하지마세요|이것만은\s*하지\s*마세요)",re.I),120,["하지마세요","지시","축소","무시","설득"]),
    CardSpec("ask","ASK_DIRECTLY_TEMPLATE","S2",re.compile(r"(자살생각\s*유무|자살생각의\s*빈도|자살생각의\s*강도|자살\s*할\s*계획)",re.I),160,["죽고 싶","자살","계획","빈도","강도"]),
    CardSpec("eval_form","EVAL_INTERVIEW_FORM","S2",re.compile(r"(면담기록지|평가결과\s*낮은\s*위험|중간\s*위험|높은\s*위험)",re.I),180,["평가결과","낮은 위험","중간 위험","높은 위험","면담","기록","보호자"]),
    CardSpec("rule_checklist","RULE_CHECKLIST_TEMPLATE","S3",re.compile(r"(체크리스트)",re.I),260,["체크리스트","극도의 위기상황","심층사정평가","주기적 평가","6개"]),
]


def extract_block(lines: List[str], start_idx: int, max_lines: int, stop_anchor: Optional[re.Pattern] = None) -> Tuple[str, Set[int]]:
    used = set()
    buff = []
    for i in range(start_idx, min(len(lines), start_idx + max_lines)):
        if stop_anchor and i > start_idx and stop_anchor.search(lines[i]):
            break
        used.add(i)
        buff.append(lines[i])
        if i > start_idx and lines[i].strip() == "":
            break
    return join_lines(buff), used


def rebuild_checklist_search_text(text: str) -> Tuple[str, int, bool]:
    items = RE_ITEM.findall(text)
    item_map = {int(n): join_single_hangul_sequences(body.strip()) for (n, body) in items if n.isdigit()}
    item_count = len(item_map)

    rule_lines = []
    for ln in text.splitlines():
        if RE_RULE_LINE.search(ln):
            rule_lines.append(join_single_hangul_sequences(clean_line(ln)))
    has_rule = len(rule_lines) > 0

    parts = []
    if item_map:
        parts.append("Checklist Items")
        parts.extend([f"{k}. {item_map[k]}" for k in sorted(item_map.keys())])
    if rule_lines:
        parts.append("Checklist Rules")
        parts.extend([f"- {r}" for r in rule_lines[:12]])

    out = DELIM.join(parts).strip()
    return out[:1600], item_count, has_rule


def minimal_eval_search_text(text: str) -> str:
    keywords = ["평가결과","낮은 위험","중간 위험","높은 위험","면담","기록","자살생각","계획","시도","보호자"]
    found = [k for k in keywords if k in text]
    head = re.sub(r"\s+", " ", text).strip()[:220]
    return (DELIM.join(found) + (DELIM if found else "") + head).strip()


def fallback_search_text(text: str, limit: int = 500) -> str:
    s = re.sub(r"\s+", " ", text).strip()
    return s[:limit]


def find_cards(lines: List[str], stage: str) -> Tuple[List[Dict], Set[int]]:
    cards = []
    used_all: Set[int] = set()

    for spec in CARD_SPECS:
        if spec.stage_hint and not stage.startswith(spec.stage_hint):
            continue

        for idx, line in enumerate(lines):
            if idx in used_all:
                continue
            if spec.anchor.search(line):
                text, used = extract_block(lines, idx, spec.max_lines, stop_anchor=spec.stop_anchor)
                if len(text) < 40:
                    continue

                if spec.type == "rule_checklist":
                    search_text, item_count, has_rule = rebuild_checklist_search_text(text)
                    if not (item_count >= 4 and has_rule):
                        if not search_text.strip():
                            search_text = fallback_search_text(text, limit=520)
                        cards.append({
                            "type": "example_checklist",
                            "policy_id": "EXAMPLE_CHECKLIST",
                            "trigger_keywords": ["체크리스트","예시","사례"],
                            "text": text,
                            "search_text": search_text,
                            "must_not_split": True,
                        })
                    else:
                        cards.append({
                            "type": "rule_checklist",
                            "policy_id": spec.policy_id,
                            "trigger_keywords": spec.trigger_keywords,
                            "text": text,
                            "search_text": search_text,
                            "must_not_split": True,
                        })
                    used_all |= used
                    continue

                if spec.type == "eval_form":
                    ctrl_text = "면담기록지/평가양식(교사용) — 표(연결된 table chunk)를 우선 확인하세요.\n" + fallback_search_text(text, 260)
                    cards.append({
                        "type": "eval_form",
                        "policy_id": spec.policy_id,
                        "trigger_keywords": spec.trigger_keywords,
                        "text": ctrl_text,
                        "search_text": minimal_eval_search_text(text),
                        "must_not_split": True,
                    })
                    used_all |= used
                    continue

                s = fallback_search_text(text, limit=1200)
                cards.append({
                    "type": spec.type,
                    "policy_id": spec.policy_id,
                    "trigger_keywords": spec.trigger_keywords,
                    "text": text,
                    "search_text": s,
                    "must_not_split": True,
                })
                used_all |= used

    return cards, used_all


def build_paragraph_chunks(lines: List[str], used_lines: Set[int], max_chars: int) -> List[str]:
    paras = []
    buff = []
    cc = 0

    def flush():
        nonlocal buff, cc
        txt = join_lines(buff).strip()
        if txt and len(txt) >= 60:
            paras.append(txt)
        buff = []
        cc = 0

    for i, ln in enumerate(lines):
        if i in used_lines:
            continue
        if ln.strip() == "":
            flush()
            continue
        buff.append(ln)
        cc += len(ln) + 1
        if cc >= max_chars:
            flush()

    flush()

    merged = []
    for p in paras:
        if merged and len(p) < 140:
            merged[-1] = merged[-1] + "\n" + p
        else:
            merged.append(p)
    return merged


def make_para_search_text_with_overlap(paras: List[str], max_chars: int) -> List[str]:
    overlap = int(max_chars * PARA_OVERLAP_RATIO)
    overlap = max(PARA_OVERLAP_MIN, min(PARA_OVERLAP_MAX, overlap))

    out = []
    prev_tail = ""
    for i, p in enumerate(paras):
        p_norm = re.sub(r"\s+", " ", p).strip()
        p_norm = join_single_hangul_sequences(p_norm)

        if i == 0:
            out.append(p_norm[:max_chars])
        else:
            tail = prev_tail[-overlap:] if prev_tail else ""
            merged = (tail + " " + p_norm).strip()
            out.append(merged[:max_chars + overlap])

        prev_tail = p_norm
    return out


TAG_RULES: List[Tuple[str, re.Pattern]] = [
    ("체크리스트", re.compile(r"체크리스트")),
    ("평가결과", re.compile(r"평가결과|낮은 위험|중간 위험|높은 위험")),
    ("면담", re.compile(r"면담|대면면담|면담기록지")),
    ("직접질문", re.compile(r"죽고 싶|자살.*생각|자살.*계획|자살.*시도|죽었으면")),
    ("보호자연계", re.compile(r"보호자|학부모|가정통신문|부모님")),
    ("나쁜개입", re.compile(r"이것만은\s*하지마세요|부정문|간접적으로|지시|축소|설득|무시")),
    ("연계", re.compile(r"Wee|정신보건|응급|112|119|1388|1577-0199|1588-9191|129")),
]


def make_tags(text: str) -> List[str]:
    tags = []
    for name, pat in TAG_RULES:
        if pat.search(text or ""):
            tags.append(name)
    return tags


def build_chunks(pdf_path: str) -> List[Dict]:
    chunks: List[Dict] = []
    current_section = "S0_기타"

    pages_lines: Dict[int, List[str]] = {}
    pages_text: Dict[int, str] = {}
    pages_has_form: Dict[int, bool] = {}

    with pdfplumber.open(pdf_path) as pdf:
        for page_idx, page in enumerate(pdf.pages):
            page_num = page_idx + 1
            if page_num in EXCLUDE_PAGES:
                continue

            raw = page.extract_text() or ""
            raw = normalize_text(raw)
            pages_text[page_num] = raw

            hint = bool(re.search(r"(면담기록지|평가결과|설문지|표\s*\|)", raw))
            pages_has_form[page_num] = hint

            lines = split_lines(raw)
            lines = postprocess_lines(lines, strong_join=hint)
            pages_lines[page_num] = lines

    repeated = collect_repeated_lines(pages_lines, top_n=3, bottom_n=3)

    with pdfplumber.open(pdf_path) as pdf:
        for page_idx, page in enumerate(pdf.pages):
            page_num = page_idx + 1
            if page_num in EXCLUDE_PAGES:
                continue

            raw = pages_text.get(page_num, "")
            if not raw.strip():
                continue

            current_section = detect_section(raw, current_section)
            stage = current_section.split("_")[0]

            lines = pages_lines.get(page_num, [])
            lines = remove_repeated_header_footer(lines, repeated)

            tables_md = extract_tables_to_markdown(page)
            page_table_ids: List[str] = []
            tseq = 1
            for md in tables_md:
                chunk_id = f"p{page_num:03d}#table#{tseq:02d}"
                page_table_ids.append(chunk_id)
                chunks.append({
                    "chunk_id": chunk_id,
                    "page_start": page_num,
                    "page_end": page_num,
                    "section": current_section,
                    "stage": stage,
                    "type": "table",
                    "policy_id": None,
                    "must_not_split": True,
                    "trigger_keywords": ["표","데이터"],
                    "tags": sorted(set(make_tags(md) + ["table"])),
                    "text": md,
                    "search_text": flatten_markdown_table(md),
                })
                tseq += 1

            cards, used_lines = find_cards(lines, stage)

            for c in cards:
                if c["type"] == "eval_form":
                    c["linked_table_chunk_ids"] = page_table_ids[:]

            seq = 1
            for c in cards:
                item = {
                    "chunk_id": f"p{page_num:03d}#{c['type']}#{seq:02d}",
                    "page_start": page_num,
                    "page_end": page_num,
                    "section": current_section,
                    "stage": stage,
                    "type": c["type"],
                    "policy_id": c["policy_id"],
                    "must_not_split": True,
                    "trigger_keywords": c["trigger_keywords"],
                    "tags": sorted(set(make_tags(c["text"]) + [c["type"]])),
                    "text": c["text"],
                    "search_text": c["search_text"],
                }
                if "linked_table_chunk_ids" in c:
                    item["linked_table_chunk_ids"] = c["linked_table_chunk_ids"]
                chunks.append(item)
                seq += 1

            paras = build_paragraph_chunks(lines, used_lines, max_chars=PARA_MAX_CHARS)
            para_search = make_para_search_text_with_overlap(paras, max_chars=PARA_MAX_CHARS)

            for i, p in enumerate(paras):
                chunks.append({
                    "chunk_id": f"p{page_num:03d}#para#{seq:02d}",
                    "page_start": page_num,
                    "page_end": page_num,
                    "section": current_section,
                    "stage": stage,
                    "type": "para",
                    "policy_id": None,
                    "must_not_split": False,
                    "trigger_keywords": [],
                    "tags": make_tags(p),
                    "text": p,
                    "search_text": para_search[i],
                })
                seq += 1

    return chunks


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    chunks = build_chunks(str(PDF_PATH))
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    counts = Counter(ch["type"] for ch in chunks)
    print(f"[OK] wrote {len(chunks)} chunks -> {OUT_PATH}")
    print("[type counts]", dict(counts))


if __name__ == "__main__":
    main()

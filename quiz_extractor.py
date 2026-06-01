#!/usr/bin/env python3
"""
quiz_extractor.py — Multi-stage Vision LLM Quiz Extraction Pipeline
=====================================================================

Stage 1  Vision OCR + Block Segmentation   (OpenAI GPT-4o Vision)
Stage 2  Handwriting Isolation + Filtering  (Pydantic + rule engine)
Stage 3  Template Reconstruction → HTML → PDF  (WeasyPrint)

Usage
-----
    python quiz_extractor.py IMAGE [OUTPUT_PREFIX]
        --api-key  KEY     OpenAI API key (or env OPENAI_API_KEY)
        --model    MODEL   (default: gpt-4o)
        --format   html|pdf|both  (default: both)

Requirements
------------
    pip install openai pydantic pillow weasyprint
"""

import argparse
import asyncio
import base64
import io
import json
import os
import re
import sys
from pathlib import Path
from typing import Literal, Optional

# ── Windows: inject GTK3 DLL path BEFORE any weasyprint import ──────────────
def _inject_gtk_dll_path() -> None:
    _candidates = [
        r"C:\Program Files\GTK3-Runtime Win64\bin",
        r"C:\Program Files\GTK3-Runtime\bin",
        r"C:\GTK\bin",
    ]
    for _c in _candidates:
        if os.path.isdir(_c):
            try:
                os.add_dll_directory(_c)          # Python 3.8+, most reliable
            except (AttributeError, OSError):
                pass
            if _c not in os.environ.get("PATH", ""):
                os.environ["PATH"] = _c + os.pathsep + os.environ.get("PATH", "")
            break

_inject_gtk_dll_path()
# ────────────────────────────────────────────────────────────────────────────

from PIL import Image
from pydantic import BaseModel, Field, model_validator


# ═══════════════════════════════════════════════════════════════
# §1  PYDANTIC DATA SCHEMA
# ═══════════════════════════════════════════════════════════════

class Token(BaseModel):
    """A single text token with source classification."""
    text: str = Field(description="Text content of this token (include surrounding spaces)")
    type: Literal["printed", "handwritten"] = Field(
        description=(
            "'printed' = original typeset font on the quiz sheet; "
            "'handwritten' = student/teacher ink (blue, black, red)"
        )
    )


class FillBlankQuestion(BaseModel):
    """Part 1: Fill-in-the-blank question with token-level labeling."""
    number: int = Field(description="Question number (1, 2, 3 …)")
    tokens: list[Token] = Field(
        description=(
            "ALL visible tokens in the sentence, in strict left-to-right reading order. "
            "Printed tokens include the sentence body AND the hint letters that flank "
            "each blank (e.g., the 'i' before the blank and 't' after it). "
            "Handwritten tokens are the student's fill-in text written on the blank lines. "
            "EXAMPLE for 'he is very i_____t.': "
            "[{\"text\":\"he is very \",\"type\":\"printed\"},"
            "{\"text\":\"i\",\"type\":\"printed\"},"
            "{\"text\":\"ntelligen\",\"type\":\"handwritten\"},"
            "{\"text\":\"t.\",\"type\":\"printed\"}]"
        )
    )


class MCOption(BaseModel):
    """One option in a multiple-choice question."""
    letter: str = Field(description="Option letter: 'A', 'B', 'C', or 'D'")
    text: str = Field(description="Option text (printed)")


class MCQuestion(BaseModel):
    """Part 2: Multiple-choice question."""
    number: int
    prompt: str = Field(
        description=(
            "The PRINTED question sentence only. "
            "If the sentence has a blank, write it as '________'. "
            "Do NOT include handwritten text."
        )
    )
    options: list[MCOption] = Field(
        description="All four options A, B, C, D in order."
    )
    handwritten_answer: Optional[str] = Field(
        default=None,
        description="The letter (A/B/C/D) the student circled or wrote, or null if not visible."
    )

    @model_validator(mode="after")
    def _check_options(self) -> "MCQuestion":
        if len(self.options) != 4:
            # pad or trim gracefully — never raise, just warn
            pass
        return self


class BankItem(BaseModel):
    """One item in the Part 3 word bank."""
    letter: str = Field(description="Bank label, e.g. 'Ⓐ', 'Ⓑ', or 'A', 'B' …")
    text: str = Field(description="Word or phrase (printed)")


class MatchQuestion(BaseModel):
    """Part 3: Sentence-completion / matching question."""
    number: int
    sentence: str = Field(
        description=(
            "The PRINTED sentence. Replace the blank position with '___'. "
            "Do NOT include the student's handwritten answer in this field."
        )
    )
    handwritten_answer: Optional[str] = Field(
        default=None,
        description="The letter the student wrote in/near the blank, or null."
    )


class QuizData(BaseModel):
    """Complete structured extraction of one quiz page."""
    unit: str = Field(description="Unit header, e.g. 'UNIT 4 Practice' or 'UNIT 4 隨堂小練習'")
    part1_title: str = Field(default="Part 1: Fill in the blanks.")
    part1: list[FillBlankQuestion] = Field(default_factory=list)
    part2_title: str = Field(default="Part 2: Multiple Choices.")
    part2: list[MCQuestion] = Field(default_factory=list)
    part3_title: str = Field(default="Part 3: Match and complete the sentences.")
    part3_bank: list[BankItem] = Field(default_factory=list)
    part3: list[MatchQuestion] = Field(default_factory=list)


# ═══════════════════════════════════════════════════════════════
# §2  PASS 1 — EXPLICIT SYSTEM PROMPT (anti-hallucination)
# ═══════════════════════════════════════════════════════════════

_SCHEMA_JSON = json.dumps(QuizData.model_json_schema(), ensure_ascii=False, indent=2)

SYSTEM_PROMPT = f"""\
You are an expert Quiz OCR extraction system with strict accuracy requirements.
Your task: analyze the provided quiz image and return a single JSON object
that exactly matches the following Pydantic schema.

━━━ OUTPUT SCHEMA (return ONLY this JSON, no markdown, no explanation) ━━━
{_SCHEMA_JSON}

━━━ COLD-START RULE (HIGHEST PRIORITY) ━━━

  ⚑ You MUST treat each image as completely independent.
  ⚑ You have NO memory of any previous image in this session.
  ⚑ Read the unit title PRINTED at the top of THIS image (e.g. "UNIT 4 Practice").
    • Set the "unit" field ONLY to what is physically printed on this page.
    • If extracted text from Part 1/2/3 contains vocabulary or names that belong
      to a DIFFERENT unit than the printed title (e.g. the title says "UNIT 4" but
      text references names or topics from Unit 2), those tokens are CACHE ARTIFACTS.
      Discard them immediately and do NOT include them in the output.
  ⚑ Never carry over content (names, sentences, vocabulary) from a previously
    processed image. Only transcribe what you can physically see in THIS image.

━━━ CRITICAL EXTRACTION RULES ━━━

RULE 1 — Printed vs. Handwritten
  • "printed"    = regular typeset font; part of the original quiz design
  • "handwritten" = irregular ink strokes by student (blue/black) or teacher (red/green)
  • Faint, mirrored, or reversed text (bleed-through from the reverse side) → IGNORE

RULE 2 — Part 1 (Fill in the blanks) — FillBlankQuestion.tokens
  • List every token in strict left-to-right, top-to-bottom reading order.
  • The quiz paper prints a hint letter BEFORE the blank underline and a hint letter
    AFTER the blank underline (e.g., printed "i", then underline characters, then "t").
    The student writes their answer ON the underline → mark as "handwritten".
  • Emit the hint letters as separate "printed" tokens adjacent to the handwritten run.
  • The printed sentence text (outside the blank) is one or more "printed" tokens
    with spaces included in the text value.
  • EXAMPLE token sequence for "he is very i_____t.":
    [{{"text":"he is very ","type":"printed"}},
     {{"text":"i","type":"printed"}},
     {{"text":"ntelligen","type":"handwritten"}},
     {{"text":"t.","type":"printed"}}]

RULE 3 — Part 2 (Multiple Choices) — MCQuestion
  • prompt: the printed question sentence; use '________' for any printed blank.
  • options: capture ALL four A/B/C/D option texts (printed).
  • handwritten_answer: the letter the student circled or wrote, or null.
  • DO NOT include the student's circled letter inside the prompt or options text.

RULE 4 — Part 3 (Matching) — MatchQuestion
  • Capture every word-bank item (letter + text) in part3_bank.
  • For each sentence: write the printed sentence in the "sentence" field,
    replacing the blank with '___'.
  • handwritten_answer: the letter written by the student in/near the blank, or null.

RULE 5 — No leaking
  • Handwritten words MUST NOT appear in any "printed"-typed token.
  • If you are unsure whether a token is printed or handwritten, prefer "handwritten"
    so the rule engine can safely discard it.

Return ONLY valid JSON. No markdown fences. No preamble. No trailing text.\
"""


# ═══════════════════════════════════════════════════════════════
# §3  PASS 1 — ASYNC VISION LLM CALL
# ═══════════════════════════════════════════════════════════════

def _encode_image(img_path: Path, max_long_edge: int = 1568) -> tuple[str, str]:
    """
    Load, optionally resize, and base64-encode the image as JPEG.
    Returns (media_type, base64_string) for use as an OpenAI data URL.
    GPT-4o vision works best at <= 1568px on the long edge.
    """
    with Image.open(img_path) as img:
        img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_long_edge:
            scale = max_long_edge / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
    return "image/jpeg", base64.b64encode(buf.getvalue()).decode()


async def pass1_extract(
    img_path: Path,
    api_key: str,
    model: str,
    base_url: str | None = None,
) -> QuizData:
    """
    Stage 1: Send image to OpenAI Vision with the explicit system prompt.
    Uses Structured Outputs (response_format=QuizData) to guarantee schema
    compliance. The SDK returns a fully validated Pydantic instance via
    completion.choices[0].message.parsed.
    Retries once if .parsed is None or an exception occurs.
    Set base_url for custom / OpenAI-compatible endpoints (e.g. RealGPT).
    """
    try:
        from openai import AsyncOpenAI
    except ImportError:
        sys.exit("[錯誤] 請先安裝: pip install openai")

    media_type, img_b64 = _encode_image(img_path)
    data_url = f"data:{media_type};base64,{img_b64}"

    client_kwargs: dict = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url

    # Claude models do not accept `temperature`
    is_claude = model.startswith("claude")
    extra_kwargs: dict = {} if is_claude else {"temperature": 0}

    async with AsyncOpenAI(**client_kwargs) as client:
        for attempt in range(2):
            try:
                completion = await client.beta.chat.completions.parse(
                    model=model,
                    max_tokens=4096,
                    **extra_kwargs,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": (
                                        "Extract the complete quiz content from this "
                                        "image and return the JSON object."
                                    ),
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": data_url,
                                        "detail": "high",
                                    },
                                },
                            ],
                        },
                    ],
                    response_format=QuizData,  # Structured Outputs → Pydantic
                )

                # Preferred path: SDK validates and returns Pydantic instance
                parsed = completion.choices[0].message.parsed
                if parsed is not None:
                    return parsed

                # Fallback: manual JSON parse from raw text content
                raw = (completion.choices[0].message.content or "").strip()
                if raw.startswith("```"):
                    lines = raw.splitlines()
                    raw = "\n".join(
                        lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
                    )
                data = json.loads(raw)
                return QuizData.model_validate(data)

            except Exception as exc:
                # 403 / AuthenticationError / PermissionDeniedError: 重試無意義，直接中止
                cls_name = exc.__class__.__name__
                is_fatal = (
                    "PermissionDenied" in cls_name
                    or "Authentication" in cls_name
                    or getattr(exc, "status_code", None) in (401, 403)
                )
                if is_fatal:
                    sys.exit(
                        f"[錯誤] API 拒絕存取 ({cls_name}): {exc}\n"
                        f"請確認 API Key 是否正確，以及所選模型是否有權限。"
                    )
                if attempt == 0:
                    print(
                        f"  ⚠ 第一次解析失敗 ({cls_name}): {exc}, 重試中..."
                    )
                    continue
                sys.exit(
                    f"[錯誤] OpenAI API 呼叫或 JSON 驗證失敗: {exc}\n"
                    f"請確認 API Key 與模型名稱是否正確。"
                )


# ═══════════════════════════════════════════════════════════════
# §4  PASS 2 — RULE-BASED RECONSTRUCTION
# ═══════════════════════════════════════════════════════════════

def _reconstruct_fill_blank(q: FillBlankQuestion) -> str:
    """
    Rule engine for Part 1:
    • Handwritten token run  →  strip text, insert '__________'
    • Printed tokens         →  keep as-is (include hint letters)
    • Concatenate without extra spaces; normalise double-spaces.
    """
    parts: list[str] = []
    i = 0
    tokens = q.tokens

    while i < len(tokens):
        tok = tokens[i]
        if tok.type == "printed":
            parts.append(tok.text)
            i += 1
        else:
            # Collect full consecutive handwritten run
            hw_len = 0
            while i < len(tokens) and tokens[i].type == "handwritten":
                hw_len += len(tokens[i].text)
                i += 1
            # Replace with underline blank (min 10 chars for visual clarity)
            parts.append("_" * max(10, hw_len))

    sentence = "".join(parts)
    # Collapse any run of underscores longer than 10 back to 10
    sentence = re.sub(r"_{11,}", "__________", sentence)
    # Remove double spaces (but keep single spaces)
    sentence = re.sub(r"  +", " ", sentence)
    # Remove space immediately before punctuation
    sentence = re.sub(r" ([.,;:!?])", r"\1", sentence)
    return sentence.strip()


def pass2_reconstruct(quiz: QuizData) -> dict:
    """
    Stage 2: Transform QuizData into clean, handwriting-free content.

    Returns a dict:
        unit        – unit header string
        part1_title – section title
        part1       – list of {"number": int, "sentence": str}
        part2_title – section title
        part2       – list of {"number", "prompt", "options": [{"letter","text"}]}
        part3_title – section title
        part3_bank  – list of {"letter", "text"}
        part3       – list of {"number", "sentence"}
    """
    clean: dict = {
        "unit":        quiz.unit,
        "part1_title": quiz.part1_title,
        "part2_title": quiz.part2_title,
        "part3_title": quiz.part3_title,
        "part1":       [],
        "part2":       [],
        "part3_bank":  [],
        "part3":       [],
    }

    # ── Part 1: replace handwritten fills with blanks ──
    for q in quiz.part1:
        clean["part1"].append({
            "number":   q.number,
            "sentence": _reconstruct_fill_blank(q),
        })

    # ── Part 2: discard handwritten_answer; keep printed prompt + options ──
    for q in quiz.part2:
        clean["part2"].append({
            "number":  q.number,
            "prompt":  q.prompt,
            "options": [{"letter": o.letter, "text": o.text} for o in q.options],
        })

    # ── Part 3: keep printed sentence (with ___) and word bank ──
    clean["part3_bank"] = [
        {"letter": b.letter, "text": b.text} for b in quiz.part3_bank
    ]
    for q in quiz.part3:
        clean["part3"].append({
            "number":   q.number,
            "sentence": q.sentence,
        })

    return clean


# ═══════════════════════════════════════════════════════════════
# §5  STAGE 3 — HTML GENERATION WITH CSS LAYOUT
# ═══════════════════════════════════════════════════════════════

# Map A→Ⓐ, B→Ⓑ, C→Ⓒ, D→Ⓓ, E→Ⓔ
_CIRCLE = {chr(ord("A") + i): chr(0x24B6 + i) for i in range(26)}


def _circled(letter: str) -> str:
    return _CIRCLE.get(letter.strip().upper(), letter.strip())


_CSS = """\
@page {
    size: A4;
    margin: 1.4cm 1.8cm 1.2cm 1.8cm;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html {
    zoom: 1.0;
}
body {
    font-family: "Times New Roman", "Georgia", serif;
    font-size: 11pt;
    line-height: 1.75;
    color: #111;
}
h1 {
    font-size: 13.5pt;
    font-weight: bold;
    text-align: center;
    margin-bottom: 3pt;
}
.subtitle {
    text-align: center;
    font-size: 9pt;
    color: #555;
    margin-bottom: 10pt;
}
h2 {
    font-size: 11pt;
    font-weight: bold;
    margin-top: 11pt;
    margin-bottom: 4pt;
    border-bottom: 1px solid #888;
    padding-bottom: 2pt;
    page-break-after: avoid;
}
.section {
    page-break-inside: avoid;
}
.q {
    margin: 3pt 0;
}
.paren {
    display: inline-block;
    border: 1px solid #333;
    min-width: 18pt;
    text-align: center;
    vertical-align: middle;
    margin-right: 3pt;
    padding: 0 2pt;
}
/* MC options: 4 columns by default; .cols-2 overrides to 2 columns */
.options {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    margin: 2pt 0 5pt 18pt;
    gap: 1pt 6pt;
}
.options.cols-2 {
    grid-template-columns: repeat(2, 1fr);
}
/* Word bank bordered box */
.word-bank {
    display: flex;
    flex-wrap: wrap;
    gap: 3pt 16pt;
    border: 1.5px solid #333;
    border-radius: 3pt;
    padding: 4pt 9pt;
    margin: 4pt 0 8pt 0;
    background: #fafafa;
    page-break-inside: avoid;
}
.bank-item {
    white-space: nowrap;
}
/* Blank underline in Part 3 sentences */
.blank {
    display: inline-block;
    border-bottom: 1px solid #333;
    min-width: 38pt;
    vertical-align: bottom;
}
"""


def generate_html(clean: dict) -> str:
    """Stage 3: Assemble clean A4-ready HTML from the reconstructed data."""
    parts: list[str] = []

    parts.append(
        f"""<!DOCTYPE html>
<html lang="zh-TW">
<head>
<meta charset="utf-8">
<style>
{_CSS}
</style>
</head>
<body>
<h1>{clean["unit"]}</h1>
"""
    )

    # ── Part 1 ──
    if clean["part1"]:
        parts.append(f'<div class="section">\n<h2>{clean["part1_title"]}</h2>\n')
        for q in clean["part1"]:
            parts.append(f'<div class="q">{q["sentence"]}</div>\n')
        parts.append('</div>\n')

    # ── Part 2 ──
    if clean["part2"]:
        parts.append(f'<div class="section">\n<h2>{clean["part2_title"]}</h2>\n')
        for q in clean["part2"]:
            # Use 2-column layout if any option text is long (> 14 chars)
            max_opt = max((len(o["text"]) for o in q["options"]), default=0)
            col_class = "cols-2" if max_opt > 14 else ""

            parts.append(
                f'<div class="q">'
                f'<span class="paren">&nbsp;&nbsp;&nbsp;</span>'
                f'{q["number"]}. {q["prompt"]}'
                f'</div>\n'
            )
            if q["options"]:
                parts.append(f'<div class="options {col_class}">\n')
                for opt in q["options"]:
                    circle = _circled(opt["letter"])
                    parts.append(f'  <div>{circle} {opt["text"]}</div>\n')
                parts.append("</div>\n")
        parts.append('</div>\n')

    # ── Part 3 ──
    if clean.get("part3_bank") or clean["part3"]:
        parts.append(f'<div class="section">\n<h2>{clean["part3_title"]}</h2>\n')

        if clean.get("part3_bank"):
            parts.append('<div class="word-bank">\n')
            for item in clean["part3_bank"]:
                circle = _circled(item["letter"])
                parts.append(
                    f'  <span class="bank-item">{circle} {item["text"]}</span>\n'
                )
            parts.append("</div>\n")

        for q in clean["part3"]:
            # Replace ___ with a styled underline span
            sentence_html = q["sentence"].replace(
                "___",
                '<span class="blank">&ensp;&ensp;&ensp;&ensp;</span>',
            )
            parts.append(
                f'<div class="q">{q["number"]}. {sentence_html}</div>\n'
            )
        parts.append('</div>\n')

    parts.append("</body>\n</html>")
    return "".join(parts)


# ═══════════════════════════════════════════════════════════════
# §6  PDF OUTPUT VIA WEASYPRINT
# ═══════════════════════════════════════════════════════════════

_GTK_CANDIDATES = [
    r"C:\Program Files\GTK3-Runtime Win64\bin",
    r"C:\Program Files\GTK3-Runtime\bin",
    r"C:\GTK\bin",
]

def _ensure_gtk_in_path() -> None:
    """Add GTK bin directory to the DLL search path (Windows-safe)."""
    import os
    for candidate in _GTK_CANDIDATES:
        if os.path.isdir(candidate):
            # os.add_dll_directory() is the only reliable way on Windows
            # to inject a DLL search path into an already-running process.
            try:
                os.add_dll_directory(candidate)
            except (AttributeError, OSError):
                pass
            # Also update PATH as fallback (helps ctypes.util.find_library)
            path_env = os.environ.get("PATH", "")
            if candidate not in path_env:
                os.environ["PATH"] = candidate + os.pathsep + path_env
            break


def html_to_pdf(html: str, out_path: Path) -> bool:
    """Convert HTML string to A4 PDF using WeasyPrint.
    Returns True on success, False if GTK / WeasyPrint is unavailable.
    """
    _ensure_gtk_in_path()
    try:
        from weasyprint import HTML
        HTML(string=html).write_pdf(str(out_path))
        print(f"  已輸出 PDF : {out_path.resolve()}")
        return True
    except ImportError:
        print(
            "  ⚠ WeasyPrint 未安裝，略過 PDF 輸出。\n"
            "    如需 PDF，請安裝 GTK3 runtime 後執行:\n"
            "    pip install weasyprint"
        )
        return False
    except OSError as exc:
        if "libgobject" in str(exc) or "libcairo" in str(exc) or "error 0x7e" in str(exc).lower():
            print(
                "  ⚠ 缺少 GTK runtime (libgobject)，略過 PDF 輸出。\n"
                "    請至 https://github.com/tschoonj/GTK-for-Windows-Runtime-Environment-Installer\n"
                "    下載安裝 GTK3 runtime，或改用「僅 HTML」格式。"
            )
            return False
        raise


# ═══════════════════════════════════════════════════════════════
# §7  ASYNC ORCHESTRATION
# ═══════════════════════════════════════════════════════════════

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


def collect_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in IMAGE_EXTS else []
    return sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)


async def process_one(
    img_path: Path,
    out_prefix: Path,
    api_key: str,
    model: str,
    fmt: str,
    base_url: str | None = None,
) -> None:
    """Full pipeline for a single image: Pass1 → Pass2 → HTML → PDF."""
    print(f"\n[{img_path.name}]")

    print("  Stage 1 — Vision LLM 擷取 & 標注 (Pass 1) ...")
    quiz_data = await pass1_extract(img_path, api_key, model, base_url=base_url)
    print(
        f"  ✓ Part1:{len(quiz_data.part1)} 題  "
        f"Part2:{len(quiz_data.part2)} 題  "
        f"Part3:{len(quiz_data.part3)} 題"
    )

    print("  Stage 2 — 手寫過濾 & 空格重建 (Pass 2, rule engine) ...")
    clean = pass2_reconstruct(quiz_data)

    print("  Stage 3 — HTML/CSS 排版 ...")
    html = generate_html(clean)

    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    if fmt in ("html", "both"):
        html_path = out_prefix.with_suffix(".html")
        html_path.write_text(html, encoding="utf-8")
        print(f"  已輸出 HTML: {html_path.resolve()}")

    if fmt in ("pdf", "both"):
        pdf_path = out_prefix.with_suffix(".pdf")
        ok = html_to_pdf(html, pdf_path)
        # GTK unavailable → fallback to HTML so output is not lost
        if not ok and fmt == "pdf":
            html_path = out_prefix.with_suffix(".html")
            html_path.write_text(html, encoding="utf-8")
            print(f"  (fallback) 已輸出 HTML: {html_path.resolve()}")


async def main_async(args: argparse.Namespace) -> None:
    images = collect_images(Path(args.input))
    if not images:
        sys.exit(f"[錯誤] 找不到圖片: {args.input}")
    print(f"找到 {len(images)} 張圖片，模型: {args.model}，格式: {args.fmt}")
    print("─" * 50)

    tasks = []
    for img_path in images:
        if args.output:
            if len(images) == 1:
                out_prefix = Path(args.output)
            else:
                out_prefix = Path(args.output) / img_path.stem
        else:
            out_prefix = img_path.with_suffix("")

        tasks.append(
            process_one(img_path, out_prefix, args.api_key, args.model, args.fmt,
                        base_url=args.base_url or None)
        )

    # Process concurrently (one API call per image in parallel)
    await asyncio.gather(*tasks)
    print("\n完成。")


# ═══════════════════════════════════════════════════════════════
# §8  CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-stage Vision LLM quiz extraction pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("input",  help="圖片路徑或資料夾")
    parser.add_argument("output", nargs="?", default=None,
                        help="輸出檔名前綴（預設與輸入同名，副檔名自動調整）")
    parser.add_argument(
        "--api-key", default=os.getenv("OPENAI_API_KEY", ""),
        dest="api_key", metavar="KEY",
        help="OpenAI API key（或設定 OPENAI_API_KEY 環境變數）",
    )
    parser.add_argument(
        "--base-url", default=os.getenv("OPENAI_BASE_URL", ""),
        dest="base_url", metavar="URL",
        help="自訂 OpenAI-compatible endpoint（或設定 OPENAI_BASE_URL）",
    )
    parser.add_argument(
        "--model", default="gpt-4o", metavar="MODEL",
        help="OpenAI 模型 (預設: gpt-4o)",
    )
    parser.add_argument(
        "--format", choices=["html", "pdf", "both"], default="both",
        dest="fmt", help="輸出格式（預設: both）",
    )

    args = parser.parse_args()

    if not args.api_key:
        sys.exit(
            "[錯誤] 請提供 --api-key 或設定環境變數:\n"
            "    set OPENAI_API_KEY=sk-...\n"
            "    python quiz_extractor.py ..."
        )

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()

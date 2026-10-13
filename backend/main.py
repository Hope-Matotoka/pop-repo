from __future__ import annotations

import base64
import io
import json
import os
import re
import statistics
import time
from datetime import datetime, timezone

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    import pytesseract
except ImportError:
    pytesseract = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_PDF_PAGES = 5
IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}

TESSERACT_CMD = None
# TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if TESSERACT_CMD and pytesseract is not None:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

AI_MODEL = os.getenv("AI_MODEL", "gpt-4o-mini")
AI_BASE_URL = os.getenv("AI_BASE_URL") or None
AI_API_KEY = os.getenv("AI_API_KEY") or os.getenv("OPENAI_API_KEY")
AI_TIMEOUT = float(os.getenv("AI_TIMEOUT", "45"))
AI_MAX_TOKENS = int(os.getenv("AI_MAX_TOKENS", "1500"))

AI_SYSTEM_PROMPT = """You are a forensic document examiner specializing in \
proof-of-payment (POP) tampering detection.

You will receive:
- The original uploaded image.
- An Error Level Analysis (ELA) heatmap of the same image.
- A metadata summary (EXIF, software, timestamps).
- Numeric ELA metrics.
- OCR-extracted fields (amounts, dates, reference numbers) and any rule failures.

Your task: decide whether this proof of payment has been TAMPERED WITH.

Focus specifically on:
1. Text rendering inconsistencies: mixed fonts, uneven baselines, different
   antialiasing, letters that do not match the surrounding typeface.
2. Amount / reference / date regions: sharp rectangular edges, colour shifts
   behind text, or ELA bright spots around numbers.
3. Copy-paste indicators: a region whose ELA brightness is different.
4. Mismatched or stripped metadata.
5. Layout anomalies.
6. Multiple conflicting values for the same field (two different amounts) — this \
   is a very strong indicator of an edited document.

Rules:
- Only report tampering you can point to visually. Do not speculate.
- A clean ELA heatmap with clean typography is a PASS.

Return STRICT JSON only, no markdown, matching exactly:
{
  "tampering_detected": boolean,
  "confidence": integer 0-100,
  "findings": [string],
  "reasoning": string
}
"""

EDITING_APPS = {
    "canva", "photoshop", "gimp", "illustrator", "figma", "picsart", "pixlr",
    "affinity", "inkscape", "paint.net", "coreldraw", "sketch", "procreate",
    "photopea", "snapseed", "lightroom", "preview", "snipping tool",
    "greenshot", "sharex", "word", "libreoffice", "powerpoint", "excel",
    "google docs", "chrome", "firefox", "whatsapp", "telegram", "signal",
    "facebook", "instagram",
}

CAMERA_HINT_TAGS = {
    "Make", "Model", "FNumber", "ExposureTime", "ISOSpeedRatings",
    "FocalLength", "LensModel", "DateTimeOriginal",
}

app = FastAPI(title="POP Verifier", version="5.8")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def score(value: float) -> int:
    return max(0, min(100, round(value)))


def _resize(image: Image.Image, max_side: int) -> Image.Image:
    if max(image.size) <= max_side:
        return image
    ratio = max_side / max(image.size)
    return image.resize((round(image.width * ratio), round(image.height * ratio)))


# ---------------------------------------------------------------------------
# ELA + heatmap + region detection
# ---------------------------------------------------------------------------

def ela_heatmap(image: Image.Image) -> Image.Image:
    rgb = _resize(image.convert("RGB"), 1280)
    buffer = io.BytesIO()
    rgb.save(buffer, "JPEG", quality=90)
    buffer.seek(0)
    recompressed = Image.open(buffer).convert("RGB")
    diff = ImageChops.difference(rgb, recompressed)
    return diff.point(lambda p: min(255, p * 15)).convert("RGB")


def _ela_regions(image: Image.Image, window: int = 64) -> list[dict]:
    try:
        heatmap = ela_heatmap(image).convert("L")
        arr = np.array(heatmap, dtype=np.float32)
    except Exception:
        return []

    h, w = arr.shape
    if h < window or w < window:
        return []

    global_mean = float(arr.mean())
    global_std = float(arr.std())
    threshold = max(25.0, global_mean + 2.0 * global_std)

    step = max(window // 2, 16)
    suspicious: list[dict] = []
    for y in range(0, h - window + 1, step):
        for x in range(0, w - window + 1, step):
            patch = arr[y:y + window, x:x + window]
            patch_mean = float(patch.mean())
            if patch_mean > threshold:
                suspicious.append({
                    "x": x / w, "y": y / h,
                    "w": window / w, "h": window / h,
                    "brightness": round(patch_mean, 2),
                })

    suspicious.sort(key=lambda r: r["brightness"], reverse=True)

    merged: list[dict] = []
    for region in suspicious:
        if any(
            abs(region["x"] - m["x"]) < 0.08 and abs(region["y"] - m["y"]) < 0.08
            for m in merged
        ):
            continue
        merged.append(region)
        if len(merged) >= 8:
            break
    return merged


def ela(image: Image.Image):
    rgb = _resize(image.convert("RGB"), 1600)

    compressed = io.BytesIO()
    rgb.save(compressed, "JPEG", quality=90)
    compressed.seek(0)
    recompressed = Image.open(compressed).convert("RGB")

    diff = ImageChops.difference(rgb, recompressed)
    gray = ImageOps.grayscale(diff)
    pixels = list(gray.getdata())

    mean_difference = statistics.fmean(pixels)
    high_difference = sum(p >= 32 for p in pixels) / len(pixels)

    regions = _ela_regions(image)
    region_penalty = min(1.0, len(regions) / 8.0)

    anomaly = min(
        1.0,
        (mean_difference / 25.0) * 0.35
        + high_difference * 0.30
        + region_penalty * 0.35,
    )

    return score(100 - anomaly * 100), {
        "mean_difference": round(mean_difference, 3),
        "high_difference_ratio": round(high_difference, 5),
        "suspicious_regions": len(regions),
        "regions": regions,
    }


# ---------------------------------------------------------------------------
# OCR + field validation
# ---------------------------------------------------------------------------

AMOUNT_PATTERN = re.compile(r"(?:R|ZAR)\s?([\d][\d,\s]*\.\d{2})")
DATE_PATTERNS = [
    re.compile(r"\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4})\b", re.I),
    re.compile(r"\b(\d{4}[-/]\d{2}[-/]\d{2})\b"),
    re.compile(r"\b(\d{1,2}[-/]\d{1,2}[-/]\d{4})\b"),
]
REF_PATTERN = re.compile(r"\b([A-Z0-9]{8,20})\b")
DATE_FORMATS = [
    "%d %B %Y", "%d %b %Y", "%d %B. %Y", "%d %b. %Y",
    "%Y-%m-%d", "%Y/%m/%d",
    "%d/%m/%Y", "%d-%m-%Y",
]


def ocr_available() -> bool:
    return pytesseract is not None


def extract_ocr_text(image: Image.Image) -> str:
    if pytesseract is None:
        return ""
    try:
        return pytesseract.image_to_string(image.convert("RGB"), lang="eng")
    except Exception:
        return ""


def find_text_boxes(image: Image.Image) -> list[dict]:
    """PyTesseract: Groups fragmented words into single line-level bounding boxes."""
    if pytesseract is None:
        return []
    try:
        data = pytesseract.image_to_data(
            image.convert("RGB"),
            output_type=pytesseract.Output.DICT,
        )
    except Exception:
        return []

    lines = {}
    for i in range(len(data.get("text", []))):
        text = (data["text"][i] or "").strip()
        if not text:
            continue
        try:
            conf = float(data["conf"][i])
        except (KeyError, ValueError, TypeError):
            conf = 0
        if conf < 10:
            continue

        # Group words belonging to the same block, paragraph, and line
        line_id = f"{data['block_num'][i]}_{data['par_num'][i]}_{data['line_num'][i]}"
        x, y = int(data["left"][i]), int(data["top"][i])
        w, h = int(data["width"][i]), int(data["height"][i])

        if line_id not in lines:
            lines[line_id] = {
                "text": text,
                "x_min": x, "y_min": y,
                "x_max": x + w, "y_max": y + h,
                "conf_list": [conf]
            }
        else:
            lines[line_id]["text"] += f" {text}"
            lines[line_id]["x_min"] = min(lines[line_id]["x_min"], x)
            lines[line_id]["y_min"] = min(lines[line_id]["y_min"], y)
            lines[line_id]["x_max"] = max(lines[line_id]["x_max"], x + w)
            lines[line_id]["y_max"] = max(lines[line_id]["y_max"], y + h)
            lines[line_id]["conf_list"].append(conf)

    boxes: list[dict] = []
    for line in lines.values():
        boxes.append({
            "text": line["text"],
            "x": line["x_min"],
            "y": line["y_min"],
            "w": line["x_max"] - line["x_min"],
            "h": line["y_max"] - line["y_min"],
            "conf": sum(line["conf_list"]) / len(line["conf_list"]),
        })
    return boxes


def extract_fields(text: str) -> dict:
    lines = [l.strip() for l in text.splitlines() if l.strip()]

    amounts: list[float] = []
    for raw in AMOUNT_PATTERN.findall(text):
        cleaned = raw.replace(",", "").replace(" ", "")
        try:
            amounts.append(float(cleaned))
        except ValueError:
            continue

    dates: list[str] = []
    for pattern in DATE_PATTERNS:
        dates.extend(m.strip() for m in pattern.findall(text))

    reference = None
    for i, line in enumerate(lines):
        if re.search(r"\bref(?:erence)?\b", line, re.I):
            candidates = REF_PATTERN.findall(line)
            if not candidates and i + 1 < len(lines):
                candidates = REF_PATTERN.findall(lines[i + 1])
            if candidates:
                reference = candidates[0]
                break

    return {
        "raw_text": text,
        "amounts": amounts,
        "dates": dates,
        "reference": reference,
        "line_count": len(lines),
        "char_count": len(text),
    }


def _parse_date(text: str):
    text = text.strip().rstrip(".")
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def validate_fields(fields: dict, is_pdf: bool = False) -> list[str]:
    issues: list[str] = []

    amounts = fields.get("amounts", [])
    if not amounts:
        issues.append("No payment amount found in the document.")
    else:
        for value in amounts:
            if value <= 0:
                issues.append(f"Amount R{value:.2f} is not positive.")
            elif value > 1_000_000:
                issues.append(f"Amount R{value:.2f} is unusually large.")
        distinct = sorted(set(round(a, 2) for a in amounts))
        if len(distinct) > 1:
            issues.append(
                "CONFLICTING AMOUNTS: "
                + " and ".join(f"R{v:.2f}" for v in distinct)
                + " both appear in the document — a strong indicator of an edited amount."
            )

    dates = fields.get("dates", [])
    if not dates:
        issues.append("No date found in the document.")
    else:
        for d in dates:
            parsed = _parse_date(d)
            if parsed is None:
                issues.append(f"Date '{d}' is not in a recognised format.")
            else:
                if parsed > datetime.now():
                    issues.append(f"Date '{d}' is in the future.")
                if parsed.year < 2000:
                    issues.append(f"Date '{d}' predates modern banking apps.")

    ref = fields.get("reference")
    if not ref:
        issues.append("No reference number found.")
    elif len(ref) < 6:
        issues.append(f"Reference '{ref}' is unusually short.")

    if not is_pdf:
        if fields.get("char_count", 0) < 30:
            issues.append("Very little text detected — may be cropped or fake.")
        if fields.get("line_count", 0) < 4:
            issues.append("Screenshot has almost no readable text.")

    return issues


def _has_conflict(issues: list[str]) -> bool:
    return any(
        "conflict" in str(i).lower() or "conflicting" in str(i).lower()
        for i in issues
    )


def ocr_score(fields: dict, is_pdf: bool = False) -> int:
    issues = validate_fields(fields, is_pdf=is_pdf)
    base = 100 - len(issues) * 18
    if _has_conflict(issues):
        base = min(base, 25)
    return max(0, base)


# ---------------------------------------------------------------------------
# Field annotations — decide WHAT to highlight and HOW
# ---------------------------------------------------------------------------

def _boxes_for_amount(text_boxes: list[dict], value: float) -> list[dict]:
    if value is None or value <= 0:
        return []
        
    val_str_cents = f"{value:.2f}"
    val_str_int = str(int(value))
    
    matches = []
    for box in text_boxes:
        raw = box.get("text", "").strip()
        clean_raw = re.sub(r"[^\d\.]", "", raw.replace(",", ""))
        
        if not clean_raw:
            continue
            
        if clean_raw == val_str_cents or clean_raw == val_str_int:
            matches.append(box)
        elif val_str_cents in raw or (val_str_int in raw and len(val_str_int) >= 3):
            matches.append(box)
            
    return matches


def _boxes_for_text(text_boxes: list[dict], needle: str) -> list[dict]:
    if not needle:
        return []
    
    needle_str = str(needle).lower()
    tokens = [re.sub(r"[^\w]", "", t) for t in re.split(r'[\s/\\-]', needle_str)]
    tokens = [t for t in tokens if len(t) >= 2]
    
    if not tokens:
        tokens = [re.sub(r"[^\w]", "", needle_str)]
        
    needle_clean = re.sub(r"[^\w]", "", needle_str)
        
    matches = []
    for box in text_boxes:
        raw = box.get("text", "").lower()
        clean_raw = re.sub(r"[^\w]", "", raw)
        
        if not clean_raw:
            continue
            
        if len(needle_clean) >= 4 and needle_clean in clean_raw:
            matches.append(box)
            continue
            
        for token in tokens:
            if clean_raw == token:
                matches.append(box)
                break
            elif len(token) >= 4 and token in clean_raw:
                matches.append(box)
                break
    return matches


def build_field_annotations(ocr_fields: dict) -> list[dict]:
    annotations: list[dict] = []

    amounts = ocr_fields.get("amounts", []) or []
    distinct_amounts = sorted(set(round(a, 2) for a in amounts))
    amounts_conflict = len(distinct_amounts) > 1
    for value in distinct_amounts:
        annotations.append({
            "value": value,
            "severity": "high" if amounts_conflict else "info",
        })

    dates = ocr_fields.get("dates", []) or []
    distinct_dates = list(dict.fromkeys(dates))
    # We no longer flag dates as conflicts
    for date_str in distinct_dates:
        annotations.append({
            "text": date_str,
            "severity": "info",
        })

    return annotations


# ---------------------------------------------------------------------------
# Annotation — findings header + circles + labelled field boxes
# ---------------------------------------------------------------------------

def _load_font(size: int):
    candidates = [
        "C:\\Windows\\Fonts\\segoeui.ttf",
        "C:\\Windows\\Fonts\\arial.ttf",
        "C:\\Windows\\Fonts\\calibri.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "arial.ttf",
        "DejaVuSans.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default()
    except Exception:
        return None


_SEV_ORDER = {"high": 0, "medium": 1, "info": 2, "": 3}


def annotate_image(
    image: Image.Image,
    ela_regions: list[dict],
    text_boxes: list[dict] | None = None,
    field_annotations: list[dict] | None = None,
    findings: list[dict] | None = None,
    verdict: str = "investigate",
    overall_score: int = 0,
    output_max: int = 1400,
) -> Image.Image:
    img_only = _resize(image.convert("RGB"), output_max)
    img_w, img_h = img_only.size

    findings = findings or []
    sorted_findings = sorted(
        findings,
        key=lambda f: _SEV_ORDER.get((f.get("severity") or "info").lower(), 3),
    )
    show_findings = sorted_findings[:8]

    is_pass = (verdict or "").lower() == "passed"
    accent = (255, 212, 0) if is_pass else (255, 77, 77)

    title_h = 34
    sub_h = 22
    row_h = 22
    pad_top = 12
    pad_bottom = 12
    header_h = pad_top + title_h + sub_h + max(1, len(show_findings)) * row_h + pad_bottom

    canvas = Image.new("RGB", (img_w, img_h + header_h), (10, 10, 10))
    canvas.paste(img_only, (0, header_h))
    draw = ImageDraw.Draw(canvas)

    font_title = _load_font(22)
    font_sub = _load_font(14)
    font_body = _load_font(14)
    font_pill = _load_font(14)

    title_text = (
        "POP VERIFY  —  "
        + (verdict or "").upper()
        + f"  —  {overall_score}/100"
    )
    draw.text((14, pad_top), title_text, fill=accent, font=font_title)

    sub_text = f"Findings ({len(findings)}):"
    draw.text((14, pad_top + title_h), sub_text, fill=(180, 180, 180), font=font_sub)

    sev_colors = {
        "high": (255, 77, 77),
        "medium": (255, 159, 26),
        "info": (140, 140, 140),
    }
    y = pad_top + title_h + sub_h
    for f in show_findings:
        sev = (f.get("severity") or "info").lower()
        kind = (f.get("kind") or "").lower()
        raw_msg = str(f.get("message", ""))
        msg = raw_msg if len(raw_msg) <= 95 else raw_msg[:92] + "…"

        bullet_color = sev_colors.get(sev, (200, 200, 200))
        if sev == "high":
            draw.polygon(
                [(18, y + 4), (26, y + 18), (10, y + 18)],
                fill=bullet_color,
            )
        else:
            draw.ellipse([(16, y + 6), (24, y + 14)], fill=bullet_color)

        prefix = f"[{kind.upper()}] " if kind else ""
        text_fill = (255, 220, 220) if sev == "high" else (225, 225, 225)
        draw.text((32, y), prefix + msg, fill=text_fill, font=font_body)
        y += row_h

    draw.line(
        [(0, header_h - 2), (img_w, header_h - 2)],
        fill=accent, width=2,
    )

    for idx, region in enumerate(ela_regions, start=1):
        x1 = int(region["x"] * img_w)
        y1 = int(header_h + region["y"] * img_h)
        x2 = int((region["x"] + region["w"]) * img_w)
        y2 = int(header_h + (region["y"] + region["h"]) * img_h)
        pad = 5
        draw.rectangle(
            [max(0, x1 - pad), max(header_h, y1 - pad),
             min(img_w - 1, x2 + pad), min(header_h + img_h - 1, y2 + pad)],
            outline=(255, 45, 45), width=4,
        )

    if text_boxes and field_annotations:
        scale_x = img_w / image.width
        scale_y = img_h / image.height

        for ann in field_annotations:
            severity = (ann.get("severity") or "info").lower()

            if "value" in ann and ann["value"] is not None:
                boxes = _boxes_for_amount(text_boxes, ann["value"])
            elif "text" in ann and ann["text"]:
                boxes = _boxes_for_text(text_boxes, ann["text"])
            else:
                boxes = []

            # Filter out boxes located in the bottom 12% of the page
            boxes = [b for b in boxes if b["y"] < image.height * 0.88]

            if not boxes:
                continue

            if severity != "high" and ela_regions:
                for box in boxes:
                    center_x = (box["x"] + box["w"] / 2) / max(image.width, 1)
                    center_y = (box["y"] + box["h"] / 2) / max(image.height, 1)
                    if any(
                        region["x"] <= center_x <= region["x"] + region["w"]
                        and region["y"] <= center_y <= region["y"] + region["h"]
                        for region in ela_regions
                    ):
                        severity = "medium"
                        break

            if severity == "high":
                color = (255, 45, 45)
            elif severity == "medium":
                color = (255, 159, 26)
            else:
                color = (255, 165, 0)

            for box in boxes:
                bx = int(box["x"] * scale_x)
                by = int(box["y"] * scale_y) + header_h
                bw = int(box["w"] * scale_x)
                bh = int(box["h"] * scale_y)
                pad = 4

                draw.rectangle(
                    [bx - pad, by - pad, bx + bw + pad, by + bh + pad],
                    outline=color, width=3,
                )

    return canvas


def image_to_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

def image_metadata(image: Image.Image, filename: str = "") -> dict:
    names = {
        271: "Make", 272: "Model", 305: "Software", 306: "DateTime",
        274: "Orientation", 282: "XResolution", 283: "YResolution",
        36867: "DateTimeOriginal", 36868: "DateTimeDigitized",
    }

    exif = image.getexif()
    values = {names.get(tag, str(tag)): str(value) for tag, value in exif.items()}
    info = " ".join(str(v) for v in image.info.values()).lower()
    all_text = (str(values) + " " + info).lower()

    editing_detected = any(word in all_text for word in EDITING_APPS)

    lname = filename.lower()
    screenshot_detected = (
        "screenshot" in all_text
        or lname.startswith("screenshot")
        or "screencapture" in lname
        or "screen shot" in lname
    )

    return {
        "has_exif": bool(exif),
        "fields": sorted(values.keys()),
        "values": values,
        "software": values.get("Software", ""),
        "editing_detected": editing_detected,
        "screenshot_detected": screenshot_detected,
    }


def pdf_metadata(document) -> dict:
    data = document.metadata or {}
    combined = " ".join(
        str(data.get(k) or "")
        for k in ["creator", "producer", "title", "author"]
    ).lower()

    return {
        "title": data.get("title", "") or "",
        "author": data.get("author", "") or "",
        "creator": data.get("creator", "") or "",
        "producer": data.get("producer", "") or "",
        "created": data.get("creationDate", "") or "",
        "modified": data.get("modDate", "") or "",
        "has_exif": False,
        "fields": [],
        "values": {},
        "software": data.get("creator", "") or data.get("producer", "") or "",
        "editing_detected": any(word in combined for word in EDITING_APPS),
        "screenshot_detected": False,
    }


def metadata_score(meta: dict, filename: str = "", is_pdf: bool = False) -> int:
    if meta.get("editing_detected"):
        return 20

    if is_pdf:
        base = 78
        if not meta.get("creator") and not meta.get("producer"):
            base -= 20
        created, modified = meta.get("created"), meta.get("modified")
        if created and modified and modified > created:
            base -= 15
        return score(base)

    if meta.get("screenshot_detected"):
        return 80

    if not meta.get("has_exif"):
        return 55

    fields = set(meta.get("fields", []))
    if not (fields & CAMERA_HINT_TAGS):
        return 65

    return score(82 - (15 if meta.get("software") else 0))


# ---------------------------------------------------------------------------
# AI forensic examiner
# ---------------------------------------------------------------------------

_client = None


def ai_client():
    global _client
    if OpenAI is None or not AI_API_KEY:
        return None
    if _client is None:
        kwargs = {"api_key": AI_API_KEY, "timeout": AI_TIMEOUT}
        if AI_BASE_URL:
            kwargs["base_url"] = AI_BASE_URL
        _client = OpenAI(**kwargs)
    return _client


def _png_b64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, "PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


AI_UNAVAILABLE = {
    "available": False,
    "tampering_detected": False,
    "confidence": 0,
    "findings": [],
    "reasoning": "AI forensic model is not configured.",
    "model": None,
}


def ai_forensics(image, meta, ela_metrics, extra_context="") -> dict:
    client = ai_client()
    if client is None:
        return dict(AI_UNAVAILABLE)

    original = _resize(image.convert("RGB"), 1280)
    heatmap = ela_heatmap(image)

    user_text = (
        "Analyze this proof of payment.\n\n"
        f"Metadata:\n{json.dumps(meta, indent=2, default=str)}\n\n"
        f"ELA metrics:\n{json.dumps(ela_metrics, indent=2)}\n"
    )
    if extra_context:
        user_text += f"\nAdditional context:\n{extra_context}\n"
    user_text += (
        "\nThe first image is the original. The second is the amplified ELA "
        "heatmap. Return only the JSON object described in the system prompt."
    )

    last_error = None
    response = None
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=AI_MODEL,
                temperature=0,
                max_tokens=AI_MAX_TOKENS,
                messages=[
                    {"role": "system", "content": AI_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_text},
                            {"type": "image_url",
                             "image_url": {"url": f"data:image/png;base64,{_png_b64(original)}",
                                           "detail": "high"}},
                            {"type": "image_url",
                             "image_url": {"url": f"data:image/png;base64,{_png_b64(heatmap)}",
                                           "detail": "high"}},
                        ],
                    },
                ],
            )
            last_error = None
            break
        except Exception as exc:
            last_error = exc
            msg = str(exc)
            if any(k in msg for k in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")):
                time.sleep(2 ** attempt)
                continue
            break

    if last_error is not None:
        result = dict(AI_UNAVAILABLE)
        result["reasoning"] = f"AI forensic call failed: {last_error}"
        return result

    raw = (response.choices[0].message.content or "").strip()
    if not raw:
        result = dict(AI_UNAVAILABLE)
        result["reasoning"] = "AI returned no content."
        return result

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end == -1:
            result = dict(AI_UNAVAILABLE)
            result["reasoning"] = "AI returned non-JSON output."
            return result
        try:
            parsed = json.loads(raw[start:end + 1])
        except json.JSONDecodeError:
            result = dict(AI_UNAVAILABLE)
            result["reasoning"] = "AI returned malformed JSON."
            return result

    return {
        "available": True,
        "tampering_detected": bool(parsed.get("tampering_detected", False)),
        "confidence": score(parsed.get("confidence", 50)),
        "findings": [str(f) for f in parsed.get("findings", [])][:10],
        "reasoning": str(parsed.get("reasoning", ""))[:2000],
        "model": AI_MODEL,
    }


def ai_score(ai_result: dict) -> int:
    if not ai_result.get("available"):
        return 50
    confidence = ai_result.get("confidence", 0)
    if ai_result.get("tampering_detected"):
        return score(100 - confidence)
    return 100


# ---------------------------------------------------------------------------
# Decision — with HARD FAIL on conflicts
# ---------------------------------------------------------------------------

def decide(
    ela_value: int,
    ocr_value: int,
    meta_value: int,
    ai_result: dict,
    meta: dict,
    extra_issues=(),
):
    ai_value = ai_score(ai_result)
    ai_available = ai_result.get("available", False)

    if ai_available:
        overall = round(
            ela_value * 0.30 + ocr_value * 0.35
            + meta_value * 0.15 + ai_value * 0.20
        )
    else:
        overall = round(
            ela_value * 0.45 + ocr_value * 0.45 + meta_value * 0.10
        )

    issues = list(extra_issues)
    issues.extend(ai_result.get("findings", []))

    if not ai_available:
        issues.append("AI examiner unavailable — verdict relies on ELA + OCR.")
    if ela_value < 55:
        issues.append("ELA found stronger-than-usual recompression differences.")
    if ocr_value < 60:
        issues.append("Extracted fields failed consistency checks.")
    if meta_value < 60:
        issues.append("Metadata consistency was low.")
    if meta.get("editing_detected"):
        issues.append("Known editing/design software metadata was detected.")
    if ai_result.get("tampering_detected"):
        issues.append(
            f"AI flagged tampering (confidence {ai_result.get('confidence', 0)}%)."
        )

    has_conflict = _has_conflict(list(extra_issues))

    valid = (
        overall >= 70
        and ela_value >= 55
        and ocr_value >= 60
        and not has_conflict
        and not meta.get("editing_detected")
        and not ai_result.get("tampering_detected", False)
    )
    return valid, score(overall), issues


# ---------------------------------------------------------------------------
# Structured report builder
# ---------------------------------------------------------------------------

def build_report(
    ela_value: int,
    ela_details: dict,
    ocr_value: int,
    ocr_fields: dict,
    ocr_issues: list[str],
    meta_value: int,
    meta: dict,
    ai_result: dict,
    overall: int,
    valid: bool,
) -> dict:
    findings: list[dict] = []

    def add(kind: str, severity: str, message: str):
        findings.append({"kind": kind, "severity": severity, "message": message})

    regions = ela_details.get("suspicious_regions", 0)
    if regions >= 3:
        add("ela", "high",
            f"{regions} bright ELA regions detected — possible pasted/edited areas; manual review is required.")
    elif regions > 0:
        add("ela", "medium",
            f"{regions} minor ELA hotspot(s) detected — worth a closer look; this is not proof of editing.")
    else:
        add("ela", "info",
            "ELA heatmap is uniform — no localised recompression hotspots.")
    if ela_details.get("high_difference_ratio", 0) > 0.02:
        add("ela", "medium",
            "A significant portion of pixels differ strongly from the re-saved copy.")

    if ocr_issues:
        for issue in ocr_issues:
            sev = "high" if ("conflict" in issue.lower() or "conflicting" in issue.lower()) else "medium"
            add("ocr", sev, issue)
    else:
        add("ocr", "info", "OCR fields (amount, date, reference) all passed validation.")
    if ocr_fields.get("amounts"):
        add("ocr", "info",
            "Detected amount(s): "
            + ", ".join(f"R{a:.2f}" for a in ocr_fields["amounts"]) + ".")
    if ocr_fields.get("dates"):
        add("ocr", "info",
            "Detected date(s): " + ", ".join(ocr_fields["dates"]) + ".")
    if ocr_fields.get("reference"):
        add("ocr", "info", f"Detected reference: {ocr_fields['reference']}.")

    if meta.get("editing_detected"):
        add("metadata", "high",
            f"Editing/design software in metadata: "
            f"{meta.get('software') or 'unknown'}.")
    elif meta.get("screenshot_detected"):
        add("metadata", "info",
            "Source is a screenshot — missing EXIF is expected, not suspicious.")
    elif not meta.get("has_exif"):
        add("metadata", "medium",
            "No EXIF metadata present — could be a re-share or a stripped file.")
    else:
        add("metadata", "info", "EXIF metadata present and consistent.")

    if ai_result.get("available"):
        if ai_result.get("tampering_detected"):
            add("ai", "high",
                f"AI examiner flagged tampering "
                f"(confidence {ai_result.get('confidence', 0)}%).")
        else:
            add("ai", "info", "AI examiner found no visual signs of tampering.")
        for finding in ai_result.get("findings", [])[:5]:
            add("ai", "medium", finding)
    else:
        add("ai", "info", "AI examiner was unavailable for this scan.")

    return {
        "verdict": "passed" if valid else "investigate",
        "overall_score": overall,
        "summary": (
            f"Scores — ELA {ela_value}, OCR {ocr_value}, "
            f"Metadata {meta_value}, AI {ai_score(ai_result)}."
        ),
        "findings": findings,
    }


# ---------------------------------------------------------------------------
# PDF analysis
# ---------------------------------------------------------------------------

def pdf_forensics(document) -> list[str]:
    issues = []
    try:
        if document.xref_length() > 6 * max(document.page_count, 1):
            issues.append("PDF has many incremental revisions.")
    except Exception:
        pass

    for index in range(min(document.page_count, MAX_PDF_PAGES)):
        try:
            page = document.load_page(index)
            fonts = {
                span["font"]
                for block in page.get_text("dict")["blocks"]
                if block.get("type") == 0
                for line in block["lines"]
                for span in line["spans"]
            }
            if len(fonts) > 6:
                issues.append(f"Page {index + 1} uses {len(fonts)} distinct fonts.")
            if page.get_images() and page.get_text().strip():
                issues.append(f"Page {index + 1} mixes text and image overlays.")
        except Exception:
            continue
    return issues


def get_pdf_native_text_boxes(page, scale: float = 2.0) -> list[dict]:
    """PyMuPDF: Extracts text line-by-line natively to guarantee perfect bounding boxes."""
    boxes = []
    try:
        page_dict = page.get_text("dict")
        for block in page_dict.get("blocks", []):
            if block.get("type") == 0:  # 0 means text block
                for line in block.get("lines", []):
                    # Combine all spans (font styles) in the line
                    text = " ".join([span.get("text", "").strip() for span in line.get("spans", [])])
                    text = text.strip()
                    if text:
                        x0, y0, x1, y1 = line["bbox"]
                        boxes.append({
                            "text": text,
                            "x": int(x0 * scale),
                            "y": int(y0 * scale),
                            "w": int((x1 - x0) * scale),
                            "h": int((y1 - y0) * scale),
                            "conf": 100
                        })
    except Exception:
        pass
    return boxes


def analyze_pdf(data: bytes):
    if fitz is None:
        raise HTTPException(500, "PDF support is unavailable. Install PyMuPDF.")

    try:
        document = fitz.open(stream=data, filetype="pdf")
    except Exception:
        raise HTTPException(400, "The uploaded PDF could not be opened.")

    if document.page_count == 0:
        document.close()
        raise HTTPException(400, "The PDF contains no pages.")

    meta = pdf_metadata(document)
    meta_value = metadata_score(meta, is_pdf=True)
    structural_issues = pdf_forensics(document)

    page_count = document.page_count
    pages_to_analyze = min(page_count, MAX_PDF_PAGES)

    page_images: list[Image.Image] = []
    embedded_text_per_page: list[str] = []
    pdf_boxes_per_page: list[list[dict]] = []
    
    for index in range(pages_to_analyze):
        page = document.load_page(index)
        pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        page_images.append(
            Image.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples)
        )
        pdf_boxes_per_page.append(get_pdf_native_text_boxes(page, scale=2.0))
        try:
            embedded_text_per_page.append(page.get_text() or "")
        except Exception:
            embedded_text_per_page.append("")
    document.close()

    ela_scores: list[int] = []
    ela_details_per_page: list[dict] = []
    for img in page_images:
        e, details = ela(img)
        ela_scores.append(e)
        ela_details_per_page.append(details)

    ela_value = score(statistics.fmean(ela_scores)) if ela_scores else 0
    ela_details_combined = {
        "pages": ela_details_per_page,
        "mean_ela_score": ela_value,
        "suspicious_regions": sum(
            d.get("suspicious_regions", 0) for d in ela_details_per_page
        ),
    }

    combined_text = "\n".join(t for t in embedded_text_per_page if t.strip())
    ocr_source = "embedded"
    
    if combined_text.strip() and pdf_boxes_per_page and pdf_boxes_per_page[0]:
        text_boxes = pdf_boxes_per_page[0]
    elif page_images and ocr_available():
        combined_text = extract_ocr_text(page_images[0])
        ocr_source = "tesseract"
        text_boxes = find_text_boxes(page_images[0])
    else:
        text_boxes = []

    fields = extract_fields(combined_text)
    ocr_issues = validate_fields(fields, is_pdf=True)
    ocr_value = ocr_score(fields, is_pdf=True)

    ai_result = dict(AI_UNAVAILABLE)
    if page_images:
        ai_result = ai_forensics(
            page_images[0],
            meta,
            {
                "page_1_ela": ela_details_per_page[0],
                "pages_analyzed": pages_to_analyze,
                "mean_ela_score": ela_value,
            },
            extra_context=(
                f"PDF with {page_count} pages ({pages_to_analyze} analyzed). "
                f"Structural issues: {structural_issues or 'none'}. "
                f"OCR source: {ocr_source}. "
                f"Amounts={fields['amounts']}, dates={fields['dates']}, "
                f"reference={fields['reference']}."
            ),
        )

    valid, overall, issues = decide(
        ela_value, ocr_value, meta_value,
        ai_result, meta,
        extra_issues=structural_issues + ocr_issues,
    )

    report = build_report(
        ela_value, ela_details_combined, ocr_value, fields, ocr_issues,
        meta_value, meta, ai_result, overall, valid,
    )

    annotated_b64 = None
    if page_images:
        regions = ela_details_per_page[0].get("regions", [])
        field_annotations = build_field_annotations(fields)
        annotated = annotate_image(
            page_images[0],
            regions,
            text_boxes,
            field_annotations,
            findings=report["findings"],
            verdict=report["verdict"],
            overall_score=report["overall_score"],
        )
        annotated_b64 = image_to_data_url(annotated)

    return {
        "valid": valid,
        "decision": "passed" if valid else "investigate",
        "overall_score": overall,
        "scores": {
            "ela": ela_value,
            "ocr": ocr_value,
            "metadata": meta_value,
            "ai": ai_score(ai_result),
        },
        "ai": ai_result,
        "ocr": fields,
        "ocr_issues": ocr_issues,
        "ocr_source": ocr_source,
        "file": {
            "kind": "pdf",
            "page_count": page_count,
            "pages_analyzed": pages_to_analyze,
            "width": page_images[0].width if page_images else 0,
            "height": page_images[0].height if page_images else 0,
        },
        "metadata": meta,
        "issues": issues,
        "report": {**report, "annotated_image": annotated_b64},
    }


# ---------------------------------------------------------------------------
# Image pipeline
# ---------------------------------------------------------------------------

def analyze_image(image: Image.Image, filename: str, run_ai: bool = True) -> dict:
    ela_value, ela_details = ela(image)

    meta = image_metadata(image, filename)
    meta_value = metadata_score(meta, filename)

    text = extract_ocr_text(image) if ocr_available() else ""
    fields = extract_fields(text)
    ocr_issues = validate_fields(fields, is_pdf=False)
    ocr_value = ocr_score(fields, is_pdf=False)

    ai_result = (
        ai_forensics(image, meta, ela_details) if run_ai else dict(AI_UNAVAILABLE)
    )

    return {
        "ela": ela_value,
        "ela_details": ela_details,
        "ocr": fields,
        "ocr_score": ocr_value,
        "ocr_issues": ocr_issues,
        "metadata": meta,
        "metadata_score": meta_value,
        "ai": ai_result,
        "ai_score": ai_result.get("confidence", 100) if ai_result.get("available") and not ai_result.get("tampering_detected") else ai_score(ai_result),
    }


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    client = ai_client()
    return {
        "status": "ok",
        "ai_available": client is not None,
        "ai_model": AI_MODEL if client is not None else None,
        "pdf_available": fitz is not None,
        "ocr_available": ocr_available(),
    }


@app.post("/api/verify")
async def verify(file: UploadFile = File(...)):
    filename = file.filename or "upload"
    content_type = file.content_type or ""
    is_pdf = content_type == "application/pdf" or filename.lower().endswith(".pdf")
    is_image = content_type in IMAGE_TYPES

    if not is_pdf and not is_image:
        raise HTTPException(415, "Upload a JPG, PNG, WEBP image or PDF.")

    data = await file.read()
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(413, "The file must be smaller than 10MB.")

    if is_pdf:
        if not data.startswith(b"%PDF"):
            raise HTTPException(400, "The file is not a valid PDF.")
        result = analyze_pdf(data)
    else:
        try:
            image = Image.open(io.BytesIO(data))
            image.verify()
            image = Image.open(io.BytesIO(data))
            image.load()
        except (UnidentifiedImageError, OSError):
            raise HTTPException(400, "The uploaded file is not a valid image.")

        analysis = analyze_image(image, filename)
        valid, overall, issues = decide(
            analysis["ela"],
            analysis["ocr_score"],
            analysis["metadata_score"],
            analysis["ai"],
            analysis["metadata"],
            extra_issues=analysis["ocr_issues"],
        )

        report = build_report(
            analysis["ela"], analysis["ela_details"],
            analysis["ocr_score"], analysis["ocr"], analysis["ocr_issues"],
            analysis["metadata_score"], analysis["metadata"],
            analysis["ai"], overall, valid,
        )

        regions = analysis["ela_details"].get("regions", [])
        text_boxes = find_text_boxes(image) if ocr_available() else []
        field_annotations = build_field_annotations(analysis["ocr"])

        annotated = annotate_image(
            image,
            regions,
            text_boxes,
            field_annotations,
            findings=report["findings"],
            verdict=report["verdict"],
            overall_score=report["overall_score"],
        )

        result = {
            "valid": valid,
            "decision": "passed" if valid else "investigate",
            "overall_score": overall,
            "scores": {
                "ela": analysis["ela"],
                "ocr": analysis["ocr_score"],
                "metadata": analysis["metadata_score"],
                "ai": analysis["ai_score"],
            },
            "file": {
                "kind": "image",
                "filename": filename,
                "content_type": content_type,
                "size_bytes": len(data),
                "width": image.width,
                "height": image.height,
            },
            "metadata": analysis["metadata"],
            "ai": analysis["ai"],
            "ocr": analysis["ocr"],
            "ocr_issues": analysis["ocr_issues"],
            "ela": analysis["ela_details"],
            "issues": issues,
            "report": {**report, "annotated_image": image_to_data_url(annotated)},
        }

    result["file"].update({"filename": filename, "size_bytes": len(data)})
    result["timestamp"] = datetime.now(timezone.utc).isoformat()
    result["note"] = (
        "Automated image/document-forensics screening. It does not independently "
        "confirm that a bank transaction occurred."
    )
    return result
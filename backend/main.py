from __future__ import annotations

import base64
import io
import json
import os
import statistics
from datetime import datetime, timezone

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageChops, ImageOps, UnidentifiedImageError

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_PDF_PAGES = 5
IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}

# FIX: vision model config. Works with any OpenAI-compatible endpoint
# (OpenAI, Azure, Together, Groq, OpenRouter, local vLLM/Ollama).
AI_MODEL = os.getenv("AI_MODEL", "gpt-4o-mini")
AI_BASE_URL = os.getenv("AI_BASE_URL") or None
AI_API_KEY = os.getenv("AI_API_KEY") or os.getenv("OPENAI_API_KEY")
AI_TIMEOUT = float(os.getenv("AI_TIMEOUT", "45"))

# FIX: single source of truth for "this looks edited / re-shared"
EDITING_APPS = {
    "canva", "photoshop", "gimp", "illustrator", "figma", "picsart", "pixlr",
    "affinity", "inkscape", "paint.net", "coreldraw", "sketch", "procreate",
    "photopea", "snapseed", "lightroom", "preview", "snipping tool",
    "greenshot", "sharex", "word", "libreoffice", "powerpoint", "excel",
    "google docs", "chrome", "firefox", "whatsapp", "telegram", "signal",
    "facebook", "instagram",
}

# FIX: EXIF tags that indicate an actual capture device
CAMERA_HINT_TAGS = {
    "Make", "Model", "FNumber", "ExposureTime", "ISOSpeedRatings",
    "FocalLength", "LensModel", "DateTimeOriginal",
}

AI_SYSTEM_PROMPT = """You are a forensic document examiner specializing in \
proof-of-payment (POP) tampering detection.

You will receive:
- The original uploaded image.
- An Error Level Analysis (ELA) heatmap of the same image. In an ELA heatmap, \
regions that were added or edited AFTER the last JPEG save appear brighter than \
the surrounding document. Uniform brightness everywhere is normal; isolated \
bright patches around text or numbers are suspicious.
- A metadata summary (EXIF, software, timestamps).
- Numeric ELA metrics.

Your task: decide whether this proof of payment has been TAMPERED WITH (amounts \
altered, reference numbers changed, text pasted over, layout re-composed).

Focus specifically on:
1. Text rendering inconsistencies: mixed fonts within one field, different \
antialiasing between adjacent text, text that is crisper or blurrier than its \
neighbours, uneven baselines, uneven character spacing, letters that do not \
quite match the surrounding typeface.
2. Amount / reference / date regions: sharp rectangular edges, slight colour \
shifts behind text, or ELA bright spots around numbers.
3. Copy-paste indicators: a region whose ELA brightness is uniformly different \
from the rest of the document.
4. Mismatched or stripped metadata (Photoshop/Canva/Word/Preview, missing EXIF \
on what claims to be a camera photo).
5. Layout anomalies: fields that do not align with the rest of the template, \
duplicated or overlapping glyphs, inconsistent margins.

Rules:
- Only report tampering you can point to visually. Do not speculate.
- If the document is clean, say so even if metadata is sparse. Sparse metadata \
is suspicious but not proof.
- Be skeptical of your own ELA reading. A plain JPEG re-save creates mild, \
uniform ELA noise without any tampering.
- A clean ELA heatmap with clean typography is a PASS, even if metadata is \
missing.

Return STRICT JSON only, no markdown, matching exactly:
{
  "tampering_detected": boolean,
  "confidence": integer 0-100,   // your confidence in this verdict
  "findings": [string],          // short, specific, evidence-based
  "reasoning": string            // 2-4 sentences
}
"""

app = FastAPI(title="POP Verifier", version="4.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def score(value: float) -> int:
    return max(0, min(100, round(value)))


# ---------------------------------------------------------------------------
# ELA + heatmap
# ---------------------------------------------------------------------------

def _resize(image: Image.Image, max_side: int) -> Image.Image:
    if max(image.size) <= max_side:
        return image
    ratio = max_side / max(image.size)
    return image.resize((round(image.width * ratio), round(image.height * ratio)))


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
    anomaly = min(1, (mean_difference / 25) * 0.55 + high_difference * 0.45)

    return score(100 - anomaly * 100), {
        "mean_difference": round(mean_difference, 3),
        "high_difference_ratio": round(high_difference, 5),
    }


def ela_heatmap(image: Image.Image) -> Image.Image:
    """Amplified ELA image, sent to the vision model so it can see anomalies."""
    rgb = _resize(image.convert("RGB"), 1280)
    buffer = io.BytesIO()
    rgb.save(buffer, "JPEG", quality=90)
    buffer.seek(0)
    recompressed = Image.open(buffer).convert("RGB")
    diff = ImageChops.difference(rgb, recompressed)
    # Amplify so faint compression differences become visible.
    return diff.point(lambda p: min(255, p * 15)).convert("RGB")


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

def image_metadata(image: Image.Image):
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

    filename = str(image.filename or "").lower() if hasattr(image, "filename") else ""
    screenshot_detected = (
        "screenshot" in all_text
        or filename.startswith("screenshot")
        or "screencapture" in filename
    )

    return {
        "has_exif": bool(exif),
        "fields": sorted(values.keys()),
        "values": values,
        "software": values.get("Software", ""),
        "editing_detected": editing_detected,
        "screenshot_detected": screenshot_detected,
    }


def pdf_metadata(document):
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
        "editing_detected": any(word in combined for word in EDITING_APPS),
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

    if not meta.get("has_exif"):
        return 35

    fields = set(meta.get("fields", []))
    if not (fields & CAMERA_HINT_TAGS):
        return 55

    return score(82 - (15 if meta.get("software") else 0))


# ---------------------------------------------------------------------------
# AI forensic examiner (replaces OCR)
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


def ai_forensics(
    image: Image.Image,
    meta: dict,
    ela_metrics: dict,
    extra_context: str = "",
) -> dict:
    """Send image + ELA heatmap + metadata to a vision model."""
    client = ai_client()
    if client is None:
        return dict(AI_UNAVAILABLE)

    # Keep what we send to the model reasonably sized.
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
        "\nThe first image is the original. The second image is the amplified "
        "ELA heatmap. Return only the JSON object described in the system prompt."
    )

    try:
        response = client.chat.completions.create(
            model=AI_MODEL,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": AI_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{_png_b64(original)}",
                                "detail": "high",
                            },
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{_png_b64(heatmap)}",
                                "detail": "high",
                            },
                        },
                    ],
                },
            ],
        )
    except Exception as exc:
        result = dict(AI_UNAVAILABLE)
        result["reasoning"] = f"AI forensic call failed: {exc}"
        return result

    raw = (response.choices[0].message.content or "").strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        # Try to salvage a JSON object if the model wrapped it in prose.
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end == -1:
            result = dict(AI_UNAVAILABLE)
            result["reasoning"] = "AI returned non-JSON output."
            return result
        try:
            parsed = json.loads(raw[start : end + 1])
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


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------

def ai_score(ai_result: dict) -> int:
    """Turn the AI verdict into a 0-100 trust score.

    - No tampering detected -> 100 minus any residual uncertainty.
    - Tampering detected     -> 100 minus its confidence.
    """
    if not ai_result.get("available"):
        return 50  # neutral; decision falls back to ELA + metadata
    confidence = ai_result.get("confidence", 0)
    if ai_result.get("tampering_detected"):
        return score(100 - confidence)
    return score(100)


def decide(
    ela_value: int,
    meta_value: int,
    ai_result: dict,
    meta: dict,
    extra_issues=(),
):
    ai_value = ai_score(ai_result)
    ai_available = ai_result.get("available", False)

    if ai_available:
        # AI vision is the strongest signal; ELA and metadata corroborate.
        overall = round(ela_value * 0.25 + meta_value * 0.25 + ai_value * 0.50)
    else:
        overall = round(ela_value * 0.60 + meta_value * 0.40)

    issues = list(extra_issues)
    issues.extend(ai_result.get("findings", []))

    if not ai_available:
        issues.append("AI forensic model was unavailable; verdict is weaker.")
    if ela_value < 55:
        issues.append("ELA found stronger-than-usual recompression differences.")
    if meta_value < 60:
        issues.append("Metadata consistency was low.")
    if meta.get("editing_detected"):
        issues.append("Known editing/design software metadata was detected.")
    if ai_result.get("tampering_detected"):
        issues.append(
            f"AI forensic model flagged tampering "
            f"(confidence {ai_result.get('confidence', 0)}%)."
        )

    # Fail closed: every available gate must pass.
    valid = (
        overall >= 75
        and ela_value >= 55
        and meta_value >= 60
        and not meta.get("editing_detected")
        and not ai_result.get("tampering_detected", False)
    )
    return valid, score(overall), issues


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
    structural_issues = pdf_forensics(document)

    page_count = document.page_count
    pages = []
    for index in range(min(page_count, MAX_PDF_PAGES)):
        page = document.load_page(index)
        pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        pages.append(
            Image.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples)
        )
    document.close()

    results = [analyze_image(image, "pdf-page", run_ai=False) for image in pages]

    ela_value = score(statistics.fmean(r["ela"] for r in results)) if results else 0
    meta_value = metadata_score(meta, is_pdf=True)

    # Run AI once on the first page + its heatmap, with the PDF context.
    ai_result = dict(AI_UNAVAILABLE)
    if pages:
        ai_result = ai_forensics(
            pages[0],
            meta,
            {"page_1_ela": results[0]["ela_details"], "pages_analyzed": len(pages)},
            extra_context=f"PDF with {page_count} pages. "
                          f"Structural issues: {structural_issues or 'none'}.",
        )

    valid, overall, issues = decide(
        ela_value,
        meta_value,
        ai_result,
        meta,
        extra_issues=structural_issues,
    )

    return {
        "valid": valid,
        "decision": "passed" if valid else "investigate",
        "overall_score": overall,
        "scores": {
            "ela": ela_value,
            "metadata": meta_value,
            "ai": ai_score(ai_result),
        },
        "ai": ai_result,
        "file": {
            "kind": "pdf",
            "page_count": page_count,
            "pages_analyzed": len(pages),
            "width": pages[0].width,
            "height": pages[0].height,
        },
        "metadata": meta,
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# Image analysis pipeline
# ---------------------------------------------------------------------------

def analyze_image(image: Image.Image, filename: str, run_ai: bool = True):
    ela_value, ela_details = ela(image)
    meta = image_metadata(image)
    meta_value = metadata_score(meta, filename)

    ai_result = (
        ai_forensics(image, meta, ela_details) if run_ai else dict(AI_UNAVAILABLE)
    )

    return {
        "ela": ela_value,
        "ela_details": ela_details,
        "metadata": meta,
        "metadata_score": meta_value,
        "ai": ai_result,
        "ai_score": ai_score(ai_result),
    }


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "ai_available": ai_client() is not None,
        "ai_model": AI_MODEL if ai_client() is not None else None,
        "pdf_available": fitz is not None,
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
            analysis["metadata_score"],
            analysis["ai"],
            analysis["metadata"],
        )

        result = {
            "valid": valid,
            "decision": "passed" if valid else "investigate",
            "overall_score": overall,
            "scores": {
                "ela": analysis["ela"],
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
            "ela": analysis["ela_details"],
            "issues": issues,
        }

    result["file"].update({"filename": filename, "size_bytes": len(data)})
    result["timestamp"] = datetime.now(timezone.utc).isoformat()
    result["note"] = (
        "Automated image/document-forensics screening. It does not independently "
        "confirm that a bank transaction occurred."
    )
    return result
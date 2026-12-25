"""T32 — رمز QR على الغلاف الخلفي + تحقق فك الترميز ومطابقة الوجهة.

الوجهة تحمل معرّفاً محايداً مشتقاً من `story_id` (SHA-256 مختصر) ولا تحتوي
أي بيانات شخصية للطفل (الاسم، السن، الاهتمامات، الصور...).
"""
from __future__ import annotations

import base64
import hashlib
import html
import json
import os
import sys
from pathlib import Path

import qrcode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import compose_pdf  # noqa: E402

DEFAULT_BASE_URL = "https://stories.example.org/s/"
QR_PAGE_TITLE = "تابع قصة طفلك تفاعلياً"
QR_CAPTION = "امسح الرمز لمشاهدة فيديو القصة القصيرة"


def qr_base_url() -> str:
    return os.environ.get("STORY_QR_BASE_URL", DEFAULT_BASE_URL).rstrip("/") + "/"


def story_token(story_id: str) -> str:
    """معرّف قصير غير قابل للرجوع لبيانات الشخص."""
    return hashlib.sha256(str(story_id).encode("utf-8")).hexdigest()[:12]


def qr_target_url(storyboard: dict) -> str:
    story_id = str(storyboard.get("story_meta", {}).get("story_id") or "story")
    return f"{qr_base_url()}{story_token(story_id)}"


def generate_qr(url: str, png_path: Path, box_size: int = 12) -> Path:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    code = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=box_size,
        border=4,
    )
    code.add_data(url)
    code.make(fit=True)
    image = code.make_image(fill_color="black", back_color="white")
    image.save(str(png_path))
    return png_path


def _back_cover_css() -> str:
    return (
        "<style>"
        ".back-cover{width:210mm;height:297mm;padding:26mm 20mm;display:flex;flex-direction:column;"
        "align-items:center;justify-content:center;gap:10mm;background:#fffdf6;text-align:center}"
        ".back-cover h2{font-size:20pt;font-weight:400;margin:0;color:#5a3a12}"
        ".back-cover .qr{width:58mm;height:58mm;image-rendering:pixelated;background:#fff}"
        ".back-cover p{font-size:15pt;line-height:1.9;margin:0;color:#2f2417}"
        "</style>"
    )


def _back_cover_html(qr_png: Path) -> str:
    payload = base64.b64encode(Path(qr_png).read_bytes()).decode("ascii")
    src = f"data:image/png;base64,{payload}"
    return (
        '<section class="page back-cover">'
        f"<h2>{html.escape(QR_PAGE_TITLE)}</h2>"
        f'<img class="qr" src="{src}" alt="QR">'
        f"<p>{html.escape(QR_CAPTION)}</p>"
        "</section>"
    )


def build_html_with_qr(storyboard: dict, story_dir: Path, qr_png: Path) -> str:
    base = compose_pdf.build_html(storyboard, story_dir)
    base = base.replace("</head>", _back_cover_css() + "\n</head>", 1)
    return base.replace("</body>", _back_cover_html(qr_png) + "\n</body>", 1)


def decode_qr_from_pdf(pdf_path: Path, dpi: int = 300, page_index: int = -1) -> list[str]:
    import fitz
    import zxingcpp
    from PIL import Image

    doc = fitz.open(pdf_path)
    page = doc[page_index]
    pix = page.get_pixmap(dpi=dpi)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    results = zxingcpp.read_barcodes(img)
    doc.close()
    return [r.text for r in results]


def decode_qr_from_image(png_path: Path) -> list[str]:
    import zxingcpp
    from PIL import Image

    with Image.open(png_path) as img:
        return [r.text for r in zxingcpp.read_barcodes(img.convert("RGB"))]


def sensitive_values(storyboard: dict) -> list[str]:
    profile = storyboard.get("child_profile", {}) or {}
    values: list[str] = []
    for key in ("child_name", "favorite_character", "behavioral_issue"):
        raw = str(profile.get(key) or "").strip()
        if raw:
            values.append(raw)
    for key in ("interests", "likes", "dislikes", "strengths", "reference_images"):
        for item in profile.get(key, []) or []:
            item = str(item).strip()
            if item:
                values.append(item)
    return values


def leaked_values(payload: str, storyboard: dict) -> list[str]:
    haystack = payload.casefold()
    return [v for v in sensitive_values(storyboard) if v.casefold() in haystack]


def render_back_cover_pdf(storyboard_path: Path, out_pdf: Path, png_path: Path | None = None) -> dict:
    storyboard = json.loads(storyboard_path.read_text(encoding="utf-8"))
    story_dir = storyboard_path.parent
    url = qr_target_url(storyboard)
    qr_png = png_path or (story_dir / "qr" / "back_cover_qr.png")
    generate_qr(url, qr_png)
    html_text = build_html_with_qr(storyboard, story_dir, qr_png)
    engine = compose_pdf.render_pdf(html_text, out_pdf)
    return {"storyboard": storyboard, "url": url, "qr_png": qr_png, "html": html_text, "engine": engine}


def verify_back_cover(pdf_path: Path, storyboard: dict, url: str, qr_png: Path | None = None) -> dict:
    import fitz

    doc = fitz.open(pdf_path)
    pages = len(doc)
    doc.close()
    from_pdf = decode_qr_from_pdf(pdf_path)
    from_png = decode_qr_from_image(qr_png) if qr_png and qr_png.is_file() else []
    decoded = from_pdf[0] if from_pdf else ""
    base_report = compose_pdf.verify_pdf(pdf_path, storyboard)
    leaks = leaked_values(url, storyboard) + leaked_values(decoded, storyboard)
    checks = {
        "pages": pages == len(storyboard.get("scenes", [])) + 1,
        "png_decodes": from_png == [url],
        "pdf_decodes": from_pdf == [url],
        "url_match": decoded == url,
        "no_child_data_in_url": not leaked_values(url, storyboard),
        "no_child_data_in_qr": not leaked_values(decoded, storyboard),
        "scene_text_ok": not base_report["missing_text"],
        "scene_image_ok": not base_report["missing_image"],
        "font_embedded": base_report["font_embedded"],
        "type3_fonts": base_report["type3_fonts"] == 0,
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "pages": pages,
        "url": url,
        "decoded": decoded,
        "decoded_from_png": from_png,
        "leaks": leaks,
        "pdf": str(pdf_path),
        "bytes": pdf_path.stat().st_size,
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="T32 — QR back cover for a storyboard PDF")
    parser.add_argument("storyboard", nargs="?", default="stories/salim_sweets/storyboard.json")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    sb_path = Path(args.storyboard)
    sb_path = sb_path if sb_path.is_absolute() else ROOT / sb_path
    out_pdf = Path(args.out) if args.out else ROOT / "output" / f"{sb_path.parent.name}_qr.pdf"
    info = render_back_cover_pdf(sb_path, out_pdf)
    report = verify_back_cover(out_pdf, info["storyboard"], info["url"], info["qr_png"])
    report.update({"engine": info["engine"], "qr_png": str(info["qr_png"])})
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

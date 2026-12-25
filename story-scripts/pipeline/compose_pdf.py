"""T30 — تجميع storyboard إلى PDF عربي RTL عبر HTML/CSS وخط عربي مدمج."""
from __future__ import annotations

import argparse
import base64
import html
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FONT_DIRS = (ROOT / "assets" / "fonts", Path(r"C:\Windows\Fonts"))
FONT_CANDIDATES = (
    "segoeui.ttf",
    "NotoNaskhArabic-Regular.ttf",
    "Amiri-Regular.ttf",
    "DUBAI-REGULAR.TTF",
    "DUBAI-MEDIUM.TTF",
    "tahoma.ttf",
    "arial.ttf",
)
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
CHROME_PATHS = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)


def find_arabic_font() -> Path | None:
    for name in FONT_CANDIDATES:
        for folder in FONT_DIRS:
            if not folder.is_dir():
                continue
            candidate = folder / name
            if candidate.is_file():
                return candidate
    return None


def build_font_css() -> tuple[str, str]:
    font = find_arabic_font()
    if font is None:
        return "", "'Tahoma', Arial, sans-serif"
    payload = base64.b64encode(font.read_bytes()).decode("ascii")
    css = (
        "@font-face{font-family:'StoryArabic';"
        f"src:url(data:font/ttf;base64,{payload}) format('truetype');"
        "font-display:block;}"
    )
    return css, "'StoryArabic', 'Dubai', Tahoma, Arial, sans-serif"


def make_placeholder(number: int) -> Path:
    import fitz

    target = ROOT / "output" / "placeholders" / f"page_{number:02d}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    page = doc.new_page(width=800, height=600)
    page.draw_rect(page.rect, color=(0.85, 0.78, 0.62), fill=(1, 0.98, 0.94), width=6)
    page.get_pixmap(dpi=72).save(str(target))
    doc.close()
    return target


def resolve_image(story_dir: Path, scene: dict) -> Path | None:
    raw = str(scene.get("page_number", "")).strip()
    number = int(raw) if raw.isdigit() else 0
    for suffix in IMAGE_SUFFIXES:
        for candidate in (
            story_dir / "images" / f"page_{number:02d}{suffix}",
            story_dir / "images" / f"scene_{number}{suffix}",
        ):
            if candidate.is_file():
                return candidate
    ref = scene.get("reference_image")
    if ref:
        given = Path(str(ref))
        bases = (ROOT, story_dir, story_dir.parent) if not given.is_absolute() else ()
        for base in bases:
            candidate = base / given
            if candidate.is_file():
                return candidate
        if given.is_absolute() and given.is_file():
            return given
    if number:
        return make_placeholder(number)
    return None


def build_html(storyboard: dict, story_dir: Path) -> str:
    meta = storyboard.get("story_meta", {})
    title = html.escape(str(meta.get("title", "")))
    scenes = storyboard.get("scenes", [])
    font_css, font_family = build_font_css()
    body = []
    for index, scene in enumerate(scenes):
        number = int(scene.get("page_number", index + 1) or index + 1)
        text = html.escape(str(scene.get("text", "")))
        position = "top" if str(scene.get("text_position", "bottom")).lower() == "top" else "bottom"
        image = resolve_image(story_dir, scene)
        if image is not None:
            visual = f'<img class="art" src="{html.escape(image.resolve().as_uri())}" alt="">'
        else:
            visual = '<div class="art placeholder">مساحة الصورة</div>'
        header = f"<header><h1>{title}</h1></header>" if index == 0 else '<header class="empty"></header>'
        body.append(
            '<section class="page">'
            + header
            + f'<div class="stage pos-{position}">{visual}<p class="line">{text}</p></div>'
            + f'<footer><span class="num">{number}</span></footer>'
            + "</section>"
        )
    style = f"""{font_css}
@page{{size:210mm 297mm;margin:0}}
*{{box-sizing:border-box}}
body{{margin:0;direction:rtl;background:#fff;font-family:{font_family};color:#2f2417}}
.page{{width:210mm;height:297mm;padding:14mm 16mm;display:flex;flex-direction:column;background:#fffdf6;page-break-after:always}}
.page:last-child{{page-break-after:auto}}
header{{text-align:center}}
header.empty{{height:0}}
header h1{{font-size:21pt;font-weight:400;margin:0 0 4mm;color:#5a3a12}}
.stage{{flex:1;display:flex;flex-direction:column;justify-content:flex-start;gap:6mm;min-height:0}}
.stage.pos-bottom .art{{order:1}}
.stage.pos-bottom .line{{order:2;margin-top:auto}}
.stage.pos-top .line{{order:1;margin-bottom:auto}}
.stage.pos-top .art{{order:2}}
.art{{width:100%;max-height:165mm;object-fit:contain;border-radius:6mm;background:#fff}}
.placeholder{{height:120mm;display:flex;align-items:center;justify-content:center;border:1.5pt dashed #c9b48a;color:#8a6d3b;font-size:16pt}}
.line{{font-size:17pt;line-height:1.95;text-align:right;margin:0}}
footer{{display:flex;justify-content:center;font-size:11pt;color:#7a6a55}}
"""
    return (
        '<!doctype html>\n<html lang="ar" dir="rtl">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{title}</title>\n<style>\n{style}</style>\n</head>\n<body>\n"
        + "\n".join(body)
        + "\n</body>\n</html>\n"
    )


def render_pdf(html_text: str, pdf_path: Path) -> str:
    from playwright.sync_api import sync_playwright

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    with sync_playwright() as pw:
        for attempt in ("system", "chrome", "chromium"):
            try:
                if attempt == "system":
                    exe = next((p for p in CHROME_PATHS if Path(p).is_file()), None)
                    if exe is None:
                        raise RuntimeError("no system chrome")
                    browser = pw.chromium.launch(executable_path=exe)
                elif attempt == "chrome":
                    browser = pw.chromium.launch(channel="chrome")
                else:
                    browser = pw.chromium.launch()
                page = browser.new_page()
                page.set_content(html_text, wait_until="load")
                page.evaluate("() => document.fonts.ready.then(() => true)")
                page.pdf(path=str(pdf_path), print_background=True, prefer_css_page_size=True)
                browser.close()
                return attempt
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{attempt}: {type(exc).__name__}: {exc}")
    raise RuntimeError("pdf render failed: " + " | ".join(errors))


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    return re.sub(r"[^\w\u0600-\u06FF]+", "", text)


def _tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"[^\w\u0600-\u06FF]+", " ", text)
    return [tok for tok in text.split() if len(tok) >= 3]


def verify_pdf(pdf_path: Path, storyboard: dict) -> dict:
    import fitz

    scenes = storyboard.get("scenes", [])
    doc = fitz.open(pdf_path)
    missing_text, missing_image, position_bad = [], [], []
    boxes = 0
    type3 = 0
    fonts: set[str] = set()
    for number, page in enumerate(doc, start=1):
        raw = page.get_text()
        boxes += raw.count("\u25a1") + raw.count("\ufffd")
        norm = _normalize(raw)
        scene = scenes[number - 1] if number <= len(scenes) else {}
        tokens = _tokens(str(scene.get("text", "")))
        if tokens:
            ratio = sum(1 for tok in tokens if tok in norm) / len(tokens)
            if ratio < 0.8:
                missing_text.append(number)
        if not page.get_images(full=True) and not page.get_drawings():
            missing_image.append(number)
        for font in page.get_fonts(full=True):
            if "type3" in str(font[2]).lower():
                type3 += 1
            fonts.add(str(font[3]))
        position = str(scene.get("text_position", "bottom")).lower()
        hits = [
            (w[1] + w[3]) / 2
            for w in page.get_text("words")
            if tokens and _normalize(w[4]) in tokens
        ]
        if hits:
            center = (sum(hits) / len(hits)) / max(page.rect.height, 1)
            expected_low = position != "top"
            if expected_low and center <= 0.55:
                position_bad.append(number)
            if not expected_low and center >= 0.45:
                position_bad.append(number)
    pages = len(doc)
    doc.close()
    return {
        "pages": pages,
        "expected_pages": len(scenes),
        "missing_text": missing_text,
        "missing_image": missing_image,
        "boxes": boxes,
        "positions_ok": not position_bad,
        "position_bad": position_bad,
        "fonts": sorted(fonts),
        "type3_fonts": type3,
        "font_embedded": any(
            key in name.lower()
            for name in fonts
            for key in ("storyarabic", "amiri", "segoeui", "segoe ui", "notonaskh")
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Compose storyboard JSON into an Arabic RTL PDF")
    parser.add_argument("storyboard", nargs="?", default="stories/salim_sweets/storyboard.json")
    parser.add_argument("--out", default=None)
    parser.add_argument("--html", default=None)
    args = parser.parse_args(argv)

    given = Path(args.storyboard)
    sb_path = given if given.is_absolute() else ROOT / given
    storyboard = json.loads(sb_path.read_text(encoding="utf-8"))
    if not storyboard.get("scenes"):
        print(json.dumps({"ok": False, "error": "no scenes"}))
        return 2
    story_dir = sb_path.parent
    html_text = build_html(storyboard, story_dir)
    if args.html:
        target = Path(args.html)
        target = target if target.is_absolute() else ROOT / target
        target.write_text(html_text, encoding="utf-8")
    pdf_path = Path(args.out) if args.out else ROOT / "output" / f"{story_dir.name}.pdf"
    engine = render_pdf(html_text, pdf_path)
    report = verify_pdf(pdf_path, storyboard)
    report.update({"pdf": str(pdf_path), "engine": engine, "bytes": pdf_path.stat().st_size})
    report["ok"] = bool(
        report["pages"] == report["expected_pages"]
        and not report["missing_text"]
        and not report["missing_image"]
        and report["boxes"] == 0
        and report["positions_ok"]
        and report["font_embedded"]
        and report["type3_fonts"] == 0
    )
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

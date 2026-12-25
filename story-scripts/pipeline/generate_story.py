#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""مولّد قصص الأطفال المخصصة (T11) — offline حتمي متوافق مع schemas/story_storyboard.schema.json."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "schemas" / "story_storyboard.schema.json"
DEFAULT_MAX_CHARS = 180

SCENE_BLUEPRINT = [
    ("مقدمة: من هو {name}؟",
     "في صباحٍ جميل، استيقظ {name} وهو يحب {like1} و{like2}، ويهتم بـ{interest1} و{interest2}."),
    ("يوم الحلوى",
     "في الطريق رأى {name} واجهة مليئة بالحلوى الملونة، فابتسم وقال: «ما أجمل هذا المنظر!»."),
    ("الاختيار الصعب",
     "أراد {name} أن يأخذ كثيراً من الحلوى، لكنه توقف وسأل نفسه بهدوء: «ما الكمية المناسبة لي؟»."),
    ("نصيحة دافئة",
     "قالت الجدة بلطف: «{name}، الحلوى لذيذة عندما نعتدل، وقطعة واحدة تمنحك فرحة بلا ألم في البطن»."),
    ("القرار الذكي",
     "ابتسم {name} واختار قطعة حلوى واحدة فقط، وقال: «سأستمتع بها وأحافظ على طاقتي!»."),
    ("عادات جميلة",
     "بعد الحلوى غسل {name} أسنانه، وشرب ماءً نقياً، وخرج يلعب بالكرة بنشاط مع أصدقائه."),
    ("فرحة النتيجة",
     "في المساء شعر {name} بنشاط وراحة، وقالت أمه بفخر: «اختيارك المتوازن رائع يا {name}!». "),
    ("رسالة القصة",
     "تعلّم {name} أن {lesson}. والآن، ماذا تختار أنت عندما ترى الحلوى؟"),
]

# T13 — سيناريوهات مستقلة: الصدق (moral) والقيم الدينية (religious) والأخلاق (moral)
HONESTY_BLUEPRINT = [
    ("مقدمة: من هو {name}؟",
     "في صباحٍ مشمس، استيقظ {name} وهو يحب {like1} و{like2}، ويهتم بـ{interest1} و{interest2}."),
    ("الكوب المكسور",
     "أثناء اللعب في غرفة الجلوس، اصطدم {name} بالطاولة دون قصد، فوقع كوب العصير وانكسر على الأرض."),
    ("صوت صغير في الداخل",
     "خاف {name} وقال لنفسه: «ماذا لو عاتبتني ماما؟ ربما أقول إن القطة هي من كسر الكوب...»."),
    ("حديث دافئ مع النفس",
     "لكن {name} تذكّر أن الصدق يجلب راحة القلب، فتنفس بهدوء وقرر أن يقول الحقيقة كاملة."),
    ("قول الحقيقة",
     "ذهب {name} إلى أمه وقال بشجاعة: «ماما، أنا كسرت الكوب دون قصد، أنا آسف حقاً»."),
    ("فرحة الصدق",
     "احتضنت الأم {name} وقالت بابتسامة: «شكراً لصدقك يا {name}، شجاعتك في قول الحقيقة أجمل من أي كوب»."),
    ("التنظيف معاً",
     "ساعد {name} أمه في تنظيف المكان، وشعر بقلبه خفيفاً ومطمئناً، وابتسم ابتسامة واسعة."),
    ("رسالة القصة",
     "تعلّم {name} أن {lesson}. والآن، ماذا ستفعل أنت عندما تخطئ؟"),
]

RELIGIOUS_BLUEPRINT = [
    ("مقدمة: من هي {name}؟",
     "في صباحٍ مشرق، استيقظت {name} وهي تحب {like1} و{like2}، وتهتم بـ{interest1} و{interest2}."),
    ("صباح النعم",
     "جلس {name} على مائدة الإفطار، ورأت أمامها خبزاً ساخناً وحليباً طازجاً وفاكهة ملونة لذيذة."),
    ("سؤال جميل",
     "سألت {name} أمها بفضول: «ماما، من أين جاء كل هذا الطعام الطيب؟»."),
    ("نعم الله علينا",
     "قالت الأم بلطف: «كل هذه نعم من الله يا {name}، الطعام والصحة واللعب والعائلة كلها هدايا من الله»."),
    ("كلمة الشكر",
     "ابتسمت {name} وقالت: «الحمد لله! سأقول الحمد لله على كل شيء جميل في حياتي»."),
    ("شكر الله في كل وقت",
     "طوال اليوم، قالت {name} الحمد لله عندما لعبت، وعندما شربت العصير، وعندما ضحكت مع أخيها."),
    ("دعاء قبل النوم",
     "قبل النوم، وضعت {name} يديها الصغيرتين وقالت: «اللهم شكراً لك على هذا اليوم الجميل»."),
    ("رسالة القصة",
     "تعلّمت {name} أن {lesson}. والآن، ما النعمة التي تشكر الله عليها أنت اليوم؟"),
]

# T40a — قصة تفاعلية: جدولا الضرب 5 و10 (تحديات + مراجعة نهائية)
MULTIPLICATION_BLUEPRINT = [
    ("مقدمة: من هو {name}؟",
     "في صباحٍ مشرق، استيقظ {name} وهو يحب {like1} و{like2}، ويهتم بـ{interest1} و{interest2}."),
    ("لغز النجوم العشر",
     "رأى {name} في السماء 10 نجوم متلألئة، فسأل نفسه: «إذا كانت كل مجموعة فيها 5 نجوم، فكم مجموعة لديّ؟ 5 × 2 = 10!»."),
    ("تحدي العد بالخمسات",
     "في الحديقة، جمع {name} 5 زهور حمراء و5 زهور صفراء، فقال بفخر: «5 + 5 = 10، أو 5 × 2 = 10 زهور!»."),
    ("تحدي جدول العشرة",
     "قالت المعلمة: «{name}، لديك 10 أقلام في كل علبة، وعلبتان. كم قلماً؟» فأجاب {name} فوراً: «10 × 2 = 20 قلماً!»."),
    ("التحدي الأكبر: النجوم والأقلام",
     "في طريق العودة، رأى {name} 5 أعمدة في كل منها 10 طيور، فقال لنفسه: «5 × 10 = 50 طائراً! يا لها من مصادفة رائعة»."),
    ("فرحة الحل",
     "احتفل {name} مع أصدقائه، وقال: «الضرب في 5 سهل، والضرب في 10 أسهل! كل ما أحتاجه هو التدريب»."),
    ("نصيحة المعلمة",
     "قالت المعلمة بلطف: «{name}، جدول 5 و10 أساس الرياضيات. تذكر: 5 × 1 = 5، 5 × 2 = 10، 5 × 3 = 15... وهكذا حتى 10 × 10 = 100»."),
    ("رسالة القصة: مراجعة نهائية",
     "تعلّم {name} أن {lesson}. والآن، جرّب أنت: كم يساوي 5 × 4؟ وكم يساوي 10 × 3؟"),
]

MANNERS_BLUEPRINT = [
    ("مقدمة: من هي {name}؟",
     "في صباحٍ لطيف، استيقظت {name} وهي تحب {like1} و{like2}، وتهتم بـ{interest1} و{interest2}."),
    ("يوم في المدرسة",
     "في المدرسة، أرادت {name} أن تشارك ألعابها مع صديقتها، فقالت: «من فضلك أعطيني القلم الأحمر»."),
    ("كلمة سحرية",
     "لاحظت {name} أن صديقتها ابتسمت وأعطتها القلم بسرعة، فتساءلت: «لماذا ابتسمت؟»."),
    ("نصيحة المعلمة",
     "قالت المعلمة بلطف: «{name}، كلمة من فضلك كلمة سحرية تجعل الآخرين سعداء بمساعدتنا»."),
    ("تجربة الكلمة الطيبة",
     "في وقت الغداء، قالت {name}: «شكراً جزيلاً» عندما أعطتها أمها صندوق الطعام، فابتسمت أمها بسعادة."),
    ("يوم مليء بالكلمات الطيبة",
     "قالت {name} من فضلك وشكراً طوال اليوم، وشعرت أن القلوب تفتح لها مثل الأبواب الجميلة."),
    ("فرحة الكلام الطيب",
     "في المساء، قالت {name} لأبيها: «تعلمت اليوم أن الكلام الطيب يجعل الجميع سعداء!»."),
    ("رسالة القصة",
     "تعلّمت {name} أن {lesson}. والآن، ماذا ستقولين أنت عندما تطلبين شيئاً؟"),
]

BLUEPRINTS = {
    1: SCENE_BLUEPRINT,
    2: HONESTY_BLUEPRINT,
    3: RELIGIOUS_BLUEPRINT,
    4: MANNERS_BLUEPRINT,
    5: MULTIPLICATION_BLUEPRINT,
}


def select_blueprint(topic_id: int) -> list:
    """يختار قالب المشاهد حسب موضوع القصة (T13)."""
    blueprint = BLUEPRINTS.get(topic_id)
    if blueprint is None:
        raise ValueError(f"موضوع غير مدعوم حالياً: topic_id={topic_id} (المواضيع المتاحة: {sorted(BLUEPRINTS.keys())})")
    return blueprint

IMAGE_PROMPT_TEMPLATE = (
    "رسم كرتوني دافئ لكتاب أطفال عربي، البطل {name} (الفئة العمرية {age_group}) "
    "في مشهد «{title}»، مع الحفاظ التام على ملامح الصورة المرجعية، بلا نص أو تخويف."
)

REQUIRED_TOP = ("story_meta", "child_profile", "educational_objective")
REQUIRED_META = ("story_id", "title", "language", "topic_id")
REQUIRED_OBJ = ("lesson",)


def _first(values, default):
    return values[0] if values else default


def _second(values, default):
    return values[1] if len(values) > 1 else default


def validate_input(data: dict) -> None:
    """يرفض المدخلات الناقصة برسائل واضحة (T11a)."""
    if not isinstance(data, dict):
        raise ValueError("المدخل يجب أن يكون كائن JSON")
    for key in REQUIRED_TOP:
        if key not in data or not isinstance(data[key], dict):
            raise ValueError(f"حقل مطلوب مفقود أو غير صالح: {key}")
    for key in REQUIRED_META:
        if key not in data["story_meta"]:
            raise ValueError(f"حقل مطلوب مفقود في story_meta: {key}")
    cp = data["child_profile"]
    if not cp.get("child_name"):
        raise ValueError("حقل مطلوب مفقود: child_profile.child_name")
    if not cp.get("age_group"):
        raise ValueError("حقل مطلوب مفقود: child_profile.age_group")
    refs = cp.get("reference_images")
    if not isinstance(refs, list) or not refs:
        raise ValueError("حقل مطلوب مفقود: child_profile.reference_images (D06)")
    for key in REQUIRED_OBJ:
        if not data["educational_objective"].get(key):
            raise ValueError(f"حقل مطلوب مفقود: educational_objective.{key}")


def build_storyboard(data: dict) -> dict:
    """يبني storyboard متوافق مع story_storyboard.schema.json ويتحقق منه حتمياً."""
    validate_input(data)
    meta = data["story_meta"]
    profile = data["child_profile"]
    objective = data["educational_objective"]
    constraints = data.get("input_constraints", {})
    max_chars = int(constraints.get("max_chars_per_page", DEFAULT_MAX_CHARS))

    name = profile["child_name"]
    age_group = profile["age_group"]
    likes = profile.get("likes") or []
    interests = profile.get("interests") or []
    refs = list(profile["reference_images"])
    lesson = objective["lesson"]

    ctx = {
        "name": name,
        "age_group": age_group,
        "like1": _first(likes, "الحلوى"),
        "like2": _second(likes, "الشوكولاتة"),
        "interest1": _first(interests, "الرسم"),
        "interest2": _second(interests, "اللعب بالكرة"),
        "lesson": lesson,
        "title": "",
    }

    topic_id = int(meta["topic_id"])
    blueprint_source = select_blueprint(topic_id)
    target_pages = int(meta.get("target_pages", len(blueprint_source)))
    if not (4 <= target_pages <= len(blueprint_source)):
        raise ValueError(
            f"النسخة الحتمية الأولى تدعم {4} إلى {len(blueprint_source)} صفحات فقط (المطلوب: {target_pages})"
        )
    blueprint = blueprint_source[:target_pages]

    scenes = []
    for index, (title_tpl, text_template) in enumerate(blueprint, start=1):
        rendered_title = title_tpl.format(**ctx)
        ctx["title"] = rendered_title
        text = text_template.format(**ctx).strip()
        if len(text) > max_chars:
            text = text[: max_chars - 1].rstrip() + "…"
        scenes.append({
            "page_number": index,
            "text": text,
            "scene_description": f"{rendered_title}: {text}",
            "image_prompt": IMAGE_PROMPT_TEMPLATE.format(**ctx),
            "reference_image": refs[0],
            "characters": [name],
            "background": "بيئة أسرية أو مدرسية دافئة",
            "text_position": "bottom",
            "generation_status": "pending",
            "retry_count": 0,
        })

    child_out = {
        "child_name": name,
        "age_group": age_group,
        "interests": list(interests),
        "likes": list(likes),
        "dislikes": list(profile.get("dislikes") or []),
        "reference_images": refs,
    }
    for opt in ("favorite_character", "favorite_character_image", "strengths", "behavioral_issue"):
        if opt in profile:
            child_out[opt] = profile[opt]

    obj_out = {"lesson": lesson}
    for opt in ("skill_type", "success_criteria"):
        if opt in objective:
            obj_out[opt] = objective[opt]

    storyboard = {
        "story_meta": {
            "story_id": meta["story_id"],
            "title": meta["title"],
            "language": meta.get("language", "ar"),
            "topic_id": int(meta["topic_id"]),
            "target_pages": target_pages,
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "version": meta.get("version", "1.0"),
        },
        "child_profile": child_out,
        "educational_objective": obj_out,
        "scenes": scenes,
    }
    validate_output(storyboard, max_chars=max_chars)
    return storyboard


def validate_output(storyboard: dict, max_chars: int = DEFAULT_MAX_CHARS) -> None:
    """يتحقق من schema + عدد الصفحات المتوقع وتسلسل page_number الفريد (T11a)."""
    scenes = storyboard.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("scenes يجب أن تكون قائمة غير فارغة")
    expected_pages = storyboard.get("story_meta", {}).get("target_pages")
    if expected_pages is not None and len(scenes) != expected_pages:
        raise ValueError(f"عدد المشاهد ({len(scenes)}) لا يطابق target_pages ({expected_pages})")
    page_nums = [s.get("page_number") for s in scenes]
    if page_nums != list(range(1, len(scenes) + 1)):
        raise ValueError(f"تسلسل page_number غير صحيح أو مكرر: {page_nums}")
    for scene in scenes:
        for field in ("page_number", "text", "scene_description", "image_prompt", "text_position", "generation_status"):
            if not scene.get(field):
                raise ValueError(f"مشهد ناقص الحقل: {field}")
        if not scene.get("reference_image"):
            raise ValueError("كل مشهد يجب أن يحمل reference_image لثبات الشخصية (D06)")
        if len(scene["text"]) > max_chars:
            raise ValueError(f"نص الصفحة {scene['page_number']} يتجاوز {max_chars} حرفاً")
    import jsonschema
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    jsonschema.validate(instance=storyboard, schema=schema)


def generate(input_path: Path, output_path: Path | None = None) -> Path:
    data = json.loads(input_path.read_text(encoding="utf-8"))
    storyboard = build_storyboard(data)
    output_path = output_path or input_path.parent / "storyboard.json"
    output_path.write_text(json.dumps(storyboard, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output_path


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (ROOT / path).resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="توليد storyboard.json من input.json (T11)")
    parser.add_argument("input", nargs="?", help="مسار input.json")
    parser.add_argument("-o", "--output", help="مسار ملف الإخراج (اختياري؛ مفيد لعزل الاختبارات)")
    parser.add_argument("--all", action="store_true", help="توليد كل ملفات stories/*/input.json")
    args = parser.parse_args(argv)

    if args.all and args.output:
        parser.error("لا يمكن الجمع بين --all و--output")
    if args.all:
        targets = sorted((ROOT / "stories").glob("*/input.json"))
        if not targets:
            print("لا توجد ملفات input.json", file=sys.stderr)
            return 1
    elif args.input:
        targets = [_resolve(args.input)]
    else:
        parser.print_help()
        return 2

    out_override = _resolve(args.output) if args.output else None
    for target in targets:
        out = generate(target, out_override)
        print(f"OK: {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

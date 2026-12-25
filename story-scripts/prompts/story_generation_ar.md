# برومبت توليد قصة أطفال عربية مخصصة (Prompt Template v1.0)

> يُستخدم لتوليد هيكل القصة (storyboard) بصياغة عربية بسيطة ومحبّبة، ثم يُحوَّل إلى JSON مطابق لـ `schemas/story_storyboard.schema.json`.
> جميع الحقول بين `{{...}}` تُستبدل من `input.json` (بيانات الطفل) قبل الإرسال للنموذج.

## 1) القالب الأساسي (Prompt)

```text
أنت كاتب قصص أطفال عربي بمستوى تربوي عالٍ.
اكتب قصة قصيرة مخصصة للطفل {{child_name}} (العمر: {{age_group}} عاماً)،
مع مراعاة اهتماماته: {{interests}}، وما يحبه: {{likes}}، وما ينفره: {{dislikes}}.

الهدف التعليمي (الرسالة التربوية): {{lesson}}
العنوان المقترح: {{story_title}}
عدد الصفحات/المشاهد المطلوب: {{pages}} مشهد بالضبط.

## قواعد إلزامية
1. لغة عربية فصحى مبسطة تناسب عمر {{age_group}}، والجمل قصيرة (لا تتجاوز صفحةً واحدة ~ {{max_chars_per_page}} حرفاً).
2. ابدأ بمشكلة يومية واقعية مرتبطة بالطفل، ثم تطور تدريجي، ثم حل إيجابي، ثم خاتمة لطيفة.
3. التزم بالتسلسل: كل مشهد يكمل السابق (لا قفزات ولا أحداث متكررة).
4. الرسالة التربوية تُكتشف من الأحداث (Show, don't tell)؛ لا خطابات وعظية ولا تلقين مباشر.
5. المشاعر مريحة وآمنة؛ ممنوع أي لون من {{forbidden_tones}} (تخويف، عقاب، سخرية، إيذاء).
6. الشخصيات بسيطة ومحدودة (الطفل + شخص واحد/اثنان + عنصر بيئة)، ولا أسماء واقعية لأشخاص آخرين.
7. لكل مشهد وصف بصري مستقل (يُستخدم لاحقاً مع الصورة المرجعية للطفل) دون ذكر صور حقيقية.
8. ممنوع ذكر أي بيانات شخصية (هاتف/بريد/عنوان/تاريخ ميلاد) أو إعلانات.

## مخرجات مطلوبة (JSON فقط بلا نص إضافي)
أعد كائناً JSON مطابقاً لـ `schemas/story_storyboard.schema.json`:
- story_meta: { story_id, title, language: "ar", topic_id, target_pages: {{pages}}, created_at, version }
- child_profile: { child_name: "{{child_name}}", age_group: "{{age_group}}", interests: [...], likes: [...], dislikes: [...], reference_images: [...] }
- educational_objective: { lesson: "{{lesson}}", skill_type, success_criteria }
- scenes: قائمة بطول {{pages}} بالضبط، كل عنصر فيه:
  page_number, text, scene_description, image_prompt, reference_image,
  characters, background, text_position, generation_status, retry_count (0..3)

## معايير نجاح المخرجات
- عدد المشاهد = {{pages}} وأن تكون page_number متسلسلة من 1 إلى {{pages}} دون تكرار.
- text لكل مشهد ≤ {{max_chars_per_page}} حرفاً.
- وجود رسالة تربوية واحدة واضحة: {{lesson}}.
- لا خطابات تخويف/عقاب/سخرية ولا تلقين مباشر.
```

## 2) المتغيرات (Placeholders)

- `{{child_name}}` ← `child_profile.child_name` (إلزامي)
- `{{age_group}}` ← `child_profile.age_group` (إلزامي)
- `{{lesson}}` ← `educational_objective.lesson` (إلزامي)
- `{{pages}}` ← `story_meta.target_pages` (إلزامي)
- `{{interests}}` / `{{likes}}` / `{{dislikes}}` ← `child_profile` (اختياري)
- `{{story_title}}` ← `story_meta.title` (اختياري)
- `{{max_chars_per_page}}` ← `input_constraints.max_chars_per_page` (اختياري)
- `{{forbidden_tones}}` ← `input_constraints.forbidden_tones` (اختياري)
- `{{topic}}` / `{{success_behavior}}` ← `educational_objective` (اختياري)

## 3) ملاحظات تشغيل
- يُستخدم هذا القالب عند الربط بمزود LLM لتوليد القصص الديناميكي (يدعم حتى `24` صفحة وفق المخطط)، بينما يوفّر `pipeline/generate_story.py` حالياً نموذجاً أولياً حتمياً (`offline`) يدعم `4–8` صفحات لتجربة `T11` بدون تكلفة API.
- القيم الافتراضية عند غياب المتغيرات الاختيارية: interests="لا شيء محدد"، max_chars_per_page=180، forbidden_tones="تخويف، عقاب، سخرية، تلقين مباشر".
- لا يحتوي هذا الملف أي بيانات شخصية حقيقية؛ المدخلات التجريبية في `stories/salim_sweets/input.json`.

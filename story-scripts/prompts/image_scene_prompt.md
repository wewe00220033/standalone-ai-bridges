# 🎨 قالب وصف المشهد لتوليد الصور — `image_scene_prompt`

> - **D08 — استقلالية المشهد:** هذا قالب وصف مستقل ومكتفٍ بذاته لكل مشهد على حدة؛ يُولَّد أي مشهد منفرداً دون الاعتماد على سياق أو صور المشاهد الأخرى.
> - **D06 — reference-first إلزامي:** ممنوع منعاً باتاً توليد أي صورة لشخصية من الأبطال بدون صورة مرجعية. اسم/مسار الصورة المرجعية حقل **إلزامي** في كل طلب توليد، ويُوثَّق في `storyboard.json` داخل `image_generation.reference_image`.

---

## 1) القواعد الإلزامية (بلا استثناء)

1. **لا توليد بلا مرجع (D06):**
   - كل طلب توليد يظهر فيه أي بطل (سليم / كارما / كنده) **يجب** أن يُرفق الصورة المرجعية الخاصة به، وأن يذكر مسارها صراحةً داخل البرومبت.
   - المرجع الحالي للتجارب (مؤقت وغير حساس — `T19a`): `assets/reference/salim_demo_ref.png` و`assets/reference/karma_demo_ref.png` و`assets/reference/kinda_demo_ref.png`.
   - بعد اعتماد الصور المصرح بها من ولي الأمر (`T19`) تُستبدل المسارات ويُحدَّث هذا الملف.
2. **استقلالية الوصف (D08):** يُكتب وصف كل مشهد كاملاً (مكان، حدث، مشاعر، تكوين، ألوان، عناصر) وممنوع أي إحالة مثل «كما في المشهد السابق».
3. **ثبات الشخصية:** تُنسخ بطاقة الشخصية `{character_card}` حرفياً في كل مشهد دون إعادة صياغة أو اختصار، مع الإشارة الصريحة للصورة المرجعية.
4. **أمان المحتوى:** أسلوب رسم أطفال دافئ فقط؛ ممنوع الخوف/العنف/الواقعية الفوتوغرافية، وممنوع أي نص أو حروف داخل الصورة.
5. **سياسة إعادة المحاولة (مرتبطة بالـ schema):**
   - يُقيَّم تشابه الملامح بشرياً لكل صورة مولدة (`T22`).
   - عند الرفض: يُعدَّل البرومبت وتُعاد المحاولة بحد أقصى **3 محاولات**، ويُسجَّل العدد في `image_generation.retry_count`.
   - بعد الفشل الثالث: تُسجَّل الأسباب في `image_generation.error_log` ويُضبط `status` على «فشل» ويُطلَب تدخل بشري.
6. **التوثيق:** يُحفظ البرومبت النهائي المُرسل فعلياً في `image_generation.prompt_used` مع `model_id` المستخدم، وتُؤرشف العينات والنتائج في `output/experiments/`.

## 2) متغيرات القالب

- `{scene_id}` — معرف المشهد (`SC-01` … `SC-08`). **[إلزامي]**
- `{scene_title}` — عنوان المشهد القصير. **[إلزامي]**
- `{character_name}` — اسم البطل الظاهر في المشهد. **[إلزامي]**
- `{character_age}` — عمر البطل بالسنوات. **[إلزامي]**
- `{character_card}` — بطاقة الوصف الثابتة للشخصية (تُنسخ حرفياً). **[إلزامي]**
- `{reference_image}` — اسم/مسار الصورة المرجعية. **[إلزامي — D06]**
- `{setting}` — المكان والزمان. **[إلزامي]**
- `{action}` — الحدث الأساسي في المشهد. **[إلزامي]**
- `{emotion}` — تعبير الوجه والمشاعر العامة. **[إلزامي]**
- `{props}` — العناصر المساندة (وقد تكون «بدون»). **[إلزامي]**
- `{composition}` — زاوية اللقطة والتكوين. **[إلزامي]**
- `{color_palette}` — لوحة الألوان المطلوبة. **[إلزامي]**
- `{style_block}` — كتلة الأسلوب الثابتة (انظر §3). **[ثابت لكل المشاهد]**
- `{negative_prompt}` — المحظورات الثابتة (§3) + أي محظور خاص بالمشهد. **[إلزامي]**

### مواءمة متغيرات القالب مع حقول المخطط (`story_storyboard.schema.json`)

عند التعبئة الآلية يُبنى البرومبت لكل مشهد من حقول `scenes[]` في `storyboard.json`، وتُكتب المتغيرات بصيغة `{{...}}`:

- `{{child_name}}` — اسم الطفل (من `child_profile.child_name`).
- `{{age_group}}` — الفئة العمرية (من `child_profile.age_group`).
- `{{reference_image}}` — مسار الصورة المرجعية (حقل `reference_image` داخل `image_generation`).
- `{{page_number}}` — رقم الصفحة (حقل `page_number`).
- `{{scene_description}}` — وصف المشهد الكامل (حقل `scene_description`).
- `{{characters}}` — الشخصيات الظاهرة في المشهد (حقل `characters`).
- `{{background}}` — الخلفية والمكان (حقل `background`).
- `{{text_position}}` — موضع نص القصة في الصفحة (حقل `text_position`)؛ النص لا يُرسَل لموديل الصور ولا يظهر داخل الصورة نفسها، بل يُضاف لاحقاً أثناء تخطيط الصفحة.

## 3) الكتل الثابتة لكل المشاهد

### كتلة الأسلوب `{style_block}` (ثابتة — لا تُعدَّل)

```text
soft watercolor storybook illustration for children ages 3-8, warm gentle lighting, rounded friendly shapes, vibrant but soft colors, clean uncluttered background
```

### المحظورات الثابتة `{negative_prompt}` (الحد الأدنى لكل مشهد)

```text
scary, dark, violent, horror, realistic photo, deformed face, extra fingers, extra limbs, text, letters, words, watermark, logo, blurry, low quality
```

- **ممنوع توليد «صور حقيقية»:** الأسلوب المعتمد هو الرسم المائي القصصي فقط؛ يُمنع منعاً باتاً توليد صور حقيقية (`realistic photo`) أو محاكاة صور فوتوغرافية لأطفال، التزاماً بالخصوصية وبإشراف ولي الأمر.
- **سياسة إعادة المحاولة:** عند فشل التوليد يُعاد الطلب بحد أقصى `retry_count` = 3 محاولات لكل مشهد، ثم يُسجَّل `status` النهائي في `storyboard.json`.

## 4) القالب الجاهز (يُرسَل لموديل الصور بالإنجليزية لثبات الجودة)

```text
{style_block}.
Scene {scene_id}: {scene_title}.
Character: {character_name}, a {character_age}-year-old child. {character_card}.
IMPORTANT — character consistency: use the attached reference image "{reference_image}" and keep the exact same face, hairstyle, skin tone and outfit of {character_name}. Do not redesign the character.
Action: {action}.
Setting: {setting}.
Expression and mood: {emotion}.
Composition: {composition}.
Color palette: {color_palette}.
Props: {props}.
Negative prompt: {negative_prompt}.
```

## 5) مثال معبّأ بالكامل — سيناريو الطائرة (موضوع 5، المشهد SC-01)

> مثال توضيحي جاهز لتجربة `T21` (3 مشاهد متتالية لسليم). بطاقة الشخصية تُحدَّث بعد اعتماد الصور المصرح بها (`T19`).

```text
soft watercolor storybook illustration for children ages 3-8, warm gentle lighting, rounded friendly shapes, vibrant but soft colors, clean uncluttered background.
Scene SC-01: Salim boards the airplane.
Character: Salim, a 7-year-old boy. Short dark hair, big curious brown eyes, light blue t-shirt with a small yellow star, navy shorts, white sneakers.
IMPORTANT — character consistency: use the attached reference image "assets/reference/salim_demo_ref.png" and keep the exact same face, hairstyle, skin tone and outfit of Salim. Do not redesign the character.
Action: Salim climbs the airplane stairs holding his small red backpack, turning back to wave.
Setting: airport apron in the early morning, a big white passenger airplane with open door and mobile stairs.
Expression and mood: excited and happy, wide smile, sparkling eyes.
Composition: medium full-body shot, Salim on the stairs slightly right of center, airplane filling the background.
Color palette: bright sky blue, white, warm yellow sunlight, red backpack accent.
Props: small red backpack, mobile stairs, airplane.
Negative prompt: scary, dark, violent, horror, realistic photo, deformed face, extra fingers, extra limbs, text, letters, words, watermark, logo, blurry, low quality.
```

## 6) قائمة فحص سريعة قبل الإرسال (Checklist)

- [ ] هل أُرفقت الصورة المرجعية الصحيحة وذُكر مسارها داخل البرومبت؟ (D06)
- [ ] هل وصف المشهد مستقل تماماً ولا يحيل على أي مشهد آخر؟ (D08)
- [ ] هل بطاقة الشخصية منسوخة حرفياً بلا أي تغيير؟
- [ ] هل المحظورات الثابتة موجودة كاملة في `negative_prompt`؟
- [ ] بعد التوليد: هل سُجّل `model_id` و`prompt_used` و`retry_count` و`status` في `storyboard.json`؟

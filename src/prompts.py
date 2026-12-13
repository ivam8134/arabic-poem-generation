"""Prompt templates shared by data preparation, generation and the app.

The system prompt and the user prompt must be identical in every stage,
otherwise the fine-tuned model is evaluated on prompts it never saw.
"""

SYSTEM_PROMPT = """
أنت مساعد متخصص في توليد الشعر العربي الفصيح.
اكتب بلغة عربية سليمة وبأسلوب شعري مناسب.
احترم التعليمات المتعلقة بالبحر الشعري والعصر والموضوع وعدد الأبيات.
لا تضف شروحات خارج النص الشعري.
""".strip()

# Themes, meters and lengths offered in the test set and in the Gradio app.
THEMES = ["الغزل والحب", "المدح", "الرثاء", "الدين", "الوطن", "الحكمة", "الطبيعة"]
METERS = ["الطويل", "الكامل", "البسيط", "الوافر"]          # used by the 20 test cases
APP_METERS = METERS + ["الخفيف", "الرجز", "الرمل", "المتقارب"]  # offered in the Gradio app
VERSE_COUNTS = [4, 8, 12]


def build_prompt(theme, meter, n, poet=None, era=None):
    """Build the user instruction for one poem.

    Args:
        theme: requested theme (Arabic label), or None/"عامة" to omit it.
        meter: requested meter (Arabic name, e.g. "الطويل").
        n: requested number of verses.
        poet: optional reference poet (used in half of the training examples).
        era: optional era (used in half of the training examples).

    Returns:
        The instruction text, one requirement per line.
    """
    parts = [
        "اكتب قصيدة عربية فصيحة بأسلوب شعري تقليدي.",
        f"حاول مراعاة البحر الشعري: {meter}.",
        f"عدد الأبيات: {n}.",
    ]
    if theme and theme != "عامة":
        parts.append(f"الموضوع: {theme}.")
    if poet:
        parts.append(f"الشاعر المرجعي: {poet}.")
    if era and era != "غير محدد":
        parts.append(f"العصر: {era}.")
    parts.append("اكتب القصيدة فقط دون أي شرح إضافي.")
    return "\n".join(parts)


def build_messages(user_prompt):
    """Wrap a user instruction in the chat format expected by Llama 3 Instruct."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

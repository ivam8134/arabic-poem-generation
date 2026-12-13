"""Gradio interface for the Arabic poem generator (مولّد الشعر العربي).

The user picks a theme, a meter and a number of verses. The fine-tuned model
(Llama 3 8B + LoRA) writes the poem and, if asked, the base model writes one
for the same prompt so both can be compared side by side.

Two ways to run it:

    python src/app.py            # live: loads the 4-bit model on a GPU
    python src/app.py --share    # live, with a public gradio.live link (Colab)
    python src/app.py --demo     # no GPU: replays outputs recorded during the
                                 # evaluation run (demo/sample_outputs.json)

In live mode the base weights are loaded once; the base output is produced with
the adapter switched off (`disable_adapter()`), so one T4 GPU is enough.
"""

import argparse
import html
import json
import os
import time

import gradio as gr

import config
from prompts import APP_METERS, THEMES, VERSE_COUNTS, build_prompt

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = os.path.join(HERE, "..", "demo", "sample_outputs.json")

MODEL, TOKENIZER = None, None
HAS_ADAPTER = False
DEMO = False
DEMO_CASES = []

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Amiri:wght@400;700&family=Reem+Kufi:wght@500;700&display=swap');
.gradio-container { max-width: 1180px !important; margin: auto; background: #f3f5f4; }
#hero { background: #0e3b34; border-radius: 18px; padding: 28px 34px; color: #f6f1e4; }
#hero h1 { font-family: 'Reem Kufi', 'Amiri', serif; font-size: 2.6em; margin: 0; color: #e2c275; direction: rtl; }
#hero p { margin: 6px 0 0; color: #cfe0da; font-size: 1.02em; }
#hero .tag { display: inline-block; margin-top: 12px; padding: 4px 12px; border-radius: 999px;
             background: #b8892b; color: #0e3b34; font-weight: 700; font-size: .85em; }
#controls { background: white; border-radius: 16px; padding: 14px; }
.poem-card { background: white; border-radius: 16px; padding: 20px 24px; min-height: 360px;
             box-shadow: 0 2px 10px rgba(14,59,52,.08); direction: rtl; }
.poem-card h3 { font-family: 'Reem Kufi', serif; margin: 0 0 4px; color: #0e3b34; font-size: 1.25em; }
.poem-card .meta { color: #6b7a76; font-size: .9em; margin-bottom: 14px; direction: rtl; }
.poem-card .ok { color: #1f7a54; font-weight: 700; }
.poem-card .bad { color: #b0412e; font-weight: 700; }
.verse { display: grid; grid-template-columns: 1fr 1fr; gap: 26px; padding: 7px 0;
         border-bottom: 1px dashed #e5e0d2; font-family: 'Amiri', serif; font-size: 1.32em; line-height: 1.9; }
.verse span:first-child { text-align: right; } .verse span:last-child { text-align: left; }
.line { font-family: 'Amiri', serif; font-size: 1.32em; line-height: 1.9; text-align: center;
        padding: 3px 0; border-bottom: 1px dashed #efeadf; }
.placeholder { color: #9aa5a2; text-align: center; padding-top: 120px; font-family: 'Amiri', serif; font-size: 1.3em; }
#note { color: #6b7a76; font-size: .88em; text-align: center; }
"""


def count_verses(poem):
    """Count non-empty lines; in the fine-tuned format one line is one verse."""
    return len([l for l in poem.split("\n") if l.strip()])


def render(poem, title, requested):
    """Turn a poem into an HTML card: two hemistich columns when the line has ' ... '."""
    if not poem:
        return f"<div class='poem-card'><h3>{title}</h3><div class='placeholder'>…</div></div>"
    lines = [l.strip() for l in poem.split("\n") if l.strip()]
    rows = []
    for l in lines:
        if " ... " in l:
            a, b = l.split(" ... ", 1)
            rows.append(f"<div class='verse'><span>{html.escape(a)}</span><span>{html.escape(b)}</span></div>")
        else:
            rows.append(f"<div class='line'>{html.escape(l)}</div>")
    n = len(lines)
    ok = n in (requested, 2 * requested)  # one verse per line, or one hemistich per line
    status, mark = ("ok", "✓") if ok else ("bad", "✗")
    meta = (f"<div class='meta'>عدد الأسطر: <span class='{status}'>{n} {mark}</span>"
            f" — المطلوب: {requested} أبيات ({requested} أو {2 * requested} سطراً)</div>")
    return f"<div class='poem-card'><h3>{title}</h3>{meta}{''.join(rows)}</div>"


def load_models():
    """Load the 4-bit base model once and attach the LoRA adapter if it exists."""
    global MODEL, TOKENIZER, HAS_ADAPTER
    from generate import attach_adapter, load_base
    MODEL, TOKENIZER = load_base()
    if os.path.isdir(config.ADAPTER_DIR):
        MODEL = attach_adapter(MODEL)
        HAS_ADAPTER = True
    else:
        print("No adapter found at", config.ADAPTER_DIR, "- only the base model is available.")


def load_demo():
    """Load the recorded outputs used in --demo mode."""
    global DEMO_CASES
    with open(SAMPLES, encoding="utf-8") as f:
        DEMO_CASES = json.load(f)["cases"]


def demo_lookup(theme, meter, verses):
    """Return the recorded case that best matches the request (theme, meter, verses)."""
    def score(c):
        """Rank a stored case: same theme first, then same meter, then same length."""
        return (c["theme"] == theme) * 4 + (c["meter"] == meter) * 2 + (c["verses"] == verses)
    return max(DEMO_CASES, key=score)


def generate(theme, meter, verses, temperature, compare):
    """Gradio callback: return (fine-tuned card, base card, prompt text)."""
    verses = int(verses)
    prompt = build_prompt(theme, meter, verses)
    if DEMO:
        case = demo_lookup(theme, meter, verses)
        time.sleep(1.2)
        ft, base = case["finetuned"], case["baseline"] if compare else ""
        verses = case["verses"]
        prompt = build_prompt(case["theme"], case["meter"], verses)
    else:
        from generate import generate_poem
        if HAS_ADAPTER:
            ft = generate_poem(prompt, MODEL, TOKENIZER, temperature=temperature)
            base = ""
            if compare:
                with MODEL.disable_adapter():
                    base = generate_poem(prompt, MODEL, TOKENIZER, temperature=temperature)
        else:
            ft, base = "", generate_poem(prompt, MODEL, TOKENIZER, temperature=temperature)
    return (render(ft, "النموذج المدرَّب · Llama 3 + LoRA", verses),
            render(base, "النموذج الأساسي · Llama 3 8B Instruct", verses),
            prompt)


def build_ui():
    """Build the Gradio Blocks interface."""
    mode = "وضع العرض: نتائج مسجّلة من التقييم" if DEMO else "Llama 3 8B · QLoRA r=16"
    with gr.Blocks(title="مولّد الشعر العربي") as demo:
        gr.HTML(f"""<div id='hero'><h1>مولّد الشعر العربي</h1>
            <p>Arabic poem generation with Llama 3 and LoRA · choose a theme, a meter and a length</p>
            <span class='tag'>{mode}</span></div>""")
        with gr.Row(elem_id="controls"):
            theme = gr.Dropdown(THEMES, value="الطبيعة", label="الموضوع · Theme", allow_custom_value=True)
            meter = gr.Dropdown(APP_METERS, value="الطويل", label="البحر · Meter", allow_custom_value=True)
            verses = gr.Radio([str(v) for v in VERSE_COUNTS], value="4", label="عدد الأبيات · Verses")
            with gr.Column(min_width=180):
                temperature = gr.Slider(0.1, 1.5, value=config.TEMPERATURE, step=0.1, label="Temperature")
                compare = gr.Checkbox(value=True, label="قارن مع النموذج الأساسي")
        btn = gr.Button("✦ ولّد القصيدة ✦", variant="primary", size="lg")
        with gr.Row(equal_height=True):
            out_ft = gr.HTML(render("", "النموذج المدرَّب · Llama 3 + LoRA", 4))
            out_base = gr.HTML(render("", "النموذج الأساسي · Llama 3 8B Instruct", 4))
        with gr.Accordion("التعليمة المرسلة إلى النموذج · Prompt sent to the model", open=False):
            prompt_box = gr.Textbox(show_label=False, lines=5, rtl=True)
        gr.HTML("<div id='note'>البحر يُمرَّر إلى النموذج كطلب فقط ولا يُضمن الالتزام به · "
                "generated text is machine-made and must not be attributed to a real poet</div>")
        btn.click(generate, [theme, meter, verses, temperature, compare], [out_ft, out_base, prompt_box])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    ap.add_argument("--demo", action="store_true", help="replay recorded outputs, no GPU needed")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    DEMO = args.demo
    load_demo() if DEMO else load_models()
    theme = gr.themes.Soft(primary_hue="emerald", secondary_hue="amber", neutral_hue="stone")
    build_ui().launch(share=args.share, server_port=args.port, css=CSS, theme=theme)

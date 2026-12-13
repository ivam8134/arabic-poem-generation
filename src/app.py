"""Gradio demo: pick a theme, a meter and a verse count, and compare the
base Llama 3 model with the LoRA fine-tuned model side by side.

The base weights are loaded once. The LoRA adapter is attached on top and
switched off with `disable_adapter()` for the base output, so a single T4
GPU (16 GB) is enough.

Usage:
    python src/app.py            # local URL
    python src/app.py --share    # public gradio.live link (useful on Colab)
"""

import argparse
import os

import gradio as gr

import config
from generate import attach_adapter, generate_poem, load_base
from prompts import METERS, THEMES, VERSE_COUNTS, build_prompt

MODEL, TOKENIZER = None, None
HAS_ADAPTER = False


def load_models():
    """Load the base model once and attach the adapter if it exists."""
    global MODEL, TOKENIZER, HAS_ADAPTER
    MODEL, TOKENIZER = load_base()
    if os.path.isdir(config.ADAPTER_DIR):
        MODEL = attach_adapter(MODEL)
        HAS_ADAPTER = True
    else:
        print("No adapter found at", config.ADAPTER_DIR, "- only the base model is available.")


def generate(theme, meter, verses, temperature, compare):
    """Gradio callback: return (fine-tuned poem, base poem) for the chosen options."""
    prompt = build_prompt(theme, meter, int(verses))
    if HAS_ADAPTER:
        ft = generate_poem(prompt, MODEL, TOKENIZER, temperature=temperature)
        base = ""
        if compare:
            with MODEL.disable_adapter():
                base = generate_poem(prompt, MODEL, TOKENIZER, temperature=temperature)
        return ft, base
    return "(لا يوجد نموذج مدرَّب)", generate_poem(prompt, MODEL, TOKENIZER, temperature=temperature)


def build_ui():
    """Build the Gradio Blocks interface."""
    rtl = "textarea { direction: rtl; text-align: right; font-size: 1.15em; line-height: 1.9; }"
    with gr.Blocks(title="مولّد الشعر العربي", css=rtl) as demo:
        gr.Markdown("# مولّد الشعر العربي — Llama 3 + LoRA\nاختر الموضوع والبحر وعدد الأبيات.")
        with gr.Row():
            theme = gr.Dropdown(THEMES, value=THEMES[0], label="الموضوع", allow_custom_value=True)
            meter = gr.Dropdown(METERS, value=METERS[0], label="البحر", allow_custom_value=True)
            verses = gr.Radio([str(v) for v in VERSE_COUNTS], value="4", label="عدد الأبيات")
        with gr.Row():
            temperature = gr.Slider(0.1, 1.5, value=config.TEMPERATURE, step=0.1, label="Temperature")
            compare = gr.Checkbox(value=True, label="قارن مع النموذج الأساسي")
        btn = gr.Button("ولّد القصيدة", variant="primary")
        with gr.Row():
            out_ft = gr.Textbox(label="النموذج المدرَّب (LoRA)", lines=14)
            out_base = gr.Textbox(label="النموذج الأساسي", lines=14)
        btn.click(generate, [theme, meter, verses, temperature, compare], [out_ft, out_base])
        gr.Markdown("ملاحظة: البحر يُمرَّر للنموذج كطلب فقط، ولا يضمن النموذج الالتزام به.")
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    load_models()
    build_ui().launch(share=args.share)

import gradio as gr
import spaces
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL = "sshleifer/distilbart-cnn-12-6"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL).to("cuda")

# (minimum, maximum) new tokens for each choice
LENGTHS = {"Short": (10, 60), "Long": (70, 150)}

EXAMPLE = (
    "Mumbai's local railway will test a new crowd-monitoring system at Dadar "
    "station from next month, officials said on Monday. The system uses cameras "
    "to estimate how many people are on each platform and alerts staff when "
    "numbers cross a safe limit. Dadar is one of the busiest interchanges in the "
    "city, handling lakhs of passengers every day. Railway officials said the "
    "trial will run for three months. If it reduces overcrowding during peak "
    "hours, the system could be extended to Thane, Kurla and Andheri. Some "
    "commuter groups welcomed the move but said more frequent trains are also "
    "needed. Others raised concerns about privacy and asked how long the camera "
    "footage would be stored."
)


@spaces.GPU
def summarize(text, length):
    if not text.strip():
        raise gr.Error("Paste some text first.")
    min_len, max_len = LENGTHS[length]
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=1024
    ).to("cuda")
    output = model.generate(
        **inputs,
        min_new_tokens=min_len,
        max_new_tokens=max_len,
        num_beams=4,
        no_repeat_ngram_size=3,
    )
    summary = tokenizer.decode(output[0], skip_special_tokens=True).strip()
    stats = f"{len(text.split())} words in, {len(summary.split())} words out"
    return summary, stats


theme = gr.themes.Soft(
    primary_hue="teal",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Source Sans 3"), "sans-serif"],
)
css = ".gradio-container {max-width: 1000px !important; margin: auto !important;}"

with gr.Blocks(title="Text Summarizer") as demo:
    gr.Markdown(
        "# Text Summarizer\n"
        "Paste an English article and get the main points. "
        "Very long text is cut off after about 700 words."
    )
    with gr.Row():
        with gr.Column(min_width=200):
            text = gr.Textbox(label="Your article", lines=14,
                              placeholder="Paste text here")
            length = gr.Radio(list(LENGTHS), value="Short",
                              label="Summary length")
            button = gr.Button("Summarize", variant="primary")
        with gr.Column():
            summary = gr.Textbox(label="Summary", lines=14, interactive=False)
            stats = gr.Markdown()

    gr.Examples([[EXAMPLE, "Short"]], inputs=[text, length], cache_examples=False)
    button.click(summarize, inputs=[text, length], outputs=[summary, stats])

demo.launch(theme=theme, css=css)
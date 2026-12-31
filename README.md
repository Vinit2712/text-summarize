# Text Summarizer

Paste an English article and get a short or long summary.

**Live demo:** https://huggingface.co/spaces/Vinit1316/text-summarizer

![Screenshot of the app](screenshot.png)

## How it works

Text is tokenized, read by the encoder, summarized token by token by the decoder, then decoded back into words.

- Model: [`sshleifer/distilbart-cnn-12-6`](https://huggingface.co/sshleifer/distilbart-cnn-12-6)
- Libraries: Transformers, PyTorch, Streamlit, Gradio

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit app for running locally |
| `app_gradio.py` | Gradio app used on Hugging Face (needs the ZeroGPU setup) |
| `requirements.txt` | Dependencies |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- Input beyond 1,024 tokens (about 700 words) is cut off.
- The model was trained on news, so other kinds of text may summarize poorly.
- Summaries can contain mistakes. Check important facts against the original.

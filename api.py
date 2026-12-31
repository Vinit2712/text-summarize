from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL = "sshleifer/distilbart-cnn-12-6"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL)

app = FastAPI()

class Request(BaseModel):
    text: str

@app.post("/summarize")
def summarize(req: Request):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text is empty")
    if len(req.text) > 10000:
        raise HTTPException(status_code=413, detail="Text is too long")

    inputs = tokenizer(req.text, return_tensors="pt", truncation=True, max_length=1024)
    output = model.generate(**inputs, max_new_tokens=150)
    return {"summary": tokenizer.decode(output[0], skip_special_tokens=True)}
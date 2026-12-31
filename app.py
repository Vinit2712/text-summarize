import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL = "sshleifer/distilbart-cnn-12-6"

@st.cache_resource
def load():
    return AutoTokenizer.from_pretrained(MODEL) , AutoModelForSeq2SeqLM.from_pretrained(MODEL)

tokenizer , model = load()

st.title("Text Summarizer")
text = st.text_area("Paste Text" , height = 250)
length = st.radio("Length" , ["Short" , "Long"])
if length =="Short":
    min_len , max_len = 10 , 45
else:
    min_len , max_len = 70 , 150

if st.button("Summarize") and text.strip():
    inputs = tokenizer(text , return_tensors = "pt" , truncation = True , max_length = 1024)
    output = model.generate(**inputs , max_new_tokens = max_len, min_length = min_len , num_beams = 1)
    st.write(tokenizer.decode(output[0], skip_special_tokens=True))
import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch
from ibm_watson import TextToSpeechV1
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
import base64
import os
import tempfile

# -------------------- Config --------------------
st.set_page_config(page_title="EchoVerse", layout="wide")
st.title("🎧 EchoVerse – AI-Powered Audiobook Generator")
st.markdown("Transform text into expressive, downloadable audio with tone customization and voice selection.")

# -------------------- Sidebar: Inputs --------------------
st.sidebar.header("🔧 Customize Audio")
tone = st.sidebar.selectbox("Choose Tone", ["Neutral", "Suspenseful", "Inspiring"])
voice = st.sidebar.selectbox("Choose Voice", ["en-US_LisaV3Voice", "en-US_MichaelV3Voice", "en-US_AllisonV3Voice"])

# -------------------- File Upload / Text Input --------------------
uploaded_file = st.file_uploader("📁 Upload a .txt File", type=["txt"])
input_text = ""

if uploaded_file:
    input_text = uploaded_file.read().decode("utf-8")
else:
    input_text = st.text_area("✍️ Or paste your text here", height=300)

# -------------------- Hugging Face Model Setup --------------------
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained("ibm/granite-3b-instruct", token=True)
    model = AutoModelForCausalLM.from_pretrained(
        "ibm/granite-3b-instruct",
        device_map="auto",
        torch_dtype=torch.float16,
        token=True
    )
    return tokenizer, model

if input_text:
    tokenizer, model = load_model()

# -------------------- Prompt Construction --------------------
def generate_rewrite(input_text, tone):
    system_prompt = f"Rewrite the following text in a {tone.lower()} tone, while preserving the original meaning:\n\n"
    prompt = system_prompt + input_text

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(model.device)
    output = model.generate(**inputs, max_new_tokens=500, do_sample=True, top_p=0.9, temperature=0.8)
    result = tokenizer.decode(output[0], skip_special_tokens=True)

    # Extract only rewritten portion
    rewritten_text = result.replace(prompt, "").strip()
    return rewritten_text

# -------------------- IBM Watson TTS Setup --------------------
def setup_tts():
    authenticator = IAMAuthenticator("YOUR_IBM_API_KEY")
    tts = TextToSpeechV1(authenticator=authenticator)
    tts.set_service_url("YOUR_IBM_SERVICE_URL")
    return tts

# -------------------- Text-to-Speech --------------------
def text_to_speech(text, voice):
    tts = setup_tts()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as audio_file:
        audio_path = audio_file.name
        with open(audio_path, 'wb') as f:
            response = tts.synthesize(text, voice=voice, accept='audio/mp3').get_result()
            f.write(response.content)
    return audio_path

# -------------------- Main UI Logic --------------------
if input_text:
    if st.button("✨ Generate Audiobook"):
        with st.spinner("Rewriting text with selected tone..."):
            rewritten_text = generate_rewrite(input_text, tone)

        # Layout: Side-by-Side Display
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📝 Original Text")
            st.text_area("", input_text, height=300, key="original")

        with col2:
            st.subheader(f"🎨 {tone} Rewritten Text")
            st.text_area("", rewritten_text, height=300, key="rewritten")

        with st.spinner("🗣️ Generating voice narration..."):
            audio_file = text_to_speech(rewritten_text, voice)

        # Audio player and download
        st.subheader("🎧 Audio Playback")
        audio_bytes = open(audio_file, 'rb').read()
        st.audio(audio_bytes, format="audio/mp3")

        st.download_button(
            label="⬇️ Download MP3",
            data=audio_bytes,
            file_name="echoverse_output.mp3",
            mime="audio/mp3"
        )

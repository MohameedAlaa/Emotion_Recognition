import io

import streamlit as st

from src.inference import predict
from src.listener import SURE
from src.speech import NoSpeechError

st.set_page_config(page_title="Speech Emotion Recognition", page_icon=":material/mic:", layout="centered")

st.title("Speech Emotion Recognition")
st.write("Say a sentence with feeling, or choose a recording. The model learned from actors speaking "
         "English and Arabic, so clear, acted emotion works best.")

record_tab, file_tab = st.tabs(["Record", "Choose a file"])
with record_tab:
    recording = st.audio_input("Press the microphone, speak for a few seconds, then press stop")
with file_tab:
    upload = st.file_uploader("WAV, MP3, FLAC or OGG", type=["wav", "mp3", "flac", "ogg"])
    if upload:
        st.audio(upload)

audio = upload or recording
if audio:
    try:
        with st.spinner("Listening…"):
            emotion, probabilities = predict(io.BytesIO(audio.getvalue()))
    except NoSpeechError as error:
        st.warning(str(error))
    except Exception as error:  # an unreadable file must not take the page down
        print(f"Could not read the audio: {error!r}")
        st.error("This file could not be read as audio. Try a WAV or MP3 recording.")
    else:
        ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
        if ranked[0][1] >= SURE:
            st.success(f"I think this is **{emotion}** ({ranked[0][1]:.0%})")
        else:
            st.info(f"I'm not sure. It sounds most like **{emotion}** ({ranked[0][1]:.0%}) or {ranked[1][0]} ({ranked[1][1]:.0%}).")
        for name, probability in ranked:
            st.progress(probability, text=f"{name}: {probability:.0%}")
        st.caption("On voices it never heard, the model is right about two times in three in English, and just over half "
                   "the time in Saudi, Jordanian and Moroccan Arabic. Calm includes neutral.")

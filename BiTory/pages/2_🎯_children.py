import json
import os
import re
import sys
import importlib
from pathlib import Path

import openai
import streamlit as st
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import utils
if not hasattr(utils, "render_navigation_sidebar"):
    utils = importlib.reload(utils)
utils.render_navigation_sidebar()


st.title("Hi my buddy🎈")

chat_container = st.container()
input_container = st.container()

load_dotenv(verbose=True)
openai.api_key = os.getenv("OPENAI_API_KEY")


utils.ensure_session_context(
    ["pv_outputs", "session_id", "select_language", "select_lang_name", "parent_prefer"]
)

if "child_prefer" not in st.session_state:
    st.session_state.child_prefer = None
if "child_input" not in st.session_state:
    st.session_state.child_input = None

if "child_messages" not in st.session_state:
    st.session_state.child_messages = [
        {
            "role": "system",
            "content": """
너는 아이와 대화하며 친구가 되어주는 챗봇이야.

1. 아이의 선호 요소를 파악해 (예: 좋아하는 음식, 동물, 캐릭터 등).
2. 아이의 답변에서 키워드를 찾아.
3. 질문은 총 5개를 하되, 한 번에 여러 질문을 하지 마.
4. 아이가 답하면 다음 질문을 해. 마지막 답변을 들은 후에는 "너가 좋아하는 것들로 동화를 만들어 줄게" 같은 말을 하고, 질문으로 끝내지 마.

모든 답변을 다 받으면 아래 <예시>처럼 정리해.

형식: {답변1의 키워드, 답변2의 키워드, 답변3의 키워드, 답변4의 키워드, 답변5의 키워드}
<예시>: {젤리, 고양이, 하늘색, 숨바꼭질, 루피}
""",
        },
        {
            "role": "assistant",
            "content": "Hi! I'm your buddy and I'm here to make your own fairytale! You ready?",
        },
    ]


with chat_container:
    for message in st.session_state.child_messages:
        if message["role"] == "system":
            continue
        with st.chat_message(message["role"]):
            st.write(message["content"])


with input_container:
    st.markdown(
        """
        <style>
        .stTextInput {
            position: fixed;
            bottom: 3rem;
            width: calc(100% - 15rem);
        }
        .stSpinner {
            position: fixed;
            bottom: 7rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    button_child = st.button("Record!")

    if button_child:
        try:
            audio_file = utils.record_audio(
                duration=5,
                fs=44100,
                filename=st.session_state.pv_outputs + "tmp_child_voice.wav",
            )
        except Exception:
            audio_file = None
            st.write("Microphone is unavailable, switching to text input.")

        if audio_file:
            user_audio = utils.recognize_speech(audio_file, target_lang="ko")
            if user_audio is not None:
                st.session_state.child_input = user_audio

    text_input = st.text_input("It's okay to type your answer instead.", key="text_input")
    if text_input:
        st.session_state.child_input = text_input
        del st.session_state["text_input"]
        st.rerun()

    if st.session_state.child_input is not None:
        st.session_state.child_messages.append(
            {"role": "user", "content": st.session_state.child_input}
        )
        with chat_container:
            with st.chat_message("user"):
                st.write(st.session_state.child_input)
        st.session_state.child_input = None

        with chat_container:
            with st.chat_message("assistant"):
                with st.spinner("thinking..."):
                    llm = openai.chat.completions.create(
                        model="gpt-4",
                        messages=st.session_state.child_messages,
                    )
                    gpt_response = "\n".join(
                        llm.choices[0].message.content.strip().split("\n")
                    )
                    st.session_state.child_messages.append(
                        {"role": "assistant", "content": gpt_response}
                    )
                    st.write(gpt_response)

        response = gpt_response.strip()
        if "{" in response and "}" in response:
            match = re.search(r"\{(.*?)\}", response)
            if match:
                st.session_state.child_prefer = match.group(1).strip()


if st.session_state.child_prefer is not None:
    filename_c = st.session_state.session_id + "_child_prefer.json"
    with open(st.session_state.pv_outputs + filename_c, "w", encoding="utf-8") as f:
        json.dump(st.session_state.child_prefer, f, ensure_ascii=False, indent=4)
    st.write("Preference summary complete. You can move to the next page.")
    st.page_link("pages/3_📖_Fairytale.py", label="Fairytale", icon="📖")

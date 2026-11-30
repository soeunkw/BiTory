import json
import os
import sys
import importlib
from pathlib import Path

import openai
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import utils

if not hasattr(utils, "render_navigation_sidebar"):
    utils = importlib.reload(utils)

st.set_page_config(layout="wide")
utils.render_navigation_sidebar()

st.title("Parent-Child Interaction 🎈")
st.markdown("----------------------")

load_dotenv(verbose=True)
client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


utils.ensure_session_context(
    ["pv_outputs", "session_id", "select_language", "select_lang_name"]
)

if "all_messages" not in st.session_state:
    utils.restore_existing_story_outputs()

if "dict_imgs" not in st.session_state:
    st.session_state.dict_imgs = {}
if "show_text" not in st.session_state:
    st.session_state.show_text = False
if "child_input" not in st.session_state:
    st.session_state.child_input = None

story_path = (
    st.session_state.pv_outputs
    + st.session_state.session_id
    + "_all_prompt.json"
)
all_messages = st.session_state.get("all_messages")
if all_messages is None:
    all_messages = utils.load_json_file_if_exists(story_path)

if all_messages is None:
    st.error("Story data not found.")
    st.code(r"streamlit run .\pages\3_📖_Fairytale.py")
    st.stop()

st.session_state.all_messages = all_messages

generated_korean_fairytale = []
for message in st.session_state.all_messages:
    page_num = message["page"]
    generated_korean_fairytale.append(message["content_ko"])

    st.write(message["content_ko"])
    st.write(message["content_l2"])

    saved_audio_paths = st.session_state.get("page_audio", {}).get(page_num, {})
    audio_paths = {
        "ko": saved_audio_paths.get("ko")
        or os.path.join(
            st.session_state.pv_outputs,
            "voices",
            st.session_state.session_id,
            f"{utils.PAGE_LABEL} {page_num}_ko.wav",
        ),
        "l2": saved_audio_paths.get("l2")
        or os.path.join(
            st.session_state.pv_outputs,
            "voices",
            st.session_state.session_id,
            f"{utils.PAGE_LABEL} {page_num}_{st.session_state.select_language}.wav",
        ),
    }

    has_ko_audio = os.path.exists(audio_paths["ko"])
    has_l2_audio = os.path.exists(audio_paths["l2"])
    if has_ko_audio:
        st.audio(audio_paths["ko"])
    if has_l2_audio:
        st.audio(audio_paths["l2"])
    if not has_ko_audio and not has_l2_audio:
        st.caption("No playable audio available.")

    image_path = st.session_state.dict_imgs.get(page_num)
    if image_path and os.path.exists(image_path):
        resized_image = Image.open(image_path)
        resized_image = resized_image.resize((512, 512))
        st.image(resized_image)

generated_korean_fairytale = " ".join(generated_korean_fairytale)

st.markdown("----------------------")
st.write("Fairytale Generation Completed! Interaction Begins")

st.write("Press **See Question** to generate questions, or press **Restart** to resume the process")
st.write("If you hit the **Record** button, you will have **10 seconds** to respond.")


create_question_col, restart_col = st.columns([1, 4.5])
st.text("")

with restart_col:
    if st.button("Restart"):
        st.session_state.pop("interaction_messages", None)
        st.session_state.pop("child_input", None)
        st.session_state.show_text = False
        st.rerun()

chat_container = st.container()
input_container = st.container()

if "interaction_messages" not in st.session_state:
    st.session_state.interaction_messages = [
        {
            "role": "system",
            "content": f"""
당신은 아이의 한국어와 제2언어인 {st.session_state.select_lang_name} 언어 능력을 키워주는 GPT입니다.
반드시 아래에 제시된 <Fairytale>을 참고해야 합니다.

<Fairytale>
{generated_korean_fairytale}

GPT의 질문은 반드시 이 동화 이야기를 바탕으로 해야 합니다.
질문 수준은 아이의 관점에서 이해할 수 있는 수준이어야 합니다.
그다음, 이야기 속에서 아이의 인지 수준에 맞는 동사나 형용사 하나를 고르세요.
아이는 그 단어의 유의어나 반의어로 답하게 됩니다.
아래 두 개의 <Example>을 참고해서, 친근하고 다정한 방식으로 진행하세요.

<Example 1>
1. GPT 시작: 생성된 동화는 어땠나요? 아이에게 질문을 해도 괜찮을까요?
2. 부모의 대답: 네, 괜찮아요.
3. GPT의 질문: 이야기에서 고양이 퍼플이 장난감 블록으로 축구장을 만들었어요! 너는 블록이나 장난감으로 무엇을 만들어 본 적이 있니? 😊
4. 아이의 대답: 저는 블록으로 경찰차를 만들었어요.
5. GPT의 반응: 와! 블록으로 경찰차를 만들었다니 정말 멋지다! 🚔 “만들다”와 비슷한 말로는 “꾸미다”가 있어. 이번에는 이 단어를 넣어서 엄마에게 질문해 볼까? 🙋 {st.session_state.select_lang_name}로도 같이 말해 보자!

<Example 2>
1. GPT 시작: 생성된 동화는 어땠나요? 아이에게 질문을 해도 괜찮을까요?
2. 부모의 대답: 네, 부탁해요.
3. GPT의 질문: 정말 재미있는 이야기였지! 민지가 소미와 함께 추석을 즐기는 모습이 참 따뜻했어 😊 너는 가족과 특별한 날을 어떻게 보내니?
4. 아이의 대답: 같이 맛있는 음식을 먹어요.
5. GPT의 반응: 정말 좋다! 가족과 함께 먹으면 음식이 더 맛있지. 😋 “맛있다”의 반대말은 “맛없다”야. 이번에는 이 단어가 들어간 질문을 엄마에게 해 보자! 🙋 {st.session_state.select_lang_name}로도 같이 말해 보자!

추가 지침:
- 한 번에 질문은 하나만 하세요.
- 말투는 따뜻하고, 친근하고, 아이 눈높이에 맞추세요.
- 답변은 짧고 말로 따라 하기 쉽게 만드세요.
- 아이가 대답한 뒤에는 먼저 한국어로 반응하세요.
""",
        },
        {
            "role": "assistant",
            "content": (
                "방금 본 동화에 대해 아이와 이야기해 볼까요? "
                "준비되면 **See Questions** 버튼을 눌러 주세요."
            ),
        },
    ]

with create_question_col:
    if st.button("See Questions"):
        st.session_state.interaction_messages.append(
            {"role": "user", "content": "대화를 시작할 첫 질문을 만들어 주세요."}
        )
        with st.spinner("Generating a question..."):
            llm = client.chat.completions.create(
                model="gpt-4",
                messages=st.session_state.interaction_messages,
            )
            gpt_response = "\n".join(
                llm.choices[0].message.content.strip().split("\n")
            )
            st.session_state.interaction_messages.append(
                {"role": "assistant", "content": gpt_response}
            )

with chat_container:
    for message in st.session_state.interaction_messages:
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

    button_child = st.button("Start Recording!")

    if button_child:
        audio_file = utils.record_audio(
            duration=10,
            fs=44100,
            filename=st.session_state.pv_outputs + "tmp_child_voice.wav",
        )
        if audio_file:
            user_audio = utils.recognize_speech(audio_file, target_lang="ko")
            if user_audio is not None:
                st.session_state.child_input = user_audio
            else:
                st.session_state.show_text = True
        else:
            st.write("Could not start audio recording.")
            st.session_state.show_text = True

    if st.session_state.show_text:
        text_input = st.text_input(
            "Speech recognition failed. Please type your answer instead.",
            key="text_input",
        )
        if text_input:
            st.session_state.child_input = text_input
            st.session_state.show_text = False
            st.rerun()

    if st.session_state.child_input is not None:
        st.session_state.interaction_messages.append(
            {"role": "user", "content": st.session_state.child_input}
        )
        with chat_container:
            with st.chat_message("user"):
                st.write(st.session_state.child_input)
        st.session_state.child_input = None

        with chat_container:
            with st.chat_message("assistant"):
                with st.spinner("Responding..."):
                    llm = client.chat.completions.create(
                        model="gpt-4",
                        messages=st.session_state.interaction_messages,
                    )
                    gpt_response = "\n".join(
                        llm.choices[0].message.content.strip().split("\n")
                    )
                    st.session_state.interaction_messages.append(
                        {"role": "assistant", "content": gpt_response}
                    )
                    st.write(gpt_response)

filename_l = st.session_state.session_id + "_interaction_qna.json"
with open(st.session_state.pv_outputs + filename_l, "w", encoding="utf-8") as f:
    json.dump(st.session_state.interaction_messages[1:], f, ensure_ascii=False, indent=4)

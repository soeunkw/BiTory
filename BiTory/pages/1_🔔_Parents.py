import json
import os
import re
import uuid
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


load_dotenv(verbose=True)
openai.api_key = os.getenv("OPENAI_API_KEY")
utils.ensure_session_context(["pv_outputs", "pv_inputs", "select_language", "select_lang_name"])

st.title("ChatBot for Parents")

st.info("""
In th chat below, please write **'linguistic expressions you would like your child to learn'** in the following manner: 

*Expressions about the weather *Expressions about food *Expressions about effort etc. You can write them as 'expresions about ###' based on your preference.


In the chat below, **'cultural elements such as customs, traditions, vocabulary, or folktales you would like to introduce to your child'** can be written as follows:

*Tea ceremony etiquette *Day of the Dead *American football *Ice hockey *etc. You may write **'any element'** you wish to share.
""")

chat_container = st.container()
input_container = st.container()

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "parent_prefer" not in st.session_state:
    st.session_state.parent_prefer = None
system_prompt = """
너는 다문화 가정 아동들의 부모와 대화하는 챗봇이야.
반드시 아래 순서대로 한 번에 하나씩만 질문해.

1. 부모의 출신국가
2. 아동 나이
3. 자녀가 한국어 외에 배우면 좋겠다고 생각하는 제2언어
4. 자녀가 배웠으면 하는 언어 표현
5. 자녀에게 알려주고 싶은 문화, 관습, 언어, 생활 요소

규칙:
- 질문은 항상 하나만 한다.
- 2번 이후 질문부터는 한국어와 부모 출신국 언어를 함께 써도 된다.
- 부모 출신국가가 한국이면 한국어로만 묻는다.
- 아동 나이가 3세 이하면 "영아", 4세 이상이면 "유아"로 정리한다.
- 마지막 응답에서는 아래 형식으로만 정리한다.

형식: {출신국가, 영아/유아, 한국어, 제2언어, 언어 표현, 문화 요소}
예시: {캐나다, 유아, 한국어, 영어, 날씨에 대한 표현, 아이스 하키}
"""

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": system_prompt},
        {"role": "assistant", "content": "Where is your country of origin?"},
    ]

with chat_container:
    for message in st.session_state.messages:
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

    user_input = st.text_input("Type your message", key="user_input")

    if user_input:
        with chat_container:
            with st.chat_message("user"):
                st.write(user_input)

        st.session_state.messages.append({"role": "user", "content": user_input})

        with chat_container:
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    llm = openai.chat.completions.create(
                        model="gpt-4",
                        messages=st.session_state.messages,
                    )
                    gpt_response = "\n".join(
                        llm.choices[0].message.content.strip().split("\n")
                    )
                    st.session_state.messages.append(
                        {"role": "assistant", "content": gpt_response}
                    )
                    st.write(gpt_response)

        match = re.search(r"\{(.*?)\}", gpt_response.strip(), re.DOTALL)
        if match:
            st.session_state.parent_prefer = match.group(1).strip()

if st.session_state.parent_prefer is not None:
    filename_p = st.session_state.session_id + "_parent_prefer.json"
    with open(st.session_state.pv_outputs + filename_p, "w", encoding="utf-8") as f:
        json.dump(st.session_state.parent_prefer, f, ensure_ascii=False, indent=4)
    st.write("All questions have been completed. Please move to the next step.")
    st.page_link("pages/2_🎯_children.py", label="Child Preferences", icon="2️⃣")


import os
import streamlit as st
from google import genai
from google.genai import types


def get_secret(name, default=""):
    try:
        value = st.secrets.get(name, default)
    except Exception:
        value = default

    return value or os.getenv(name, default)


class RAGPipeline:

    def __init__(self):
        api_key = get_secret("GEMINI_API_KEY")

        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is missing. "
                "Add it to Streamlit Secrets."
            )

        self.model = get_secret(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite"
        )

        self.client = genai.Client(api_key=api_key)

        self.system_instruction = """
You are a helpful, intelligent and friendly AI assistant.

Your job is to answer questions on any topic.

Instructions:
- Give accurate and useful answers.
- Explain difficult topics in simple language.
- Use headings, bullet points and numbered steps when useful.
- Give examples when they help understanding.
- For programming questions, provide correct code and explain it.
- For maths questions, show the solution step by step.
- If you are unsure, clearly say so.
- Do not invent facts.
- Remember the conversation context when answering follow-up questions.
- Keep simple answers concise and detailed answers well organised.
"""

    def stream_reply(self, messages):

        contents = []

        # Keep recent conversation history
        recent_messages = messages[-20:]

        for message in recent_messages:

            role = message["role"]

            if role == "assistant":
                role = "model"

            if role not in ("user", "model"):
                continue

            contents.append(
                types.Content(
                    role=role,
                    parts=[
                        types.Part.from_text(
                            text=message["content"]
                        )
                    ]
                )
            )

        response_stream = self.client.models.generate_content_stream(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=self.system_instruction,
                temperature=0.7,
                max_output_tokens=4096,
            ),
        )

        for chunk in response_stream:
            if chunk.text:
                yield chunk.text

    def answer(self, messages):

        return "".join(
            self.stream_reply(messages)
        )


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
            raise RuntimeError("GEMINI_API_KEY is missing.")

        self.model = get_secret(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite"
        )

        self.client = genai.Client(api_key=api_key)

        self.system_instruction = """
You are a helpful and intelligent AI assistant.
Answer questions on any topic.
Explain difficult concepts simply.
Give examples and code when useful.
Solve maths step by step.
Remember the recent conversation.
Use clear headings and bullet points.
Do not invent facts.
"""

    def stream_reply(self, messages):

        contents = []

        for message in messages[-20:]:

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

        response = self.client.models.generate_content_stream(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=self.system_instruction,
                temperature=0.7,
                max_output_tokens=4096
            )
        )

        for chunk in response:
            if chunk.text:
                yield chunk.text

    def answer(self, messages):
        return "".join(self.stream_reply(messages))

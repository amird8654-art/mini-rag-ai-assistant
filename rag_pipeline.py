
import os
import streamlit as st
from google import genai
from google.genai import types


class RAGPipeline:

    def __init__(self):
        api_key = st.secrets.get(
            "GEMINI_API_KEY",
            os.getenv("GEMINI_API_KEY", "")
        )

        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is missing.")

        self.model = st.secrets.get(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite"
        )

        self.client = genai.Client(api_key=api_key)

    def stream_reply(self, messages):
        contents = []

        for message in messages[-20:]:
            role = message["role"]

            if role == "assistant":
                role = "model"

            if role in ("user", "model"):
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
                system_instruction=(
                    "You are a helpful general AI assistant. "
                    "Answer clearly with examples when useful."
                ),
                temperature=0.7,
                max_output_tokens=4096
            )
        )

        for chunk in response:
            if chunk.text:
                yield chunk.text

    def answer(self, messages):
        return "".join(self.stream_reply(messages))

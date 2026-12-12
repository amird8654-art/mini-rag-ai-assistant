
import os
import streamlit as st
from google import genai
from google.genai import types


class RAGPipeline:

    def __init__(self):

        try:
            api_key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing.")

        try:
            self.model = st.secrets["GEMINI_MODEL"]
        except Exception:
            self.model = os.getenv(
                "GEMINI_MODEL",
                "gemini-3.5-flash-lite"
            )

        self.client = genai.Client(api_key=api_key)

        self.system_instruction = """
        You are a helpful general AI assistant.
        Answer questions on any topic.
        Explain concepts in simple language.
        Give examples when useful.
        For Python, provide working code.
        For mathematics, explain step by step.
        Be accurate and do not invent facts.
        """

    def answer(self, messages):

        contents = []

        for message in messages[-20:]:

            role = message.get("role")
            content = message.get("content", "")

            if role == "assistant":
                role = "model"

            if role not in ["user", "model"]:
                continue

            contents.append(
                types.Content(
                    role=role,
                    parts=[
                        types.Part.from_text(text=content)
                    ]
                )
            )

        if not contents:
            return "Please enter a message."

        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=self.system_instruction,
                temperature=0.7,
                max_output_tokens=4096
            )
        )

        if response.text:
            return response.text

        return "Gemini returned an empty response."

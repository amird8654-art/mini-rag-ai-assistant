
import os
import streamlit as st
from google import genai
from google.genai import types


class RAGPipeline:

    def __init__(self):

        # Read Gemini API key
        try:
            api_key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Add it to Streamlit Secrets."
            )

        # Read model name
        try:
            self.model = st.secrets["GEMINI_MODEL"]
        except Exception:
            self.model = os.getenv(
                "GEMINI_MODEL",
                "gemini-3.5-flash-lite"
            )

        self.client = genai.Client(api_key=api_key)

        self.system_instruction = """
You are a helpful, intelligent and friendly AI assistant.

Answer questions on any topic.

Rules:
1. Explain difficult concepts in simple language.
2. Give examples whenever useful.
3. Write correct Python and programming code.
4. Solve mathematics step by step.
5. Use headings and bullet points when helpful.
6. Remember the recent conversation.
7. Never invent information.
8. Give clear and useful answers.
"""

    def answer(self, messages):

        contents = []

        # Convert chat history into Gemini format
        for message in messages[-20:]:

            role = message.get("role", "")
            content = message.get("content", "")

            # Ensure content is text, not a list
            if not isinstance(content, str):
                content = str(content)

            content = content.strip()

            if not content:
                continue

            if role == "assistant":
                role = "model"

            if role not in ("user", "model"):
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

        # Generate Gemini response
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

        return "Gemini did not return a response. Please try again."

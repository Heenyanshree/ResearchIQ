
import os

from dotenv import load_dotenv
from google import genai


# Load environment variables from .env
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not found. Please check your .env file."
    )


# Initialize Gemini client
client = genai.Client(api_key=API_KEY)


def generate_answer(prompt: str) -> str:
    """
    Generate an answer using Google Gemini.
    """

    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    try:
        response = client.models.generate_content(
model="gemini-3.5-flash-lite",
            contents=prompt
        )

        if not response.text:
            raise RuntimeError("Gemini returned an empty response.")

        return response.text.strip()

    except Exception as error:
        raise RuntimeError(
            f"Gemini answer generation failed: {error}"
        ) from error

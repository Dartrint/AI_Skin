import base64
import json
import mimetypes
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv


load_dotenv()


def encode_file(filepath):
    with open(filepath, "rb") as file:
        return base64.b64encode(file.read()).decode("utf-8")


def get_media_type(filepath, fallback):
    media_type, _ = mimetypes.guess_type(filepath)
    return media_type or fallback


def brain_of_the_doctor(patient_text, image_filepath=None, video_filepath=None):
    gemini_api_key = os.environ.get("GEMINI_API_KEY")
    if not gemini_api_key:
        raise ValueError("Missing GEMINI_API_KEY in .env or environment")

    if not image_filepath:
        raise ValueError("Please upload a skin image before analysis.")

    prompt = (
        "You are a careful skin care assistant. Provide general informational guidance, not a diagnosis. "
        "Reply in two or three concise sentences. Do not use markdown, symbols, or asterisks because the response will be converted directly to audio.\n\n"
        f"Patient text: {patient_text}"
    )
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": get_media_type(image_filepath, "image/png"),
                            "data": encode_file(image_filepath),
                        }
                    },
                ],
            }
        ],
        "generationConfig": {
            "maxOutputTokens": 500,
            "temperature": 0.2,
        },
    }
    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    request = Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-goog-api-key": gemini_api_key,
            "Content-Type": "application/json",
        },
    )

    try:
        with urlopen(request, timeout=90) as response:
            result = json.loads(response.read())
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Gemini request failed ({error.code}): {detail}") from error
    except URLError as error:
        raise RuntimeError(f"Could not reach Gemini: {error.reason}") from error

    try:
        parts = result["candidates"][0]["content"]["parts"]
        text_parts = [part["text"] for part in parts if part.get("text")]
        return " ".join(text_parts)
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError(f"Unexpected Gemini response: {result}") from error

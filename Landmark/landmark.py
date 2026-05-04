import base64
import os

import requests

API_KEY = os.environ.get(
    "GOOGLE_VISION_API_KEY",
    "AIzaSyBiujQotFVbxN0IQ1riOpcqBqbp1XZItwQ",
)

def detect_landmark(image_path):
    if not API_KEY:
        return {"landmark": "None", "error": "Missing Google Vision API key."}

    try:
        with open(image_path, "rb") as img:
            content = img.read()

        encoded_image = base64.b64encode(content).decode("utf-8")
        url = f"https://vision.googleapis.com/v1/images:annotate?key={API_KEY}"
        payload = {
            "requests": [
                {
                    "image": {"content": encoded_image},
                    "features": [{"type": "LANDMARK_DETECTION"}],
                }
            ]
        }

        response = requests.post(url, json=payload, timeout=15)
        if response.status_code != 200:
            print(
                f"[DEBUG] Vision API status={response.status_code} body={response.text[:500]}"
            )
        try:
            result = response.json()
        except ValueError:
            return {
                "landmark": "None",
                "error": f"Invalid Vision API response: {response.text[:200]}",
            }

        if response.status_code != 200:
            message = None
            if isinstance(result, dict):
                message = (result.get("error") or {}).get("message")
            return {
                "landmark": "None",
                "error": f"Vision API error ({response.status_code}): {message or 'Unknown error'}",
            }

        responses = result.get("responses") or []
        annotations = None
        if responses and isinstance(responses[0], dict):
            annotations = responses[0].get("landmarkAnnotations")

        if annotations:
            landmark = annotations[0].get("description") or "None"
        else:
            landmark = "None"

        return {"landmark": landmark, "error": None}
    except Exception as error:
        return {"landmark": "None", "error": str(error)}

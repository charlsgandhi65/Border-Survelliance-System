import logging

from transformers import CLIPProcessor, CLIPModel
from transformers import logging as hf_logging
from huggingface_hub.utils import logging as hf_hub_logging
import torch
from PIL import Image


hf_logging.set_verbosity_error()
logging.getLogger("transformers").setLevel(logging.ERROR)
hf_hub_logging.set_verbosity_error()
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

model = None
processor = None


def _load_clip():
    global model, processor
    if model is None or processor is None:
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

labels = [
    "desert border India",
    "Rajasthan desert fence",
    "Punjab agricultural border road",
    "mountain border India Ladakh",
    "snowy high altitude border",
    "urban Indian street",
    "indoor room",
    "forest border area India",
    "Taj Mahal monument Agra India",
    "river border crossing India",
]


def infer_scene(image_path):
    try:
        _load_clip()
        image = Image.open(image_path).convert("RGB")

        inputs = processor(
            text=labels,
            images=image,
            return_tensors="pt",
            padding=True,
        )

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits_per_image
            probs = logits.softmax(dim=1)

        best_idx = int(probs.argmax())
        best_label = labels[best_idx]
        confidence = float(probs[0][best_idx])

        return {
            "scene_guess": best_label,
            "scene_confidence": round(confidence, 4),
        }
    except Exception:
        return {
            "scene_guess": "unknown",
            "scene_confidence": 0.0,
        }

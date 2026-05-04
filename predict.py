import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load MobileNetV2
model = models.mobilenet_v2(weights="IMAGENET1K_V1")

# Modify final layer
model.classifier[1] = nn.Linear(1280, 6)

# Load trained weights
base_dir = os.path.dirname(__file__)
model_path = os.path.join(base_dir, "army_classifier.pth")

model.load_state_dict(torch.load(
    model_path,
    map_location=device))

model = model.to(device)
model.eval()

# Class labels
class_names = [
    "armed_person",
    "army_person",
    "drones",
    "explosion",
    "normal_person",
    "ships_cluster",
]

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

def predict_image(image_path):

    image = Image.open(image_path).convert("RGB")
    image = transform(image)
    image = image.unsqueeze(0)
    image = image.to(device)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)
        print("Probabilities:", probabilities)

    confidence, predicted = torch.max(probabilities, 1)

    predicted_class = class_names[predicted.item()]
    confidence = confidence.item()

    return predicted_class, confidence


# Test prediction
if __name__ == "__main__":

    image_path = os.path.join(os.path.dirname(__file__), "test.jpg")

    prediction, confidence = predict_image(image_path)

    threat_map = {
        "armed_person": "HIGH",
        "army_person": "LOW",
        "drones": "HIGH",
        "explosion": "HIGH",
        "normal_person": "MEDIUM",
        "ships_cluster": "HIGH",
    }
    threat = threat_map.get(prediction, "NONE")

    print("Prediction:", prediction)
    print("Confidence:", round(confidence*100,2), "%")
    print("Threat Level:", threat)


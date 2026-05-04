import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(1280, 6)

base_dir = os.path.dirname(__file__)
model_path = os.path.join(base_dir, "army_classifier.pth")
dataset_path = os.path.join(base_dir, "dataset")

model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# Image transforms
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

# Load validation dataset
val_dataset = datasets.ImageFolder(dataset_path, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=8)

correct = 0
total = 0

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total

print("Validation Accuracy:", accuracy, "%")
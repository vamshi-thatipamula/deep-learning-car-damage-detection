import os
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image

# Path to the saved model, relative to THIS file (works on Mac, Windows and in Docker)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "saved_models", "car_damage_resnet50.pth")

# Readable names for the app, in the same order as the training labels
DISPLAY_NAMES = {
    "F_Breakage": "Front Breakage",
    "F_Crushed":  "Front Crushed",
    "F_Normal":   "Front Normal",
    "R_Breakage": "Rear Breakage",
    "R_Crushed":  "Rear Crushed",
    "R_Normal":   "Rear Normal",
}

# Same image preparation as validation/test in the notebook (no random changes)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class CarClassifierResNet(nn.Module):
    """Same architecture as Model 4a in the notebook."""
    def __init__(self, num_classes=6, dropout_rate=0.5):
        super().__init__()
        self.model = models.resnet50(weights=None)   # no download: our own weights are loaded below
        self.model.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.model.fc.in_features, num_classes)
        )

    def forward(self, x):
        return self.model(x)


trained_model = None
class_names = None


def load_model():
    """Load the saved model once and keep it in memory."""
    global trained_model, class_names
    if trained_model is None:
        checkpoint = torch.load(MODEL_PATH, map_location="cpu")
        class_names = checkpoint["class_names"]
        trained_model = CarClassifierResNet(num_classes=len(class_names),
                                            dropout_rate=checkpoint["dropout_rate"])
        trained_model.load_state_dict(checkpoint["model_state_dict"])
        trained_model.eval()
    return trained_model


def predict(image_path):
    """Return the predicted class name and the model's confidence (0–100%)."""
    model = load_model()
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0)          # [3,224,224] → [1,3,224,224]

    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)[0]   # 6 scores → 6 probabilities
        confidence, predicted_class = torch.max(probabilities, 0)

    label = DISPLAY_NAMES[class_names[predicted_class.item()]]
    return label, round(confidence.item() * 100, 1)

import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
from PIL import Image
from pathlib import Path
from torchvision import transforms

from model import ColonCancerCNN


# ==========================================
# PATHS AND SETTINGS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_DIR / "dataset" / "raw"
    / "ColonCancerCT-2025 A Dataset of Abdominal CT Scans"
    / "Split_Data" / "Split_Data"
)

MODEL_PATH = PROJECT_DIR / "models" / "best_model.pth"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "gradcam"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASS_NAMES = ["Non_Cancer", "cancer"]


# ==========================================
# IMAGE TRANSFORMATION
# ==========================================

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5],
        std=[0.5]
    )
])


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

print("Loading trained CNN model...")

model = ColonCancerCNN(num_classes=2).to(DEVICE)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Model loaded successfully!")
print("Device:", DEVICE)


# ==========================================
# GRAD-CAM CLASS
# ==========================================

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.gradients = None
        self.activations = None

        self.forward_hook = target_layer.register_forward_hook(
            self.save_activation
        )

        self.backward_hook = target_layer.register_full_backward_hook(
            self.save_gradient
        )

    def save_activation(self, module, input, output):

        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):

        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_class):

        self.model.zero_grad(set_to_none=True)

        output = self.model(input_tensor)

        score = output[:, target_class]
        score.backward()

        gradients = self.gradients
        activations = self.activations

        weights = gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = torch.sum(
            weights * activations,
            dim=1
        )

        cam = F.relu(cam)

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze()

        cam = cam.cpu().numpy()

        cam = cam - cam.min()

        if cam.max() > 0:
            cam = cam / cam.max()

        return cam

    def close(self):

        self.forward_hook.remove()
        self.backward_hook.remove()


# ==========================================
# SELECT TEST IMAGE
# ==========================================

image_path = (
    DATASET_DIR / "test" / "cancer"
    / "image_1.png"
)

if not image_path.exists():

    raise FileNotFoundError(
        f"Image not found: {image_path}"
    )


# ==========================================
# PREPARE IMAGE
# ==========================================

original_image = Image.open(image_path).convert("L")

input_tensor = transform(original_image)
input_tensor = input_tensor.unsqueeze(0).to(DEVICE)


# ==========================================
# PREDICTION
# ==========================================

with torch.no_grad():

    prediction = model(input_tensor)

    probabilities = torch.softmax(
        prediction,
        dim=1
    )

    predicted_class = probabilities.argmax(dim=1).item()

    confidence = probabilities[0, predicted_class].item() * 100

print("\n===== CNN PREDICTION =====")

print("Actual folder class: cancer")

print(
    "Predicted class:",
    CLASS_NAMES[predicted_class]
)

print(
    "Model score (softmax):",
    f"{confidence:.2f}%"
)


# ==========================================
# GENERATE GRAD-CAM
# ==========================================

target_layer = model.features[12]

gradcam = GradCAM(model, target_layer)

cam = gradcam.generate(
    input_tensor,
    predicted_class
)

gradcam.close()


# ==========================================
# SAVE VISUALIZATION
# ==========================================

image_array = np.array(
    original_image.resize((224, 224))
)

fig, axes = plt.subplots(1, 3, figsize=(14, 5))

axes[0].imshow(image_array, cmap="gray")
axes[0].set_title("Original CT Image")

axes[1].imshow(cam, cmap="jet")
axes[1].set_title("Grad-CAM Heatmap")

axes[2].imshow(image_array, cmap="gray")
axes[2].imshow(cam, cmap="jet", alpha=0.4)
axes[2].set_title("Grad-CAM Overlay")

for ax in axes:
    ax.axis("off")

plt.suptitle(
    f"Predicted: {CLASS_NAMES[predicted_class]} "
    f"({confidence:.2f}%)"
)

plt.tight_layout()

output_path = OUTPUT_DIR / "gradcam_result.png"

plt.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\nGrad-CAM completed!")
print("Saved visualization:", output_path)

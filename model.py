
import torch
import torch.nn as nn


class ColonCancerCNN(nn.Module):

    def __init__(self, num_classes=2):
        super(ColonCancerCNN, self).__init__()

        self.features = nn.Sequential(

            # Convolution Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Convolution Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Convolution Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Convolution Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)

        return x


# ==========================================
# MODEL TEST
# ==========================================

if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = ColonCancerCNN(num_classes=2).to(device)

    dummy_input = torch.randn(2, 1, 224, 224).to(device)

    output = model(dummy_input)

    print("===== CNN MODEL TEST =====")
    print("Device:", device)
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Total parameters:",
          sum(p.numel() for p in model.parameters()))

    print("\nCNN model created successfully!")

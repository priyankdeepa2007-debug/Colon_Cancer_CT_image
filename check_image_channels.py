
from pathlib import Path
from PIL import Image
import numpy as np

DATASET_PATH = Path(
    "dataset/raw/ColonCancerCT-2025 A Dataset of Abdominal CT Scans/Split_Data/Split_Data"
)

splits = ["train", "val", "test"]
classes = ["cancer", "Non_Cancer"]

total = 0
identical_rgb = 0
opaque_alpha = 0
non_opaque_alpha = 0

print("\n===== CT IMAGE CHANNEL ANALYSIS =====")

for split in splits:
    for class_name in classes:

        folder = DATASET_PATH / split / class_name

        for path in folder.glob("*.png"):

            with Image.open(path) as image:
                rgba = np.array(image.convert("RGBA"))

            red = rgba[:, :, 0]
            green = rgba[:, :, 1]
            blue = rgba[:, :, 2]
            alpha = rgba[:, :, 3]

            total += 1

            if (
                np.array_equal(red, green)
                and np.array_equal(green, blue)
            ):
                identical_rgb += 1

            if np.all(alpha == 255):
                opaque_alpha += 1
            else:
                non_opaque_alpha += 1

print("\nTotal images:", total)

print(
    "Images with identical RGB channels:",
    identical_rgb
)

print(
    "Images with fully opaque alpha:",
    opaque_alpha
)

print(
    "Images with non-opaque alpha:",
    non_opaque_alpha
)

print("\n===== ANALYSIS COMPLETED =====")

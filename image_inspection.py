
from pathlib import Path
from collections import Counter
from PIL import Image, ImageOps, ImageDraw

BASE = Path(
    "dataset/raw/ColonCancerCT-2025 A Dataset of Abdominal CT Scans/"
    "Split_Data/Split_Data"
)

extensions = {".png", ".jpg", ".jpeg"}

dimension_counts = Counter()
corrupted = []
total = 0

samples = []

print("\n========== CT IMAGE INSPECTION ==========\n")

# Inspect all images
for split in ["train", "val", "test"]:

    for category in ["cancer", "Non_Cancer"]:

        folder = BASE / split / category

        if not folder.exists():
            print("Missing folder:", folder)
            continue

        files = [
            f for f in folder.iterdir()
            if f.suffix.lower() in extensions
        ]

        print(split, "-", category, ":", len(files))

        for file in files:

            total += 1

            try:
                with Image.open(file) as img:
                    img.verify()

                with Image.open(file) as img:
                    dimension_counts[img.size] += 1

                    # Collect two sample images per class and split
                    if len([
                        s for s in samples
                        if s[0] == split and s[1] == category
                    ]) < 2:
                        samples.append(
                            (split, category, file)
                        )

            except Exception:
                corrupted.append(str(file))

print("\nTOTAL IMAGES:", total)

print("\nIMAGE DIMENSIONS:")
for size, count in dimension_counts.most_common(10):
    print(size, ":", count)

print("\nCORRUPTED IMAGES:", len(corrupted))

# Create a contact sheet
if samples:
    width, height = 220, 240
    columns = 3
    rows = (len(samples) + columns - 1) // columns

    sheet = Image.new(
        "RGB",
        (columns * width, rows * height),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for i, (split, category, file) in enumerate(samples):

        with Image.open(file) as img:
            img = img.convert("RGB")
            img = ImageOps.fit(img, (200, 190))

        x = (i % columns) * width
        y = (i // columns) * height

        sheet.paste(img, (x + 10, y + 5))

        draw.text(
            (x + 10, y + 200),
            f"{split} - {category}",
            fill="black"
        )

    output = Path("results/sample_images.png")
    sheet.save(output)

    print("\nSample visualization saved:", output)

print("\n========== INSPECTION COMPLETED ==========")

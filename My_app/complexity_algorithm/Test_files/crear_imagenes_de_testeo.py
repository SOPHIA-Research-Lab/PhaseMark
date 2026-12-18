from PIL import Image, ImageDraw
import os
import random

# --- List of resolutions ---
resolutions = [
    (128, 128), (256, 256), (512, 512), (640, 480), (800, 600),
    (1024, 768), (1024, 1024), (1280, 960), (1600, 1200), (1920, 1440),
    (2048, 2048), (2560, 1920), (3840, 2880), (4096, 4096), (2*4096, 2*4096)
]

# --- Base output folder ---
base_folder = "imagenes_grises"
os.makedirs(base_folder, exist_ok=True)

# --- Generate 3 images per resolution ---
for width, height in resolutions:
    # Create a folder for this resolution
    folder_name = f"{width}x{height}"
    output_folder = os.path.join(base_folder, folder_name)
    os.makedirs(output_folder, exist_ok=True)

    for i in range(1, 4):
        # Create a grayscale image
        img = Image.new("L", (width, height))

        # Fill with a random gray pattern
        pixels = img.load()
        for x in range(width):
            for y in range(height):
                pixels[x, y] = random.randint(0, 255)  # gray value between 0 (black) and 255 (white)

        # Add text with the resolution
        draw = ImageDraw.Draw(img)
        text = f"{width}x{height} #{i}"
        draw.text((10, 10), text, fill=255)

        # Save the image in the corresponding subfolder
        filename = f"img{i}.png"
        img.save(os.path.join(output_folder, filename))

print("✅ Imágenes generadas por carpetas en:", base_folder)

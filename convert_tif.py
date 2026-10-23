import os
import rasterio
import numpy as np
from PIL import Image

# Ungaloda exact folder path
tif_folder = r"D:/IMAGE_16_GRID"
output_folder = "./preview_images"

os.makedirs(output_folder, exist_ok=True)

for filename in os.listdir(tif_folder):
    if filename.endswith(".tif"):
        tif_path = os.path.join(tif_folder, filename)
        try:
            with rasterio.open(tif_path) as src:
                # Read bands (RGB or multi-spectral)
                count = src.count
                if count >= 3:
                    # Read first 3 bands
                    img_arr = src.read([1, 2, 3]) # shape: (3, H, W)
                    img_arr = np.moveaxis(img_arr, 0, -1) # shape: (H, W, 3)
                else:
                    img_arr = src.read(1)
                    img_arr = np.stack([img_arr]*3, axis=-1)
                
                # Normalize values to 0-255 for PNG viewing
                img_min = img_arr.min()
                img_max = img_arr.max()
                if img_max > img_min:
                    img_norm = ((img_arr - img_min) / (img_max - img_min) * 255).astype(np.uint8)
                else:
                    img_norm = np.zeros_like(img_arr, dtype=np.uint8)
                
                # Save as PNG
                out_path = os.path.join(output_folder, filename.replace(".tif", ".png"))
                Image.fromarray(img_norm).save(out_path)
                print(f"Converted: {filename} -> PNG")
        except Exception as e:
            print(f"Could not convert {filename}: {e}")

print("All files successfully converted to PNG inside './preview_images' folder!")
# image_enhancer_corrected.py

import cv2
import os
import torch
from realesrgan import RealESRGANer
# Import the correct model architecture from the basicsr library
from basicsr.archs.rrdbnet_arch import RRDBNet
import urllib.request
import sys
from tqdm import tqdm # Import tqdm for the progress bar

# --- HARDCODED PATHS ---
# The 'r' before the string is important for Windows paths.
input_folder = r"C:\Users\Aastha sengar\Desktop\deepfake\real_cifake_images"
output_folder = r"C:\Users\Aastha sengar\Desktop\deepfake\real_enhanced_images-realesrgan"
model_name = 'RealESRGAN_x4plus.pth'

# Determine the directory of the script to correctly locate the model file
if getattr(sys, 'frozen', False):
    script_dir = os.path.dirname(sys.executable)
else:
    script_dir = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(script_dir, model_name)


def download_model():
    """Downloads the Real-ESRGAN model if it doesn't exist."""
    if not os.path.exists(model_path):
        print(f"Model '{model_name}' not found. Downloading...")
        try:
            url = f'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/{model_name}'
            urllib.request.urlretrieve(url, model_path)
            print("Download complete.")
        except Exception as e:
            print(f"--- CRITICAL ERROR ---")
            print(f"Failed to download the model automatically: {e}")
            print("\nPlease manually download the model from this URL:")
            print(f"https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/{model_name}")
            print(f"\nAnd place it in this directory: {script_dir}")
            return False
    return True

def main():
    """Main function to process images using the Real-ESRGAN model."""
    
    if not download_model():
        return

    print("Setting up the Real-ESRGAN model...")
    try:
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        upsampler = RealESRGANer(
            scale=4,
            model_path=model_path,
            model=model,
            tile=0,
            tile_pad=10,
            pre_pad=0,
            half=torch.cuda.is_available()
        )
        print("Model loaded successfully.")
    except Exception as e:
        print(f"--- CRITICAL ERROR ---")
        print(f"Could not initialize the Real-ESRGAN model: {e}")
        return

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created output directory: {output_folder}")

    supported_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(supported_extensions)]
    
    if not image_files:
        print(f"No supported image files found in '{input_folder}'.")
        return
        
    print(f"\nFound {len(image_files)} images to process...")

    # Use tqdm for a clean progress bar instead of printing every filename
    for filename in tqdm(image_files, desc="Enhancing images"):
        base_name, extension = os.path.splitext(filename)
        input_path = os.path.join(input_folder, filename)

        try:
            # FIX 2: Use IMREAD_UNCHANGED to correctly handle all image types
            image = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
            if image is None:
                # This will be shown in the tqdm progress bar's log
                tqdm.write(f"Warning: Could not read {filename}. Skipping.")
                continue
            
            output_image, _ = upsampler.enhance(image, outscale=4)
            
            if output_image is not None:
                # Change: Output filename will be the same as the input filename.
                output_filename = filename
                output_path = os.path.join(output_folder, output_filename)
                cv2.imwrite(output_path, output_image)

        except Exception as e:
            tqdm.write(f"An error occurred while processing {filename}: {e}")
            
    print("\nProcessing complete.")
    print(f"All enhanced images have been saved to: {output_folder}")

if __name__ == "__main__":
    main()


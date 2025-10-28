"""
Setup script to download OmniParser models from Hugging Face
"""
import os
import requests
from huggingface_hub import hf_hub_download

def setup_omniparser():
    print("Setting up OmniParser...")
    
    # Create directories
    os.makedirs("icon_detect", exist_ok=True)
    
    # Download icon detection model from Hugging Face
    print("Downloading icon detection model...")
    try:
        model_path = hf_hub_download(
            repo_id="microsoft/OmniParser",
            filename="icon_detect/best.pt",
            local_dir="."
        )
        print(f"✓ Model downloaded to: {model_path}")
    except Exception as e:
        print(f"Error downloading model: {e}")
        print("\nManual download instructions:")
        print("1. Go to: https://huggingface.co/microsoft/OmniParser/tree/main")
        print("2. Download 'icon_detect/best.pt'")
        print("3. Place it in './icon_detect/best.pt'")
    
    print("\nSetup complete!")

if __name__ == "__main__":
    setup_omniparser()

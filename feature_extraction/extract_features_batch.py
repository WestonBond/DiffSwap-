import os
from feature_extraction import FeatureExtractor
import argparse
import torch
import numpy as np
from utils.camera_utils import FOV_to_intrinsics, LookAtPoseSampler
from PIL import Image
import torchvision.transforms as transforms
import io

def load_image_safely(image_path, device):
    try:
        # First try to read the file as bytes
        with open(image_path, 'rb') as f:
            image_bytes = f.read()
        
        # Try to load the image from bytes
        img = Image.open(io.BytesIO(image_bytes))
        img = img.convert('RGB')
        
        # Resize to 256x256 as expected by the model
        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        
        # Apply transformations
        img_tensor = transform(img)
        # Add batch dimension and move to device
        img_tensor = img_tensor.unsqueeze(0).to(device)
        
        return img_tensor
    except Exception as e:
        print(f"Error loading image {image_path}: {str(e)}")
        return None

def get_default_camera_pose(device):
    # Create default camera parameters
    intrinsics = FOV_to_intrinsics(18.837, device=device)
    cam_pivot = torch.tensor([0, 0, 0], device=device)
    cam_radius = 2.7
    
    # Generate camera parameters using LookAtPoseSampler
    cam2world_pose = LookAtPoseSampler.sample(
        np.pi/2,  # Yaw (front view)
        np.pi/2,  # Pitch (front view)
        cam_pivot,
        radius=cam_radius,
        device=device
    )
    camera_params = torch.cat([cam2world_pose.reshape(-1, 16), intrinsics.reshape(-1, 9)], 1)
    return camera_params

def process_directory(input_dir, output_dir):
    # Create output directory if it doesn't exist with proper permissions
    try:
        os.makedirs(output_dir, exist_ok=True)
        # Ensure the directory has write permissions
        os.chmod(output_dir, 0o755)
    except Exception as e:
        print(f"Error creating output directory {output_dir}: {str(e)}")
        return
    
    # Initialize feature extractor
    extractor = FeatureExtractor()
    
    # Create default camera pose
    default_camera_pose = get_default_camera_pose(extractor.device)
    
    # Get all image files from input directory
    image_extensions = ('.jpg', '.jpeg', '.png')
    image_files = [f for f in os.listdir(input_dir) 
                  if f.lower().endswith(image_extensions)]
    
    # Process each image
    for image_file in image_files:
        # Construct input and output paths
        input_path = os.path.join(input_dir, image_file)
        base_name = os.path.splitext(image_file)[0]
        output_path = os.path.join(output_dir, f'feature_{base_name}.pt')
        
        print(f"Processing {image_file}...")
        
        # Load image safely
        img_tensor = load_image_safely(input_path, extractor.device)
        if img_tensor is None:
            print(f"Skipping {image_file} due to loading failure")
            continue
            
        try:
            # Ensure the output directory exists for this specific file
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            # Extract and save features with default camera pose
            extractor.extract_and_save_features(input_path, output_path, camera_pose=default_camera_pose)
            print(f"Saved features to {output_path}")
        except Exception as e:
            print(f"Error processing {image_file}: {str(e)}")
            print(f"Full error details:", e.__class__.__name__)
            # Print the full traceback for debugging
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Extract features from images in a directory')
    parser.add_argument('--input_dir', required=True, help='Directory containing input images')
    parser.add_argument('--output_dir', required=True, help='Directory to save feature files')
    
    args = parser.parse_args()
    process_directory(args.input_dir, args.output_dir)
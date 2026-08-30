import torch
import PIL.Image
import os
import torchvision.transforms as transforms
from models.inversion_coach import InversionCoach, TRANSFORM
from utils.camera_utils import FOV_to_intrinsics, LookAtPoseSampler
from models.faceswap_coach import configure_optimizers, load_image, load_parameter
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
import os.path as osp

def set_random_seed(seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class FeatureExtractor:
    def __init__(self):
        self.coach = InversionCoach()
        self.device = self.coach.device
        
    def extract_and_save_features(self, image_path, save_path, camera_pose=None, num_epochs=500, lr=3e-4):
        """Extract 3D features following exactly the inversion_coach process"""
        # Get image index from path
        name = os.path.splitext(os.path.basename(image_path))[0]
        
        # Load image exactly as in inversion_coach
        image = load_image(image_path, self.device)
        
        # Use provided camera_pose or try to load from default location
        if camera_pose is None:
            camera_pose_path = osp.join(osp.dirname(image_path), '..', 'camera_pose', name + '.npy')
            camera_pose = load_parameter(camera_pose_path, self.device)
        
        # Process image exactly as in inversion_coach
        x = torch.nn.functional.interpolate(image, size=[256, 256], mode='bilinear', align_corners=True)
        with torch.no_grad():
            # Keep x on GPU and move encoder to GPU if needed
            if next(self.coach.encoder.parameters()).device != self.device:
                self.coach.encoder = self.coach.encoder.to(self.device)
            w_pivot = self.coach.encoder(x) + self.coach.w_avg
        
        # # Optimization process from inversion_coach
        # real_images = image.to(self.device)
        # LPIPS_value_threshold = 0.06
        
        # self.coach.decoder.train()
        # optimizer = configure_optimizers(self.coach.decoder, lr)
        
        # print("Optimizing decoder...")
        # for _ in tqdm(range(num_epochs)):
        #     generated_images = self.coach.decoder.synthesis(w_pivot, camera_pose)['image']
        #     loss, loss_l2, loss_lpips = self.coach.calc_loss(generated_images, real_images)
        #     optimizer.zero_grad()
        #     if loss_lpips <= LPIPS_value_threshold:
        #         break
        #     loss.backward()
        #     optimizer.step()
            
        # self.coach.decoder.eval()
            
        # Save the features and optimized decoder state
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({
            'w_pivot': w_pivot,
            'camera_pose': camera_pose,
            # 'decoder_state': self.coach.decoder.state_dict()
        }, save_path)
        
        return w_pivot, camera_pose

    def load_features(self, feature_path):
        """Load saved features and decoder state"""
        data = torch.load(feature_path)
        if 'decoder_state' in data:
            self.coach.decoder.load_state_dict(data['decoder_state'])
        return data['w_pivot'], data['camera_pose']

class ImageReconstructor:
    def __init__(self):
        self.coach = InversionCoach()
        self.device = torch.device('cuda')
        # Ensure decoder is on GPU
        self.coach.decoder = self.coach.decoder.to(self.device)
        set_random_seed()
    
    def load_features(self, feature_path):
        """Load features from a file"""
        features = torch.load(feature_path)
        return features.to(self.device)  # Ensure loaded features are on GPU
    
    def reconstruct_image(self, features, output_path, angles=None):
        """Reconstruct image from features with optional different view angles"""
        if angles is None:
            angles = [(0, -0.2)]  # Default front view
            
        imgs = []
        # Get camera parameters
        intrinsics = FOV_to_intrinsics(18.837, device=self.device)
        cam_pivot = torch.tensor(self.coach.decoder.rendering_kwargs.get('avg_camera_pivot', [0, 0, 0]), device=self.device)
        cam_radius = self.coach.decoder.rendering_kwargs.get('avg_camera_radius', 2.7)
        
        # Ensure features are in the right shape [batch_size, num_ws, w_dim]
        if len(features.shape) == 2:
            features = features.unsqueeze(0)  # Add batch dimension if missing
        
        for angle_y, angle_p in angles:
            # Generate camera parameters using LookAtPoseSampler
            cam2world_pose = LookAtPoseSampler.sample(
                np.pi/2 + angle_y,  # Yaw
                np.pi/2 + angle_p,  # Pitch
                cam_pivot,
                radius=cam_radius,
                device=self.device
            )
            camera_params = torch.cat([cam2world_pose.reshape(-1, 16), intrinsics.reshape(-1, 9)], 1)
            
            # Ensure camera_params matches the batch size of features
            if camera_params.shape[0] != features.shape[0]:
                camera_params = camera_params.repeat(features.shape[0], 1)
            
            # Generate image with constant noise
            with torch.no_grad():
                img = self.coach.decoder.synthesis(features, camera_params, noise_mode='const')['image']
                img = (img.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8)
                imgs.append(img)
        
        # Combine all generated views
        final_img = torch.cat(imgs, dim=2)
        PIL.Image.fromarray(final_img[0].cpu().numpy(), 'RGB').save(output_path)
        
        return final_img 
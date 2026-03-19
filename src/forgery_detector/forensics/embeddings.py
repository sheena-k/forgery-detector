import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T

class SimilarityChecker:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Using the small, fast ViT model
        self.model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14').to(self.device)
        self.transform = T.Compose([
            T.Resize(256), T.CenterCrop(224), T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def get_score(self, img_path_a, img_path_b):
        """Returns Cosine Similarity (0.0 to 1.0)"""
        imgs = [Image.open(p).convert('RGB') for p in [img_path_a, img_path_b]]
        tensors = torch.stack([self.transform(i) for i in imgs]).to(self.device)
        
        with torch.no_grad():
            features = self.model(tensors)
        
        return F.cosine_similarity(features[0:1], features[1:2]).item()
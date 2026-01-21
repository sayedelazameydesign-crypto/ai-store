"""
Image processing head using Vision Transformer.
"""
import numpy as np
from typing import Dict, Any, Optional
from PIL import Image
import logging

try:
    from transformers import ViTImageProcessor, ViTModel
    import torch
except ImportError:
    ViTImageProcessor = None
    ViTModel = None
    torch = None

from .base_head import BaseHead

logger = logging.getLogger(__name__)


class ImageHead(BaseHead):
    """Image processing head for visual content."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.model_name = config.get('model_name', 'google/vit-base-patch16-224')
        self.image_size = config.get('image_size', 224)
        self.patch_size = config.get('patch_size', 16)
        self.num_channels = config.get('num_channels', 3)

    def initialize(self) -> None:
        """Initialize the vision model and processor."""
        if ViTImageProcessor is None or ViTModel is None or torch is None:
            raise ImportError("transformers and torch not installed. Install with: pip install transformers torch")

        try:
            self.processor = ViTImageProcessor.from_pretrained(self.model_name)
            self.model = ViTModel.from_pretrained(self.model_name)
            self.embedding_dim = self.model.config.hidden_size
            self._initialized = True
            logger.info(f"Initialized ImageHead with model: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize ImageHead: {e}")
            raise

    def _preprocess(self, data: Any) -> Image.Image:
        """Preprocess image data."""
        if isinstance(data, str):
            # Assume it's a file path
            try:
                image = Image.open(data)
            except Exception as e:
                raise ValueError(f"Could not open image file {data}: {e}")
        elif isinstance(data, Image.Image):
            image = data
        elif isinstance(data, dict) and 'image' in data:
            image = data['image']
        else:
            raise ValueError("Unsupported image data type")

        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Resize if too large (keep aspect ratio)
        max_size = self.image_size * 2
        if image.width > max_size or image.height > max_size:
            image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

        return image

    def _generate_embedding(self, processed_data: Image.Image) -> np.ndarray:
        """Generate embedding from image."""
        if not self._initialized:
            raise RuntimeError("ImageHead not initialized")

        # Process image
        inputs = self.processor(images=processed_data, return_tensors="pt")

        # Generate embeddings
        with torch.no_grad():
            outputs = self.model(**inputs)
            embedding = outputs.last_hidden_state[:, 0, :]  # CLS token

        # Convert to numpy and normalize
        embedding = embedding.squeeze().numpy()
        embedding = embedding / np.linalg.norm(embedding)

        return embedding.astype(np.float32)
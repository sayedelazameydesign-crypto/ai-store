"""
Text processing head using sentence transformers.
"""
import numpy as np
from typing import Dict, Any, Optional
import logging

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

from .base_head import BaseHead

logger = logging.getLogger(__name__)


class TextHead(BaseHead):
    """Text processing head for natural language text."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.model_name = config.get('model_name', 'sentence-transformers/all-MiniLM-L6-v2')
        self.max_length = config.get('max_length', 512)
        self.pooling_strategy = config.get('pooling_strategy', 'mean')

    def initialize(self) -> None:
        """Initialize the sentence transformer model."""
        if SentenceTransformer is None:
            raise ImportError("sentence-transformers not installed. Install with: pip install sentence-transformers")

        try:
            self.model = SentenceTransformer(self.model_name)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            self._initialized = True
            logger.info(f"Initialized TextHead with model: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize TextHead: {e}")
            raise

    def _preprocess(self, data: Any) -> str:
        """Preprocess text data."""
        if isinstance(data, str):
            text = data
        elif isinstance(data, dict) and 'text' in data:
            text = data['text']
        else:
            text = str(data)

        # Truncate if too long
        if len(text) > self.max_length:
            text = text[:self.max_length]

        return text

    def _generate_embedding(self, processed_data: str) -> np.ndarray:
        """Generate embedding from text."""
        if not self._initialized:
            raise RuntimeError("TextHead not initialized")

        # Generate embedding
        embedding = self.model.encode(processed_data, convert_to_numpy=True)

        # Ensure it's normalized for cosine similarity
        if self.pooling_strategy == 'mean':
            embedding = embedding / np.linalg.norm(embedding)

        return embedding.astype(np.float32)
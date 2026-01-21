"""
Code processing head using CodeBERT.
"""
import numpy as np
from typing import Dict, Any, Optional
import logging

try:
    from transformers import AutoTokenizer, AutoModel
    import torch
except ImportError:
    AutoTokenizer = None
    AutoModel = None
    torch = None

from .base_head import BaseHead

logger = logging.getLogger(__name__)


class CodeHead(BaseHead):
    """Code processing head for programming languages."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.model_name = config.get('model_name', 'microsoft/codebert-base')
        self.max_length = config.get('max_length', 512)
        self.pooling_strategy = config.get('pooling_strategy', 'cls')

    def initialize(self) -> None:
        """Initialize the code model and tokenizer."""
        if AutoTokenizer is None or AutoModel is None or torch is None:
            raise ImportError("transformers and torch not installed. Install with: pip install transformers torch")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.embedding_dim = self.model.config.hidden_size
            self._initialized = True
            logger.info(f"Initialized CodeHead with model: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize CodeHead: {e}")
            raise

    def _preprocess(self, data: Any) -> str:
        """Preprocess code data."""
        if isinstance(data, str):
            code = data
        elif isinstance(data, dict) and 'code' in data:
            code = data['code']
        else:
            code = str(data)

        # Truncate if too long (considering tokenization)
        # Rough estimate: 1 token ≈ 4 characters for code
        max_chars = self.max_length * 4
        if len(code) > max_chars:
            code = code[:max_chars]

        return code

    def _generate_embedding(self, processed_data: str) -> np.ndarray:
        """Generate embedding from code."""
        if not self._initialized:
            raise RuntimeError("CodeHead not initialized")

        # Tokenize
        inputs = self.tokenizer(
            processed_data,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=self.max_length
        )

        # Generate embeddings
        with torch.no_grad():
            outputs = self.model(**inputs)

            if self.pooling_strategy == 'cls':
                embedding = outputs.last_hidden_state[:, 0, :]  # CLS token
            elif self.pooling_strategy == 'mean':
                embedding = outputs.last_hidden_state.mean(dim=1)  # Mean pooling
            else:
                raise ValueError(f"Unsupported pooling strategy: {self.pooling_strategy}")

        # Convert to numpy and normalize
        embedding = embedding.squeeze().numpy()
        embedding = embedding / np.linalg.norm(embedding)

        return embedding.astype(np.float32)
"""
Base class for all head modules.
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import numpy as np
import logging

from ..core.backbone import DataProcessor

logger = logging.getLogger(__name__)


class BaseHead(DataProcessor):
    """Abstract base class for all head modules."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self._initialized = False
        self.model = None
        self.embedding_dim = 0

    def initialize(self) -> None:
        """Initialize the head module."""
        raise NotImplementedError("Subclasses must implement initialize()")

    def process(self, data: Any) -> Dict[str, Any]:
        """Process input data and return structured output with embedding."""
        if not self._initialized:
            raise RuntimeError(f"{self.__class__.__name__} not initialized")

        try:
            # Preprocess the data
            processed_data = self._preprocess(data)

            # Generate embedding
            embedding = self._generate_embedding(processed_data)

            return {
                'embedding': embedding,
                'processed_data': processed_data,
                'metadata': {
                    'head_type': self.__class__.__name__,
                    'model_name': getattr(self, 'model_name', 'unknown'),
                    'embedding_dim': self.embedding_dim
                }
            }
        except Exception as e:
            logger.error(f"Error processing data in {self.__class__.__name__}: {e}")
            raise

    @abstractmethod
    def _preprocess(self, data: Any) -> Any:
        """Preprocess input data for the specific modality."""
        pass

    @abstractmethod
    def _generate_embedding(self, processed_data: Any) -> np.ndarray:
        """Generate embedding from preprocessed data."""
        pass

    def get_embedding_dim(self) -> int:
        """Return the embedding dimension."""
        return self.embedding_dim

    def is_initialized(self) -> bool:
        """Check if the head is initialized."""
        return self._initialized
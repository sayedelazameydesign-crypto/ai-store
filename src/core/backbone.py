"""
Shared backbone for data processing and unified embeddings.
"""
import torch
import numpy as np
from typing import List, Dict, Any, Union, Optional
from abc import ABC, abstractmethod
from pathlib import Path
import logging

from .config import config

logger = logging.getLogger(__name__)


class DataProcessor(ABC):
    """Abstract base class for data processors."""

    @abstractmethod
    def process(self, data: Any) -> Dict[str, Any]:
        """Process input data and return structured output."""
        pass

    @abstractmethod
    def get_embedding_dim(self) -> int:
        """Return the embedding dimension for this processor."""
        pass


class EmbeddingGenerator:
    """Unified embedding generator for different modalities."""

    def __init__(self, device: str = "auto"):
        self.device = self._get_device(device)
        self.processors = {}
        logger.info(f"Initialized embedding generator on device: {self.device}")

    def _get_device(self, device: str) -> torch.device:
        """Determine the appropriate device."""
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif device == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        else:
            return torch.device("cpu")

    def register_processor(self, modality: str, processor: DataProcessor) -> None:
        """Register a data processor for a specific modality."""
        self.processors[modality] = processor
        logger.info(f"Registered processor for modality: {modality}")

    def generate_embedding(self, modality: str, data: Any) -> Optional[np.ndarray]:
        """Generate embedding for given data using appropriate processor."""
        if modality not in self.processors:
            logger.warning(f"No processor registered for modality: {modality}")
            return None

        try:
            processed_data = self.processors[modality].process(data)
            # For now, return a placeholder embedding
            # In practice, this would use the actual model to generate embeddings
            embedding_dim = self.processors[modality].get_embedding_dim()
            embedding = np.random.normal(0, 1, embedding_dim).astype(np.float32)
            # Normalize to unit vector for cosine similarity
            embedding = embedding / np.linalg.norm(embedding)
            return embedding
        except Exception as e:
            logger.error(f"Error generating embedding for {modality}: {e}")
            return None

    def batch_generate_embeddings(self, modality: str, data_list: List[Any]) -> List[Optional[np.ndarray]]:
        """Generate embeddings for a batch of data."""
        return [self.generate_embedding(modality, data) for data in data_list]


class UnifiedMemory:
    """Unified memory interface for storing and retrieving embeddings."""

    def __init__(self, embedding_dim: int = 768):
        self.embedding_dim = embedding_dim
        self.memory = {}
        self.metadata = {}
        logger.info(f"Initialized unified memory with embedding dimension: {embedding_dim}")

    def store(self, key: str, embedding: np.ndarray, metadata: Dict[str, Any] = None) -> None:
        """Store an embedding with associated metadata."""
        if embedding.shape[0] != self.embedding_dim:
            raise ValueError(f"Embedding dimension mismatch: expected {self.embedding_dim}, got {embedding.shape[0]}")

        self.memory[key] = embedding.copy()
        self.metadata[key] = metadata or {}
        logger.debug(f"Stored embedding for key: {key}")

    def retrieve(self, key: str) -> Optional[Dict[str, Any]]:
        """Retrieve an embedding and its metadata by key."""
        if key not in self.memory:
            return None

        return {
            'embedding': self.memory[key].copy(),
            'metadata': self.metadata[key].copy()
        }

    def search_similar(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search for most similar embeddings using cosine similarity."""
        if not self.memory:
            return []

        embeddings = np.stack(list(self.memory.values()))
        keys = list(self.memory.keys())

        # Cosine similarity
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        embedding_norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized_embeddings = embeddings / embedding_norms

        similarities = np.dot(normalized_embeddings, query_norm)

        # Get top-k results
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if similarities[idx] > 0:  # Only return positive similarities
                results.append({
                    'key': keys[idx],
                    'similarity': float(similarities[idx]),
                    'embedding': embeddings[idx].copy(),
                    'metadata': self.metadata[keys[idx]].copy()
                })

        return results

    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        return {
            'total_entries': len(self.memory),
            'embedding_dim': self.embedding_dim,
            'memory_usage_mb': len(self.memory) * self.embedding_dim * 4 / (1024 * 1024)  # float32
        }


class Backbone:
    """Main shared backbone coordinating all components."""

    def __init__(self):
        self.config = config
        self.embedding_generator = EmbeddingGenerator(
            device=self.config.get('backbone.device', 'auto')
        )
        self.memory = UnifiedMemory(
            embedding_dim=self.config.get('backbone.embedding_dim', 768)
        )
        self._initialized = False
        logger.info("Initialized AI agent backbone")

    def initialize(self) -> None:
        """Initialize all components."""
        if self._initialized:
            return

        # Initialize will be called after processors are registered
        self._initialized = True
        logger.info("Backbone initialization complete")

    def process_and_store(self, modality: str, data: Any, key: str, metadata: Dict[str, Any] = None) -> bool:
        """Process data, generate embedding, and store in memory."""
        embedding = self.embedding_generator.generate_embedding(modality, data)
        if embedding is None:
            return False

        self.memory.store(key, embedding, metadata)
        return True

    def query(self, modality: str, query_data: Any, top_k: int = 5) -> List[Dict[str, Any]]:
        """Query the system with data and retrieve similar items."""
        query_embedding = self.embedding_generator.generate_embedding(modality, query_data)
        if query_embedding is None:
            return []

        return self.memory.search_similar(query_embedding, top_k)

    def get_status(self) -> Dict[str, Any]:
        """Get system status and statistics."""
        return {
            'initialized': self._initialized,
            'device': str(self.embedding_generator.device),
            'registered_modalities': list(self.embedding_generator.processors.keys()),
            'memory_stats': self.memory.get_stats()
        }


# Global backbone instance
backbone = Backbone()
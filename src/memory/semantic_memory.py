"""
Semantic memory for storing concepts and relationships.
"""
import json
import numpy as np
from typing import List, Dict, Any, Optional, Set
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class ConceptNode:
    """Represents a concept in semantic memory."""

    def __init__(self, name: str, embedding: np.ndarray, modality: str, confidence: float = 1.0):
        self.name = name
        self.embedding = embedding.copy()
        self.modality = modality
        self.confidence = confidence
        self.relationships = {}  # Dict[concept_name, relationship_type]
        self.instances = []  # List of instance embeddings
        self.metadata = {}

    def add_relationship(self, other_concept: str, relationship_type: str, strength: float = 1.0) -> None:
        """Add a relationship to another concept."""
        self.relationships[other_concept] = {
            'type': relationship_type,
            'strength': strength
        }

    def add_instance(self, embedding: np.ndarray, metadata: Dict[str, Any] = None) -> None:
        """Add an instance of this concept."""
        self.instances.append({
            'embedding': embedding.copy(),
            'metadata': metadata or {}
        })

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'name': self.name,
            'embedding': self.embedding.tolist(),
            'modality': self.modality,
            'confidence': self.confidence,
            'relationships': self.relationships,
            'instances': [
                {
                    'embedding': instance['embedding'].tolist(),
                    'metadata': instance['metadata']
                }
                for instance in self.instances
            ],
            'metadata': self.metadata
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ConceptNode':
        """Create from dictionary."""
        node = cls(
            name=data['name'],
            embedding=np.array(data['embedding']),
            modality=data['modality'],
            confidence=data.get('confidence', 1.0)
        )
        node.relationships = data.get('relationships', {})
        node.metadata = data.get('metadata', {})

        # Load instances
        for instance_data in data.get('instances', []):
            embedding = np.array(instance_data['embedding'])
            metadata = instance_data['metadata']
            node.add_instance(embedding, metadata)

        return node


class SemanticMemory:
    """Semantic memory for storing concepts and their relationships."""

    def __init__(self, persistence_path: str = "data/memory/semantic.json", max_concepts: int = 5000):
        self.persistence_path = Path(persistence_path)
        self.persistence_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_concepts = max_concepts
        self.concepts = {}  # Dict[concept_name, ConceptNode]
        self._load_from_disk()
        logger.info(f"Initialized semantic memory with {len(self.concepts)} concepts")

    def add_concept(self,
                   name: str,
                   embedding: np.ndarray,
                   modality: str,
                   confidence: float = 1.0,
                   metadata: Dict[str, Any] = None) -> None:
        """Add or update a concept."""

        if name in self.concepts:
            # Update existing concept
            concept = self.concepts[name]
            concept.embedding = embedding.copy()
            concept.confidence = max(concept.confidence, confidence)
            if metadata:
                concept.metadata.update(metadata)
        else:
            # Create new concept
            if len(self.concepts) >= self.max_concepts:
                self._cleanup_concepts()

            concept = ConceptNode(name, embedding, modality, confidence)
            if metadata:
                concept.metadata.update(metadata)
            self.concepts[name] = concept

        self._save_to_disk()
        logger.debug(f"Added/updated concept: {name}")

    def find_similar_concepts(self,
                            query_embedding: np.ndarray,
                            modality: str = None,
                            top_k: int = 5) -> List[Dict[str, Any]]:
        """Find concepts similar to the query embedding."""

        candidates = []
        for concept in self.concepts.values():
            if modality and concept.modality != modality:
                continue

            similarity = self._cosine_similarity(query_embedding, concept.embedding)
            candidates.append({
                'name': concept.name,
                'similarity': similarity,
                'modality': concept.modality,
                'confidence': concept.confidence,
                'metadata': concept.metadata.copy()
            })

        # Sort by similarity
        candidates.sort(key=lambda x: x['similarity'], reverse=True)
        return candidates[:top_k]

    def get_concept(self, name: str) -> Optional[ConceptNode]:
        """Get a concept by name."""
        return self.concepts.get(name)

    def add_relationship(self,
                        concept1: str,
                        concept2: str,
                        relationship_type: str,
                        strength: float = 1.0) -> bool:
        """Add a relationship between two concepts."""

        if concept1 not in self.concepts or concept2 not in self.concepts:
            return False

        self.concepts[concept1].add_relationship(concept2, relationship_type, strength)
        # Add bidirectional relationship if not already present
        if concept2 not in self.concepts[concept2].relationships:
            self.concepts[concept2].add_relationship(concept1, relationship_type, strength)

        self._save_to_disk()
        return True

    def get_related_concepts(self, concept_name: str, relationship_type: str = None) -> List[Dict[str, Any]]:
        """Get concepts related to the given concept."""

        if concept_name not in self.concepts:
            return []

        concept = self.concepts[concept_name]
        related = []

        for related_name, rel_data in concept.relationships.items():
            if relationship_type and rel_data['type'] != relationship_type:
                continue

            if related_name in self.concepts:
                related.append({
                    'name': related_name,
                    'relationship': rel_data,
                    'concept': self.concepts[related_name]
                })

        return related

    def cluster_concepts(self, threshold: float = 0.8) -> List[List[str]]:
        """Cluster similar concepts based on embedding similarity."""

        concept_names = list(self.concepts.keys())
        if len(concept_names) < 2:
            return [[name] for name in concept_names]

        clusters = []
        visited = set()

        for name in concept_names:
            if name in visited:
                continue

            cluster = [name]
            visited.add(name)

            # Find similar concepts
            embedding = self.concepts[name].embedding
            for other_name in concept_names:
                if other_name not in visited:
                    other_embedding = self.concepts[other_name].embedding
                    similarity = self._cosine_similarity(embedding, other_embedding)
                    if similarity >= threshold:
                        cluster.append(other_name)
                        visited.add(other_name)

            clusters.append(cluster)

        return clusters

    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""

        total_relationships = sum(len(concept.relationships) for concept in self.concepts.values())
        total_instances = sum(len(concept.instances) for concept in self.concepts.values())

        modality_counts = {}
        for concept in self.concepts.values():
            modality_counts[concept.modality] = modality_counts.get(concept.modality, 0) + 1

        return {
            'total_concepts': len(self.concepts),
            'total_relationships': total_relationships,
            'total_instances': total_instances,
            'modality_breakdown': modality_counts,
            'average_confidence': np.mean([c.confidence for c in self.concepts.values()]) if self.concepts else 0.0
        }

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        try:
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        except (ValueError, ZeroDivisionError):
            return 0.0

    def _cleanup_concepts(self) -> None:
        """Remove concepts with lowest confidence to maintain max_concepts limit."""

        if len(self.concepts) <= self.max_concepts:
            return

        # Sort by confidence and keep top concepts
        sorted_concepts = sorted(self.concepts.items(), key=lambda x: x[1].confidence, reverse=True)
        keep_concepts = dict(sorted_concepts[:self.max_concepts])

        removed_count = len(self.concepts) - len(keep_concepts)
        self.concepts = keep_concepts

        logger.info(f"Cleaned up {removed_count} low-confidence concepts")

    def _save_to_disk(self) -> None:
        """Save concepts to disk."""

        data = {
            'concepts': [concept.to_dict() for concept in self.concepts.values()],
            'metadata': {
                'version': '1.0',
                'total_concepts': len(self.concepts)
            }
        }

        try:
            with open(self.persistence_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Failed to save semantic memory: {e}")

    def _load_from_disk(self) -> None:
        """Load concepts from disk."""

        if not self.persistence_path.exists():
            return

        try:
            with open(self.persistence_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            for concept_data in data.get('concepts', []):
                concept = ConceptNode.from_dict(concept_data)
                self.concepts[concept.name] = concept

        except Exception as e:
            logger.error(f"Failed to load semantic memory: {e}")
            # Start with empty memory if loading fails
            self.concepts = {}
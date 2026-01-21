"""
Utility functions for the AI agent.
"""
import hashlib
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


def get_file_hash(file_path: str) -> str:
    """Generate SHA256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def get_text_hash(text: str) -> str:
    """Generate SHA256 hash of text content."""
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def ensure_directory(path: str) -> Path:
    """Ensure directory exists and return Path object."""
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def get_file_extension(file_path: str) -> str:
    """Get file extension in lowercase."""
    return Path(file_path).suffix.lower()


def is_supported_file(file_path: str, supported_extensions: List[str]) -> bool:
    """Check if file has a supported extension."""
    ext = get_file_extension(file_path)
    return ext in supported_extensions


def read_text_file(file_path: str, max_size: int = 10*1024*1024) -> Optional[str]:
    """Read text file with size limit."""
    try:
        file_size = os.path.getsize(file_path)
        if file_size > max_size:
            logger.warning(f"File {file_path} is too large ({file_size} bytes), skipping")
            return None

        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    except Exception as e:
        logger.error(f"Error reading file {file_path}: {e}")
        return None


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """Split text into overlapping chunks."""
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        # If we're not at the end, try to break at a sentence or word boundary
        if end < len(text):
            # Look for sentence endings
            for boundary in ['. ', '! ', '? ', '\n\n']:
                boundary_pos = text.rfind(boundary, start, end)
                if boundary_pos != -1:
                    end = boundary_pos + len(boundary)
                    break
            else:
                # Look for word boundaries
                space_pos = text.rfind(' ', start, end)
                if space_pos != -1:
                    end = space_pos + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Move start position with overlap
        start = max(start + 1, end - overlap)

    return chunks


def setup_logging(config: Dict[str, Any]) -> None:
    """Setup logging configuration."""
    logging_config = config.get('logging', {})

    # Create logs directory if it doesn't exist
    log_path = logging_config.get('file_path', 'logs/agent.log')
    ensure_directory(str(Path(log_path).parent))

    # Configure logging
    logging.basicConfig(
        level=getattr(logging, logging_config.get('level', 'INFO')),
        format=logging_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s'),
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler()
        ]
    )


def get_modality_from_extension(extension: str) -> str:
    """Determine modality from file extension."""
    code_extensions = {'.py', '.js', '.ts', '.java', '.cpp', '.c', '.h', '.cs', '.php', '.rb', '.go', '.rs'}
    text_extensions = {'.txt', '.md', '.rst', '.json', '.xml', '.yaml', '.yml', '.ini', '.cfg'}
    image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp'}
    audio_extensions = {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
    document_extensions = {'.pdf', '.docx', '.doc'}

    if extension in code_extensions:
        return 'code'
    elif extension in text_extensions or extension in document_extensions:
        return 'text'
    elif extension in image_extensions:
        return 'image'
    elif extension in audio_extensions:
        return 'audio'
    else:
        return 'text'  # Default to text for unknown extensions


def validate_embedding(embedding: Any) -> bool:
    """Validate that an embedding is a proper numpy array."""
    try:
        import numpy as np
        if not isinstance(embedding, np.ndarray):
            return False
        if embedding.dtype not in [np.float32, np.float64]:
            return False
        if len(embedding.shape) != 1:
            return False
        if np.isnan(embedding).any() or np.isinf(embedding).any():
            return False
        return True
    except ImportError:
        return False
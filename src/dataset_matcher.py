"""
Dataset Matcher - Tier 1 Response Layer
Handles similarity matching against curated BFSI dataset
"""

import json
import numpy as np
from sentence_transformers import SentenceTransformer, util
from typing import Dict, Optional, Tuple
from loguru import logger


class DatasetMatcher:
    """
    Matches user queries against pre-curated dataset responses.
    Returns stored response if similarity exceeds threshold.
    """
    
    def __init__(self, dataset_path: str, embedding_model: str, threshold: float = 0.85):
        """
        Initialize dataset matcher with embeddings.
        
        Args:
            dataset_path: Path to Alpaca formatted dataset
            embedding_model: Sentence transformer model name
            threshold: Minimum similarity score for match (0-1)
        """
        self.threshold = threshold
        self.dataset = self._load_dataset(dataset_path)
        self.encoder = SentenceTransformer(embedding_model)
        
        logger.info(f"Loading dataset from {dataset_path}")
        logger.info(f"Loaded {len(self.dataset)} conversation samples")
        
        # Pre-compute embeddings for all instructions
        self.instructions = [item['instruction'] for item in self.dataset]
        logger.info("Computing instruction embeddings...")
        self.instruction_embeddings = self.encoder.encode(
            self.instructions, 
            convert_to_tensor=True,
            show_progress_bar=True
        )
        logger.info("Dataset matcher initialized successfully")
    
    def _load_dataset(self, path: str) -> list:
        """Load Alpaca formatted dataset."""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data
        except FileNotFoundError:
            logger.warning(f"Dataset not found at {path}. Using empty dataset.")
            return []
    
    def find_match(self, query: str) -> Tuple[Optional[Dict], float]:
        """
        Find best matching response from dataset.
        
        Args:
            query: User's input query
            
        Returns:
            Tuple of (matched_item, similarity_score) or (None, 0.0)
        """
        if not self.dataset:
            logger.warning("Dataset is empty, no match possible")
            return None, 0.0
        
        # Encode the query
        query_embedding = self.encoder.encode(query, convert_to_tensor=True)
        
        # Calculate cosine similarities
        similarities = util.cos_sim(query_embedding, self.instruction_embeddings)[0]
        
        # Find best match
        best_idx = int(similarities.argmax())
        best_score = float(similarities[best_idx])
        
        logger.info(f"Best match score: {best_score:.4f} (threshold: {self.threshold})")
        
        if best_score >= self.threshold:
            matched_item = self.dataset[best_idx]
            logger.info(f"Dataset match found: {matched_item['instruction'][:50]}...")
            return matched_item, best_score
        
        logger.info("No strong dataset match found")
        return None, best_score
    
    def get_response(self, query: str) -> Optional[str]:
        """
        Get response if strong match exists.
        
        Args:
            query: User's input query
            
        Returns:
            Response string if match found, None otherwise
        """
        match, score = self.find_match(query)
        
        if match:
            # Combine output with input context if available
            response = match['output']
            if match.get('input'):
                # Some queries might have additional context
                response = f"{response}"
            
            logger.info(f"Returning dataset response (confidence: {score:.4f})")
            return response
        
        return None

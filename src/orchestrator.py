"""
Main Orchestrator - BFSI AI Assistant Pipeline
Coordinates all three tiers: Dataset → SLM → RAG
"""

import yaml
from pathlib import Path
from typing import Dict, Optional
from loguru import logger

from dataset_matcher import DatasetMatcher
from slm_handler import SLMHandler
from rag_retriever import RAGRetriever
from guardrails import Guardrails


class BFSIAssistant:
    """
    Main orchestrator for BFSI call center AI assistant.
    Implements three-tier response strategy with guardrails.
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize the assistant with configuration.
        
        Args:
            config_path: Path to configuration file
        """
        logger.info("Initializing BFSI AI Assistant...")
        
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Initialize guardrails (first line of defense)
        self.guardrails = Guardrails(
            blocked_topics=self.config['GUARDRAILS']['BLOCKED_TOPICS'],
            allowed_domains=self.config['GUARDRAILS']['ALLOWED_DOMAINS'],
            max_response_length=self.config['GUARDRAILS']['MAX_RESPONSE_LENGTH']
        )
        
        # Initialize Tier 1: Dataset Matcher
        self.dataset_matcher = DatasetMatcher(
            dataset_path=self.config['DATASET']['PATH'],
            embedding_model=self.config['DATASET']['EMBEDDING_MODEL'],
            threshold=self.config['DATASET']['SIMILARITY_THRESHOLD']
        )
        
        # Initialize Tier 2: Fine-tuned SLM
        self.slm = SLMHandler(
            base_model=self.config['MODEL']['BASE_MODEL'],
            max_length=self.config['MODEL']['MAX_LENGTH'],
            temperature=self.config['MODEL']['TEMPERATURE'],
            device=self.config['MODEL']['DEVICE']
        )
        
        # Try to load fine-tuned weights if available
        adapter_path = Path("models/finetuned_lora")
        if adapter_path.exists():
            self.slm.load_finetuned_weights(str(adapter_path))
        else:
            logger.warning("Fine-tuned adapters not found, using base model")
        
        # Initialize Tier 3: RAG Retriever
        self.rag = RAGRetriever(
            knowledge_base_path=self.config['RAG']['KNOWLEDGE_BASE_PATH'],
            embedding_model=self.config['DATASET']['EMBEDDING_MODEL'],
            chunk_size=self.config['RAG']['CHUNK_SIZE'],
            top_k=self.config['RAG']['TOP_K'],
            threshold=self.config['RAG']['RETRIEVAL_THRESHOLD']
        )
        
        logger.info("BFSI AI Assistant initialized successfully")
    
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    def process_query(self, query: str) -> Dict:
        """
        Process user query through three-tier pipeline.
        
        Args:
            query: User's input query
            
        Returns:
            Dictionary with response and metadata
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing query: {query}")
        logger.info(f"{'='*60}")
        
        # Step 1: Validate query with guardrails
        is_valid, error_msg = self.guardrails.validate_query(query)
        if not is_valid:
            logger.warning(f"Query failed validation: {error_msg}")
            return {
                'response': error_msg,
                'tier_used': 'guardrails',
                'confidence': 1.0,
                'safe': False
            }
        
        # Step 2: Try Tier 1 - Dataset Match
        logger.info("Tier 1: Checking dataset match...")
        dataset_response = self.dataset_matcher.get_response(query)
        
        if dataset_response:
            response = dataset_response
            tier_used = 'dataset'
            confidence = 0.95  # High confidence for dataset matches
            logger.info("✓ Response from Tier 1 (Dataset)")
        
        else:
            # Step 3: Check if query needs RAG (Tier 3)
            needs_rag = self.rag.is_complex_query(query)
            
            if needs_rag:
                logger.info("Tier 3: Complex query detected, retrieving from knowledge base...")
                context = self.rag.retrieve(query)
                
                if context:
                    # Generate with RAG context
                    logger.info("✓ Context retrieved, generating with SLM + RAG")
                    response = self.slm.generate_response(query, context=context)
                    tier_used = 'rag'
                    confidence = 0.85
                else:
                    # RAG found nothing, fall back to SLM only
                    logger.info("No relevant context found, using SLM only")
                    response = self.slm.generate_response(query)
                    tier_used = 'slm'
                    confidence = 0.70
            
            else:
                # Step 4: Use Tier 2 - Fine-tuned SLM
                logger.info("Tier 2: Generating with fine-tuned SLM...")
                response = self.slm.generate_response(query)
                tier_used = 'slm'
                confidence = 0.75
                logger.info("✓ Response from Tier 2 (SLM)")
        
        # Step 5: Validate and sanitize response
        is_safe, validated_response = self.guardrails.validate_response(response)
        
        if not is_safe:
            logger.error("Response failed safety validation")
            return {
                'response': validated_response,
                'tier_used': 'guardrails',
                'confidence': 0.0,
                'safe': False
            }
        
        # Sanitize and format
        final_response = self.guardrails.sanitize_response(validated_response)
        final_response = self.guardrails.format_safe_response(final_response)
        
        logger.info(f"Final response ({tier_used}): {final_response[:100]}...")
        
        return {
            'response': final_response,
            'tier_used': tier_used,
            'confidence': confidence,
            'safe': True
        }
    
    def chat(self):
        """Interactive chat interface for testing."""
        print("\n" + "="*60)
        print("BFSI AI Assistant - Interactive Mode")
        print("="*60)
        print("Type 'quit' to exit\n")
        
        while True:
            query = input("You: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not query:
                continue
            
            result = self.process_query(query)
            
            print(f"\nAssistant: {result['response']}")
            print(f"[Tier: {result['tier_used']}, Confidence: {result['confidence']:.2f}]\n")


if __name__ == "__main__":
    # Initialize and run interactive chat
    assistant = BFSIAssistant()
    assistant.chat()

"""
Guardrails and Safety Module
Ensures compliance, safety, and domain validation
"""

import re
from typing import Tuple, List, Optional
from loguru import logger


class Guardrails:
    """
    Safety and compliance guardrails for BFSI assistant.
    Validates queries and responses for security and regulatory compliance.
    """
    
    def __init__(self, blocked_topics: List[str], allowed_domains: List[str],
                 max_response_length: int = 300):
        """
        Initialize guardrails.
        
        Args:
            blocked_topics: List of blocked/sensitive topics
            allowed_domains: List of allowed query domains
            max_response_length: Maximum allowed response length
        """
        self.blocked_topics = [topic.lower() for topic in blocked_topics]
        self.allowed_domains = [domain.lower() for domain in allowed_domains]
        self.max_response_length = max_response_length
        
        # Patterns for detecting sensitive information
        self.sensitive_patterns = {
            'card_number': r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b',
            'cvv': r'\b\d{3,4}\b',
            'account_number': r'\b\d{10,18}\b',
            'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
            'pin': r'\b\d{4,6}\b'
        }
        
        logger.info("Guardrails initialized")
    
    def validate_query(self, query: str) -> Tuple[bool, Optional[str]]:
        """
        Validate incoming query for safety and domain.
        
        Args:
            query: User's input query
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        query_lower = query.lower()
        
        # Check for blocked topics
        for topic in self.blocked_topics:
            if topic in query_lower:
                logger.warning(f"Query blocked: contains sensitive topic '{topic}'")
                return False, f"I cannot assist with queries about {topic} for security reasons."
        
        # Check if query is in allowed domain
        if not self._is_in_domain(query_lower):
            logger.warning("Query out of domain")
            return False, "I can only assist with banking, financial services, and insurance queries. Please rephrase your question."
        
        # Check for request to reveal sensitive info
        if self._requests_sensitive_info(query_lower):
            logger.warning("Query requests sensitive information")
            return False, "I cannot provide or request sensitive information like passwords, PINs, or account numbers. Please contact customer support directly for account-specific help."
        
        logger.info("Query validated successfully")
        return True, None
    
    def _is_in_domain(self, query: str) -> bool:
        """Check if query is within allowed BFSI domains."""
        # Check for domain keywords
        for domain in self.allowed_domains:
            if domain in query:
                return True
        
        # Also allow general banking terms
        general_terms = [
            'bank', 'finance', 'money', 'customer', 'help',
            'support', 'query', 'question', 'application',
            'status', 'details', 'information'
        ]
        
        for term in general_terms:
            if term in query:
                return True
        
        return False
    
    def _requests_sensitive_info(self, query: str) -> bool:
        """Check if query asks for sensitive information."""
        sensitive_requests = [
            'password', 'pin', 'cvv', 'otp', 'security code',
            'account number', 'card number', 'ssn', 'social security'
        ]
        
        return any(term in query for term in sensitive_requests)
    
    def validate_response(self, response: str) -> Tuple[bool, Optional[str]]:
        """
        Validate generated response for safety.
        
        Args:
            response: Generated response
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check length
        if len(response) > self.max_response_length:
            logger.warning(f"Response too long: {len(response)} chars")
            response = response[:self.max_response_length] + "..."
        
        # Check for sensitive data leakage
        for pattern_name, pattern in self.sensitive_patterns.items():
            if re.search(pattern, response):
                logger.error(f"Response contains {pattern_name}!")
                return False, "I apologize, but I cannot provide that information. Please contact customer support."
        
        # Check for financial number generation (avoid hallucinating rates/amounts)
        if self._contains_specific_numbers(response):
            logger.warning("Response contains specific financial numbers")
            # This is a warning, not a block - context matters
        
        logger.info("Response validated successfully")
        return True, response
    
    def _contains_specific_numbers(self, text: str) -> bool:
        """Check if response contains specific financial numbers."""
        # Look for percentage or currency patterns
        percentage_pattern = r'\d+\.?\d*\s*%'
        currency_pattern = r'[$₹£€]\s*\d+[,\d]*\.?\d*'
        
        has_percentage = bool(re.search(percentage_pattern, text))
        has_currency = bool(re.search(currency_pattern, text))
        
        return has_percentage or has_currency
    
    def sanitize_response(self, response: str) -> str:
        """
        Sanitize response by removing any accidental sensitive data.
        
        Args:
            response: Response to sanitize
            
        Returns:
            Sanitized response
        """
        sanitized = response
        
        # Mask any detected sensitive patterns
        for pattern_name, pattern in self.sensitive_patterns.items():
            sanitized = re.sub(pattern, '[REDACTED]', sanitized)
        
        return sanitized
    
    def format_safe_response(self, response: str) -> str:
        """
        Format response with compliance footer.
        
        Args:
            response: Response text
            
        Returns:
            Formatted response with disclaimer
        """
        # Add compliance disclaimer for financial advice
        if any(term in response.lower() for term in ['rate', 'interest', 'eligibility', 'amount']):
            footer = "\n\nNote: Please verify current rates and terms with our official documentation or customer support."
            return response + footer
        
        return response

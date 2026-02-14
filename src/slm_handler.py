"""
Fine-Tuned SLM Handler - Tier 2 Response Layer
Handles generation using locally fine-tuned small language model
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from typing import Optional
from loguru import logger


class SLMHandler:
    """
    Manages the fine-tuned small language model for response generation.
    Used when no strong dataset match is found.
    """
    
    def __init__(self, base_model: str, max_length: int = 512, 
                 temperature: float = 0.3, device: str = "cpu"):
        """
        Initialize the fine-tuned SLM.
        
        Args:
            base_model: HuggingFace model name
            max_length: Maximum response length
            temperature: Sampling temperature
            device: Device to run model on
        """
        self.max_length = max_length
        self.temperature = temperature
        self.device = device
        
        logger.info(f"Loading base model: {base_model}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model with quantization for efficiency
        if device == "cuda":
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                base_model,
                quantization_config=quantization_config,
                device_map="auto"
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                base_model,
                torch_dtype=torch.float32
            )
            self.model.to(device)
        
        self.model.eval()
        logger.info("SLM loaded successfully")
    
    def load_finetuned_weights(self, adapter_path: str):
        """
        Load LoRA adapter weights from fine-tuning.
        
        Args:
            adapter_path: Path to saved LoRA adapters
        """
        try:
            logger.info(f"Loading fine-tuned adapters from {adapter_path}")
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            logger.info("Fine-tuned weights loaded successfully")
        except Exception as e:
            logger.warning(f"Could not load adapters: {e}. Using base model.")
    
    def generate_response(self, query: str, context: Optional[str] = None) -> str:
        """
        Generate response using the fine-tuned model.
        
        Args:
            query: User's input query
            context: Optional context from RAG or previous conversation
            
        Returns:
            Generated response string
        """
        # Format prompt for instruction following
        prompt = self._format_prompt(query, context)
        
        logger.info("Generating SLM response...")
        
        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_length,
                temperature=self.temperature,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode and extract response
        full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = self._extract_response(full_response, prompt)
        
        logger.info(f"SLM response generated: {response[:50]}...")
        return response
    
    def _format_prompt(self, query: str, context: Optional[str] = None) -> str:
        """Format the prompt for the model."""
        system_prompt = """You are a helpful BFSI (Banking, Financial Services, Insurance) call center assistant.
Provide accurate, professional, and compliant responses to customer queries.
Never guess financial numbers. Never share sensitive information. Stay within your domain."""
        
        if context:
            prompt = f"""<|system|>
{system_prompt}

Context: {context}
</s>
<|user|>
{query}
</s>
<|assistant|>
"""
        else:
            prompt = f"""<|system|>
{system_prompt}
</s>
<|user|>
{query}
</s>
<|assistant|>
"""
        return prompt
    
    def _extract_response(self, full_response: str, prompt: str) -> str:
        """Extract the actual response from the generated text."""
        # Remove the prompt part
        response = full_response[len(prompt):].strip()
        
        # Clean up common artifacts
        if "</s>" in response:
            response = response.split("</s>")[0].strip()
        
        return response

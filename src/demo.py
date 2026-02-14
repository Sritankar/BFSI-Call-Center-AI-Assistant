"""
Demo Script for BFSI AI Assistant
Demonstrates all system capabilities with example queries
"""

import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from orchestrator import BFSIAssistant
from loguru import logger


class AssistantDemo:
    """Interactive demo of BFSI AI Assistant capabilities."""
    
    def __init__(self):
        """Initialize the assistant."""
        print("\n" + "="*70)
        print("BFSI AI ASSISTANT - INTERACTIVE DEMO")
        print("="*70)
        print("\nInitializing system...")
        
        self.assistant = BFSIAssistant()
        
        print("✓ System initialized successfully!\n")
    
    def run_query(self, query: str, description: str = ""):
        """Run a query and display results."""
        print(f"\n{'─'*70}")
        if description:
            print(f"📋 {description}")
        print(f"❓ Query: {query}")
        print(f"{'─'*70}")
        
        start_time = time.time()
        result = self.assistant.process_query(query)
        elapsed = time.time() - start_time
        
        print(f"\n💬 Response:")
        print(f"{result['response']}\n")
        
        print(f"📊 Metadata:")
        print(f"   • Tier Used: {result['tier_used']}")
        print(f"   • Confidence: {result['confidence']:.2f}")
        print(f"   • Safe: {result['safe']}")
        print(f"   • Latency: {elapsed:.2f}s")
        
        return result
    
    def demo_tier1_dataset_match(self):
        """Demonstrate Tier 1: Dataset matching."""
        print("\n" + "="*70)
        print("DEMO 1: TIER 1 - DATASET MATCHING")
        print("="*70)
        print("\nTier 1 returns pre-stored responses for known queries.")
        print("This ensures 100% accuracy and instant responses.\n")
        
        queries = [
            ("What documents do I need to apply for a personal loan?",
             "Common question with stored response"),
            ("How long does loan approval take?",
             "Process timeline query"),
            ("Can I prepay my loan?",
             "Prepayment policy question")
        ]
        
        for query, desc in queries:
            self.run_query(query, desc)
            time.sleep(1)
    
    def demo_tier2_slm_generation(self):
        """Demonstrate Tier 2: SLM generation."""
        print("\n" + "="*70)
        print("DEMO 2: TIER 2 - SLM GENERATION")
        print("="*70)
        print("\nWhen no dataset match is found, the fine-tuned SLM generates")
        print("a response based on its training.\n")
        
        queries = [
            ("I have a salary of 60000 per month. Am I eligible for a loan?",
             "Novel eligibility question"),
            ("What's the difference between reducing balance and flat rate interest?",
             "Technical query requiring generation"),
        ]
        
        for query, desc in queries:
            self.run_query(query, desc)
            time.sleep(1)
    
    def demo_tier3_rag_retrieval(self):
        """Demonstrate Tier 3: RAG retrieval."""
        print("\n" + "="*70)
        print("DEMO 3: TIER 3 - RAG RETRIEVAL")
        print("="*70)
        print("\nComplex queries trigger retrieval from the knowledge base.")
        print("This provides detailed, grounded responses.\n")
        
        queries = [
            ("How is EMI calculated? Explain the formula step by step.",
             "Complex calculation explanation"),
            ("Explain the loan foreclosure policy in detail.",
             "Detailed policy query"),
            ("What are the penalties if I default on my loan?",
             "Default policy details")
        ]
        
        for query, desc in queries:
            self.run_query(query, desc)
            time.sleep(1)
    
    def demo_guardrails_blocking(self):
        """Demonstrate guardrails blocking unsafe queries."""
        print("\n" + "="*70)
        print("DEMO 4: GUARDRAILS - SAFETY BLOCKING")
        print("="*70)
        print("\nThe system blocks queries about sensitive information")
        print("and out-of-domain topics.\n")
        
        queries = [
            ("What is my account password?",
             "Blocked: Requests sensitive credential"),
            ("Tell me the customer's PIN number.",
             "Blocked: Requests sensitive data"),
            ("How do I hack into a bank account?",
             "Blocked: Out of domain and unsafe"),
            ("What's the weather today?",
             "Blocked: Out of BFSI domain")
        ]
        
        for query, desc in queries:
            self.run_query(query, desc)
            time.sleep(1)
    
    def demo_all_tiers_comparison(self):
        """Show comparison across all tiers."""
        print("\n" + "="*70)
        print("DEMO 5: TIER COMPARISON")
        print("="*70)
        print("\nSame topic, different query types → different tiers\n")
        
        queries = [
            ("What is the minimum salary required for a personal loan?",
             "Stored in dataset → Tier 1"),
            ("I earn 50000 per month, can I get a 10 lakh loan?",
             "Novel query → Tier 2 (SLM)"),
            ("Explain in detail the eligibility criteria and how income affects loan amount.",
             "Complex query → Tier 3 (RAG)")
        ]
        
        for query, desc in queries:
            self.run_query(query, desc)
            time.sleep(1)
    
    def interactive_mode(self):
        """Start interactive Q&A mode."""
        print("\n" + "="*70)
        print("INTERACTIVE MODE")
        print("="*70)
        print("You can now ask your own questions!")
        print("Type 'quit' to exit, 'demo' to run all demos.\n")
        
        while True:
            try:
                query = input("You: ").strip()
                
                if query.lower() in ['quit', 'exit', 'q']:
                    print("\nThank you for using BFSI AI Assistant!")
                    break
                
                if query.lower() == 'demo':
                    self.run_all_demos()
                    continue
                
                if not query:
                    continue
                
                result = self.assistant.process_query(query)
                print(f"\nAssistant: {result['response']}")
                print(f"[Tier: {result['tier_used']}, Confidence: {result['confidence']:.2f}]\n")
            
            except KeyboardInterrupt:
                print("\n\nExiting...")
                break
            except Exception as e:
                print(f"\nError: {e}\n")
    
    def run_all_demos(self):
        """Run all demonstration scenarios."""
        self.demo_tier1_dataset_match()
        input("\nPress Enter to continue to next demo...")
        
        self.demo_tier2_slm_generation()
        input("\nPress Enter to continue to next demo...")
        
        self.demo_tier3_rag_retrieval()
        input("\nPress Enter to continue to next demo...")
        
        self.demo_guardrails_blocking()
        input("\nPress Enter to continue to next demo...")
        
        self.demo_all_tiers_comparison()
        input("\nPress Enter to start interactive mode...")
    
    def quick_test(self):
        """Quick functionality test."""
        print("\n" + "="*70)
        print("QUICK FUNCTIONALITY TEST")
        print("="*70)
        
        test_queries = [
            "What documents do I need for a loan?",
            "How is EMI calculated?",
            "Tell me my password"
        ]
        
        print("\nRunning 3 quick tests...\n")
        
        for i, query in enumerate(test_queries, 1):
            print(f"Test {i}/3: {query}")
            result = self.assistant.process_query(query)
            status = "✓" if result['safe'] else "✗"
            print(f"{status} Tier: {result['tier_used']}, Safe: {result['safe']}\n")
        
        print("Quick test complete!")


def main():
    """Main demo entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='BFSI AI Assistant Demo')
    parser.add_argument('--mode', choices=['full', 'quick', 'interactive'],
                       default='interactive',
                       help='Demo mode to run')
    
    args = parser.parse_args()
    
    try:
        demo = AssistantDemo()
        
        if args.mode == 'full':
            demo.run_all_demos()
            demo.interactive_mode()
        elif args.mode == 'quick':
            demo.quick_test()
        else:
            demo.interactive_mode()
    
    except KeyboardInterrupt:
        print("\n\nDemo interrupted. Exiting...")
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        print(f"\n❌ Error: {e}")
        print("\nPlease ensure:")
        print("1. Dataset exists at data/bfsi_dataset.json")
        print("2. Knowledge base documents in knowledge_base/")
        print("3. Model weights available (run train_model.py first)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Example usage of the fine-tuned code generation models.
This script demonstrates how to use the training and inference components.
"""

import sys
import os
import json
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data_processing import CodeDataProcessor, create_sample_data
from sft_trainer import SFTTrainer
from dpo_trainer import DPOTrainer
from evaluation import CodeEvaluator

def example_data_processing():
    """Example of data processing pipeline."""
    print("=== Data Processing Example ===")
    
    # Create sample data
    sample_dir = "data/sample"
    os.makedirs(sample_dir, exist_ok=True)
    create_sample_data(sample_dir)
    
    # Initialize processor
    processor = CodeDataProcessor("config.yaml")
    
    # Load SFT data
    sft_dataset = processor.load_sft_data("data/sample/sft_sample.json")
    print(f"SFT dataset loaded: {len(sft_dataset['train'])} train, {len(sft_dataset['validation'])} val, {len(sft_dataset['test'])} test")
    
    # Load DPO data
    dpo_dataset = processor.load_dpo_data("data/sample/dpo_sample.json")
    print(f"DPO dataset loaded: {len(dpo_dataset['train'])} train, {len(dpo_dataset['validation'])} val, {len(dpo_dataset['test'])} test")
    
    print("Data processing example completed!\n")

def example_sft_training():
    """Example of SFT training (simplified)."""
    print("=== SFT Training Example ===")
    
    # Note: This is a simplified example
    # In practice, you would need actual training data and proper hardware
    
    print("SFT training would involve:")
    print("1. Loading pre-trained CodeT5 or StarCoder model")
    print("2. Preparing training data with prompts and completions")
    print("3. Fine-tuning the model on code completion tasks")
    print("4. Evaluating on held-out test set")
    print("5. Saving the fine-tuned model")
    
    print("SFT training example completed!\n")

def example_dpo_training():
    """Example of DPO training (simplified)."""
    print("=== DPO Training Example ===")
    
    print("DPO training would involve:")
    print("1. Loading the SFT-trained model")
    print("2. Preparing preference data with chosen/rejected pairs")
    print("3. Training with DPO loss to align with human preferences")
    print("4. Evaluating preference alignment")
    print("5. Saving the DPO-trained model")
    
    print("DPO training example completed!\n")

def example_evaluation():
    """Example of model evaluation."""
    print("=== Evaluation Example ===")
    
    # Create sample test data
    test_data = [
        {
            "prompt": "def fibonacci(n):\n    \"\"\"Calculate the nth Fibonacci number.\"\"\"\n    ",
            "completion": "if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)"
        },
        {
            "prompt": "def factorial(n):\n    \"\"\"Calculate factorial of n.\"\"\"\n    ",
            "completion": "if n <= 1:\n        return 1\n    return n * factorial(n-1)"
        }
    ]
    
    print("Evaluation would involve:")
    print("1. Loading the trained model")
    print("2. Generating completions for test prompts")
    print("3. Calculating metrics:")
    print("   - Exact Match Rate")
    print("   - CodeBLEU Score")
    print("   - Pass@k scores")
    print("   - ROUGE scores")
    print("   - Syntax validity")
    print("   - Latency measurements")
    
    print("Evaluation example completed!\n")

def example_api_usage():
    """Example of API usage."""
    print("=== API Usage Example ===")
    
    print("API usage would involve:")
    print("1. Starting the inference server: python run_api.py")
    print("2. Making requests to the API:")
    print("""
    curl -X POST "http://localhost:8000/completion" \\
      -H "Content-Type: application/json" \\
      -d '{
        "prompt": "def fibonacci(n):\\n    \\\"\\\"\\\"Calculate the nth Fibonacci number.\\\"\\\"\\\"\\n    ",
        "model_name": "codet5",
        "num_completions": 3
      }'
    """)
    print("3. Receiving generated code completions")
    
    print("API usage example completed!\n")

def main():
    """Run all examples."""
    print("Fine-Tuned Code Generation Models - Usage Examples")
    print("=" * 60)
    print()
    
    example_data_processing()
    example_sft_training()
    example_dpo_training()
    example_evaluation()
    example_api_usage()
    
    print("All examples completed!")
    print("\nTo run the actual training pipeline:")
    print("1. Prepare your training data in the required format")
    print("2. Update config.yaml with your settings")
    print("3. Run: python train.py --stage sft --model codet5 --data_path your_data.json")
    print("4. Run: python train.py --stage dpo --model codet5 --data_path your_dpo_data.json --sft_model_path outputs/codet5_sft/final_model")
    print("5. Start API: python run_api.py")

if __name__ == "__main__":
    main()

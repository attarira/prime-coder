#!/usr/bin/env python3
"""
Main training script for fine-tuning code generation models.
Supports both SFT and DPO training for CodeT5 and StarCoder models.
"""

import os
import sys
import argparse
import yaml
import json
import logging
from pathlib import Path
from typing import Dict, Any

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from data_processing import CodeDataProcessor, create_sample_data
from sft_trainer import SFTTrainer
from dpo_trainer import DPOTrainer
from evaluation import CodeEvaluator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def setup_directories(config: Dict[str, Any]):
    """Create necessary directories."""
    paths = config['paths']
    for path_key in ['data_dir', 'model_dir', 'output_dir', 'log_dir', 'cache_dir']:
        os.makedirs(paths[path_key], exist_ok=True)
        logger.info(f"Created directory: {paths[path_key]}")


def run_sft_training(config: Dict[str, Any], model_name: str, data_path: str, output_dir: str):
    """Run supervised fine-tuning."""
    logger.info(f"Starting SFT training for {model_name}")
    
    # Initialize trainer
    trainer = SFTTrainer("config.yaml", model_name)
    
    # Load data
    processor = CodeDataProcessor("config.yaml")
    dataset = processor.load_sft_data(data_path)
    
    # Train model
    trainer.train(dataset['train'], dataset['validation'], output_dir)
    
    # Evaluate model
    logger.info("Evaluating SFT model...")
    results = trainer.evaluate(dataset['test'], os.path.join(output_dir, "final_model"))
    
    # Save results
    with open(os.path.join(output_dir, "sft_results.json"), 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"SFT training completed. Results saved to {output_dir}")
    return results


def run_dpo_training(config: Dict[str, Any], model_name: str, data_path: str, sft_model_path: str, output_dir: str):
    """Run DPO training."""
    logger.info(f"Starting DPO training for {model_name}")
    
    # Initialize trainer
    trainer = DPOTrainer("config.yaml", model_name, sft_model_path)
    
    # Load data
    processor = CodeDataProcessor("config.yaml")
    dataset = processor.load_dpo_data(data_path)
    
    # Train model
    trainer.train(dataset, dataset, output_dir)  # Using same dataset for train/val
    
    # Evaluate model
    logger.info("Evaluating DPO model...")
    results = trainer.evaluate(dataset['test'], os.path.join(output_dir, "final_model"))
    
    # Save results
    with open(os.path.join(output_dir, "dpo_results.json"), 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"DPO training completed. Results saved to {output_dir}")
    return results


def run_evaluation(config: Dict[str, Any], model_name: str, model_path: str, test_data_path: str, output_file: str):
    """Run comprehensive evaluation."""
    logger.info(f"Evaluating {model_name} model from {model_path}")
    
    # Load test data
    with open(test_data_path, 'r') as f:
        test_data = json.load(f)
    
    # Initialize evaluator
    evaluator = CodeEvaluator("config.yaml", model_name, model_path)
    
    # Run evaluation
    results = evaluator.evaluate(test_data)
    
    # Save results
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Evaluation completed. Results saved to {output_file}")
    return results


def create_sample_datasets(config: Dict[str, Any]):
    """Create sample datasets for testing."""
    logger.info("Creating sample datasets...")
    
    # Create sample data
    sample_data_dir = os.path.join(config['paths']['data_dir'], 'sample')
    create_sample_data(sample_data_dir)
    
    # Create larger sample datasets
    sft_data = []
    dpo_data = []
    
    # Generate more SFT examples
    sft_examples = [
        {
            "prompt": "def merge_sort(arr):\n    \"\"\"Sort array using merge sort algorithm.\"\"\"\n    if len(arr) <= 1:\n        return arr\n    ",
            "completion": "mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    return merge(left, right)\n\ndef merge(left, right):\n    result = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            result.append(left[i])\n            i += 1\n        else:\n            result.append(right[j])\n            j += 1\n    result.extend(left[i:])\n    result.extend(right[j:])\n    return result"
        },
        {
            "prompt": "class BinaryTree:\n    def __init__(self, value):\n        self.value = value\n        self.left = None\n        self.right = None\n    \n    def insert(self, value):\n        ",
            "completion": "if value < self.value:\n            if self.left is None:\n                self.left = BinaryTree(value)\n            else:\n                self.left.insert(value)\n        else:\n            if self.right is None:\n                self.right = BinaryTree(value)\n            else:\n                self.right.insert(value)"
        },
        {
            "prompt": "def binary_search(arr, target):\n    \"\"\"Binary search implementation.\"\"\"\n    ",
            "completion": "left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1"
        }
    ]
    
    # Generate more DPO examples
    dpo_examples = [
        {
            "prompt": "def is_prime(n):\n    \"\"\"Check if a number is prime.\"\"\"\n    ",
            "chosen": "if n < 2:\n        return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0:\n            return False\n    return True",
            "rejected": "if n < 2:\n        return False\n    for i in range(2, n):\n        if n % i == 0:\n            return False\n    return True"
        },
        {
            "prompt": "def reverse_string(s):\n    \"\"\"Reverse a string.\"\"\"\n    ",
            "chosen": "return s[::-1]",
            "rejected": "result = \"\"\n    for i in range(len(s) - 1, -1, -1):\n        result += s[i]\n    return result"
        }
    ]
    
    # Save datasets
    with open(os.path.join(sample_data_dir, 'sft_large.json'), 'w') as f:
        json.dump(sft_examples * 100, f, indent=2)  # Repeat to create larger dataset
    
    with open(os.path.join(sample_data_dir, 'dpo_large.json'), 'w') as f:
        json.dump(dpo_examples * 50, f, indent=2)  # Repeat to create larger dataset
    
    logger.info(f"Sample datasets created in {sample_data_dir}")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Train and evaluate code generation models")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--model", type=str, choices=["codet5", "starcoder"], help="Model to train")
    parser.add_argument("--stage", type=str, choices=["sft", "dpo", "eval", "all"], help="Training stage")
    parser.add_argument("--data_path", type=str, help="Path to training data")
    parser.add_argument("--sft_model_path", type=str, help="Path to SFT model for DPO training")
    parser.add_argument("--output_dir", type=str, help="Output directory")
    parser.add_argument("--test_data", type=str, help="Path to test data for evaluation")
    parser.add_argument("--create_samples", action="store_true", help="Create sample datasets")
    parser.add_argument("--eval_model_path", type=str, help="Path to model for evaluation")
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup directories
    setup_directories(config)
    
    # Create sample datasets if requested
    if args.create_samples:
        create_sample_datasets(config)
        return
    
    # Determine output directory
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = os.path.join(config['paths']['output_dir'], f"{args.model}_{args.stage}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Run training stages
    if args.stage == "sft" or args.stage == "all":
        if not args.model or not args.data_path:
            logger.error("Model and data_path are required for SFT training")
            return
        
        sft_output = os.path.join(output_dir, "sft")
        results = run_sft_training(config, args.model, args.data_path, sft_output)
        
        # Update config with SFT model path for DPO
        sft_model_path = os.path.join(sft_output, "final_model")
    
    if args.stage == "dpo" or args.stage == "all":
        if not args.model or not args.data_path:
            logger.error("Model and data_path are required for DPO training")
            return
        
        sft_model_path = args.sft_model_path or os.path.join(output_dir, "sft", "final_model")
        if not os.path.exists(sft_model_path):
            logger.error(f"SFT model not found at {sft_model_path}")
            return
        
        dpo_output = os.path.join(output_dir, "dpo")
        results = run_dpo_training(config, args.model, args.data_path, sft_model_path, dpo_output)
    
    if args.stage == "eval":
        if not args.model or not args.eval_model_path or not args.test_data:
            logger.error("Model, eval_model_path, and test_data are required for evaluation")
            return
        
        eval_output = os.path.join(output_dir, "evaluation_results.json")
        results = run_evaluation(config, args.model, args.eval_model_path, args.test_data, eval_output)
    
    logger.info("Training pipeline completed successfully!")


if __name__ == "__main__":
    main()

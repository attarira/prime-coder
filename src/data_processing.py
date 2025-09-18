"""
Data processing pipeline for SFT and DPO datasets.
Handles data loading, preprocessing, and tokenization for both CodeT5 and StarCoder models.
"""

import os
import json
import yaml
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer
import torch
from torch.utils.data import DataLoader
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CodeDataProcessor:
    """Handles data processing for code generation tasks."""
    
    def __init__(self, config_path: str):
        """Initialize the data processor with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data_config = self.config['data']
        self.models_config = self.config['models']
        
    def load_sft_data(self, data_path: str) -> Dataset:
        """
        Load and process SFT data from JSON/CSV files.
        
        Expected format:
        - JSON: [{"prompt": "...", "completion": "..."}, ...]
        - CSV: columns "prompt" and "completion"
        """
        logger.info(f"Loading SFT data from {data_path}")
        
        if data_path.endswith('.json'):
            with open(data_path, 'r') as f:
                data = json.load(f)
            df = pd.DataFrame(data)
        elif data_path.endswith('.csv'):
            df = pd.read_csv(data_path)
        else:
            raise ValueError("Unsupported file format. Use JSON or CSV.")
        
        # Validate required columns
        required_cols = ['prompt', 'completion']
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"Missing required columns: {required_cols}")
        
        # Filter and clean data
        df = self._clean_data(df)
        
        # Convert to HuggingFace dataset
        dataset = Dataset.from_pandas(df)
        
        # Split data
        train_size = int(len(dataset) * self.data_config['train_split'])
        val_size = int(len(dataset) * self.data_config['val_split'])
        
        train_dataset = dataset.select(range(train_size))
        val_dataset = dataset.select(range(train_size, train_size + val_size))
        test_dataset = dataset.select(range(train_size + val_size, len(dataset)))
        
        return DatasetDict({
            'train': train_dataset,
            'validation': val_dataset,
            'test': test_dataset
        })
    
    def load_dpo_data(self, data_path: str) -> Dataset:
        """
        Load and process DPO data from JSON/CSV files.
        
        Expected format:
        - JSON: [{"prompt": "...", "chosen": "...", "rejected": "..."}, ...]
        - CSV: columns "prompt", "chosen", and "rejected"
        """
        logger.info(f"Loading DPO data from {data_path}")
        
        if data_path.endswith('.json'):
            with open(data_path, 'r') as f:
                data = json.load(f)
            df = pd.DataFrame(data)
        elif data_path.endswith('.csv'):
            df = pd.read_csv(data_path)
        else:
            raise ValueError("Unsupported file format. Use JSON or CSV.")
        
        # Validate required columns
        required_cols = ['prompt', 'chosen', 'rejected']
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"Missing required columns: {required_cols}")
        
        # Filter and clean data
        df = self._clean_data(df, dpo=True)
        
        # Convert to HuggingFace dataset
        dataset = Dataset.from_pandas(df)
        
        # Split data
        train_size = int(len(dataset) * self.data_config['train_split'])
        val_size = int(len(dataset) * self.data_config['val_split'])
        
        train_dataset = dataset.select(range(train_size))
        val_dataset = dataset.select(range(train_size, train_size + val_size))
        test_dataset = dataset.select(range(train_size + val_size, len(dataset)))
        
        return DatasetDict({
            'train': train_dataset,
            'validation': val_dataset,
            'test': test_dataset
        })
    
    def _clean_data(self, df: pd.DataFrame, dpo: bool = False) -> pd.DataFrame:
        """Clean and filter the dataset."""
        logger.info("Cleaning dataset...")
        
        # Remove rows with missing values
        df = df.dropna()
        
        # Remove duplicates
        df = df.drop_duplicates()
        
        # Filter by length
        max_prompt_len = self.data_config['max_prompt_length']
        max_completion_len = self.data_config['max_completion_length']
        
        if dpo:
            df = df[
                (df['prompt'].str.len() <= max_prompt_len) &
                (df['chosen'].str.len() <= max_completion_len) &
                (df['rejected'].str.len() <= max_completion_len)
            ]
        else:
            df = df[
                (df['prompt'].str.len() <= max_prompt_len) &
                (df['completion'].str.len() <= max_completion_len)
            ]
        
        # Remove empty strings
        if dpo:
            df = df[
                (df['prompt'].str.strip() != '') &
                (df['chosen'].str.strip() != '') &
                (df['rejected'].str.strip() != '')
            ]
        else:
            df = df[
                (df['prompt'].str.strip() != '') &
                (df['completion'].str.strip() != '')
            ]
        
        logger.info(f"Cleaned dataset size: {len(df)}")
        return df
    
    def create_tokenizer(self, model_name: str) -> AutoTokenizer:
        """Create tokenizer for the specified model."""
        logger.info(f"Loading tokenizer for {model_name}")
        
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=self.config['paths']['cache_dir']
        )
        
        # Add padding token if not present
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        return tokenizer
    
    def tokenize_sft_data(self, dataset: Dataset, tokenizer: AutoTokenizer) -> Dataset:
        """Tokenize SFT dataset."""
        logger.info("Tokenizing SFT dataset...")
        
        def tokenize_function(examples):
            # Tokenize prompts and completions
            prompts = tokenizer(
                examples['prompt'],
                truncation=True,
                padding=True,
                max_length=self.data_config['max_prompt_length'],
                return_tensors='pt'
            )
            
            completions = tokenizer(
                examples['completion'],
                truncation=True,
                padding=True,
                max_length=self.data_config['max_completion_length'],
                return_tensors='pt'
            )
            
            return {
                'input_ids': prompts['input_ids'],
                'attention_mask': prompts['attention_mask'],
                'labels': completions['input_ids']
            }
        
        return dataset.map(tokenize_function, batched=True)
    
    def tokenize_dpo_data(self, dataset: Dataset, tokenizer: AutoTokenizer) -> Dataset:
        """Tokenize DPO dataset."""
        logger.info("Tokenizing DPO dataset...")
        
        def tokenize_function(examples):
            # Tokenize prompts
            prompts = tokenizer(
                examples['prompt'],
                truncation=True,
                padding=True,
                max_length=self.data_config['max_prompt_length'],
                return_tensors='pt'
            )
            
            # Tokenize chosen completions
            chosen = tokenizer(
                examples['chosen'],
                truncation=True,
                padding=True,
                max_length=self.data_config['max_completion_length'],
                return_tensors='pt'
            )
            
            # Tokenize rejected completions
            rejected = tokenizer(
                examples['rejected'],
                truncation=True,
                padding=True,
                max_length=self.data_config['max_completion_length'],
                return_tensors='pt'
            )
            
            return {
                'prompt_input_ids': prompts['input_ids'],
                'prompt_attention_mask': prompts['attention_mask'],
                'chosen_input_ids': chosen['input_ids'],
                'chosen_attention_mask': chosen['attention_mask'],
                'rejected_input_ids': rejected['input_ids'],
                'rejected_attention_mask': rejected['attention_mask']
            }
        
        return dataset.map(tokenize_function, batched=True)
    
    def create_dataloader(self, dataset: Dataset, batch_size: int, shuffle: bool = True) -> DataLoader:
        """Create PyTorch DataLoader from dataset."""
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=self.config['hardware']['dataloader_num_workers'],
            pin_memory=True
        )


def create_sample_data(output_dir: str):
    """Create sample datasets for testing purposes."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Sample SFT data
    sft_data = [
        {
            "prompt": "def fibonacci(n):\n    \"\"\"Calculate the nth Fibonacci number.\"\"\"\n    ",
            "completion": "if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)"
        },
        {
            "prompt": "class Calculator:\n    def __init__(self):\n        self.result = 0\n    \n    def add(self, x):\n        ",
            "completion": "self.result += x\n        return self"
        },
        {
            "prompt": "def quicksort(arr):\n    \"\"\"Sort array using quicksort algorithm.\"\"\"\n    if len(arr) <= 1:\n        return arr\n    ",
            "completion": "pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)"
        }
    ]
    
    # Sample DPO data
    dpo_data = [
        {
            "prompt": "def factorial(n):\n    \"\"\"Calculate factorial of n.\"\"\"\n    ",
            "chosen": "if n <= 1:\n        return 1\n    return n * factorial(n-1)",
            "rejected": "result = 1\n    for i in range(1, n+1):\n        result *= i\n    return result"
        },
        {
            "prompt": "def binary_search(arr, target):\n    \"\"\"Binary search implementation.\"\"\"\n    ",
            "chosen": "left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1",
            "rejected": "for i, val in enumerate(arr):\n        if val == target:\n            return i\n    return -1"
        }
    ]
    
    # Save sample data
    with open(os.path.join(output_dir, 'sft_sample.json'), 'w') as f:
        json.dump(sft_data, f, indent=2)
    
    with open(os.path.join(output_dir, 'dpo_sample.json'), 'w') as f:
        json.dump(dpo_data, f, indent=2)
    
    logger.info(f"Sample data created in {output_dir}")


if __name__ == "__main__":
    # Create sample data for testing
    create_sample_data("./data/sample")

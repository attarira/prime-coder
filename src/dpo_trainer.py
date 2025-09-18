"""
Direct Preference Optimization (DPO) trainer for CodeT5 and StarCoder models.
Implements DPO training pipeline for aligning models with human preferences.
"""

import os
import yaml
import torch
import wandb
from typing import Dict, Any, Optional, List
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer
)
from transformers import T5ForConditionalGeneration
from trl import DPOTrainer, DPOConfig
from torch.utils.data import DataLoader
import logging
from tqdm import tqdm
import json
from datetime import datetime
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DPOTrainer:
    """Direct Preference Optimization trainer for code generation models."""
    
    def __init__(self, config_path: str, model_name: str, sft_model_path: Optional[str] = None):
        """Initialize the DPO trainer."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model_name = model_name
        self.model_config = self.config['models'][model_name]
        self.training_config = self.config['training']['dpo']
        self.hardware_config = self.config['hardware']
        
        # Set up device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Initialize tokenizer and model
        self.tokenizer = self._load_tokenizer()
        self.model = self._load_model(sft_model_path)
        
        # Initialize wandb if available
        self._init_wandb()
    
    def _load_tokenizer(self):
        """Load the tokenizer for the specified model."""
        logger.info(f"Loading tokenizer for {self.model_name}")
        
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_config['name'],
            cache_dir=self.config['paths']['cache_dir']
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        return tokenizer
    
    def _load_model(self, sft_model_path: Optional[str] = None):
        """Load the model for DPO training."""
        logger.info(f"Loading model {self.model_name} for DPO training")
        
        # Load from SFT checkpoint if provided, otherwise from base model
        model_path = sft_model_path if sft_model_path else self.model_config['name']
        
        if self.model_name == 'codet5':
            model = T5ForConditionalGeneration.from_pretrained(
                model_path,
                cache_dir=self.config['paths']['cache_dir'],
                torch_dtype=torch.bfloat16 if self.hardware_config['mixed_precision'] == 'bf16' else torch.float32
            )
        else:  # starcoder
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                cache_dir=self.config['paths']['cache_dir'],
                torch_dtype=torch.bfloat16 if self.hardware_config['mixed_precision'] == 'bf16' else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
        
        return model
    
    def _init_wandb(self):
        """Initialize Weights & Biases logging."""
        try:
            wandb.init(
                project="code-generation-dpo",
                name=f"{self.model_name}-dpo-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
                config={
                    'model_name': self.model_name,
                    'model_config': self.model_config,
                    'training_config': self.training_config
                }
            )
            logger.info("Wandb initialized successfully")
        except Exception as e:
            logger.warning(f"Failed to initialize wandb: {e}")
    
    def prepare_dpo_data(self, dataset):
        """Prepare the dataset for DPO training."""
        logger.info("Preparing DPO data...")
        
        def format_dpo_examples(examples):
            """Format examples for DPO training."""
            formatted_examples = []
            
            for i in range(len(examples['prompt'])):
                prompt = examples['prompt'][i]
                chosen = examples['chosen'][i]
                rejected = examples['rejected'][i]
                
                # Format based on model type
                if self.model_name == 'codet5':
                    # For CodeT5, format as text-to-text
                    formatted_prompt = f"Complete the following code:\n{prompt}"
                    chosen_text = f"{formatted_prompt}\n{chosen}"
                    rejected_text = f"{formatted_prompt}\n{rejected}"
                else:
                    # For StarCoder, format as completion task
                    chosen_text = f"<fim_prefix>{prompt}<fim_suffix><fim_middle>{chosen}"
                    rejected_text = f"<fim_prefix>{prompt}<fim_suffix><fim_middle>{rejected}"
                
                formatted_examples.append({
                    'prompt': formatted_prompt,
                    'chosen': chosen_text,
                    'rejected': rejected_text
                })
            
            return formatted_examples
        
        # Process the dataset
        processed_data = []
        for split in ['train', 'validation', 'test']:
            if split in dataset:
                split_data = dataset[split]
                formatted_data = format_dpo_examples(split_data)
                processed_data.extend(formatted_data)
        
        return processed_data
    
    def create_dpo_config(self, output_dir: str) -> DPOConfig:
        """Create DPO configuration."""
        return DPOConfig(
            output_dir=output_dir,
            learning_rate=self.training_config['learning_rate'],
            per_device_train_batch_size=self.training_config['batch_size'],
            per_device_eval_batch_size=self.training_config['batch_size'],
            num_train_epochs=self.training_config['num_epochs'],
            warmup_steps=self.training_config['warmup_steps'],
            weight_decay=self.training_config['weight_decay'],
            gradient_accumulation_steps=self.training_config['gradient_accumulation_steps'],
            max_grad_norm=self.training_config['max_grad_norm'],
            logging_steps=self.training_config['logging_steps'],
            eval_steps=self.training_config['eval_steps'],
            save_steps=self.training_config['save_steps'],
            evaluation_strategy="steps",
            save_strategy="steps",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            fp16=self.hardware_config['mixed_precision'] == 'fp16',
            bf16=self.hardware_config['mixed_precision'] == 'bf16',
            dataloader_num_workers=self.hardware_config['dataloader_num_workers'],
            remove_unused_columns=False,
            report_to="wandb" if wandb.run else None,
            run_name=f"{self.model_name}-dpo-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
            beta=self.training_config['beta']
        )
    
    def train(self, train_dataset, val_dataset, output_dir: str):
        """Train the model using DPO."""
        logger.info("Starting DPO training...")
        
        # Prepare datasets
        train_data = self.prepare_dpo_data(train_dataset)
        val_data = self.prepare_dpo_data(val_dataset)
        
        # Create DPO config
        dpo_config = self.create_dpo_config(output_dir)
        
        # Create DPO trainer
        dpo_trainer = DPOTrainer(
            model=self.model,
            ref_model=None,  # We'll use the same model as reference
            args=dpo_config,
            train_dataset=train_data,
            eval_dataset=val_data,
            tokenizer=self.tokenizer,
            beta=dpo_config.beta
        )
        
        # Train the model
        logger.info("Starting DPO training...")
        dpo_trainer.train()
        
        # Save the final model
        final_model_path = os.path.join(output_dir, "final_model")
        dpo_trainer.save_model(final_model_path)
        self.tokenizer.save_pretrained(final_model_path)
        
        logger.info(f"DPO training completed. Model saved to {final_model_path}")
        
        return dpo_trainer
    
    def evaluate(self, test_dataset, model_path: Optional[str] = None):
        """Evaluate the DPO-trained model on test dataset."""
        logger.info("Evaluating DPO model...")
        
        if model_path:
            # Load the trained model
            if self.model_name == 'codet5':
                model = T5ForConditionalGeneration.from_pretrained(model_path)
            else:
                model = AutoModelForCausalLM.from_pretrained(model_path)
            model.to(self.device)
        else:
            model = self.model
        
        model.eval()
        
        # Prepare test data
        test_data = self.prepare_dpo_data(test_dataset)
        
        # Evaluation metrics
        total_examples = len(test_data)
        exact_matches = 0
        preference_accuracy = 0  # How often the model prefers the chosen completion
        
        with torch.no_grad():
            for example in tqdm(test_data, desc="Evaluating DPO model"):
                # Generate predictions for both chosen and rejected completions
                chosen_text = example['chosen']
                rejected_text = example['rejected']
                
                # Tokenize inputs
                chosen_inputs = self.tokenizer(
                    chosen_text, 
                    return_tensors='pt', 
                    truncation=True, 
                    max_length=512
                )
                rejected_inputs = self.tokenizer(
                    rejected_text, 
                    return_tensors='pt', 
                    truncation=True, 
                    max_length=512
                )
                
                chosen_inputs = {k: v.to(self.device) for k, v in chosen_inputs.items()}
                rejected_inputs = {k: v.to(self.device) for k, v in rejected_inputs.items()}
                
                # Get log probabilities
                chosen_outputs = model(**chosen_inputs)
                rejected_outputs = model(**rejected_inputs)
                
                chosen_log_prob = chosen_outputs.logits.log_softmax(dim=-1)
                rejected_log_prob = rejected_outputs.logits.log_softmax(dim=-1)
                
                # Calculate preference score
                chosen_score = chosen_log_prob.mean().item()
                rejected_score = rejected_log_prob.mean().item()
                
                # Check if model prefers chosen completion
                if chosen_score > rejected_score:
                    preference_accuracy += 1
                
                # Generate completion for exact match evaluation
                prompt = example['prompt']
                if self.model_name == 'codet5':
                    input_text = f"Complete the following code:\n{prompt}"
                    inputs = self.tokenizer(input_text, return_tensors='pt', truncation=True, max_length=512)
                else:
                    input_text = f"<fim_prefix>{prompt}<fim_suffix><fim_middle>"
                    inputs = self.tokenizer(input_text, return_tensors='pt', truncation=True, max_length=512)
                
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # Generate completion
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_length=self.config['data']['max_completion_length'],
                        temperature=self.model_config['temperature'],
                        do_sample=self.model_config['do_sample'],
                        top_p=self.model_config['top_p'],
                        top_k=self.model_config['top_k'],
                        pad_token_id=self.tokenizer.eos_token_id
                    )
                
                # Decode prediction
                prediction = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                # Extract the completion part for exact match
                if self.model_name == 'codet5':
                    # For CodeT5, the prediction should contain the completion
                    completion = prediction.split('\n')[-1] if '\n' in prediction else prediction
                else:
                    # For StarCoder, extract the middle part
                    if '<fim_middle>' in prediction:
                        completion = prediction.split('<fim_middle>')[-1]
                    else:
                        completion = prediction
                
                # Check exact match with chosen completion
                chosen_completion = example['chosen'].split('\n')[-1] if '\n' in example['chosen'] else example['chosen']
                if completion.strip() == chosen_completion.strip():
                    exact_matches += 1
        
        # Calculate metrics
        exact_match_rate = exact_matches / total_examples
        preference_accuracy_rate = preference_accuracy / total_examples
        
        results = {
            'exact_match_rate': exact_match_rate,
            'preference_accuracy': preference_accuracy_rate,
            'total_examples': total_examples
        }
        
        logger.info(f"DPO Evaluation Results:")
        logger.info(f"  Exact Match Rate: {exact_match_rate:.4f}")
        logger.info(f"  Preference Accuracy: {preference_accuracy_rate:.4f}")
        logger.info(f"  Total Examples: {total_examples}")
        
        # Log to wandb
        if wandb.run:
            wandb.log(results)
        
        return results


def main():
    """Main function for DPO training."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train code generation models with DPO")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--model", type=str, choices=["codet5", "starcoder"], required=True, help="Model to train")
    parser.add_argument("--data_path", type=str, required=True, help="Path to DPO training data")
    parser.add_argument("--sft_model_path", type=str, help="Path to SFT model checkpoint")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for model")
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = DPOTrainer(args.config, args.model, args.sft_model_path)
    
    # Load data
    from data_processing import CodeDataProcessor
    processor = CodeDataProcessor(args.config)
    dataset = processor.load_dpo_data(args.data_path)
    
    # Train model
    trainer.train(dataset, dataset, args.output_dir)  # Using same dataset for train/val
    
    # Evaluate model
    results = trainer.evaluate(dataset['test'], os.path.join(args.output_dir, "final_model"))
    
    # Save results
    with open(os.path.join(args.output_dir, "dpo_evaluation_results.json"), 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()

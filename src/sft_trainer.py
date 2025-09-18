"""
Supervised Fine-Tuning (SFT) trainer for CodeT5 and StarCoder models.
Implements the training pipeline with proper logging, evaluation, and checkpointing.
"""

import os
import yaml
import torch
import wandb
from typing import Dict, Any, Optional
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments, 
    Trainer,
    DataCollatorForLanguageModeling
)
from transformers import T5ForConditionalGeneration
from torch.utils.data import DataLoader
import logging
from tqdm import tqdm
import json
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SFTTrainer:
    """Supervised Fine-Tuning trainer for code generation models."""
    
    def __init__(self, config_path: str, model_name: str):
        """Initialize the SFT trainer."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model_name = model_name
        self.model_config = self.config['models'][model_name]
        self.training_config = self.config['training']['sft']
        self.hardware_config = self.config['hardware']
        
        # Set up device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Initialize tokenizer and model
        self.tokenizer = self._load_tokenizer()
        self.model = self._load_model()
        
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
    
    def _load_model(self):
        """Load the model for fine-tuning."""
        logger.info(f"Loading model {self.model_name}")
        
        if self.model_name == 'codet5':
            model = T5ForConditionalGeneration.from_pretrained(
                self.model_config['name'],
                cache_dir=self.config['paths']['cache_dir'],
                torch_dtype=torch.bfloat16 if self.hardware_config['mixed_precision'] == 'bf16' else torch.float32
            )
        else:  # starcoder
            model = AutoModelForCausalLM.from_pretrained(
                self.model_config['name'],
                cache_dir=self.config['paths']['cache_dir'],
                torch_dtype=torch.bfloat16 if self.hardware_config['mixed_precision'] == 'bf16' else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
        
        return model
    
    def _init_wandb(self):
        """Initialize Weights & Biases logging."""
        try:
            wandb.init(
                project="code-generation-sft",
                name=f"{self.model_name}-sft-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
                config={
                    'model_name': self.model_name,
                    'model_config': self.model_config,
                    'training_config': self.training_config
                }
            )
            logger.info("Wandb initialized successfully")
        except Exception as e:
            logger.warning(f"Failed to initialize wandb: {e}")
    
    def prepare_training_data(self, dataset):
        """Prepare the dataset for training."""
        logger.info("Preparing training data...")
        
        def tokenize_function(examples):
            # For CodeT5, we need to format as text-to-text
            if self.model_name == 'codet5':
                inputs = [f"Complete the following code:\n{prompt}" for prompt in examples['prompt']]
                targets = examples['completion']
            else:  # StarCoder
                # Format as completion task
                inputs = [f"<fim_prefix>{prompt}<fim_suffix><fim_middle>" for prompt in examples['prompt']]
                targets = [f"{prompt}{completion}" for prompt, completion in zip(examples['prompt'], examples['completion'])]
            
            # Tokenize inputs
            model_inputs = self.tokenizer(
                inputs,
                truncation=True,
                padding=True,
                max_length=self.config['data']['max_prompt_length'],
                return_tensors='pt'
            )
            
            # Tokenize targets
            with self.tokenizer.as_target_tokenizer():
                labels = self.tokenizer(
                    targets,
                    truncation=True,
                    padding=True,
                    max_length=self.config['data']['max_completion_length'],
                    return_tensors='pt'
                )
            
            model_inputs['labels'] = labels['input_ids']
            return model_inputs
        
        return dataset.map(tokenize_function, batched=True)
    
    def create_data_collator(self):
        """Create data collator for training."""
        return DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,  # We're doing causal LM, not masked LM
            pad_to_multiple_of=8
        )
    
    def train(self, train_dataset, val_dataset, output_dir: str):
        """Train the model using supervised fine-tuning."""
        logger.info("Starting SFT training...")
        
        # Prepare datasets
        train_dataset = self.prepare_training_data(train_dataset)
        val_dataset = self.prepare_training_data(val_dataset)
        
        # Create data collator
        data_collator = self.create_data_collator()
        
        # Set up training arguments
        training_args = TrainingArguments(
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
            run_name=f"{self.model_name}-sft-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        )
        
        # Create trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
            tokenizer=self.tokenizer
        )
        
        # Train the model
        logger.info("Starting training...")
        trainer.train()
        
        # Save the final model
        final_model_path = os.path.join(output_dir, "final_model")
        trainer.save_model(final_model_path)
        self.tokenizer.save_pretrained(final_model_path)
        
        logger.info(f"Training completed. Model saved to {final_model_path}")
        
        return trainer
    
    def evaluate(self, test_dataset, model_path: Optional[str] = None):
        """Evaluate the trained model on test dataset."""
        logger.info("Evaluating model...")
        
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
        test_dataset = self.prepare_training_data(test_dataset)
        
        # Evaluation metrics
        total_examples = len(test_dataset)
        exact_matches = 0
        total_loss = 0.0
        
        with torch.no_grad():
            for i, example in enumerate(tqdm(test_dataset, desc="Evaluating")):
                # Generate prediction
                if self.model_name == 'codet5':
                    input_text = f"Complete the following code:\n{example['prompt']}"
                    inputs = self.tokenizer(input_text, return_tensors='pt', truncation=True, max_length=512)
                else:
                    input_text = f"<fim_prefix>{example['prompt']}<fim_suffix><fim_middle>"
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
                
                # Check exact match
                if prediction.strip() == example['completion'].strip():
                    exact_matches += 1
                
                # Calculate loss
                labels = self.tokenizer(
                    example['completion'],
                    return_tensors='pt',
                    truncation=True,
                    max_length=self.config['data']['max_completion_length']
                )
                labels = {k: v.to(self.device) for k, v in labels.items()}
                
                outputs = model(**inputs, labels=labels['input_ids'])
                total_loss += outputs.loss.item()
        
        # Calculate metrics
        exact_match_rate = exact_matches / total_examples
        avg_loss = total_loss / total_examples
        
        results = {
            'exact_match_rate': exact_match_rate,
            'avg_loss': avg_loss,
            'total_examples': total_examples
        }
        
        logger.info(f"Evaluation Results:")
        logger.info(f"  Exact Match Rate: {exact_match_rate:.4f}")
        logger.info(f"  Average Loss: {avg_loss:.4f}")
        logger.info(f"  Total Examples: {total_examples}")
        
        # Log to wandb
        if wandb.run:
            wandb.log(results)
        
        return results


def main():
    """Main function for training."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train code generation models with SFT")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--model", type=str, choices=["codet5", "starcoder"], required=True, help="Model to train")
    parser.add_argument("--data_path", type=str, required=True, help="Path to training data")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for model")
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = SFTTrainer(args.config, args.model)
    
    # Load data
    from data_processing import CodeDataProcessor
    processor = CodeDataProcessor(args.config)
    dataset = processor.load_sft_data(args.data_path)
    
    # Train model
    trainer.train(dataset['train'], dataset['validation'], args.output_dir)
    
    # Evaluate model
    results = trainer.evaluate(dataset['test'], os.path.join(args.output_dir, "final_model"))
    
    # Save results
    with open(os.path.join(args.output_dir, "evaluation_results.json"), 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()

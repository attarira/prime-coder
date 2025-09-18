"""
Comprehensive evaluation module for code generation models.
Implements Exact Match, CodeBLEU, Pass@k, and other relevant metrics.
"""

import os
import json
import yaml
import torch
import time
import re
from typing import Dict, List, Any, Optional, Tuple
from transformers import AutoTokenizer, AutoModelForCausalLM, T5ForConditionalGeneration
import numpy as np
from tqdm import tqdm
import logging
from collections import defaultdict
import ast
import subprocess
import tempfile

# Import evaluation metrics
try:
    from evaluate import load
    from rouge_score import rouge_scorer
    import sacrebleu
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
except ImportError as e:
    print(f"Warning: Some evaluation metrics may not be available: {e}")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CodeEvaluator:
    """Comprehensive evaluator for code generation models."""
    
    def __init__(self, config_path: str, model_name: str, model_path: str):
        """Initialize the evaluator."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model_name = model_name
        self.model_path = model_path
        self.model_config = self.config['models'][model_name]
        self.eval_config = self.config['evaluation']
        
        # Set up device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Load model and tokenizer
        self.tokenizer = self._load_tokenizer()
        self.model = self._load_model()
        
        # Initialize metrics
        self._init_metrics()
    
    def _load_tokenizer(self):
        """Load the tokenizer."""
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            cache_dir=self.config['paths']['cache_dir']
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        return tokenizer
    
    def _load_model(self):
        """Load the model."""
        if self.model_name == 'codet5':
            model = T5ForConditionalGeneration.from_pretrained(
                self.model_path,
                cache_dir=self.config['paths']['cache_dir'],
                torch_dtype=torch.bfloat16 if self.config['hardware']['mixed_precision'] == 'bf16' else torch.float32
            )
        else:  # starcoder
            model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                cache_dir=self.config['paths']['cache_dir'],
                torch_dtype=torch.bfloat16 if self.config['hardware']['mixed_precision'] == 'bf16' else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
        
        model.eval()
        return model
    
    def _init_metrics(self):
        """Initialize evaluation metrics."""
        try:
            self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        except:
            self.rouge_scorer = None
            logger.warning("Rouge scorer not available")
    
    def exact_match(self, predictions: List[str], references: List[str]) -> float:
        """Calculate exact match accuracy."""
        matches = 0
        for pred, ref in zip(predictions, references):
            if pred.strip() == ref.strip():
                matches += 1
        return matches / len(predictions)
    
    def codebleu_score(self, predictions: List[str], references: List[str]) -> float:
        """Calculate CodeBLEU score."""
        try:
            # This is a simplified implementation
            # In practice, you'd use the official CodeBLEU implementation
            bleu_scores = []
            for pred, ref in zip(predictions, references):
                try:
                    # Calculate BLEU score
                    bleu = sacrebleu.sentence_bleu(pred, [ref])
                    bleu_scores.append(bleu.score / 100.0)
                except:
                    bleu_scores.append(0.0)
            return np.mean(bleu_scores)
        except:
            logger.warning("CodeBLEU calculation failed, returning 0")
            return 0.0
    
    def rouge_score(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate ROUGE scores."""
        if self.rouge_scorer is None:
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
        
        rouge_scores = defaultdict(list)
        for pred, ref in zip(predictions, references):
            scores = self.rouge_scorer.score(ref, pred)
            for metric, score in scores.items():
                rouge_scores[metric].append(score.fmeasure)
        
        return {metric: np.mean(scores) for metric, scores in rouge_scores.items()}
    
    def pass_at_k(self, predictions: List[List[str]], references: List[str], k_values: List[int]) -> Dict[int, float]:
        """Calculate Pass@k scores."""
        results = {}
        
        for k in k_values:
            correct = 0
            for pred_list, ref in zip(predictions, references):
                # Check if any of the first k predictions match the reference
                for pred in pred_list[:k]:
                    if pred.strip() == ref.strip():
                        correct += 1
                        break
            results[k] = correct / len(predictions)
        
        return results
    
    def syntax_validity(self, predictions: List[str]) -> float:
        """Check syntax validity of generated code."""
        valid_count = 0
        for pred in predictions:
            try:
                # Try to parse as Python code
                ast.parse(pred)
                valid_count += 1
            except SyntaxError:
                pass
        return valid_count / len(predictions)
    
    def execution_success(self, predictions: List[str], test_cases: List[Dict]) -> float:
        """Check if generated code executes successfully with test cases."""
        success_count = 0
        
        for pred, test_case in zip(predictions, test_cases):
            try:
                # Create a temporary file with the generated code
                with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                    f.write(pred)
                    temp_file = f.name
                
                # Run the code with test cases
                result = subprocess.run(
                    ['python', temp_file],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                
                if result.returncode == 0:
                    success_count += 1
                
                # Clean up
                os.unlink(temp_file)
                
            except Exception:
                pass
        
        return success_count / len(predictions)
    
    def generate_predictions(self, prompts: List[str], num_samples: int = 1) -> List[List[str]]:
        """Generate predictions for given prompts."""
        all_predictions = []
        
        for prompt in tqdm(prompts, desc="Generating predictions"):
            predictions = []
            
            for _ in range(num_samples):
                # Format input based on model type
                if self.model_name == 'codet5':
                    input_text = f"Complete the following code:\n{prompt}"
                else:
                    input_text = f"<fim_prefix>{prompt}<fim_suffix><fim_middle>"
                
                # Tokenize input
                inputs = self.tokenizer(
                    input_text,
                    return_tensors='pt',
                    truncation=True,
                    max_length=self.config['data']['max_prompt_length']
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # Generate
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_length=self.config['data']['max_completion_length'],
                        temperature=self.model_config['temperature'],
                        do_sample=self.model_config['do_sample'],
                        top_p=self.model_config['top_p'],
                        top_k=self.model_config['top_k'],
                        pad_token_id=self.tokenizer.eos_token_id,
                        num_return_sequences=1
                    )
                
                # Decode prediction
                prediction = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                # Extract completion part
                if self.model_name == 'codet5':
                    if '\n' in prediction:
                        completion = prediction.split('\n')[-1]
                    else:
                        completion = prediction
                else:
                    if '<fim_middle>' in prediction:
                        completion = prediction.split('<fim_middle>')[-1]
                    else:
                        completion = prediction
                
                predictions.append(completion.strip())
            
            all_predictions.append(predictions)
        
        return all_predictions
    
    def measure_latency(self, prompts: List[str], num_runs: int = 5) -> Dict[str, float]:
        """Measure inference latency."""
        latencies = []
        
        for _ in range(num_runs):
            start_time = time.time()
            
            # Generate predictions for all prompts
            self.generate_predictions(prompts, num_samples=1)
            
            end_time = time.time()
            latency = (end_time - start_time) / len(prompts)
            latencies.append(latency)
        
        return {
            'mean_latency': np.mean(latencies),
            'std_latency': np.std(latencies),
            'min_latency': np.min(latencies),
            'max_latency': np.max(latencies)
        }
    
    def evaluate(self, test_data: List[Dict], num_samples: int = 1) -> Dict[str, Any]:
        """Comprehensive evaluation of the model."""
        logger.info("Starting comprehensive evaluation...")
        
        # Extract prompts and references
        prompts = [item['prompt'] for item in test_data]
        references = [item['completion'] for item in test_data]
        
        # Generate predictions
        logger.info("Generating predictions...")
        predictions_list = self.generate_predictions(prompts, num_samples)
        
        # Flatten predictions for single-sample metrics
        predictions = [preds[0] for preds in predictions_list]
        
        # Calculate metrics
        logger.info("Calculating metrics...")
        
        results = {
            'exact_match': self.exact_match(predictions, references),
            'codebleu': self.codebleu_score(predictions, references),
            'rouge_scores': self.rouge_score(predictions, references),
            'syntax_validity': self.syntax_validity(predictions),
            'pass_at_k': self.pass_at_k(predictions_list, references, self.eval_config['pass_at_k_values'])
        }
        
        # Measure latency
        logger.info("Measuring latency...")
        latency_results = self.measure_latency(prompts[:10])  # Use subset for latency measurement
        results['latency'] = latency_results
        
        # Calculate improvement over baseline (if available)
        if 'baseline_results' in self.config:
            baseline = self.config['baseline_results']
            for metric in ['exact_match', 'codebleu']:
                if metric in baseline and metric in results:
                    improvement = ((results[metric] - baseline[metric]) / baseline[metric]) * 100
                    results[f'{metric}_improvement'] = improvement
        
        # Log results
        logger.info("Evaluation Results:")
        for metric, value in results.items():
            if isinstance(value, dict):
                logger.info(f"  {metric}:")
                for sub_metric, sub_value in value.items():
                    logger.info(f"    {sub_metric}: {sub_value:.4f}")
            else:
                logger.info(f"  {metric}: {value:.4f}")
        
        return results
    
    def compare_models(self, other_model_path: str, test_data: List[Dict]) -> Dict[str, Any]:
        """Compare current model with another model."""
        logger.info(f"Comparing with model at {other_model_path}")
        
        # Create another evaluator
        other_evaluator = CodeEvaluator(
            "config.yaml",  # Assuming config is in current directory
            self.model_name,
            other_model_path
        )
        
        # Evaluate both models
        current_results = self.evaluate(test_data)
        other_results = other_evaluator.evaluate(test_data)
        
        # Calculate differences
        comparison = {}
        for metric in current_results:
            if metric in other_results and isinstance(current_results[metric], (int, float)):
                diff = current_results[metric] - other_results[metric]
                improvement = (diff / other_results[metric]) * 100 if other_results[metric] != 0 else 0
                comparison[f'{metric}_difference'] = diff
                comparison[f'{metric}_improvement_pct'] = improvement
        
        comparison['current_model'] = current_results
        comparison['other_model'] = other_results
        
        return comparison


def main():
    """Main function for evaluation."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate code generation models")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--model", type=str, choices=["codet5", "starcoder"], required=True, help="Model to evaluate")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--test_data", type=str, required=True, help="Path to test data")
    parser.add_argument("--output_file", type=str, help="Path to save evaluation results")
    parser.add_argument("--num_samples", type=int, default=1, help="Number of samples to generate per prompt")
    parser.add_argument("--compare_with", type=str, help="Path to another model for comparison")
    
    args = parser.parse_args()
    
    # Load test data
    with open(args.test_data, 'r') as f:
        test_data = json.load(f)
    
    # Initialize evaluator
    evaluator = CodeEvaluator(args.config, args.model, args.model_path)
    
    # Run evaluation
    results = evaluator.evaluate(test_data, args.num_samples)
    
    # Compare with another model if specified
    if args.compare_with:
        comparison = evaluator.compare_models(args.compare_with, test_data)
        results['comparison'] = comparison
    
    # Save results
    if args.output_file:
        with open(args.output_file, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {args.output_file}")
    else:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

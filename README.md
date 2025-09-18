# Fine-Tuned Code Generation Models

This project implements fine-tuned CodeT5 and StarCoder models for enhanced code completion accuracy using Supervised Fine-Tuning (SFT) and Direct Preference Optimization (DPO) techniques.

## 🎯 Project Overview

The goal is to achieve a **15% improvement** in code completion accuracy by fine-tuning state-of-the-art code generation models on domain-specific datasets. The project supports both CodeT5-large (770M parameters) and StarCoder-base (15.5B parameters) models.

### Key Features

- **Supervised Fine-Tuning (SFT)**: Initial training phase to adapt models to domain-specific code
- **Direct Preference Optimization (DPO)**: Alignment with human preferences for code quality
- **Comprehensive Evaluation**: Multiple metrics including Exact Match, CodeBLEU, and Pass@k
- **Production-Ready API**: FastAPI-based inference server for serving code completions
- **Flexible Configuration**: YAML-based configuration for easy hyperparameter tuning

## 🚀 Quick Start

### Installation

1. Clone the repository:

```bash
git clone <repository-url>
cd prime-coder
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create necessary directories:

```bash
mkdir -p data models outputs logs cache
```

### Training Pipeline

1. **Create sample datasets** (for testing):

```bash
python train.py --create_samples
```

2. **Run SFT training**:

```bash
python train.py --stage sft --model codet5 --data_path data/sample/sft_large.json --output_dir outputs/codet5_sft
```

3. **Run DPO training**:

```bash
python train.py --stage dpo --model codet5 --data_path data/sample/dpo_large.json --sft_model_path outputs/codet5_sft/final_model --output_dir outputs/codet5_dpo
```

4. **Run evaluation**:

```bash
python train.py --stage eval --model codet5 --eval_model_path outputs/codet5_dpo/final_model --test_data data/sample/sft_large.json --output_dir outputs/evaluation
```

### Running the API Server

1. **Start the inference API**:

```bash
python run_api.py --host 0.0.0.0 --port 8000
```

2. **Test the API**:

```bash
curl -X POST "http://localhost:8000/completion" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "def fibonacci(n):\n    \"\"\"Calculate the nth Fibonacci number.\"\"\"\n    ",
    "model_name": "codet5",
    "num_completions": 3
  }'
```

## 📁 Project Structure

```
prime-coder/
├── src/                    # Source code
│   ├── data_processing.py  # Data loading and preprocessing
│   ├── sft_trainer.py     # Supervised fine-tuning
│   ├── dpo_trainer.py     # Direct preference optimization
│   ├── evaluation.py      # Comprehensive evaluation metrics
│   └── inference_api.py   # FastAPI inference server
├── config.yaml            # Configuration file
├── requirements.txt       # Python dependencies
├── train.py              # Main training script
├── run_api.py            # API server script
├── data/                 # Data directory
├── models/               # Model checkpoints
├── outputs/              # Training outputs
├── logs/                 # Training logs
└── cache/                # Model cache
```

## ⚙️ Configuration

The project uses `config.yaml` for all configuration. Key sections:

### Model Configuration

```yaml
models:
  codet5:
    name: "Salesforce/codet5-large"
    max_length: 512
    temperature: 0.1
    do_sample: true
    top_p: 0.95
    top_k: 50
```

### Training Hyperparameters

```yaml
training:
  sft:
    learning_rate: 3e-5
    batch_size: 8
    num_epochs: 3
    warmup_steps: 100
    weight_decay: 0.01

  dpo:
    learning_rate: 1e-5
    batch_size: 8
    num_epochs: 2
    beta: 0.1
```

## 📊 Evaluation Metrics

The project implements comprehensive evaluation metrics:

- **Exact Match**: Percentage of generated code that exactly matches the reference
- **CodeBLEU**: BLEU score adapted for code evaluation
- **Pass@k**: Probability that at least one of k generated samples is correct
- **ROUGE Scores**: ROUGE-1, ROUGE-2, and ROUGE-L for text similarity
- **Syntax Validity**: Percentage of syntactically valid generated code
- **Latency**: Inference time per completion

## 🔧 API Usage

### Code Completion Endpoint

```bash
POST /completion
```

**Request Body:**

```json
{
  "prompt": "def fibonacci(n):\n    \"\"\"Calculate the nth Fibonacci number.\"\"\"\n    ",
  "model_name": "codet5",
  "max_length": 512,
  "temperature": 0.1,
  "top_p": 0.95,
  "top_k": 50,
  "num_completions": 1,
  "do_sample": true
}
```

**Response:**

```json
{
  "completions": [
    "if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)"
  ],
  "model_name": "codet5",
  "generation_time": 0.123,
  "prompt_length": 45,
  "completion_lengths": [67]
}
```

### Other Endpoints

- `GET /health` - Health check
- `GET /models` - List loaded models
- `POST /load_model` - Load a new model
- `POST /batch_completion` - Batch code completion
- `GET /model_info/{model_name}` - Get model information
- `DELETE /unload_model/{model_name}` - Unload a model

## 🎯 Training Process

### Phase 1: Supervised Fine-Tuning (SFT)

1. **Data Preparation**: Load and preprocess code completion datasets
2. **Model Initialization**: Load pre-trained CodeT5 or StarCoder models
3. **Training**: Fine-tune on domain-specific code completion tasks
4. **Evaluation**: Assess performance on held-out test set

### Phase 2: Direct Preference Optimization (DPO)

1. **Data Preparation**: Load preference datasets with chosen/rejected pairs
2. **Model Initialization**: Start from SFT-trained model
3. **Training**: Optimize preferences using DPO loss
4. **Evaluation**: Assess alignment with human preferences

## 📈 Expected Results

Based on the specification, the project aims to achieve:

- **15% improvement** in code completion accuracy
- **Exact Match Rate**: Target >60% on domain-specific datasets
- **CodeBLEU Score**: Target >0.7 for semantic similarity
- **Pass@10**: Target >80% for at least one correct completion
- **Latency**: <1 second per completion on A100 GPU

## 🛠️ Hardware Requirements

### Training

- **GPUs**: 4x NVIDIA A100 (80GB VRAM each)
- **Storage**: 2TB SSD for datasets and checkpoints
- **Memory**: 64GB+ RAM recommended

### Inference

- **GPU**: 1x NVIDIA A100 (80GB VRAM)
- **Memory**: 32GB+ RAM recommended

## 📝 Data Format

### SFT Dataset Format

```json
[
  {
    "prompt": "def fibonacci(n):\n    \"\"\"Calculate the nth Fibonacci number.\"\"\"\n    ",
    "completion": "if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)"
  }
]
```

### DPO Dataset Format

```json
[
  {
    "prompt": "def factorial(n):\n    \"\"\"Calculate factorial of n.\"\"\"\n    ",
    "chosen": "if n <= 1:\n        return 1\n    return n * factorial(n-1)",
    "rejected": "result = 1\n    for i in range(1, n+1):\n        result *= i\n    return result"
  }
]
```

## 🔍 Monitoring and Logging

The project includes comprehensive logging and monitoring:

- **Weights & Biases**: Training metrics and model performance
- **TensorBoard**: Training curves and model analysis
- **Structured Logging**: Detailed logs for debugging and analysis
- **Model Checkpointing**: Automatic saving of best models

## 🚨 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce batch size or use gradient accumulation
2. **Model Loading Errors**: Check model paths and cache directory permissions
3. **Data Loading Issues**: Verify data format and file paths
4. **API Connection Errors**: Check if the server is running and accessible

### Debug Mode

Enable debug logging:

```bash
export LOG_LEVEL=DEBUG
python train.py --stage sft --model codet5 --data_path data/sample/sft_large.json
```

## 📚 References

- [CodeT5: Identifier-aware Unified Pre-trained Encoder-Decoder Models for Code Understanding and Generation](https://arxiv.org/abs/2109.00859)
- [StarCoder: May the source be with you!](https://arxiv.org/abs/2305.06161)
- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)
- [CodeBLEU: a Method for Automatic Evaluation of Code Synthesis](https://arxiv.org/abs/2009.10297)

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📞 Support

For questions and support, please open an issue in the repository or contact the development team.

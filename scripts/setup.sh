#!/bin/bash

# Setup script for the fine-tuned code generation models project

echo "Setting up the fine-tuned code generation models project..."

# Create necessary directories
echo "Creating directories..."
mkdir -p data/sample
mkdir -p models
mkdir -p outputs
mkdir -p logs
mkdir -p cache

# Make scripts executable
echo "Making scripts executable..."
chmod +x train.py
chmod +x run_api.py

# Install dependencies
echo "Installing Python dependencies..."
pip install -r requirements.txt

# Create sample data
echo "Creating sample datasets..."
python train.py --create_samples

echo "Setup completed successfully!"
echo ""
echo "Next steps:"
echo "1. Prepare your training data in the required format"
echo "2. Update config.yaml with your specific settings"
echo "3. Run training: python train.py --stage sft --model codet5 --data_path your_data.json"
echo "4. Start the API: python run_api.py"

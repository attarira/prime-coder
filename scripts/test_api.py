#!/usr/bin/env python3
"""
Test script for the inference API.
"""

import requests
import json
import time

API_BASE_URL = "http://localhost:8000"

def test_health():
    """Test health endpoint."""
    print("Testing health endpoint...")
    response = requests.get(f"{API_BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()

def test_models():
    """Test models endpoint."""
    print("Testing models endpoint...")
    response = requests.get(f"{API_BASE_URL}/models")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()

def test_completion():
    """Test code completion endpoint."""
    print("Testing code completion endpoint...")
    
    test_prompts = [
        "def fibonacci(n):\n    \"\"\"Calculate the nth Fibonacci number.\"\"\"\n    ",
        "class Calculator:\n    def __init__(self):\n        self.result = 0\n    \n    def add(self, x):\n        ",
        "def quicksort(arr):\n    \"\"\"Sort array using quicksort algorithm.\"\"\"\n    if len(arr) <= 1:\n        return arr\n    "
    ]
    
    for i, prompt in enumerate(test_prompts):
        print(f"Test {i+1}: {prompt[:50]}...")
        
        payload = {
            "prompt": prompt,
            "model_name": "codet5",
            "num_completions": 2,
            "temperature": 0.1
        }
        
        start_time = time.time()
        response = requests.post(f"{API_BASE_URL}/completion", json=payload)
        end_time = time.time()
        
        print(f"Status: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"Generation time: {result['generation_time']:.3f}s")
            print(f"Completions:")
            for j, completion in enumerate(result['completions']):
                print(f"  {j+1}: {completion}")
        else:
            print(f"Error: {response.text}")
        print()

def test_batch_completion():
    """Test batch completion endpoint."""
    print("Testing batch completion endpoint...")
    
    requests_data = [
        {
            "prompt": "def factorial(n):\n    \"\"\"Calculate factorial of n.\"\"\"\n    ",
            "model_name": "codet5",
            "num_completions": 1
        },
        {
            "prompt": "def binary_search(arr, target):\n    \"\"\"Binary search implementation.\"\"\"\n    ",
            "model_name": "codet5",
            "num_completions": 1
        }
    ]
    
    response = requests.post(f"{API_BASE_URL}/batch_completion", json=requests_data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def main():
    """Run all tests."""
    print("Starting API tests...")
    print("=" * 50)
    
    try:
        test_health()
        test_models()
        test_completion()
        test_batch_completion()
        
        print("All tests completed!")
        
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to API server.")
        print("Make sure the server is running: python run_api.py")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()

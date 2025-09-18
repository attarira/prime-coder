"""
FastAPI-based inference API for serving code completion requests.
Supports both CodeT5 and StarCoder models with various generation parameters.
"""

import os
import yaml
import torch
import time
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import logging
from contextlib import asynccontextmanager
import asyncio
from transformers import AutoTokenizer, AutoModelForCausalLM, T5ForConditionalGeneration
import uvicorn
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Request/Response models
class CodeCompletionRequest(BaseModel):
    prompt: str = Field(..., description="Code prompt to complete")
    model_name: str = Field(..., description="Model to use: 'codet5' or 'starcoder'")
    max_length: Optional[int] = Field(512, description="Maximum length of generated code")
    temperature: Optional[float] = Field(0.1, description="Sampling temperature")
    top_p: Optional[float] = Field(0.95, description="Top-p sampling parameter")
    top_k: Optional[int] = Field(50, description="Top-k sampling parameter")
    num_completions: Optional[int] = Field(1, description="Number of completions to generate")
    do_sample: Optional[bool] = Field(True, description="Whether to use sampling")


class CodeCompletionResponse(BaseModel):
    completions: List[str] = Field(..., description="Generated code completions")
    model_name: str = Field(..., description="Model used for generation")
    generation_time: float = Field(..., description="Time taken for generation in seconds")
    prompt_length: int = Field(..., description="Length of input prompt")
    completion_lengths: List[int] = Field(..., description="Length of each completion")


class ModelInfo(BaseModel):
    model_name: str
    model_path: str
    is_loaded: bool
    device: str
    max_length: int
    temperature: float
    top_p: float
    top_k: int


class HealthResponse(BaseModel):
    status: str
    models_loaded: Dict[str, bool]
    timestamp: float


# Global model storage
models = {}
tokenizers = {}


class ModelManager:
    """Manages loading and serving of multiple models."""
    
    def __init__(self, config_path: str):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
    
    def load_model(self, model_name: str, model_path: str):
        """Load a model and its tokenizer."""
        logger.info(f"Loading {model_name} from {model_path}")
        
        try:
            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                cache_dir=self.config['paths']['cache_dir']
            )
            
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            # Load model
            if model_name == 'codet5':
                model = T5ForConditionalGeneration.from_pretrained(
                    model_path,
                    cache_dir=self.config['paths']['cache_dir'],
                    torch_dtype=torch.bfloat16 if self.config['hardware']['mixed_precision'] == 'bf16' else torch.float32
                )
            else:  # starcoder
                model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    cache_dir=self.config['paths']['cache_dir'],
                    torch_dtype=torch.bfloat16 if self.config['hardware']['mixed_precision'] == 'bf16' else torch.float32,
                    device_map="auto" if torch.cuda.is_available() else None
                )
            
            model.eval()
            
            # Store in global variables
            models[model_name] = model
            tokenizers[model_name] = tokenizer
            
            logger.info(f"Successfully loaded {model_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load {model_name}: {e}")
            return False
    
    def generate_completion(self, 
                          model_name: str, 
                          prompt: str, 
                          max_length: int = 512,
                          temperature: float = 0.1,
                          top_p: float = 0.95,
                          top_k: int = 50,
                          num_completions: int = 1,
                          do_sample: bool = True) -> List[str]:
        """Generate code completions for a given prompt."""
        
        if model_name not in models:
            raise HTTPException(status_code=404, detail=f"Model {model_name} not loaded")
        
        model = models[model_name]
        tokenizer = tokenizers[model_name]
        
        # Format input based on model type
        if model_name == 'codet5':
            input_text = f"Complete the following code:\n{prompt}"
        else:  # starcoder
            input_text = f"<fim_prefix>{prompt}<fim_suffix><fim_middle>"
        
        # Tokenize input
        inputs = tokenizer(
            input_text,
            return_tensors='pt',
            truncation=True,
            max_length=self.config['data']['max_prompt_length']
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        completions = []
        
        with torch.no_grad():
            for _ in range(num_completions):
                # Generate completion
                outputs = model.generate(
                    **inputs,
                    max_length=max_length,
                    temperature=temperature,
                    do_sample=do_sample,
                    top_p=top_p,
                    top_k=top_k,
                    pad_token_id=tokenizer.eos_token_id,
                    num_return_sequences=1
                )
                
                # Decode prediction
                prediction = tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                # Extract completion part
                if model_name == 'codet5':
                    if '\n' in prediction:
                        completion = prediction.split('\n')[-1]
                    else:
                        completion = prediction
                else:  # starcoder
                    if '<fim_middle>' in prediction:
                        completion = prediction.split('<fim_middle>')[-1]
                    else:
                        completion = prediction
                
                completions.append(completion.strip())
        
        return completions


# Initialize model manager
model_manager = ModelManager("config.yaml")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan."""
    # Startup
    logger.info("Starting up inference API...")
    
    # Load default models if specified in config
    if 'default_models' in model_manager.config:
        for model_name, model_path in model_manager.config['default_models'].items():
            model_manager.load_model(model_name, model_path)
    
    yield
    
    # Shutdown
    logger.info("Shutting down inference API...")


# Create FastAPI app
app = FastAPI(
    title="Code Generation API",
    description="API for serving fine-tuned code generation models",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        models_loaded={name: name in models for name in models},
        timestamp=time.time()
    )


@app.get("/models", response_model=List[ModelInfo])
async def list_models():
    """List available models."""
    model_info = []
    for model_name in models:
        model_info.append(ModelInfo(
            model_name=model_name,
            model_path="loaded",  # Don't expose actual path
            is_loaded=True,
            device=str(model_manager.device),
            max_length=model_manager.config['data']['max_completion_length'],
            temperature=model_manager.config['models'][model_name]['temperature'],
            top_p=model_manager.config['models'][model_name]['top_p'],
            top_k=model_manager.config['models'][model_name]['top_k']
        ))
    return model_info


@app.post("/load_model")
async def load_model(model_name: str, model_path: str):
    """Load a new model."""
    success = model_manager.load_model(model_name, model_path)
    if success:
        return {"message": f"Model {model_name} loaded successfully"}
    else:
        raise HTTPException(status_code=500, detail=f"Failed to load model {model_name}")


@app.post("/completion", response_model=CodeCompletionResponse)
async def generate_completion(request: CodeCompletionRequest):
    """Generate code completions."""
    start_time = time.time()
    
    try:
        completions = model_manager.generate_completion(
            model_name=request.model_name,
            prompt=request.prompt,
            max_length=request.max_length,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            num_completions=request.num_completions,
            do_sample=request.do_sample
        )
        
        generation_time = time.time() - start_time
        
        return CodeCompletionResponse(
            completions=completions,
            model_name=request.model_name,
            generation_time=generation_time,
            prompt_length=len(request.prompt),
            completion_lengths=[len(comp) for comp in completions]
        )
        
    except Exception as e:
        logger.error(f"Error generating completion: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch_completion")
async def generate_batch_completion(requests: List[CodeCompletionRequest]):
    """Generate completions for multiple prompts in batch."""
    results = []
    
    for request in requests:
        try:
            response = await generate_completion(request)
            results.append(response)
        except Exception as e:
            results.append({
                "error": str(e),
                "model_name": request.model_name,
                "prompt": request.prompt
            })
    
    return results


@app.get("/model_info/{model_name}")
async def get_model_info(model_name: str):
    """Get detailed information about a specific model."""
    if model_name not in models:
        raise HTTPException(status_code=404, detail=f"Model {model_name} not found")
    
    model = models[model_name]
    tokenizer = tokenizers[model_name]
    
    return {
        "model_name": model_name,
        "is_loaded": True,
        "device": str(model_manager.device),
        "vocab_size": tokenizer.vocab_size,
        "max_length": model_manager.config['data']['max_completion_length'],
        "model_type": "codet5" if model_name == 'codet5' else "starcoder"
    }


@app.delete("/unload_model/{model_name}")
async def unload_model(model_name: str):
    """Unload a model from memory."""
    if model_name in models:
        del models[model_name]
        del tokenizers[model_name]
        torch.cuda.empty_cache()  # Clear GPU memory
        return {"message": f"Model {model_name} unloaded successfully"}
    else:
        raise HTTPException(status_code=404, detail=f"Model {model_name} not found")


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Code Generation API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "models": "/models",
            "completion": "/completion",
            "batch_completion": "/batch_completion",
            "docs": "/docs"
        }
    }


def main():
    """Main function to run the API server."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Run the code generation API server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes")
    
    args = parser.parse_args()
    
    uvicorn.run(
        "inference_api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers
    )


if __name__ == "__main__":
    main()

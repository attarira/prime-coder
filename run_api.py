#!/usr/bin/env python3
"""
Script to run the inference API server.
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from inference_api import main

if __name__ == "__main__":
    main()

"""
conftest.py — pytest configuration.
Adds src/ and api/ to sys.path so all modules resolve correctly during tests.
"""

import sys
import os

# Ensure src/ and api/ are importable from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "api"))

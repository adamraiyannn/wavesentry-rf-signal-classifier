#!/usr/bin/env python3
"""
Central Configuration & Path Management for RF Signal Project
==============================================================
Provides canonical directories and smart path resolvers so any script
can locate datasets, models, and generators seamlessly.
"""

import os
import sys

# Project root directory (D:\signals)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Canonical subdirectories
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
GENERATORS_DIR = os.path.join(BASE_DIR, 'generators')

# Ensure subdirectories exist
for d in [DATA_DIR, MODELS_DIR, GENERATORS_DIR]:
    os.makedirs(d, exist_ok=True)


def get_data_path(filename):
    """
    Returns path to a dataset file. Checks data/ first, then root as fallback.
    """
    primary = os.path.join(DATA_DIR, filename)
    if os.path.exists(primary):
        return primary
    fallback = os.path.join(BASE_DIR, filename)
    if os.path.exists(fallback):
        return fallback
    return primary


def get_model_path(filename="resnet_1d_best.pth"):
    """
    Returns path to a model checkpoint. Checks models/ first, then root as fallback.
    """
    primary = os.path.join(MODELS_DIR, filename)
    if os.path.exists(primary):
        return primary
    fallback = os.path.join(BASE_DIR, filename)
    if os.path.exists(fallback):
        return fallback
    return primary

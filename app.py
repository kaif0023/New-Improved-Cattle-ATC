import gradio as gr
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import pickle
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

# Define the breeds based on Indian bovine classification
BREEDS = [
    "Ayrshire cattle", "Brown Swiss cattle", "Holstein Friesian cattle", 
    "Jaffrabadi", "Jersey cattle", "Murrah", "Red Dane cattle", 
    "kankarej", "sahiwal", "sahiwal cross", "sibbi"
]

# Enhanced breed information dictionary
BREED_INFO = {
    "Ayrshire cattle": {
        "type": "Dairy Cow",
        "origin": "Scotland",
        "characteristics": "Strong, adaptable, excellent udder conformation and superior grazing ability",
        "milk_yield": "6000-7000 liters per lactation",
        "special_features": "Red and white patches, hardy in cold weather, high butterfat content",
        "weight": "450-550 kg",
        "height": "125-135 cm",
        "temperament": "Docile and friendly"
    },
    "Brown Swiss cattle": {
        "type": "Dual-purpose (Dairy & Beef)",
        "origin": "Switzerland", 
        "characteristics": "Docile, strong, excellent for cheese production, disease resistant",
        "milk_yield": "10000-14000 liters per lactation",
        "special_features": "Light to dark brown color with creamy white muzzle, exceptional longevity",
        "weight": "600-700 kg",
        "height": "135-150 cm",
        "temperament": "Calm an

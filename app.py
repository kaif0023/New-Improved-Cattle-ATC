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
        "temperament": "Calm and intelligent"
    },
    "Holstein Friesian cattle": {
        "type": "Dairy Cow",
        "origin": "Netherlands/Germany",
        "characteristics": "Highest milk production, excellent feed conversion, docile temperament",
        "milk_yield": "8000-12000 liters per lactation", 
        "special_features": "Distinctive black and white patches, large frame, heat sensitive",
        "weight": "580-700 kg",
        "height": "140-150 cm",
        "temperament": "Gentle and manageable"
    },
    "Jaffrabadi": {
        "type": "Indigenous Dairy Buffalo",
        "origin": "Gujarat, India (Saurashtra region)",
        "characteristics": "Heaviest Indian buffalo breed, adapted to harsh semi-arid conditions",
        "milk_yield": "2000-2500 liters per lactation",
        "special_features": "Black color, dome-shaped forehead, ring-like horns, highest butterfat content",
        "weight": "400-600 kg",
        "height": "130-140 cm",
        "temperament": "Hardy and resilient"
    },
    "Jersey cattle": {
        "type": "Dairy Cow", 
        "origin": "Jersey, Channel Islands",
        "characteristics": "Efficient feed conversion, calving ease, heat tolerant, docile",
        "milk_yield": "4500-6500 liters per lactation",
        "special_features": "Light tan to fawn color, smallest dairy breed, highest butterfat percentage",
        "weight": "350-450 kg",
        "height": "120-125 cm",
        "temperament": "Alert and intelligent"
    },
    "Murrah": {
        "type": "Indigenous Dairy Buffalo",
        "origin": "Haryana and Punjab, India", 
        "characteristics": "Highest milk yielding buffalo breed, docile nature, good mothers",
        "milk_yield": "2200-3000 liters per lactation",
        "special_features": "Jet black color, tightly curved horns, compact body structure",
        "weight": "450-650 kg",
        "height": "130-135 cm",
        "temperament": "Docile and calm"
    },
    "Red Dane cattle": {
        "type": "Dual-purpose (Dairy & Beef)",
        "origin": "Denmark",
        "characteristics": "Hardy, disease resistant, excellent meat quality, easy calving",
        "milk_yield": "8000-10000 liters per lactation", 
        "special_features": "Red to dark mahogany color with white markings, good heat tolerance",
        "weight": "550-650 kg",
        "height": "135-145 cm",
        "temperament": "Gentle and cooperative"
    },
    "kankarej": {
        "type": "Indigenous Dual-purpose (Dairy & Draught)",
        "origin": "Gujarat, India (Kankrej territory)",
        "characteristics": "Active, strong draught animal, drought resistant, disease resistant",
        "milk_yield": "1500-2000 liters per lactation",
        "special_features": "Silver to gray to steel black color, lyre-shaped horns, large pendulous ears",
        "weight": "400-500 kg",
        "height": "125-135 cm",
        "temperament": "Active and energetic"
    },
    "sahiwal": {
        "type": "Indigenous Dairy Cow", 
        "origin": "Punjab, Pakistan/India",
        "characteristics": "Heat resistant, tick resistant, high disease resistance, docile",
        "milk_yield": "2500-3200 liters per lactation",
        "special_features": "Brownish red to grayish red color, loose dewlap, compact build",
        "weight": "300-400 kg",
        "height": "115-125 cm",
        "temperament": "Docile and hardy"
    },
    "sahiwal cross": {
        "type": "Crossbred Dairy Cow",
        "origin": "Cross breeding programs (Sahiwal x exotic breeds)",
        "characteristics": "Hybrid vigor, improved milk yield, better adaptability than pure exotic",  
        "milk_yield": "3000-4200 liters per lactation",
        "special_features": "Variable color depending on cross, moderate heat tolerance, enhanced productivity",
        "weight": "350-450 kg",
        "height": "120-130 cm",
        "temperament": "Balanced and adaptable"
    },
    "sibbi": {
        "type": "Indigenous Dual-purpose (Draught & Beef)",
        "origin": "Sibi, Baluchistan, Pakistan", 
        "characteristics": "Largest Zebu breed, exceptional size, extremely hardy, massive build",
        "milk_yield": "1500-2200 liters per lactation",
        "special_features": "Pure white to grey with black neck, tallest cattle breed, exhibited at Sibi Mela",
        "weight": "500-800 kg",
        "height": "140-160 cm",
        "temperament": "Majestic and calm"
    }
}

class IndianBovineClassifier:
    def __init__(self):
        """Initialize the PyTorch-based classifier"""
        self.model = None
        self.model_type = None
        self.model_loaded = False
        
        # Device detection [web:184][web:185]
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🔧 Using device: {self.device}")
        
        if self.device.type == 'cuda':
            print(f"🎯 GPU: {torch.cuda.get_device_name(0)}")
            print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        
        self._load_model()

    def _load_model(self):
        """Load model from various possible sources"""
        model_candidates = [
            ("indian_bovine_breeds.pth", "pytorch"),
            ("indian_bovine_model.pth", "pytorch"),
            ("bovine_classifier.pth", "pytorch"),
            ("model.pth", "pytorch"),
            ("indian_bovine_breeds.pkl", "pickle"),
            ("bovine_classifier.pkl", "pickle"),
            ("model.pkl", "pickle"),
            ("indian_bovine_breeds.joblib", "joblib"),
            ("model.joblib", "joblib")
        ]
        
        for model_path, model_format in model_candidates:
            if os.path.exists(model_path):
                try:
                    print(f"🔄 Loading {model_format} model: {model_path}")
                    
                    if model_format == "pytorch":
                        self._load_pytorch_model(model_path)
                    elif model_format == "pickle":
                        self._load_pickle_model(model_path)
                    elif model_format == "joblib":
                        self._load_joblib_model(model_path)
                    
                    if self.model_loaded:
                        print(f"✅ Successfully loaded {model_format} model from: {model_path}")
                        return
                        
                except Exception as e:
                    print(f"❌ Failed to load {model_path}: {str(e)}")
                    continue
        
        # Create demo model if no trained model found
        print("📝 No pre-trained model found. Creating PyTorch demo model...")
        self._create_demo_model()

    def _load_pytorch_model(self, model_path):
        """Load PyTorch model (.pth files)"""
        checkpoint = torch.load(model_path, map_location=self.device)
        
        if isinstance(checkpoint, dict):
            # Handle different checkpoint formats
            if 'model_state_dict' in checkpoint:
                self.model = self._create_model_architecture()
                self.model.load_state_dict(checkpoint['model_state_dict'])
            elif 'state_dict' in checkpoint:
                self.model = self._create_model_architecture()
                self.model.load_state_dict(checkpoint['state_dict'])
            else:
                # Assume it's just state dict
                self.model = self._create_model_architecture()
                self.model.load_state_dict(checkpoint)
        else:
            # Direct model object
            self.model = checkpoint
        
        self.model.to(self.device)
        self.model.eval()
        self.model_type = "pytorch"
        self.model_loaded = True

    def _load_pickle_model(self, model_path):
        """Load pickle model (.pkl files)"""
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        # Check if it's a PyTorch model
        if hasattr(self.model, 'eval'):
            if hasattr(self.model, 'to'):
                self.model.to(self.device)
            self.model.eval()
            self.model_type = "pytorch"
        else:
            self.model_type = "sklearn"
        
        self.model_loaded = True

    def _load_joblib_model(self, model_path):
        """Load joblib model (.joblib files)"""
        self.model = joblib.load(model_path)
        self.model_type = "sklearn"
        self.model_loaded = True

    def _create_model_architecture(self):
        """Create model architecture (customize based on your model)"""
        try:
            # Try EfficientNet first [web:181]
            model = models.efficientnet_b0(pretrained=False)
            model.classifier = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(model.classifier[1].in_features, len(BREEDS))
            )
            return model
        except:
            # Fallback to ResNet [web:177]
            try:
                model = models.resnet18(pretrained=False)
                model.fc = nn.Linear(model.fc.in_features, len(BREEDS))
                return model
            except:
                # Simple CNN fallback
                return self._create_simple_cnn()

    def _create_simple_cnn(self):
        """Create simple CNN architecture"""
        class SimpleBovineClassifier(nn.Module):
            def __init__(self, num_classes=len(BREEDS)):
                super(SimpleBovineClassifier, self).__init__()
                self.features = nn.Sequential(
                    # First conv block
                    nn.Conv2d(3, 64, kernel_size=3, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                    
                    # Second conv block
                    nn.Conv2d(64, 128, kernel_size=3, padding=1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                    
                    # Third conv block
                    nn.Conv2d(128, 256, kernel_size=3, padding=1),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True),
                    nn.AdaptiveAvgPool2d((1, 1))
                )
                
                self.classifier = nn.Sequential(
                    nn.Dropout(0.5),
                    nn.Linear(256, 128),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.3),
                    nn.Linear(128, num_classes)
                )
            
            def forward(self, x):
                x = self.features(x)
                x = torch.flatten(x, 1)
                x = self.classifier(x)
                return x
        
        return SimpleBovineClassifier()

    def _create_demo_model(self):
        """Create demo model for testing"""
        self.model = self._create_simple_cnn()
        self.model.to(self.device)
        self.model.eval()
        self.model_type = "demo"
        print("✅ PyTorch demo model created successfully")

    def preprocess_image(self, image):
        """Preprocess image for model prediction [web:177][web:181]"""
        try:
            # Image preprocessing pipeline
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Define transforms
            preprocess = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],  # ImageNet means
                    std=[0.229, 0.224, 0.225]   # ImageNet stds
                )
            ])
            
            # Apply preprocessing
            if self.model_type in ["pytorch", "demo"]:
                # PyTorch format
                image_tensor = preprocess(image).unsqueeze(0)  # Add batch dimension
                return image_tensor.to(self.device)
            else:
                # Sklearn format
                image_array = np.array(image.resize((224, 224))).astype(np.float32) / 255.0
                return image_array.flatten().reshape(1, -1)
                
        except Exception as e:
            print(f"❌ Error in image preprocessing: {str(e)}")
            raise

    def predict(self, image):
        """Make prediction on input image [web:177][web:181]"""
        try:
            if self.model is None:
                return {"Error": "Model not loaded"}, "Unknown"
            
            # Preprocess image
            processed_image = self.preprocess_image(image)
            
            # Make prediction based on model type
            if self.model_type in ["pytorch", "demo"]:
                with torch.no_grad():
                    if self.model_type == "demo":
                        # Generate consistent demo predictions
                        np.random.seed(hash(str(image.size)) % 2**32)
                        predictions = np.random.dirichlet(np.ones(len(BREEDS)) * 3.0)
                    else:
                        # Real PyTorch model prediction
                        outputs = self.model(processed_image)
                        predictions = F.softmax(outputs, dim=1)
                        predictions = predictions.cpu().numpy()[0]
            
            elif self.model_type == "sklearn":
                # Sklearn model prediction
                predictions = self.model.predict_proba(processed_image)[0]
            
            else:
                # Fallback
                np.random.seed(42)
                predictions = np.random.dirichlet(np.ones(len(BREEDS)) * 2.0)
            
            # Get top 3 predictions
            top_indices = np.argsort(predictions)[::-1][:3]
            
            results = {}
            for i, idx in enumerate(top_indices):
                breed_name = BREEDS[idx]
                confidence = float(predictions[idx])
                results[f"Top {i+1}: {breed_name}"] = confidence
            
            top_breed = BREEDS[top_indices[0]]
            return results, top_breed
            
        except Exception as e:
            error_msg = f"Prediction error: {str(e)}"
            print(f"❌ {error_msg}")
            return {"Error": error_msg}, "Unknown"

# Initialize classifier
print("🚀 Initializing PyTorch Indian Bovine Classifier...")
classifier = IndianBovineClassifier()

def classify_image(image):
    """Classification function for Gradio interface"""
    if image is None:
        return (
            "Please upload an image of cattle or buffalo", 
            "Upload an image to see detailed breed information", 
            "| Status | Awaiting image upload |"
        )
    
    try:
        # Get predictions
        predictions, top_breed = classifier.predict(image)
        
        # Check for errors
        if "Error" in predictions:
            error_msg = predictions["Error"]
            return (
                f"❌ {error_msg}", 
                "Error occurred during classification", 
                f"| Status | Error: {error_msg} |"
            )
        
        # Model status indicator
        model_indicators = {
            "demo": "🎲 **DEMO MODE** - ",
            "pytorch": "🔥 **PyTorch Model** - ",
            "sklearn": "🤖 **Sklearn Model** - "
        }
        indicator = model_indicators.get(classifier.model_type, "🎯 **Model** - ")
        
        # Format predictions
        prediction_text = f"{indicator}**Classification Results:**\n\n"
        for breed, conf in predictions.items():
            prediction_text += f"• **{breed}**: {conf:.2%}\n"
        
        if classifier.model_type == "demo":
            prediction_text += "\n⚠️ *Demo mode: Upload your .pth/.pkl model for real predictions*"
        
        # Get breed information
        breed_info = ""
        breed_stats = ""
        
        if top_breed in BREED_INFO:
            info = BREED_INFO[top_breed]
            breed_info = f"""
## 🐄 {top_breed}

🏷️ **Type:** {info['type']}  
🌍 **Origin:** {info['origin']}  
📊 **Characteristics:** {info['characteristics']}  
🥛 **Milk Yield:** {info['milk_yield']}  
⭐ **Special Features:** {info['special_features']}  
⚖️ **Weight:** {info['weight']}  
📏 **Height:** {info['height']}  
😊 **Temperament:** {info['temperament']}
            """
            
            breed_stats = f"""
| Attribute | Value |
|-----------|-------|
| **Type** | {info['type']} |
| **Origin** | {info['origin']} |
| **Weight** | {info['weight']} |
| **Height** | {info['height']} |
| **Milk Yield** | {info['milk_yield']} |
| **Temperament** | {info['temperament']} |
            """
        else:
            breed_info = "ℹ️ Detailed information not available for this breed."
            breed_stats = "| Status | Information not available |"
        
        return prediction_text, breed_info, breed_stats
        
    except Exception as e:
        error_msg = f"Unexpected error: {str(e)}"
        print(f"❌ {error_msg}")
        return (
            f"❌ {error_msg}", 
            "Error in classification process", 
            f"| Status | Error: {error_msg} |"
        )

# Modern CSS styling
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

.gradio-container {
    font-family: 'Inter', sans-serif !important;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    min-height: 100vh;
}

.main-header {
    text-align: center;
    background: linear-gradient(45deg, #FF6B6B, #4ECDC4, #45B7D1, #96CEB4);
    background-size: 400% 400%;
    animation: gradientShift 8s ease infinite;
    color: white;
    padding: 2rem;
    border-radius: 15px;
    margin-bottom: 2rem;
    box-shadow: 0 10px 30px rgba(0,0,0,0.3);
}

@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

.feature-card {
    background: rgba(255, 255, 255, 0.95);
    backdrop-filter: blur(10px);
    border-radius: 15px;
    padding: 1.5rem;
    margin: 1rem 0;
    box-shadow: 0 8px 32px rgba(0,0,0,0.1);
    border: 1px solid rgba(255, 255, 255, 0.2);
}

.title-text {
    font-size: 2.8em;
    font-weight: 700;
    margin-bottom: 0.5em;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
}

.footer-stats {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    text-align: center;
    margin-top: 2rem;
    padding: 2rem;
    border-radius: 15px;
}
"""

def create_interface():
    """Create Gradio interface [web:177][web:181]"""
    with gr.Blocks(css=CUSTOM_CSS, theme=gr.themes.Soft(), title="🐄 Indian Bovine Classifier") as app:
        
        # Header
        gr.HTML(f"""
            <div class="main-header">
                <div class="title-text">🐄 Indian Bovine Breeds Classifier 🐃</div>
                <div style="font-size: 1.1em; opacity: 0.9;">
                    PyTorch-Powered Recognition of Indian Cattle & Buffalo Breeds<br>
                    <em>🔥 Ready for .pth/.pkl models | 🎯 {len(BREEDS)} Classifications | 💻 Device: {classifier.device}</em>
                </div>
            </div>
        """)

        with gr.Row():
            # Upload section
            with gr.Column(elem_classes=["feature-card"]):
                gr.HTML("<h2 style='text-align: center; color: #333;'>📸 Upload Image</h2>")
                
                image_input = gr.Image(
                    type="pil",
                    label="Upload Cattle/Buffalo Image",
                    height=300
                )

                classify_btn = gr.Button(
                    "🔍 Classify Breed",
                    variant="primary",
                    size="lg"
                )

            # Results section
            with gr.Column(elem_classes=["feature-card"]):
                gr.HTML("<h2 style='text-align: center; color: #333;'>🎯 Results</h2>")

                prediction_output = gr.Markdown(
                    value="🔄 Upload an image to see PyTorch classification results...",
                    label="Classification Results"
                )

        # Breed Information
        with gr.Row():
            with gr.Column(elem_classes=["feature-card"]):
                gr.HTML("<h2 style='text-align: center; color: #333;'>📖 Breed Information</h2>")
                
                breed_info_output = gr.Markdown(
                    value="🔄 Upload an image to see detailed breed information...",
                    label="Breed Details"
                )

        # Statistics Table
        with gr.Row():
            with gr.Column(elem_classes=["feature-card"]):
                gr.HTML("<h3 style='text-align: center; color: #333;'>📊 Breed Statistics</h3>")
                
                breed_stats_table = gr.Markdown(
                    value="| Attribute | Value |\n|-----------|-------|\n| Status | Awaiting classification... |",
                    label="Statistical Information"
                )

        # Footer with system info
        gr.HTML(f"""
            <div class="footer-stats">
                <h3>🏆 PyTorch Model System</h3>
                <div style="display: flex; justify-content: space-around; flex-wrap: wrap; margin: 1rem 0;">
                    <div style="text-align: center; margin: 0.5rem;">
                        <div style="font-size: 2em; font-weight: bold;">PyTorch</div>
                        <div>Framework</div>
                    </div>
                    <div style="text-align: center; margin: 0.5rem;">
                        <div style="font-size: 2em; font-weight: bold;">{classifier.device.type.upper()}</div>
                        <div>Device</div>
                    </div>
                    <div style="text-align: center; margin: 0.5rem;">
                        <div style="font-size: 2em; font-weight: bold;">{len(BREEDS)}</div>
                        <div>Classes</div>
                    </div>
                    <div style="text-align: center; margin: 0.5rem;">
                        <div style="font-size: 2em; font-weight: bold;">🇮🇳</div>
                        <div>Indian Focus</div>
                    </div>
                </div>
                <p style="margin-top: 1rem;">
                    🔥 Model Status: <strong>{classifier.model_type.title() if classifier.model_type else "Demo"}</strong> | 
                    💾 Framework: <strong>PyTorch {torch.__version__}</strong>
                </p>
            </div>
        """)

        # Event handlers
        classify_btn.click(
            fn=classify_image,
            inputs=[image_input],
            outputs=[prediction_output, breed_info_output, breed_stats_table]
        )

        image_input.change(
            fn=classify_image,
            inputs=[image_input],
            outputs=[prediction_output, breed_info_output, breed_stats_table]
        )

    return app

# Launch application
if __name__ == "__main__":
    print(f"🔥 PyTorch Version: {torch.__version__}")
    print(f"💻 Device: {classifier.device}")
    print(f"📱 Model Status: {classifier.model_type}")
    print("🚀 Starting PyTorch-based Indian Bovine Classifier...")
    
    app = create_interface()
    app.launch(
        share=True,
        server_name="0.0.0.0",
        server_port=7860
    )

import gradio as gr
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
import torchvision.transforms as T
import numpy as np
from PIL import Image
import pickle, joblib, os, warnings, json
warnings.filterwarnings("ignore")

# Optional: timm support if available (for EfficientNetV2, etc.)
try:
    import timm
    HAS_TIMM = True
except Exception:
    HAS_TIMM = False

BREEDS = [
    "Ayrshire cattle","Brown Swiss cattle","Holstein Friesian cattle",
    "Jaffrabadi","Jersey cattle","Murrah","Red Dane cattle",
    "kankarej","sahiwal","sahiwal cross","sibbi"
]

BREED_INFO = {
    "Ayrshire cattle":{"type":"Dairy Cow","origin":"Scotland",
        "characteristics":"Strong, adaptable, excellent udder conformation and superior grazing ability",
        "milk_yield":"6000-7000 liters per lactation",
        "special_features":"Red and white patches, hardy in cold weather, high butterfat content",
        "weight":"450-550 kg","height":"125-135 cm","temperament":"Docile and friendly"},
    "Brown Swiss cattle":{"type":"Dual-purpose (Dairy & Beef)","origin":"Switzerland",
        "characteristics":"Docile, strong, excellent for cheese production, disease resistant",
        "milk_yield":"10000-14000 liters per lactation",
        "special_features":"Light to dark brown color with creamy white muzzle, exceptional longevity",
        "weight":"600-700 kg","height":"135-150 cm","temperament":"Calm and intelligent"},
    "Holstein Friesian cattle":{"type":"Dairy Cow","origin":"Netherlands/Germany",
        "characteristics":"Highest milk production, excellent feed conversion, docile temperament",
        "milk_yield":"8000-12000 liters per lactation",
        "special_features":"Distinctive black and white patches, large frame, heat sensitive",
        "weight":"580-700 kg","height":"140-150 cm","temperament":"Gentle and manageable"},
    "Jaffrabadi":{"type":"Indigenous Dairy Buffalo","origin":"Gujarat, India (Saurashtra region)",
        "characteristics":"Heaviest Indian buffalo breed, adapted to harsh semi-arid conditions",
        "milk_yield":"2000-2500 liters per lactation",
        "special_features":"Black color, dome-shaped forehead, ring-like horns, highest butterfat content",
        "weight":"400-600 kg","height":"130-140 cm","temperament":"Hardy and resilient"},
    "Jersey cattle":{"type":"Dairy Cow","origin":"Jersey, Channel Islands",
        "characteristics":"Efficient feed conversion, calving ease, heat tolerant, docile",
        "milk_yield":"4500-6500 liters per lactation",
        "special_features":"Light tan to fawn color, smallest dairy breed, highest butterfat percentage",
        "weight":"350-450 kg","height":"120-125 cm","temperament":"Alert and intelligent"},
    "Murrah":{"type":"Indigenous Dairy Buffalo","origin":"Haryana and Punjab, India",
        "characteristics":"Highest milk yielding buffalo breed, docile nature, good mothers",
        "milk_yield":"2200-3000 liters per lactation",
        "special_features":"Jet black color, tightly curved horns, compact body structure",
        "weight":"450-650 kg","height":"130-135 cm","temperament":"Docile and calm"},
    "Red Dane cattle":{"type":"Dual-purpose (Dairy & Beef)","origin":"Denmark",
        "characteristics":"Hardy, disease resistant, excellent meat quality, easy calving",
        "milk_yield":"8000-10000 liters per lactation",
        "special_features":"Red to dark mahogany color with white markings, good heat tolerance",
        "weight":"550-650 kg","height":"135-145 cm","temperament":"Gentle and cooperative"},
    "kankarej":{"type":"Indigenous Dual-purpose (Dairy & Draught)","origin":"Gujarat, India (Kankrej territory)",
        "characteristics":"Active, strong draught animal, drought resistant, disease resistant",
        "milk_yield":"1500-2000 liters per lactation",
        "special_features":"Silver to gray to steel black color, lyre-shaped horns, large pendulous ears",
        "weight":"400-500 kg","height":"125-135 cm","temperament":"Active and energetic"},
    "sahiwal":{"type":"Indigenous Dairy Cow","origin":"Punjab, Pakistan/India",
        "characteristics":"Heat resistant, tick resistant, high disease resistance, docile",
        "milk_yield":"2500-3200 liters per lactation",
        "special_features":"Brownish red to grayish red color, loose dewlap, compact build",
        "weight":"300-400 kg","height":"115-125 cm","temperament":"Docile and hardy"},
    "sahiwal cross":{"type":"Crossbred Dairy Cow","origin":"Cross breeding programs (Sahiwal x exotic breeds)",
        "characteristics":"Hybrid vigor, improved milk yield, better adaptability than pure exotic",
        "milk_yield":"3000-4200 liters per lactation",
        "special_features":"Variable color depending on cross, moderate heat tolerance, enhanced productivity",
        "weight":"350-450 kg","height":"120-130 cm","temperament":"Balanced and adaptable"},
    "sibbi":{"type":"Indigenous Dual-purpose (Draught & Beef)","origin":"Sibi, Baluchistan, Pakistan",
        "characteristics":"Largest Zebu breed, exceptional size, extremely hardy, massive build",
        "milk_yield":"1500-2200 liters per lactation",
        "special_features":"Pure white to grey with black neck, tallest cattle breed, exhibited at Sibi Mela",
        "weight":"500-800 kg","height":"140-160 cm","temperament":"Majestic and calm"}
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def strip_module_prefix(state_dict):
    """Remove 'module.' prefix from DataParallel checkpoints if present."""
    new_sd = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            new_sd[k[len("module."):]] = v
        else:
            new_sd[k] = v
    return new_sd

def make_head(in_dim, num_classes):
    return nn.Sequential(nn.Dropout(0.2), nn.Linear(in_dim, num_classes))

class IndianBovineClassifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.model_type = "demo"
        self.num_classes = len(BREEDS)
        self.preprocess = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
        # Try autoload from repo directory if a file is present
        self._try_autoload()  # no error if nothing found

    def _build_arch(self, arch: str, num_classes: int):
        """Build a model by arch name; supports timm or torchvision."""
        arch = arch.strip()
        if HAS_TIMM:
            try:
                m = timm.create_model(arch, pretrained=False, num_classes=num_classes)
                return m
            except Exception:
                pass
        # torchvision fallbacks
        if arch.lower() in {"resnet18","tv_resnet18"}:
            m = tv_models.resnet18(weights=None)
            m.fc = nn.Linear(m.fc.in_features, num_classes)
            return m
        if arch.lower() in {"efficientnet_b0","tv_efficientnet_b0"}:
            m = tv_models.efficientnet_b0(weights=None)
            in_dim = m.classifier[1].in_features
            m.classifier = make_head(in_dim, num_classes)
            return m
        # default simple CNN
        return self._simple_cnn(num_classes)

    def _simple_cnn(self, num_classes):
        class Simple(nn.Module):
            def __init__(self, nc):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(True), nn.MaxPool2d(2),
                    nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(True), nn.MaxPool2d(2),
                    nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(True),
                    nn.AdaptiveAvgPool2d((1,1))
                )
                self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(256, nc))
            def forward(self, x):
                x = self.features(x)
                x = torch.flatten(x, 1)
                return self.classifier(x)
        return Simple(num_classes)

    def _try_autoload(self):
        candidates = [
            ("indian_bovine_breeds.pth","pytorch"),
            ("indian_bovine_model.pth","pytorch"),
            ("model.pth","pytorch"),
            ("indian_bovine_breeds.pkl","pickle"),
            ("model.pkl","pickle"),
            ("indian_bovine_breeds.joblib","joblib"),
            ("model.joblib","joblib")
        ]
        for path, kind in candidates:
            if os.path.exists(path):
                try:
                    self._load_from_path(path, kind)
                    print(f"Loaded model: {path}")
                    return
                except Exception as e:
                    print(f"Autoload failed for {path}: {e}")
        # if nothing loaded, stay in demo
        self.model = self._simple_cnn(self.num_classes).to(self.device).eval()
        self.model_type = "demo"

    def _load_from_path(self, path, kind="auto"):
        if kind == "auto":
            ext = os.path.splitext(path)[1].lower()
            kind = "pytorch" if ext == ".pth" else ("pickle" if ext == ".pkl" else "joblib")
        if kind == "pytorch":
            ckpt = torch.load(path, map_location=self.device)
            arch = None
            if isinstance(ckpt, dict):
                # discover metadata
                arch = ckpt.get("arch")
                nc = ckpt.get("num_classes", self.num_classes)
                state = ckpt.get("model_state_dict", ckpt.get("state_dict", None))
                if state is None and all(isinstance(k,str) for k in ckpt.keys()):
                    # maybe raw state dict
                    state = ckpt
                if state is None:
                    raise ValueError("No state_dict in checkpoint.")
                state = strip_module_prefix(state)
                model = self._build_arch(arch or "efficientnet_b0", nc)
                # adjust final layer if units mismatch
                if hasattr(model, "classifier") and isinstance(model.classifier, nn.Sequential):
                    last = model.classifier[-1]
                    if isinstance(last, nn.Linear) and last.out_features != nc:
                        in_f = last.in_features
                        model.classifier[-1] = nn.Linear(in_f, nc)
                elif hasattr(model, "fc") and isinstance(model.fc, nn.Linear) and model.fc.out_features != nc:
                    model.fc = nn.Linear(model.fc.in_features, nc)
                model.load_state_dict(state, strict=False)
                self.num_classes = nc
                self.model = model.to(self.device).eval()
                self.model_type = f"pytorch:{arch or 'tv_efficientnet_b0'}"
            else:
                # full serialized nn.Module
                self.model = ckpt.to(self.device).eval()
                self.model_type = "pytorch:serialized"
        elif kind == "pickle":
            with open(path, "rb") as f:
                obj = pickle.load(f)
            self._load_generic_object(obj)
        elif kind == "joblib":
            obj = joblib.load(path)
            self._load_generic_object(obj)
        else:
            raise ValueError(f"Unknown model kind: {kind}")

    def _load_generic_object(self, obj):
        if hasattr(obj, "eval") and hasattr(obj, "state_dict"):
            # likely a torch nn.Module
            self.model = obj.to(self.device).eval()
            self.model_type = "pytorch:pickle"
        elif hasattr(obj, "predict_proba"):
            # sklearn-like
            self.model = obj
            self.model_type = "sklearn"
        else:
            raise ValueError("Unsupported object type in .pkl/.joblib")

    def load_user_model(self, file_path: str):
        """Public method for UI to upload/load a model."""
        ext = os.path.splitext(file_path)[1].lower()
        kind = "pytorch" if ext == ".pth" else ("pickle" if ext == ".pkl" else ("joblib" if ext == ".joblib" else "auto"))
        self._load_from_path(file_path, kind=kind)
        return f"✅ Loaded model: {os.path.basename(file_path)} | Type: {self.model_type}"

    def preprocess(self, image: Image.Image):
        if image.mode != "RGB":
            image = image.convert("RGB")
        if self.model_type.startswith("pytorch") or self.model_type == "demo":
            x = self.preprocess(image).unsqueeze(0).to(self.device)
            return x
        else:
            arr = np.array(image.resize((224,224))).astype(np.float32)/255.0
            return arr.flatten().reshape(1,-1)

    def predict(self, image: Image.Image):
        if self.model is None:
            return {"Error":"Model not loaded"}, "Unknown"
        x = self.preprocess(image)
        if self.model_type.startswith("pytorch") or self.model_type == "demo":
            with torch.no_grad():
                if self.model_type == "demo":
                    # stable demo randomness based on image size hash
                    np.random.seed(hash(str(image.size)) % (2**32))
                    probs = np.random.dirichlet(np.ones(self.num_classes) * 3.0)
                else:
                    logits = self.model(x)
                    probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        elif self.model_type == "sklearn":
            probs = self.model.predict_proba(x)[0]
        else:
            np.random.seed(42)
            probs = np.random.dirichlet(np.ones(self.num_classes) * 2.0)
        top_idx = np.argsort(probs)[::-1][:3]
        results = {f"Top {i+1}: {BREEDS[idx]}": float(probs[idx]) for i, idx in enumerate(top_idx)}
        return results, BREEDS[top_idx[0]]

classifier = IndianBovineClassifier()

def classify_image(image: Image.Image):
    if image is None:
        return ("Please upload an image of cattle or buffalo",
                "Upload an image to see detailed breed information",
                "| Status | Awaiting image upload |")
    preds, top_breed = classifier.predict(image)
    if "Error" in preds:
        msg = preds["Error"]
        return (f"❌ {msg}","Error occurred during classification",f"| Status | Error: {msg} |")
    indicator = "🎲 DEMO - " if classifier.model_type=="demo" else f"🔥 {classifier.model_type} - "
    md = f"{indicator}**Classification Results:**\n\n"
    for k,v in preds.items():
        md += f"• **{k}**: {v:.2%}\n"
    if classifier.model_type=="demo":
        md += "\n⚠️ Demo mode: Upload a .pth/.pkl/.joblib model for real predictions."
    if top_breed in BREED_INFO:
        info = BREED_INFO[top_breed]
        desc = f"""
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
        table = f"""| Attribute | Value |
|-----------|-------|
| **Type** | {info['type']} |
| **Origin** | {info['origin']} |
| **Weight** | {info['weight']} |
| **Height** | {info['height']} |
| **Milk Yield** | {info['milk_yield']} |
| **Temperament** | {info['temperament']} |"""
    else:
        desc = "ℹ️ Detailed information not available for this breed."
        table = "| Status | Information not available |"
    return md, desc, table

def upload_and_load_model(file_obj):
    if file_obj is None:
        return "Please select a .pth, .pkl or .joblib file to load."
    try:
        status = classifier.load_user_model(file_obj.name)
        return status
    except Exception as e:
        return f"❌ Failed to load model: {e}"

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
.gradio-container { font-family: 'Inter', sans-serif !important; background: linear-gradient(135deg,#667eea 0%,#764ba2 100%); }
.main-header { text-align:center; background:linear-gradient(45deg,#FF6B6B,#4ECDC4,#45B7D1,#96CEB4); background-size:400% 400%;
 animation:grad 8s ease infinite; color:white; padding:1.6rem; border-radius:14px; margin-bottom:1.2rem; box-shadow:0 8px 24px rgba(0,0,0,.25); }
@keyframes grad { 0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%} }
.card { background:rgba(255,255,255,.96); backdrop-filter:blur(10px); border-radius:14px; padding:1rem; box-shadow:0 8px 24px rgba(0,0,0,.12); }
.footer { background:linear-gradient(135deg,#667eea 0%,#764ba2 100%); color:white; text-align:center; padding:1.2rem; border-radius:14px; }
"""

def create_interface():
    with gr.Blocks(css=CUSTOM_CSS, theme=gr.themes.Soft(), title="🐄 Indian Bovine Classifier") as app:
        gr.HTML(f"""
            <div class="main-header">
                <div style="font-size:2.2em;font-weight:700;">🐄 Indian Bovine Breeds Classifier 🐃</div>
                <div style="opacity:.95;">PyTorch runtime | {len(BREEDS)} classes | Device: {classifier.device}</div>
            </div>
        """)
        with gr.Row():
            with gr.Column(scale=1, elem_classes=["card"]):
                gr.Markdown("### 📦 Model loader")
                model_file = gr.File(label="Upload .pth / .pkl / .joblib", file_types=[".pth",".pkl",".joblib"])
                load_btn = gr.Button("Load model")
                load_status = gr.Markdown("Model status: DEMO (no trained weights loaded)")
                load_btn.click(upload_and_load_model, inputs=[model_file], outputs=[load_status])
            with gr.Column(scale=2, elem_classes=["card"]):
                gr.Markdown("### 📸 Upload image")
                image_input = gr.Image(type="pil", label="Cattle/Buffalo image", height=320)
                classify_btn = gr.Button("🔍 Classify")
        with gr.Row():
            with gr.Column(elem_classes=["card"]):
                prediction_output = gr.Markdown(value="🔄 Upload an image to see classification.")
            with gr.Column(elem_classes=["card"]):
                breed_info_output = gr.Markdown(value="ℹ️ Breed info will appear here.")
        with gr.Row():
            with gr.Column(elem_classes=["card"]):
                breed_stats_table = gr.Markdown(value="| Attribute | Value |\n|-----------|-------|\n| Status | Awaiting classification... |")
        gr.HTML(f"""<div class="footer">Model type: {classifier.model_type} • Framework: PyTorch {torch.__version__}</div>""")
        classify_btn.click(classify_image, inputs=[image_input], outputs=[prediction_output, breed_info_output, breed_stats_table])
        image_input.change(classify_image, inputs=[image_input], outputs=[prediction_output, breed_info_output, breed_stats_table])
    return app

if __name__ == "__main__":
    app = create_interface()
    app.launch(server_name="0.0.0.0", server_port=7860, share=True)

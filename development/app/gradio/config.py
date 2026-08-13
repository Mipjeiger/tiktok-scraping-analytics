import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = BASE_DIR / "models" / "ML_models"
LORA_DIR = BASE_DIR / "models" / "qwen-tiktok-fyp-lora"

print(f"BASE_DIR: {BASE_DIR}")
print(f"MODELS_DIR: {MODELS_DIR}")
print(f"LORA_DIR: {LORA_DIR}")

# Model configuration
ML_MODELS = {
    "random_forest": MODELS_DIR / "random_forest_model.joblib",
    "gradient_boosting": MODELS_DIR / "gradient_boosting_model.joblib",
    "decision_tree": MODELS_DIR / "decision_tree_model.joblib",
}

LORA_MODEL_PATH = LORA_DIR / "adapter_model.safetensors"
BASE_MODEL_NAME = "Qwen/Qwen2-0.5B-Instruct"

# Feature columns
ML_FEATURES = [
    'hour', 'day_of_week', 'is_weekend',
    'caption_length', 'word_count', 'hashtag_count', 
    'mention_count', 'question_count', 'exclamation_count',
    'video_height', 'video_width', 'video_duration',
    'mention_density', 'text_complexity'
]

# Color scheme (company branding)
COLORS = {
    "primary": "#1E3A8A",      # Dark blue
    "secondary": "#3B82F6",    # Bright blue
    "accent": "#8B5CF6",       # Purple
    "success": "#10B981",      # Green
    "warning": "#F59E0B",      # Amber
    "danger": "#EF4444",       # Red
    "dark": "#1F2937",         # Dark gray
    "light": "#F3F4F6",        # Light gray
    "white": "#FFFFFF",
}

# App metadata
APP_TITLE = "TikTok FYP Predictor Pro"
APP_DESCRIPTION = """
### 🚀 AI-Powered TikTok Viral Score Predictor

Analyze your TikTok content with ensemble ML models and get actionable FYP optimization recommendations.
"""

APP_THEME = {
    "primary_hue": "blue",
    "secondary_hue": "indigo",
    "neutral_hue": "slate",
    "font": "Inter, sans-serif",
}
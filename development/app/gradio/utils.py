import torch
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import joblib
import re
import logging
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from config import *

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables for caching
_model_cache = {}
_ml_models_cache = {}

def load_ml_models():
    """LLoad all ML models into cache."""
    global _ml_models_cache
    if _ml_models_cache:
        return _ml_models_cache

    models = {}
    for name, path in ML_MODELS.items():
        if path.exists():
            try:
                models[name] = joblib.load(path)
                logger.info(f"✅ Loaded ML model {name} from {path}")
            except Exception as e:
                logger.error(f"❌ Error loading ML model {name} from {path}: {e}")
                models[name] = None
        else:
            logger.warning(f"⚠️  ML model path does not exist: {path}")
            models[name] = None

    _ml_models_cache = models
    return models

def load_llm_model():
    """Load LLM model with caching"""
    if _model_cache.get('model') is not None and _model_cache.get('tokenizer') is not None:
        return _model_cache['model'], _model_cache['tokenizer']

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        torch_dtype=torch.float16,
        device_map=device
    )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token  # Ensure padding token is set

    # Set chat template
    tokenizer.chat_template = """
    {% for message in messages %}
        {% if message['role'] == 'system' %}
            <|im_start|>system
            {{ message['content'] }}<|im_end|>
        {% elif message['role'] == 'user' %}
            <|im_start|>user
            {{ message['content'] }}<|im_end|>
        {% elif message['role'] == 'assistant' %}
            <|im_start|>assistant
            {{ message['content'] }}<|im_end|>
        {% endif %}
    {% endfor %}
    """

    # Load LoRA adapter
    try:
        model = PeftModel.from_pretrained(base_model, str(LORA_DIR))
        logger.info(f"✅ Loaded LoRA model from {LORA_DIR}")
    except Exception as e:
        logger.error(f"❌ Error loading LoRA model from {LORA_DIR}: {e}")
        model = base_model  # Fallback to base model

    model.eval()  # Set model to evaluation mode

    # Mutate global dictionary cache to store model and tokenizer
    _model_cache['model'] = model
    _model_cache['tokenizer'] = tokenizer

    return model, tokenizer

def engineer_features(text_data):
    """Extract and engineer features from text data for ML models."""
    if isinstance(text_data, str):
        text_data = {'text': text_data}

    # Calculate basic text features
    caption_length = len(text_data.get('text', ''))
    word_count = len(text_data.get('text', '').split())

    # Count hashtags
    text = text_data.get('text', '')
    hashtag_count = len(re.findall(r'#\w+', text))
    mention_count = len(re.findall(r'@\w+', text))
    question_count = text.count('?')
    excamation_count = text.count('!')

    # Derived features
    hashtag_density = hashtag_count / (caption_length + 1)
    excalamation_ratio = excamation_count / (word_count + 1)
    question_ratio = question_count / (word_count + 1)
    mention_density = mention_count / (caption_length + 1)
    text_complexity = word_count / (caption_length + 1) 

    return {
        'caption_length': caption_length,
        'word_count': word_count,
        'hashtag_count': hashtag_count,
        'mention_count': mention_count,
        'question_count': question_count,
        'exclamation_count': excamation_count,
        'hashtag_density': hashtag_density,
        'exclamation_ratio': excalamation_ratio,
        'question_ratio': question_ratio,
        'mention_density': mention_density,
        'text_complexity': text_complexity
    }

def create_user_prompt(row):
    """Create user prompt for LLM"""
    return f"""
Analyze the following TikTok video for FYP optimization.

=== CONTENT ===
Text:
{row.get('text', '')}

Search Query:
{row.get('searchQuery', '')}

=== MUSIC ===
{row.get('musicMeta', '')}

=== VIDEO ===
Height: {row.get('video_height', 0)}
Width: {row.get('video_width', 0)}
Duration: {row.get('video_duration', 0)} seconds

=== PUBLISHING ===
Hour: {row.get('hour', 0)}
Day of Week: {row.get('day_of_week', 0)}
Day Name: {row.get('day_name', '')}
Weekend: {row.get('is_weekend', False)}

=== TEXT FEATURES ===
Caption Length: {row.get('caption_length', 0)}
Word Count: {row.get('word_count', 0)}
Hashtag Count: {row.get('hashtag_count', 0)}
Mention Count: {row.get('mention_count', 0)}
Question Count: {row.get('question_count', 0)}
Exclamation Count: {row.get('exclamation_count', 0)}

=== ML PREDICTED PERFORMANCE ===
Predicted Viral Score: {row.get('predicted_viral_score', 0.5):.3f}
Confidence Level: {row.get('prediction_confidence', 0.85):.2%}

Analyze and return:
1. Content Category:
2. Main Topic:
3. Hook Type:
4. Emotional Tone:
5. Content Intent:
6. Target Audience:
7. Call-to-Action:
8. Content Strengths:
9. Content Weaknesses:
10. Recommendations:
11. FYP Optimization Tips:
12. Best Posting Time:
13. Hashtag Strategy:
14. Performance Analysis:
"""

def predict_with_ml(text_data):
    """Predict viral score using ML models"""
    models = load_ml_models()
    valid_models = {k: v for k, v in models.items() if v is not None}

    if not valid_models:
        return {
            'viral_score': 0.5,
            'confidence': 0.0,
            'model-scores': {}
        }

    # Extract features
    features = engineer_features(text_data)

    # Create feature vector
    feature_vector = []
    for feat in ML_FEATURES:
        feature_vector.append(features.get(feat, 0))

    feature_array = np.array(feature_vector).reshape(1, -1)

    # Get predictions from each model
    predictions = {}
    for name, model in valid_models.items():
        try:
            pred = model.predict(feature_array)[0]
            predictions[name] = pred
        except:
            predictions[name] = 0.5  # Default to neutral if prediction fails

    # Calculate ensemble score
    if predictions:
        avg_score = sum(predictions.values()) / len(predictions)
        confidence = np.std(list(predictions.values())) # Using std deviation as a measure of confidence by numpy
    else:
        avg_score = 0.5
        confidence = 0.0

    return {
        'viral_score': avg_score,
        'confidence': confidence,
        'model-scores': predictions
    }

def predict_with_llm(text_data, ml_result):
    """Get LLM analysis for video"""
    model, tokenizer = load_llm_model()

    # Prepare system message
    system_message = """
    You are a Tiktok content intelligence assistant. Your task is to analyze Tiktok content and identify characteristics
    that may influence audience engagement and content performance. Return a concise and structured response.
    """

    # Create row with predictions
    row = text_data.copy()
    row['predicted_viral_score'] = ml_result['viral_score']
    row['prediction_confidence'] = ml_result['confidence']

    # Create user prompt
    user_prompt = create_user_prompt(row)

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_prompt}
    ]

    # Generate response
    input_text = tokenizer.apply_chat_template(messages, tokenize=False)
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=768,
            temperature=0.3,
            top_p=0.9,
            do_sample=True,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id
        )

    analysis = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract assistant response from the generated text
    if "<|im_start|>assistant" in analysis:
        analysis = analysis.split("<|im_start|>assistant")[1].strip()

    return analysis

def create_visualization(ml_result):
    """Create visualization for model predictions"""
    model_scores = ml_result.get('model_scores', {})

    if not model_scores:
        return None

    # Create bar chart
    fig = go.Figure(data=[
        go.Bar(
            x=list(model_scores.keys()),
            y=list(model_scores.values()),
            marker_color=['#3B82F6', '#8B5CF6', '#10B981'],
            text=[f'{v:.3f}' for v in model_scores.values()],
            textposition='auto',
        )
    ])

    fig.update_layout(
        title='Model Predictions Comparison',
        yaxis_title='Viral Score',
        yaxis_range=[0, 1],
        height=300,
        margin=dict(l=20, r=20, t=40, b=20),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#1F2937')
    )

    # Add ensemble average line
    avg_score = ml_result['viral_score']
    fig.add_hline(
        y=avg_score,
        line_dash="dash",
        line_color="#EF4444",
        annotation_text=f'Ensemble Avg: {avg_score:.3f}',
        annotation_position="bottom right"
    )
    
    return fig

def parse_analysis(analysis):
    """Parse analysis into structured format"""
    sections = {}
    current_section = None
    current_content = []

    for line in analysis.split('\n'):
        line = line.strip()
        if not line:
            continue

        # Check if line starts with a number and dot
        match = re.match(r'^(\d+)\.\s*(.+)$', line)
        if match:
            if current_section:
                sections[current_section] = ' '.join(current_content)
            current_section = match.group(2).strip()
            current_content = []
        else:
            if current_section:
                current_content.append(line)

    if current_section:
        sections[current_section] = ' '.join(current_content)

    return sections
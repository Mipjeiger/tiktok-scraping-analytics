"""
TikTok FYP Predictor - Production Gradio App
"""

import gradio as gr
import pandas as pd
import numpy as np
from datetime import datetime
import plotly.graph_objects as go
from pathlib import Path
import sys

# Add the parent directory to sys.path to import config
sys.path.append(str(Path(__file__).parent))

from utils import *
from config import *

# Load models on startup
logger.info("🚀 Loading TikTok FYP Predictor...")
ml_models = load_ml_models()
llm_model, tokenizer = load_llm_model()
logger.info("✅ Models loaded successfully.")

# Custom CSS for company branding
custom_css = """
<style>
    /* Company branding */
    .gradio-container {
        max-width: 1200px !important;
        margin: auto !important;
    }
    
    .main-header {
        background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    
    .main-header h1 {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    
    .main-header p {
        font-size: 1.1rem;
        opacity: 0.9;
        margin-top: 0.5rem;
    }
    
    .score-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        text-align: center;
        border-top: 4px solid #3B82F6;
        margin-bottom: 1rem;
    }
    
    .score-value {
        font-size: 3rem;
        font-weight: 700;
        color: #1E3A8A;
    }
    
    .score-label {
        font-size: 0.875rem;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    .confidence-bar {
        height: 8px;
        background: #E5E7EB;
        border-radius: 4px;
        overflow: hidden;
        margin-top: 0.5rem;
    }
    
    .confidence-fill {
        height: 100%;
        background: linear-gradient(90deg, #3B82F6, #8B5CF6);
        border-radius: 4px;
        transition: width 0.5s ease;
    }
    
    .analysis-section {
        background: #F8FAFC;
        border-radius: 8px;
        padding: 1.5rem;
        margin-top: 1rem;
        border-left: 4px solid #3B82F6;
    }
    
    .analysis-section h3 {
        color: #1E3A8A;
        font-size: 1rem;
        font-weight: 600;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }
    
    .analysis-section h3:first-child {
        margin-top: 0;
    }
    
    .analysis-section p {
        color: #1F2937;
        line-height: 1.6;
        margin: 0.5rem 0;
    }
    
    .feature-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 1rem;
        margin: 1rem 0;
    }
    
    .feature-item {
        background: white;
        padding: 0.75rem;
        border-radius: 8px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    
    .feature-value {
        font-size: 1.5rem;
        font-weight: 600;
        color: #1E3A8A;
    }
    
    .feature-label {
        font-size: 0.75rem;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 0.02em;
    }
    
    .btn-primary {
        background: #3B82F6 !important;
        color: white !important;
        border: none !important;
        padding: 0.75rem 2rem !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.2s !important;
    }
    
    .btn-primary:hover {
        background: #2563EB !important;
        transform: translateY(-2px);
        box-shadow: 0 4px 6px rgba(59, 130, 246, 0.3);
    }
    
    .status-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    
    .status-high {
        background: #D1FAE5;
        color: #065F46;
    }
    
    .status-medium {
        background: #FEF3C7;
        color: #92400E;
    }
    
    .status-low {
        background: #FEE2E2;
        color: #991B1B;
    }
</style>
"""

def create_score_card(viral_score, confidence):
    """Create HMTL score card"""
    status = "High" if viral_score > 0.7 else "Medium" if viral_score > 0.4 else "Low"
    status_text = "🚀 High Viral Potential" if status == "High" else "📈 Medium Potential" if status == "Medium" else "📊 Needs Optimization"
    status_class = f"status-{status}"
    confidence_percent = float(confidence) * 100

    html = f"""
    <div class="score-card">
        <div class="score-label">Predicted Viral Score</div>
        <div class="score-value">{viral_score:.3f}</div>
        <div style="margin-top: 0.5rem;">
            <span class="status-badge {status_class}">{status_text}</span>
        </div>
        <div style="margin-top: 1rem;">
            <div style="display: flex; justify-content: space-between; font-size: 0.75rem; color: #6B7280;">
                <span>Confidence</span>
                <span>{confidence_percent:.1f}%</span>
            </div>
            <div class="confidence-bar">
                <div class="confidence-fill" style="width: {confidence_percent}%;"></div>
            </div>
        </div>
    </div>
    """
    return html

def create_feature_grid(features):
    """Create feature grid HTML"""
    html = '<div class="feature-grid">'
    
    feature_display = {
        'caption_length': '📝 Length',
        'word_count': '📊 Words',
        'hashtag_count': '#️⃣ Hashtags',
        'mention_count': '@ Mentions',
        'question_count': '❓ Questions',
        'exclamation_count': '❗ Exclamations'
    }

    for key, label in feature_display.items():
        if key in features:
            value = features[key]
            html += f"""
            <div class="feature-item">
                <div class="feature-value">{value}</div>
                <div class="feature-label">{label}</div>
            </div>
            """

    html += '</div>'
    return html

def analyze_video(text, search_query, music_meta, video_height, video_width, video_duration, hour, day_name, is_weekend):
    """Main analysis function for Gradio"""

    try:
        # Prepare input data several
        text_data = {
            'text': text,
            'searchQuery': search_query,
            'musicMeta': music_meta,
            'video_height': int(video_height) if video_height else 1080,
            'video_width': int(video_width) if video_width else 1920,
            'video_duration': float(video_duration) if video_duration else 30.0,
            'hour': int(hour) if hour else 20,
            'day_name': day_name,
            'is_weekend': is_weekend
        }

        # Extract features
        features = engineer_features(text_data)
        text_data.update(features)  # Merge features into text_data

        # ML Prediction
        ml_result = predict_with_ml(text_data)

        # LLM Analysis
        analysis = predict_with_llm(text_data, ml_result)
        parsed_analysis = parse_analysis(analysis)

        # Create visualizations
        fig = create_visualization(ml_result)

        # Create score card
        score_card = create_score_card(ml_result['viral_score'], ml_result['confidence'])

        # Create feature grid
        feature_grid = create_feature_grid(features)

        # Format analysis for display
        analysis_html = '<div class="analysis-section">'
        for section, content in parsed_analysis.items():
            analysis_html += f'<h3>{section}</h3>'
            analysis_html += f'<p>{content}</p>'
        analysis_html += '</div>'

        # Model scores
        model_scores_html = '<div style="display: flex; gap: 1rem; margin: 1rem 0;">'
        for model, score in ml_result.get('model_scores', {}).items():
            model_name = model.replace('_', ' ').title()
            color = '#3B82F6' if 'random' in model else '#8B5CF6' if 'gradient' in model else '#10B981'
            model_scores_html += f"""
            <div style="flex: 1; background: white; padding: 1rem; border-radius: 8px; text-align: center; box-shadow: 0 1px 3px rgba(0,0,0,0.1);">
                <div style="font-size: 0.75rem; color: #6B7280; text-transform: uppercase;">{model_name}</div>
                <div style="font-size: 1.5rem; font-weight: 600; color: {color};">{score:.3f}</div>
            </div>
            """
        model_scores_html += '</div>'

        # Combine all outputs
        outputs = {
            'score_card': score_card,
            'feature_grid': feature_grid,
            'model_scores': model_scores_html,
            'analysis': analysis_html,
            'visualization': fig,
            'status': 'success'
        }

        return outputs

    except Exception as e:
        return {
            'score_card': f'<div class="score-card"><p style="color: red;">Error: {str(e)}</p></div>',
            'feature_grid': '',
            'model_scores': '',
            'analysis': f'<div class="analysis-section"><p style="color: red;">Error in analysis: {str(e)}</p></div>',
            'visualization': None,
            'status': 'error'
        }

# Create Gradio interface
def create_app():
    """Create the main Gradio app interface"""

    with gr.Blocks(
        title=APP_TITLE,
        theme=gr.themes.Soft(**APP_THEME),
        css=custom_css,
        fill_height=True
    ) as app:

        # Header
        gr.HTML("""
        <div class="main-header">
            <h1>🚀 TikTok FYP Predictor Pro</h1>
            <p>AI-powered viral score prediction and FYP optimization</p>
        </div>
        """)
        
        with gr.Row():
            with gr.Column(scale=2):
                # Input Section
                with gr.Group():
                    gr.Markdown("### 📝 Content Input")
                    
                    text_input = gr.Textbox(
                        label="Video Caption / Text",
                        placeholder="Enter your TikTok video caption here...",
                        lines=4,
                        max_lines=6
                    )
                    
                    with gr.Row():
                        search_query = gr.Textbox(
                            label="Search Query",
                            placeholder="e.g., beauty hacks",
                            scale=1
                        )
                        music_meta = gr.Textbox(
                            label="Music",
                            placeholder="e.g., {'musicName': 'Obsessed'}",
                            scale=1
                        )
                    
                    with gr.Row():
                        video_height = gr.Number(
                            label="Height",
                            value=1080,
                            precision=0,
                            scale=1
                        )
                        video_width = gr.Number(
                            label="Width",
                            value=1920,
                            precision=0,
                            scale=1
                        )
                        video_duration = gr.Number(
                            label="Duration (sec)",
                            value=30,
                            precision=0,
                            scale=1
                        )
                    
                    with gr.Row():
                        hour = gr.Slider(
                            label="Hour of Day",
                            minimum=0,
                            maximum=23,
                            value=20,
                            step=1
                        )
                        day_name = gr.Dropdown(
                            label="Day of Week",
                            choices=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
                            value="Saturday"
                        )
                        is_weekend = gr.Checkbox(
                            label="Weekend",
                            value=True
                        )
                
                # Analyze Button
                with gr.Row():
                    analyze_btn = gr.Button(
                        "🚀 Analyze Video",
                        variant="primary",
                        size="lg",
                        elem_classes="btn-primary"
                    )
            
            with gr.Column(scale=1):
                # Score Card
                gr.Markdown("### 📊 Prediction Results")
                score_card_output = gr.HTML(
                    value='<div class="score-card"><p style="color: #6B7280;">Enter video details and click "Analyze Video"</p></div>'
                )
        
        # Feature Grid
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 📋 Content Features")
                feature_grid_output = gr.HTML()
        
        # Model Scores
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 🎯 Model Predictions")
                model_scores_output = gr.HTML()
        
        # Visualization
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 📈 Prediction Visualization")
                visualization_output = gr.Plot()
        
        # Analysis Output
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 💡 FYP Analysis & Recommendations")
                analysis_output = gr.HTML()
        
        # Output state
        status_output = gr.State(value='idle')
        
        # Connect button to function
        analyze_btn.click(
            fn=analyze_video,
            inputs=[
                text_input,
                search_query,
                music_meta,
                video_height,
                video_width,
                video_duration,
                hour,
                day_name,
                is_weekend
            ],
            outputs=[
                score_card_output,
                feature_grid_output,
                model_scores_output,
                analysis_output,
                visualization_output,
                status_output
            ]
        )
        
        # Footer
        gr.HTML("""
        <div style="text-align: center; margin-top: 3rem; padding: 1rem; border-top: 1px solid #E5E7EB; color: #6B7280; font-size: 0.875rem;">
            <p>Powered by Ensemble ML + Fine-tuned Qwen-0.5B | For Internal Use Only</p>
        </div>
        """)
    
    return app

# Launch the Gradio app
if __name__ == "__main__":
    app = create_app()
    app.queue()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        debug=False
    )
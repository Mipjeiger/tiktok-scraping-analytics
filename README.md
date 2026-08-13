# 📊 Tiktok analytics 

Tiktok analytics goals
* Goal: Implement machine learning engineering method on analytics for video in tiktok
* Development: Build a TikTok Content Intelligence LLM that understands a video's caption/content and converts it into structured features that can later be used by an ML model to predict viral potential.
* Dataset ID account, URL web video,
* Dataset filtered: Text
* Save to JSON:
    * Full data list filtered combined all variance on text
    * Fragrance data list
* Framework on Steps:
    STEP 1
    Fine-tune Gemma
        ↓
    STEP 2
    Use Gemma to generate content features
            ↓
    STEP 3
    Combine Gemma features + TikTok metadata
            ↓
    STEP 4
    Train XGBoost/CatBoost
            ↓
    STEP 5
    Evaluate viral prediction
* Build Gradio for production experience -> Enchanched UI Apps
* Deploy Gradio to HuggingFace
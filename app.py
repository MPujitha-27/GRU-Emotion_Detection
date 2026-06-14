import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pickle

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

import plotly.express as px
import plotly.graph_objects as go

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Emotion Detection using GRU",
    page_icon="😊",
    layout="wide"
)

# ==========================================
# LOAD FILES
# ==========================================

@st.cache_resource
def load_artifacts():

    model = load_model("models/gru_model.keras")

    tokenizer = joblib.load(
        "models/tokenizer.pkl"
    )

    label_encoder = joblib.load(
        "models/label_encoder.pkl"
    )

    metrics = joblib.load(
        "models/metrics.pkl"
    )

    with open(
        "models/history.pkl",
        "rb"
    ) as f:

        history = pickle.load(f)

    return (
        model,
        tokenizer,
        label_encoder,
        metrics,
        history
    )

(
    model,
    tokenizer,
    label_encoder,
    metrics,
    history
) = load_artifacts()

# ==========================================
# CSS
# ==========================================

st.markdown("""
<style>

.main {
    padding-top: 1rem;
}

.metric-card {
    background-color:#262730;
    padding:15px;
    border-radius:15px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================

page = st.sidebar.radio(
    "📌 Navigation",
    [
        "🏠 Dashboard",
        "😊 Emotion Predictor",
        "📈 Model Performance",
        "ℹ️ About Project"
    ]
)

# ==========================================
# DASHBOARD
# ==========================================

if page == "🏠 Dashboard":

    st.title(
        "😊 Emotion Detection using GRU"
    )

    st.markdown(
        "### Deep Learning NLP Project"
    )

    c1,c2,c3,c4 = st.columns(4)

    c1.metric(
        "🎯 Accuracy",
        f"{metrics['Accuracy']:.2%}"
    )

    c2.metric(
        "📈 Precision",
        f"{metrics['Precision']:.2%}"
    )

    c3.metric(
        "📊 Recall",
        f"{metrics['Recall']:.2%}"
    )

    c4.metric(
        "🚀 F1 Score",
        f"{metrics['F1']:.2%}"
    )

    st.divider()

    st.subheader(
        "🧠 Model Architecture"
    )

    st.info("""
    Input Text
        ↓
    Tokenizer
        ↓
    Embedding
        ↓
    Bi-GRU Layers
        ↓
    Dense Layers
        ↓
    Emotion Prediction
    """)

# ==========================================
# PREDICTION PAGE
# ==========================================

elif page == "😊 Emotion Predictor":

    st.title(
        "😊 Emotion Prediction"
    )

    text = st.text_area(
        "Enter your text",
        height=150
    )

    emotion_emojis = {
        "joy":"😄",
        "sadness":"😢",
        "anger":"😠",
        "fear":"😨",
        "love":"❤️",
        "surprise":"😲"
    }

    if st.button(
        "🔮 Analyze Emotion"
    ):

        sequence = tokenizer.texts_to_sequences(
            [text]
        )

        padded = pad_sequences(
            sequence,
            maxlen=150,
            padding="post"
        )

        probs = model.predict(
            padded,
            verbose=0
        )

        pred_idx = np.argmax(
            probs
        )

        emotion = (
            label_encoder
            .inverse_transform(
                [pred_idx]
            )[0]
        )

        confidence = (
            probs[0][pred_idx]
            * 100
        )

        if emotion in [
            "joy",
            "love",
            "surprise"
        ]:
            st.balloons()

        if emotion == "sadness":
            st.snow()

        st.success(
            f"{emotion_emojis.get(emotion,'😊')} Emotion: {emotion.upper()}"
        )

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

        prob_df = pd.DataFrame({
            "Emotion":
            label_encoder.classes_,
            "Probability":
            probs[0]
        })

        fig = px.bar(
            prob_df,
            x="Emotion",
            y="Probability",
            title="🎯 Confidence Scores"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        if emotion == "joy":

            st.info(
                "✨ Positive and happy emotion detected."
            )

        elif emotion == "sadness":

            st.info(
                "💙 Sad emotional state detected."
            )

        elif emotion == "fear":

            st.warning(
                "⚠️ Fear or anxiety detected."
            )

        elif emotion == "anger":

            st.error(
                "🔥 Anger detected."
            )

        elif emotion == "love":

            st.info(
                "❤️ Affection and care detected."
            )

        elif emotion == "surprise":

            st.info(
                "😲 Surprise emotion detected."
            )

# ==========================================
# PERFORMANCE PAGE
# ==========================================

elif page == "📈 Model Performance":

    st.title(
        "📈 Model Performance"
    )

    col1,col2,col3,col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{metrics['Accuracy']:.2%}"
    )

    col2.metric(
        "Precision",
        f"{metrics['Precision']:.2%}"
    )

    col3.metric(
        "Recall",
        f"{metrics['Recall']:.2%}"
    )

    col4.metric(
        "F1 Score",
        f"{metrics['F1']:.2%}"
    )

    if "accuracy" in history:

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                y=history["accuracy"],
                name="Train Accuracy"
            )
        )

        fig.add_trace(
            go.Scatter(
                y=history["val_accuracy"],
                name="Validation Accuracy"
            )
        )

        fig.update_layout(
            title="📈 Accuracy Curve"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    if "loss" in history:

        fig2 = go.Figure()

        fig2.add_trace(
            go.Scatter(
                y=history["loss"],
                name="Train Loss"
            )
        )

        fig2.add_trace(
            go.Scatter(
                y=history["val_loss"],
                name="Validation Loss"
            )
        )

        fig2.update_layout(
            title="📉 Loss Curve"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

# ==========================================
# ABOUT
# ==========================================

elif page == "ℹ️ About Project":

    st.title(
        "ℹ️ About Project"
    )

    st.markdown("""
### 🎯 Problem Statement

Detect human emotions from text using Deep Learning.

### 🧠 Architecture

- Embedding Layer
- Bidirectional GRU
- Dense Layers
- Softmax Output

### 📊 Emotions

- Joy 😄
- Sadness 😢
- Anger 😠
- Fear 😨
- Love ❤️
- Surprise 😲

### 🚀 Tech Stack

- Python
- TensorFlow
- GRU
- Streamlit
- Plotly

### 🎓 Use Cases

- Mental Health Monitoring
- Customer Feedback Analysis
- Chatbots
- Social Media Analytics
""")
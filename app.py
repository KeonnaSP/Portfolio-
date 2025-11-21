"""
empathiq streamlit ui
interactive interface for empathy & inclusion language analysis
"""

import streamlit as st
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="empathiq - empathy & inclusion language analyzer",
    page_icon="💬",
    layout="wide"
)

@st.cache_resource
def load_models():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    tokenizer = DistilBertTokenizer.from_pretrained('empathiq_tokenizer')
    
    emotion_checkpoint = torch.load('emotion_model_final.pt', map_location=device)
    emotion_model = DistilBertForSequenceClassification.from_pretrained(
        'distilbert-base-uncased',
        num_labels=emotion_checkpoint['config']['num_labels']
    )
    emotion_model.load_state_dict(emotion_checkpoint['model_state_dict'])
    emotion_model.to(device)
    emotion_model.eval()
    
    toxicity_checkpoint = torch.load('toxicity_model_final.pt', map_location=device)
    toxicity_model = DistilBertForSequenceClassification.from_pretrained(
        'distilbert-base-uncased',
        num_labels=2
    )
    toxicity_model.load_state_dict(toxicity_checkpoint['model_state_dict'])
    toxicity_model.to(device)
    toxicity_model.eval()
    
    return emotion_model, toxicity_model, tokenizer, device

emotion_labels = [
    'admiration', 'amusement', 'anger', 'annoyance', 'approval', 'caring',
    'confusion', 'curiosity', 'desire', 'disappointment', 'disapproval',
    'disgust', 'embarrassment', 'excitement', 'fear', 'gratitude', 'grief',
    'joy', 'love', 'nervousness', 'optimism', 'pride', 'realization',
    'relief', 'remorse', 'sadness', 'surprise', 'neutral'
]

empathy_emotions = ['caring', 'approval', 'gratitude', 'optimism', 'love']

def analyze_text(text, emotion_model, toxicity_model, tokenizer, device, max_length=64):
    encoding = tokenizer(
        text,
        max_length=max_length,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    ).to(device)
    
    with torch.no_grad():
        emotion_outputs = emotion_model(**encoding)
        emotion_probs = torch.sigmoid(emotion_outputs.logits).cpu().numpy()[0]
    
    empathy_indices = [i for i, label in enumerate(emotion_labels) if label in empathy_emotions]
    empathy_score = emotion_probs[empathy_indices].mean() if empathy_indices else 0.5
    
    with torch.no_grad():
        toxicity_outputs = toxicity_model(**encoding)
        toxicity_prob = torch.softmax(toxicity_outputs.logits, dim=1)[0, 1].cpu().item()
    
    inclusion_index = 0.6 * (1 - toxicity_prob) + 0.4 * empathy_score
    
    top_emotions_idx = np.argsort(emotion_probs)[-5:][::-1]
    top_emotions = [(emotion_labels[i], emotion_probs[i]) for i in top_emotions_idx]
    
    return {
        'empathy_score': empathy_score,
        'toxicity_score': toxicity_prob,
        'inclusion_index': inclusion_index,
        'top_emotions': top_emotions,
        'all_emotions': list(zip(emotion_labels, emotion_probs))
    }

def generate_suggestions(empathy_score, toxicity_score, inclusion_index):
    suggestions = []
    
    if toxicity_score > 0.7:
        suggestions.append({
            'issue': 'high toxicity detected',
            'guidance': 'remove aggressive, disrespectful, or hateful language',
            'reference': 'apa style - bias-free language guidelines',
            'link': 'https://www.apa.org/style/bias-free-language'
        })
    
    if empathy_score < 0.3:
        suggestions.append({
            'issue': 'low empathy tone',
            'guidance': 'consider adding compassionate or supportive phrasing',
            'reference': 'microsoft inclusive design principles',
            'link': 'https://www.microsoft.com/design/inclusive/'
        })
    
    if inclusion_index < 0.4:
        suggestions.append({
            'issue': 'overall low inclusion score',
            'guidance': 'rewrite with clearer, more respectful language',
            'reference': 'apa bias-free language',
            'link': 'https://www.apa.org/style/bias-free-language'
        })
    
    return suggestions

st.title("empathiq: empathy & inclusion language analyzer")
st.markdown("analyze text for emotional tone and inclusivity. get suggestions for clearer, more empathetic communication.")

with st.sidebar:
    st.header("about empathiq")
    st.markdown("""
    empathiq helps you write more inclusive and empathetic content by:
    - detecting emotional tone (28 emotions)
    - identifying potentially toxic language
    - providing an overall inclusion score
    - suggesting improvements
    
    **models:**
    - emotion detection: distilbert on goemotions
    - toxicity detection: distilbert on jigsaw dataset
    
    **references:**
    - [goemotions dataset](https://github.com/google-research/google-research/tree/master/goemotions)
    - [jigsaw dataset](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification)
    - [apa bias-free language](https://www.apa.org/style/bias-free-language)
    - [microsoft inclusive design](https://www.microsoft.com/design/inclusive/)
    """)
    
    st.header("limitations")
    st.markdown("""
    - trained on online comments (may not generalize to all text)
    - limited sarcasm detection
    - reflects english-speaking, western perspectives
    - models are assistive tools, not decision-makers
    """)

try:
    emotion_model, toxicity_model, tokenizer, device = load_models()
    models_loaded = True
except Exception as e:
    st.error(f"error loading models: {str(e)}")
    st.info("make sure emotion_model_final.pt, toxicity_model_final.pt, and empathiq_tokenizer/ are in the same directory")
    models_loaded = False

if models_loaded:
    text_input = st.text_area(
        "enter text to analyze:",
        height=150,
        placeholder="type or paste your text here..."
    )
    
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        analyze_button = st.button("analyze text", type="primary", use_container_width=True)
    
    with col2:
        clear_button = st.button("clear", use_container_width=True)
    
    if clear_button:
        st.rerun()
    
    if analyze_button and text_input.strip():
        with st.spinner("analyzing..."):
            results = analyze_text(text_input, emotion_model, toxicity_model, tokenizer, device)
        
        st.subheader("analysis results")
        
        metric_col1, metric_col2, metric_col3 = st.columns(3)
        
        with metric_col1:
            empathy_color = "green" if results['empathy_score'] >= 0.5 else "orange" if results['empathy_score'] >= 0.3 else "red"
            st.metric("empathy score", f"{results['empathy_score']:.3f}")
            st.markdown(f"<div style='color: {empathy_color};'>{'high empathy' if results['empathy_score'] >= 0.5 else 'moderate' if results['empathy_score'] >= 0.3 else 'low empathy'}</div>", unsafe_allow_html=True)
        
        with metric_col2:
            toxicity_color = "red" if results['toxicity_score'] >= 0.7 else "orange" if results['toxicity_score'] >= 0.5 else "green"
            st.metric("toxicity score", f"{results['toxicity_score']:.3f}")
            st.markdown(f"<div style='color: {toxicity_color};'>{'high toxicity' if results['toxicity_score'] >= 0.7 else 'moderate' if results['toxicity_score'] >= 0.5 else 'low toxicity'}</div>", unsafe_allow_html=True)
        
        with metric_col3:
            inclusion_color = "green" if results['inclusion_index'] >= 0.7 else "orange" if results['inclusion_index'] >= 0.5 else "red"
            st.metric("inclusion index", f"{results['inclusion_index']:.3f}")
            st.markdown(f"<div style='color: {inclusion_color};'>{'high inclusion' if results['inclusion_index'] >= 0.7 else 'moderate' if results['inclusion_index'] >= 0.5 else 'low inclusion'}</div>", unsafe_allow_html=True)
        
        st.divider()
        
        viz_col1, viz_col2 = st.columns(2)
        
        with viz_col1:
            st.subheader("top 5 emotions detected")
            emotion_names = [e[0] for e in results['top_emotions']]
            emotion_scores = [e[1] for e in results['top_emotions']]
            
            fig = go.Figure(go.Bar(
                x=emotion_scores,
                y=emotion_names,
                orientation='h',
                marker=dict(
                    color=emotion_scores,
                    colorscale='Viridis',
                    showscale=False
                )
            ))
            fig.update_layout(
                xaxis_title="probability",
                yaxis_title="emotion",
                height=300,
                margin=dict(l=0, r=0, t=0, b=0)
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with viz_col2:
            st.subheader("score breakdown")
            
            fig = go.Figure()
            
            categories = ['empathy', 'non-toxicity', 'inclusion']
            values = [
                results['empathy_score'],
                1 - results['toxicity_score'],
                results['inclusion_index']
            ]
            
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=categories,
                fill='toself',
                name='scores'
            ))
            
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1]
                    )
                ),
                showlegend=False,
                height=300,
                margin=dict(l=0, r=0, t=0, b=0)
            )
            st.plotly_chart(fig, use_container_width=True)
        
        st.divider()
        
        suggestions = generate_suggestions(
            results['empathy_score'],
            results['toxicity_score'],
            results['inclusion_index']
        )
        
        if suggestions:
            st.subheader("suggestions for improvement")
            for i, suggestion in enumerate(suggestions, 1):
                with st.expander(f"{i}. {suggestion['issue']}", expanded=True):
                    st.markdown(f"**guidance:** {suggestion['guidance']}")
                    st.markdown(f"**reference:** [{suggestion['reference']}]({suggestion['link']})")
        else:
            st.success("great job! your text shows good empathy and inclusion.")
        
        st.divider()
        
        with st.expander("view all emotion scores"):
            emotion_df = pd.DataFrame(results['all_emotions'], columns=['emotion', 'score'])
            emotion_df = emotion_df.sort_values('score', ascending=False)
            emotion_df['score'] = emotion_df['score'].apply(lambda x: f"{x:.4f}")
            st.dataframe(emotion_df, use_container_width=True, hide_index=True)
    
    elif analyze_button:
        st.warning("please enter some text to analyze")
    
    st.divider()
    
    st.subheader("example texts")
    
    examples = {
        "positive empathetic": "thank you so much for your help. i really appreciate your kindness and understanding during this difficult time.",
        "neutral informative": "the meeting is scheduled for 3pm tomorrow in conference room b. please bring your reports.",
        "potentially problematic": "this is completely stupid and whoever thought of this idea is an idiot.",
        "biased language": "why would you assume the nurses were all women?",
        "highly toxic": "all people from that country are lazy and should be kicked out."
    }
    
    example_cols = st.columns(len(examples))
    
    for idx, (name, text) in enumerate(examples.items()):
        with example_cols[idx]:
            if st.button(name, use_container_width=True):
                st.session_state['example_text'] = text
                st.rerun()
    
    if 'example_text' in st.session_state:
        st.text_area("selected example:", value=st.session_state['example_text'], height=100, disabled=True)
        if st.button("analyze this example"):
            text_input = st.session_state['example_text']
            del st.session_state['example_text']
            st.rerun()

st.markdown("---")
st.markdown("empathiq v1.0 | built with distilbert, goemotions, and jigsaw datasets")
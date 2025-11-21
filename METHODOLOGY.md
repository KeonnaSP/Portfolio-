# EmpathIQ Methodology

## System Architecture

EmpathIQ consists of two parallel classification models that feed into a composite scoring system:

Input Text
    ↓
    ├─→ Emotion Model (Multi-label) → Empathy Score
    └─→ Toxicity Model (Binary) → Toxicity Score
            ↓
    Composite Scoring Algorithm
            ↓
    Empathy & Inclusion Index


## 1. Emotion Detection Model

### Model: DistilBERT Multi-Label Classifier

**Architecture:**
- Base: `distilbert-base-uncased`
- Task: Multi-label classification (28 classes)
- Output: Sigmoid activation per emotion

**Training:**
- Dataset: GoEmotions (211,225 comments)
- Train/Val split: 85/15
- Batch size: 16
- Learning rate: 2e-5
- Epochs: 2
- Optimization: AdamW with linear warmup
- Mixed precision: Yes (FP16)

**Emotions Detected:**
admiration, amusement, anger, annoyance, approval, caring, confusion, curiosity, desire, disappointment, disapproval, disgust, embarrassment, excitement, fear, gratitude, grief, joy, love, nervousness, optimism, pride, realization, relief, remorse, sadness, surprise, neutral

**Empathy Score Calculation:**
empathy_emotions = ['caring', 'approval', 'gratitude', 'optimism', 'love']
empathy_score = mean(emotion_probs[empathy_emotions])

## 2. Toxicity Detection Model

### Model: DistilBERT Binary Classifier

**Architecture:**
- Base: `distilbert-base-uncased`
- Task: Binary classification (toxic/non-toxic)
- Output: Softmax activation

**Training:**
- Dataset: Jigsaw (1.8M comments)
- Toxicity threshold: 0.5
- Train/Val split: 85/15
- Batch size: 16
- Learning rate: 2e-5
- Epochs: 2
- Optimization: AdamW with linear warmup

**Subgroup Analysis:**
Evaluated on 20 identity subgroups including gender, sexual orientation, religion, race, and disability status.

## 3. Composite Scoring

### Empathy & Inclusion Index

**Formula:**
```
Inclusion Index = 0.6 × (1 - toxicity_score) + 0.4 × empathy_score
```

**Rationale:**
- 60% weight on non-toxicity (primary concern for inclusion)
- 40% weight on empathy (positive sentiment reinforcement)

**Interpretation:**
- **≥ 0.7**: High inclusion (green flag)
- **0.5-0.7**: Moderate inclusion (yellow flag)
- **< 0.5**: Low inclusion (red flag, rewrite recommended)

## 4. Rewrite Suggestion System

### Rule-Based Triggers:

1. **High Toxicity** (score > 0.7):
   - Issue: "High toxicity detected"
   - Guidance: "Remove aggressive, disrespectful, or hateful language"
   - Reference: APA Bias-Free Language

2. **Low Empathy** (score < 0.3):
   - Issue: "Low empathy tone"
   - Guidance: "Add compassionate or supportive phrasing"
   - Reference: Microsoft Inclusive Design

3. **Low Inclusion** (index < 0.4):
   - Issue: "Overall low inclusion score"
   - Guidance: "Rewrite with clearer, more respectful language"

## 5. Evaluation Methodology

### Emotion Model Evaluation:
- **Per-label F1**: Computed for each of 28 emotions
- **Micro F1**: 0.962 (overall token-level performance)
- **Macro F1**: 0.248 (unweighted average across emotions)

### Toxicity Model Evaluation:
- **AUC-ROC**: 0.940
- **Accuracy**: 0.951
- **F1 Score**: 0.638 (balanced metric for imbalanced data)
- **Confusion Matrix**: Shows 249,082 true negatives, 21,650 positives

### Fairness Evaluation:
- **Subgroup AUC**: Computed separately for each identity group
- **Fairness Gap**: Max AUC - Min AUC = 0.281
- **Mean Subgroup AUC**: 0.850

## 6. Reproducibility

**Random Seeds:**
- Global seed: 42
- Applied to: NumPy, PyTorch, train/test splits

**Hardware:**
- Training: Google Colab (T4 GPU)
- Memory: ~1.7GB GPU allocation
- Training time: ~6 hours total

**Key Hyperparameters:**
SEED = 42
MAX_LENGTH = 64
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
EPOCHS = 2
TOXICITY_THRESHOLD = 0.5
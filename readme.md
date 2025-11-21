markdown# EmpathIQ - Empathy & Inclusion Language Model

**One-sentence mission:** EmpathIQ analyzes text for emotional tone and inclusivity, providing real-time feedback and suggestions for clearer, more empathetic communication.

## Quick Start

### Installation
pip install -r requirements.txt

### Run Demo
streamlit run app.py

### Basic Usage
from empathiq import analyze_text, load_modelsLoad models
emotion_model, toxicity_model, tokenizer, device = load_models()Analyze text
text = "Thank you for your help!"
results = analyze_text(text, emotion_model, toxicity_model, tokenizer, device)print(f"Empathy Score: {results['empathy_score']:.3f}")
print(f"Toxicity Score: {results['toxicity_score']:.3f}")
print(f"Inclusion Index: {results['inclusion_index']:.3f}")

## Model Architecture

- **Emotion Detection**: DistilBERT fine-tuned on GoEmotions (28 emotions)
- **Toxicity Detection**: DistilBERT fine-tuned on Jigsaw dataset (binary classification)
- **Composite Score**: Empathy & Inclusion Index = 0.6 × (1 - toxicity) + 0.4 × empathy

## Performance Metrics

| Metric   | Emotion Model | Toxicity Model |
|----------|---------------|----------------|
| Micro F1 | 0.962         | -              |
| Macro F1 | 0.248         | -              |
| AUC      | -             | 0.940          |
| Accuracy | -             | 0.951          |
| F1 Score | -             | 0.638          |

**Subgroup Fairness:**
- Mean Subgroup AUC: 0.850
- Fairness Gap: 0.281

## Datasets

- **GoEmotions**: 211,225 Reddit comments with 27 emotions + neutral
  - [Dataset]( https://huggingface.co/datasets/mrm8488/goemotions)
  - License: Apache 2.0

- **Jigsaw Unintended Bias**: 1.8M comments with toxicity labels
  - [Dataset](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification)
  - License: CC0 Public Domain

## Limitations

**Important Considerations:**
- Trained on online comments; may not generalize to all text types
- Limited sarcasm and irony detection
- Reflects primarily English-speaking, Western perspectives
- Some identity groups have limited training examples
- Should be used as assistive tool, not automated decision-maker

## Citations
```bibtex@inproceedings{demszky2020goemotions,
title={GoEmotions: A Dataset of Fine-Grained Emotions},
author={Demszky, Dorottya and Movshovitz-Attias, Dana and Ko, Jeongwoo and Cowen, Alan and Nemade, Gaurav and Ravi, Sujith},
booktitle={ACL},
year={2020}
}

## References

- [APA Bias-Free Language Guidelines](https://www.apa.org/style/bias-free-language)
- [Microsoft Inclusive Design Principles](https://www.microsoft.com/design/inclusive/)
- [DistilBERT Paper](https://arxiv.org/abs/1910.01108)

## License

MIT License

## Contact

For questions or issues, please open a GitHub issue.
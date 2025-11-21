# References and Citations

## Primary Datasets

### GoEmotions
@inproceedings{demszky2020goemotions,
  title={GoEmotions: A Dataset of Fine-Grained Emotions},
  author={Demszky, Dorottya and Movshovitz-Attias, Dana and Ko, Jeongwoo and Cowen, Alan and Nemade, Gaurav and Ravi, Sujith},
  booktitle={Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics},
  year={2020},
  pages={4040--4054}
}
- **Link:** https://huggingface.co/datasets/mrm8488/goemotions
- **Paper:** https://arxiv.org/abs/2005.00547
- **License:** Apache 2.0
- **Description:** 58,000 Reddit comments labeled with 27 emotion categories + neutral

### Jigsaw Unintended Bias in Toxicity Classification
@misc{jigsaw2019,
  title={Jigsaw Unintended Bias in Toxicity Classification},
  author={Jigsaw and Google},
  year={2019},
  howpublished={\url{https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification}}
}
- **Link:** https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification
- **Data:** https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification/data
- **License:** CC0 1.0 Public Domain
- **Description:** 1.8M comments from Civil Comments platform with toxicity and identity annotations


## Model Architecture

### DistilBERT
@article{sanh2019distilbert,
  title={DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter},
  author={Sanh, Victor and Debut, Lysandre and Chaumond, Julien and Wolf, Thomas},
  journal={arXiv preprint arXiv:1910.01108},
  year={2019}
}
- **Paper:** https://arxiv.org/abs/1910.01108
- **HuggingFace:** https://huggingface.co/distilbert-base-uncased
- **Description:** 40% smaller, 60% faster than BERT with 97% of performance


## Guidelines and Frameworks

### APA Bias-Free Language Guidelines
- **Link:** https://www.apa.org/style/bias-free-language
- **Citation:** American Psychological Association. (2020). *Publication Manual of the American Psychological Association* (7th ed.).
- **Relevance:** Informs inclusive language suggestions

### Microsoft Inclusive Design Principles
- **Link:** https://www.microsoft.com/design/inclusive/
- **Citation:** Microsoft Design. (2020). *Inclusive Design Toolkit*.
- **Relevance:** Framework for empathy in communication design


## Supporting Literature

### Emotion Detection
- Ekman, P. (1992). An argument for basic emotions. *Cognition & Emotion*, 6(3-4), 169-200.
- Cowen, A. S., & Keltner, D. (2017). Self-report captures 27 distinct categories of emotion. *PNAS*, 114(38), E7900-E7909.

### Toxicity and Bias
- Davidson, T., et al. (2017). Automated hate speech detection and the problem of offensive language. *ICWSM*.
- Borkan, D., et al. (2019). Nuanced metrics for measuring unintended bias with real data for text classification. *WWW*.

### Fairness in NLP
- Blodgett, S. L., et al. (2020). Language (technology) is power: A critical survey of "bias" in NLP. *ACL*.


## Software Dependencies
torch>=2.0.0             # PyTorch deep learning framework
transformers>=4.30.0     # Hugging Face transformers library
pandas>=2.0.0            # Data manipulation
numpy>=1.24.0            # Numerical computing
scikit-learn>=1.3.0      # Machine learning metrics
matplotlib>=3.7.0        # Plotting
seaborn>=0.12.0          # Statistical visualization
plotly>=5.14.0           # Interactive visualizations
streamlit>=1.28.0        # Web application framework
tqdm>=4.65.0             # Progress bars


## Verification Bundle

All claims in this project can be verified through:

1. **Dataset Papers:** Linked above with arXiv/DOI
2. **Evaluation Notebook:** `evaluation.ipynb` with exact metrics computation
3. **Confusion Matrices:** `toxicity_confusion_matrix.png`
4. **Subgroup Metrics:** `subgroup_fairness_metrics.csv`
5. **Emotion Metrics:** `emotion_metrics.csv`
6. **Comprehensive Report:** `evaluation_report.md`


## Acknowledgments

This project builds upon:
- Google Research (GoEmotions dataset)
- Jigsaw/Conversation AI (toxicity dataset)
- Hugging Face team (transformers library)
- APA and Microsoft (inclusive language guidelines)
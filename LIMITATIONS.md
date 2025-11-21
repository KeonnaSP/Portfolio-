# Known Limitations

## 1. Domain Shift

**Issue:** Models trained on online comments (Reddit, news comments) may not generalize well to other text types.

**Impact:**
- Formal business writing may be misclassified
- Academic or technical text shows different emotion patterns
- Creative writing (fiction, poetry) has different norms

**Mitigation:** Use with caution outside comment-style text; validate on your specific domain.


## 2. Sarcasm and Irony Detection

**Issue:** Models struggle with sarcastic, ironic, or figurative language.

**Example:**
- Text: "Oh great, another brilliant idea"
- Misclassification: May detect "admiration" or "excitement" when user means the opposite

**Mitigation:** Human review recommended for texts with suspected sarcasm.


## 3. Cultural and Linguistic Context

**Issue:** Training data reflects primarily English-speaking, Western cultural perspectives.

**Impact:**
- Cultural communication styles vary (direct vs. indirect)
- What's considered "empathetic" differs across cultures
- Non-Western identity groups underrepresented

**Mitigation:** Be aware of cultural context; models should not be used as universal standards.


## 4. Class Imbalance

**Issue:** Some emotions and identity subgroups have limited training examples.

**Examples:**
- Grief: 99 validation samples
- Pride: 184 validation samples
- Relief: 182 validation samples
- Bisexual subgroup: 16 samples

**Impact:** Lower F1 scores (0.000) for rare emotions; less reliable predictions.


## 5. Binary Toxicity Framing

**Issue:** Real-world toxicity exists on a spectrum, but model treats it as binary.

**Impact:**
- Subtle microaggressions may be missed
- Context-dependent offensiveness not captured
- Threshold of 0.5 is arbitrary

**Mitigation:** Use probability scores, not just binary labels; consider context.


## 6. Lack of Conversational Context

**Issue:** Models analyze single messages without conversation history.

**Impact:**
- Can't detect escalating hostility over multiple messages
- Missing context for responses (e.g., justified anger)

**Mitigation:** Provide conversation context when possible.


## 7. Annotation Bias

**Issue:** Training labels reflect annotator biases and subjective judgments.

**Examples:**
- What one person calls "annoyance" another calls "anger"
- Toxicity judgments influenced by annotator demographics
- Political viewpoints affect what's considered "hateful"

**Mitigation:** Treat predictions as probabilistic, not ground truth.


## 8. Evolving Language

**Issue:** Language, slang, and social norms change over time.

**Impact:**
- Models trained on 2019-2020 data may miss new terms
- Reclaimed slurs not handled appropriately
- Emerging identity terms missing

**Mitigation:** Regular retraining recommended; models have knowledge cutoff of early 2020.


## 9. Adversarial Robustness

**Issue:** Models can be fooled by deliberate obfuscation.

**Examples:**
- Leetspeak: "h4t3" instead of "hate"
- Punctuation: "h.a.t.e"
- Homoglyphs: Using Cyrillic characters

**Mitigation:** Not suitable for adversarial environments without additional preprocessing.


## 10. Performance on Short Text

**Issue:** Very short texts (1-3 words) have limited context.

**Example:**
- "OK" → Difficult to determine emotional tone
- "Fine." → Could be genuine or passive-aggressive

**Mitigation:** Best performance on texts ≥ 10 words.


## Ethical Considerations

### This Tool Should NOT Be Used For:
- Automated content moderation without human review
- Employment decisions or performance reviews
- Gatekeeping access to services or platforms
- Surveillance of protected groups

### This Tool SHOULD Be Used For:
- Writing assistance and suggestions
- Educational feedback for communication skills
- Research on language patterns (with proper IRB approval)
- Personal reflection on one's own writing

## Transparency

**What We Measure:**
- Statistical patterns in training data
- Not "objective truth" about emotions or toxicity

**What We Don't Claim:**
- Universal standards of "good" communication
- Perfect accuracy on all text types
- Ability to replace human judgment

**Regular Monitoring Needed:**
- Bias metrics on new data
- Performance across demographic groups
- User feedback on false positives/negatives
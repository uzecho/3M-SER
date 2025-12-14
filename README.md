# 3M-SER: Multi‑Modal Speech Emotion Recognition for Medical AI

## Final Exam Project – Medical AI Course

**Student:** Giyosbek Rustamov
**Course:** Medical AI
**Model:** 3M‑SER (Reimplemented, Trained, and Evaluated)

---

## Project Overview

In this final exam project, I implemented, trained, and evaluated a **multi‑modal speech emotion recognition (SER) system** based on the **3M‑SER architecture**. The goal of this project is to analyze emotional states from speech by jointly leveraging **audio features** and **textual features**, which is a highly relevant task in **Medical AI**, particularly for:

* Mental health monitoring
* Depression and stress detection
* Emotion‑aware clinical decision support systems

The model was trained and evaluated on the **IEMOCAP dataset**, a widely used benchmark for emotion recognition research.

---

## Motivation (Medical AI Context)

Emotion recognition from speech plays a crucial role in medical applications such as:

* Early detection of mood disorders
* Patient‑doctor interaction analysis
* Remote mental health assessment
* Human‑centered AI systems in healthcare

Single‑modality models often fail to capture the complexity of human emotions. This project adopts a **multi‑modal learning approach** to improve robustness and accuracy by fusing complementary information from speech acoustics and linguistic content.

---

## Model Description

The implemented model is based on **3M‑SER (Multi‑Modal, Multi‑Feature Speech Emotion Recognition)**, which uses:

* **Audio modality:** VGGish embeddings extracted from speech signals
* **Text modality:** BERT embeddings extracted from transcriptions
* **Fusion mechanism:** Multi‑Head Attention to integrate audio and text features

### Key Architectural Components

* Independent feature extractors for audio and text
* Layer Normalization applied to audio embeddings
* Multi‑Head Attention Fusion module
* Fully connected classification head

This architecture allows the model to learn cross‑modal interactions between speech and language representations.

---

## Dataset

**IEMOCAP (Interactive Emotional Dyadic Motion Capture)**

* Multi‑modal dataset containing scripted and improvised dialogues
* Emotion labels: *Angry, Happy, Sad, Neutral* (used in this project)
* Audio recordings and corresponding text transcriptions

The dataset was preprocessed to extract synchronized audio and text features suitable for multi‑modal training.

---

## Experimental Setup

* **Framework:** PyTorch
* **Python Version:** 3.8
* **GPU:** CUDA‑enabled training
* **Loss Function:** Cross‑Entropy Loss
* **Evaluation Metrics:**

  * Unweighted Accuracy (UA)
  * Weighted Accuracy (WA)

---

## Results

The trained model achieved the following performance on the IEMOCAP dataset:

* **Weighted Accuracy (WA):** 78.52%
* **Unweighted Accuracy (UA):** 78.14%

These results confirm that multi-modal fusion of audio and text features provides stable and effective emotion recognition performance for Medical AI applications.

---

## Training Pipeline

1. Dataset preprocessing (audio + text)
2. Feature extraction using pre‑trained models
3. Multi‑modal fusion with attention
4. Model training and validation
5. Performance evaluation using confusion matrices and accuracy metrics

---

## How to Run

```bash
# Clone repository
cd 3m-ser

# Activate environment
conda activate 3m-ser

# Preprocess data
cd scripts
python preprocess.py --data_root <IEMOCAP_PATH> --output_dir <OUTPUT_PATH>

# Train model
python -m scripts.train -cfg <CONFIG_PATH>
```

---

## Ethical Considerations

* Emotion recognition models must be used responsibly in medical contexts
* Predictions should support, not replace, clinical judgment
* Privacy and informed consent are critical when working with patient data

---

## Conclusion

This project demonstrates the effectiveness of **multi‑modal deep learning** for speech emotion recognition in a Medical AI context. By combining acoustic and linguistic cues using attention‑based fusion, the system achieves strong performance on a benchmark dataset and highlights the potential of emotion‑aware AI systems in healthcare applications.

---

## References

* Tran et al., *Multi‑modal Speech Emotion Recognition: Improving Accuracy Through Fusion of VGGish and BERT Features with Multi‑head Attention*, Springer, 2023.
* IEMOCAP Dataset, USC SAIL Lab.

---

*This project was implemented, trained, and evaluated as part of the Medical AI final examination.*

# Hate Speech Detection App

Hate Speech Detection App is a web-based application designed to detect and classify harmful, offensive, or violent content in text and audio inputs.  
The project was developed in an academic context with the goal of comparing multiple NLP models for hate speech detection and analyzing their performance.

In addition to classification, the application integrates a Large Language Model (LLM) to provide **natural language explanations** for why specific content has been flagged as toxic.

---

## 📌 Project Overview

The application supports:
- Detection of offensive or harmful content in **text**
- Optional **speech-to-text** processing for audio inputs
- Comparison of multiple hate speech detection models
- Explainability through a local Large Language Model (LLM)

The project is divided into two main components:
1. **Web Application** – user interface and real-time predictions
2. **NLP Evaluation Module** – offline analysis and comparison of models

---

## 🤖 Models Used

The following hate speech detection models were evaluated:

- **HateBERT**
- **IMSyPP**
- **TWEETEVAL**

All models are accessed via the **Hugging Face Transformers** library.

### Explainability Model
To generate explanations for toxic classifications, the application uses:

- **mradermacher/llama-3-8b-gpt-4o-GGUF**

This model is executed **locally** through **LM Studio**, ensuring offline inference and full control over data.

---

## 🧠 Explainable AI (XAI)

When content is flagged as offensive, the LLM provides:
- A natural language explanation
- Contextual reasoning behind the classification
- Increased transparency for the end user

This component is meant to explore **interpretability and trust** in automated moderation systems.

---

## 🧱 Technologies

**Backend / NLP**
- Python
- Flask
- Hugging Face Transformers
- PyTorch

**Audio Processing**
- SpeechRecognition
- PyDub

**Frontend**
- HTML
- CSS

**LLM Runtime**
- LM Studio (Local API)

---

## 📂 Project Structure

```text
hate-speech-detection-app/
│
├── NLP/
│   ├── dataset/                 # Raw and cleaned datasets (.csv)
│   ├── grafici/                 # Evaluation plots (ROC, confusion matrix, etc.)
│   ├── analysis.py              # Model evaluation and metrics computation
│   └── clearData.py             # Dataset cleaning utilities
│
├── static/
│   └── style.css                # Application styling
│
├── templates/
│   ├── index.html               # Main interface
│   └── result.html              # Prediction results
│
├── app.py                       # Flask application
└── README.md
```


## ⚙️ Requirements

- Python >= 3.8
- Flask
- PyTorch
- Transformers
- SpeechRecognition
- PyDub

Install dependencies with:
```text
pip install flask transformers torch pydub SpeechRecognition
```
Additional system dependencies may be required for audio processing.

## ▶️ Running the Application

1. (Optional) Create and activate a virtual environment
2. Install dependencies
3. Start the Flask app:
4. python app.py
5. Open the browser at:
```text
http://127.0.0.1:5000
```

## 🧪 NLP Evaluation Module

As part of a Natural Language Processing course, an evaluation module was developed to compare the performance of the three models.

The evaluation includes:
- ROC curves and AUC scores
- Confusion matrices
- Comparative analysis across models

All evaluation scripts, datasets, and generated plots are located in the NLP/ directory.

## 🧪 Notes

- The project is intended for research and educational purposes
- Model performance depends on dataset characteristics
- GPU acceleration is recommended but not mandatory
- The focus is on model comparison and explainability, not deployment at scale

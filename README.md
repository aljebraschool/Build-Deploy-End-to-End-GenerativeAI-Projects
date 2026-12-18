# Generative AI & NLP Projects Repository

Welcome to the **Generative AI & NLP Projects** repository! This repository is a comprehensive collection of implementations covering various concepts in Natural Language Processing (NLP), Deep Learning, and Generative AI. 

Whether you are looking to understand the basics of text preprocessing, build your first Recurrent Neural Network, or deploy a Large Language Model (LLM) using LangChain and Streamlit, you will find practical examples and end-to-end projects here.

---

## 📁 Repository Structure

The repository is primarily organized under the `python-codes/NLP/` directory, which contains several categorized projects:

### 1. LangChain & Generative AI (`NLP/Langchain/`)
This section contains projects focused on building applications using Large Language Models (LLMs) and the LangChain framework.
- **Basics & Data Ingestion**: Learn how to load and process various data formats.
- **Embeddings & Vector Stores**: Implementations of text embeddings and vector databases for semantic search.
- **Conversational Chatbots**: Build interactive chat applications.
- **LLM Integrations**: Examples showing how to integrate with **OpenAI** and local models via **Ollama**.

### 2. Deep Learning Projects
End-to-end deep learning models, complete with Streamlit web interfaces for easy interaction.
- **Artificial Neural Networks (`NLP/artificial_neural_network_project/`)**: 
  - Customer Churn Modeling (Classification).
  - Regression models with hyperparameter tuning.
  - Interactive Streamlit dashboards (`app.py`, `streamlit_regression.py`).
- **Recurrent Neural Networks (`NLP/recurrent_neural_network/`)**: 
  - Sentiment Analysis on the IMDB dataset using Simple RNNs.
  - Streamlit application (`main.py`) for real-time sentiment prediction.
- **Long Short-Term Memory (`NLP/long_short_term_memory/`)**: 
  - Next-word prediction model trained on Shakespeare's *Hamlet*.
  - Streamlit interface (`app.py`) to generate text dynamically.

### 3. Core NLP Techniques
Foundational techniques for processing and understanding text data.
- **Text Preprocessing (`NLP/preprocessing/`)**: Jupyter notebooks demonstrating Tokenization, Stemming, Lemmatization, Stopwords removal, Part-of-Speech (POS) Tagging, and Named Entity Recognition (NER).
- **Text Vectorization (`NLP/vectorization/`)**: Implementations of Bag of Words (BoW), TF-IDF, and Word2Vec models to convert text into numerical representations.

### 4. Streamlit Examples (`streamlit/`)
Standalone examples of building web applications and classification widgets using the Streamlit library.

---

## 🚀 Getting Started

Follow these instructions to set up the environment and run the projects on your local machine.

### Prerequisites
- Python 3.8+ installed on your system.
- Basic understanding of Python, Machine Learning, and standard terminal commands.

### Installation

1. **Clone the repository:**
   ```bash
   git clone [project url](https://github.com/aljebraschool/Build-Deploy-End-to-End-GenerativeAI-Projects.git)
   cd GenerativeAI_Projects
   ```

2. **Set up a Virtual Environment (Recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install Dependencies:**
   Depending on the project you want to run, you can install the specific requirements. The repository provides requirement files for different backends:
   ```bash
   # For projects primarily using PyTorch
   pip install -r python-codes/requirements-pytorch.txt

   # For projects primarily using TensorFlow/Keras
   pip install -r python-codes/requirements-tensorflow.txt
   ```

---

## 💻 Running the Applications

Many projects in this repository include a **Streamlit** user interface. To run a specific Streamlit app, navigate to its directory and execute:

```bash
# Example: Running the Next Word Prediction LSTM app
cd python-codes/NLP/long_short_term_memory/
streamlit run app.py
```

```bash
# Example: Running the ANN Churn Modeling app
cd python-codes/NLP/artificial_neural_network_project/
streamlit run app.py
```

*Note: For Deep Learning models, ensure the pre-trained `.h5` model files and `.pkl` encoders/scalers are present in the respective component directory before running the UI.*

---

## 🛠️ Built With

* **Python**: The core programming language.
* **Streamlit**: For building rapid, interactive web applications.
* **TensorFlow / Keras**: For building and training Deep Learning models (ANNs, RNNs, LSTMs).
* **LangChain**: For developing applications powered by language models.
* **NLTK & SpaCy**: For Natural Language Processing and text preprocessing.
* **Scikit-learn**: For traditional machine learning algorithms and data scaling/encoding.

---

## 🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to check the issues page if you want to contribute.

## 📄 License
[Add License Information Here if applicable]

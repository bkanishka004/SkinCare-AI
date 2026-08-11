# 🧴 SkinCare AI

An NLP-powered skincare chatbot that classifies user queries related to skincare concerns and provides relevant responses through a web-based conversational interface.

## ✨ Features

- 🤖 NLP-based conversational chatbot
- 🧠 PyTorch neural-network intent classification
- 💬 45 skincare and customer-support intents
- 🧴 Skin-concern classification for oily, dry, sensitive, acne, acne scars, and aging skin
- 🔤 Tokenization and stemming using NLTK
- 📊 Bag-of-Words feature extraction
- 🎯 Confidence-based intent classification
- 🛡️ Fallback handling for ambiguous or unsupported queries
- 🌐 Flask backend with REST API
- 💻 Browser-based chat interface

## 🛠️ Tech Stack

- **Python**
- **PyTorch**
- **NLTK**
- **Flask**
- **NumPy**
- **HTML5**
- **CSS3**
- **JavaScript**

## 🧠 How It Works

```text
User Message
     ↓
Tokenization
     ↓
Stemming & Preprocessing
     ↓
Bag-of-Words
     ↓
PyTorch Neural Network
     ↓
Intent Prediction
     ↓
Confidence Check
     ↓
Response Selection
```

The chatbot uses a `noanswer` fallback for ambiguous or unsupported queries instead of confidently returning an unrelated response.

## 📂 Project Structure

```text
SkinCare-AI/
│
├── static/
│   └── styles.css
├── templates/
│   └── index.html
├── chatbot.py
├── train.py
├── model.py
├── nltk_utils.py
├── intents.json
├── data.pth
├── requirements.txt
├── .gitignore
└── README.md
```

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/bkanishka004/SkinCare-AI.git
cd SkinCare-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Download NLTK resources

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

## ▶️ Run the Application

Start the Flask server:

```bash
python chatbot.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

## 🔄 Retrain the Model

To retrain the chatbot after modifying `intents.json`:

```bash
python train.py
```

This generates a new `data.pth` model file.

## 📊 Current Model

- **297 labeled training patterns**
- **45 intents**
- **300 unique stemmed vocabulary words**
- **83.16% training accuracy**
- **0.4771 final training cross-entropy loss**

> Training accuracy is measured on the training patterns and does not represent the model's generalization accuracy on unseen queries.

## 🔮 Future Improvements

- Expand the training dataset
- Improve classification of unseen user queries
- Add skin-type assessment
- Generate personalized skincare routines
- Add ingredient-based recommendations
- Add product recommendations
- Store user conversation history
- Improve the chatbot UI
- Add a proper validation and test pipeline
- Deploy the application

## ⚠️ Disclaimer

This project is intended for educational and informational purposes only. It does not provide medical diagnosis or replace professional dermatological advice.

## 👩‍💻 Author

**Kanishka Bhardwaj**

GitHub: https://github.com/bkanishka004

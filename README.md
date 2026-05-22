💬 Comment Toxicity Detection using Deep Learning and Streamlit
📌 Project Overview

Online communities and social media platforms are widely used for communication and interaction. However, toxic comments such as hate speech, abusive language, harassment, and offensive content negatively impact healthy online discussions.

This project focuses on developing a Deep Learning-based Comment Toxicity Detection System using Python, TensorFlow, and Streamlit. The application analyzes user comments and predicts whether the comment is Toxic or Non-Toxic in real-time.

The project also provides:

Real-time comment prediction
Bulk CSV prediction
Toxicity visualization
Interactive Streamlit dashboard
🎯 Problem Statement

Toxic comments on online platforms create unsafe digital environments and reduce the quality of online communication.

The objective of this project is to:

Detect toxic comments automatically
Classify comments as Toxic or Non-Toxic
Help moderators filter harmful content
Improve online community safety
🧠 Technologies Used
Python
TensorFlow
Keras
Streamlit
Pandas
NumPy
Scikit-learn
NLP (Natural Language Processing)
Deep Learning
LSTM (Long Short-Term Memory)
Matplotlib
WordCloud
📂 Dataset

Dataset Used:
Jigsaw Toxic Comment Classification Dataset

Dataset Source:

Kaggle Dataset

Dataset Columns:

comment_text
toxic
🚀 Features
✅ Real-Time Toxicity Prediction

Users can enter comments and instantly receive toxicity predictions.

✅ Deep Learning Model

Uses an LSTM neural network for text classification.

✅ Text Preprocessing
Lowercasing
Removing special characters
Tokenization
Padding sequences
✅ Bulk CSV Prediction

Upload CSV files containing comments and generate predictions.

✅ Download Predictions

Download predicted results as CSV files.

✅ Interactive Dashboard

Built using Streamlit with user-friendly UI.

✅ Data Visualization
Pie chart
Toxic vs Non-Toxic distribution
Word Cloud
🏗️ Project Architecture
User Input
     ↓
Text Preprocessing
     ↓
Tokenization
     ↓
Padding Sequences
     ↓
LSTM Deep Learning Model
     ↓
Prediction
     ↓
Toxic / Non-Toxic Result
📁 Project Structure
Comment_Toxicity_Project/
│
├── app.py
├── train_model.py
├── toxicity.csv
├── model.h5
├── tokenizer.pkl
└── README.md
⚙️ Installation Steps
Step 1 — Clone Project
git clone <repository_link>
Step 2 — Install Dependencies
pip install pandas numpy scikit-learn tensorflow streamlit matplotlib seaborn wordcloud nltk
Step 3 — Train Model
py -3.11 train_model.py
Step 4 — Run Streamlit App
py -3.11 -m streamlit run app.py
🧹 Data Preprocessing

The following preprocessing techniques were applied:

Lowercase conversion
Special character removal
Tokenization
Sequence padding
🧠 Deep Learning Model

The project uses:

Embedding Layer
LSTM Layer
Dense Layers
Sigmoid Activation

Loss Function:

binary_crossentropy

Optimizer:

adam
📊 Visualizations

The application includes:

Toxicity Pie Chart
Word Cloud
Prediction Results
📈 Model Output

The model predicts:

Toxic Comment
Non-Toxic Comment

It also displays:

Toxicity Score

Example:

Toxicity Score: 0.92 → Toxic
Toxicity Score: 0.06 → Non-Toxic
💼 Business Use Cases
Social Media Moderation
Online Forum Management
Content Filtering
Brand Reputation Protection
Educational Platform Monitoring
News Website Comment Moderation
🔥 Skills Gained
Deep Learning
NLP
Neural Networks
LSTM Model Building
Streamlit Deployment
Model Evaluation
Data Visualization
📌 Future Enhancements
Multi-class toxicity classification
BERT transformer integration
Real-time API deployment
User authentication
Cloud deployment
🧪 Sample Test Comments
Toxic Examples
You are stupid
I hate you
Non-Toxic Examples
Have a great day
You did a wonderful job
📷 Application Screenshots

Add screenshots of:

Home Page
Prediction Output
Bulk Prediction
Visualization Page
👩‍💻 Author

Haritha Parthiban

📜 License

This project is developed for educational and learning purposes.

🙏 Acknowledgement

Special thanks to:

Kaggle
TensorFlow
Streamlit
Open-source AI community

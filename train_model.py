import pandas as pd
import numpy as np
import re
import pickle

from sklearn.model_selection import train_test_split

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

# =========================================
# LOAD DATASET
# =========================================

df = pd.read_csv("toxicity.csv", encoding='latin1')

# Select required columns
df = df[['comment_text', 'toxic']]

# Remove missing values
df.dropna(inplace=True)

print(df.head())

# =========================================
# TEXT CLEANING
# =========================================

def clean_text(text):
    
    text = text.lower()

    text = re.sub(r'[^a-zA-Z]', ' ', text)

    return text

# Apply cleaning
df['comment_text'] = df['comment_text'].apply(clean_text)

# =========================================
# INPUT AND OUTPUT
# =========================================

X = df['comment_text']

y = df['toxic']

# =========================================
# TOKENIZATION
# =========================================

tokenizer = Tokenizer(num_words=5000)

tokenizer.fit_on_texts(X)

X_seq = tokenizer.texts_to_sequences(X)

# =========================================
# PADDING
# =========================================

X_pad = pad_sequences(X_seq, maxlen=100)

# =========================================
# TRAIN TEST SPLIT
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X_pad,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================
# BUILD LSTM MODEL
# =========================================

model = Sequential()

# Embedding Layer
model.add(
    Embedding(
        input_dim=5000,
        output_dim=128,
        input_length=100
    )
)

# LSTM Layer
model.add(LSTM(64))

# Dense Layer
model.add(Dense(64, activation='relu'))

# Output Layer
model.add(Dense(1, activation='sigmoid'))

# =========================================
# COMPILE MODEL
# =========================================

model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# =========================================
# TRAIN MODEL
# =========================================

history = model.fit(
    X_train,
    y_train,
    epochs=3,
    batch_size=32,
    validation_split=0.2
)

# =========================================
# SAVE MODEL
# =========================================

model.save("model.h5")

# Save tokenizer
with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("=================================")
print("MODEL TRAINED SUCCESSFULLY")
print("model.h5 saved")
print("tokenizer.pkl saved")
print("=================================")
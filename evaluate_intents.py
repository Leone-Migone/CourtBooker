import json
import numpy as np
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.pipeline import Pipeline

lemmatizer = WordNetLemmatizer()

with open("./data/intents.json") as file:
    data = json.load(file)

patterns = []
labels = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        patterns.append(pattern)
        labels.append(intent["label"])

def preprocess_text(text, lemmatise=False):
    tokens = word_tokenize(text.lower())

    if lemmatise:
        tokens = [
            lemmatizer.lemmatize(token)
            for token in tokens
        ]

    return " ".join(tokens)

configurations = [
    ("Unigrams", (1, 1), False),
    ("Unigrams + bigrams", (1, 2), False),
    ("Unigrams + lemmatisation", (1, 1), True),
    ("Unigrams + bigrams + lemmatisation", (1, 2), True)
]

# cross validation setup
cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)


# trials
for name, ngram_range, lemmatise in configurations:

    processed_patterns = [preprocess_text(pattern, lemmatise) for pattern in patterns]

    pipeline = Pipeline([("vectorizer", CountVectorizer( ngram_range=ngram_range,stop_words=None)), ("tfidf", TfidfTransformer()), ("classifier", MultinomialNB())])

    results = cross_validate( pipeline, processed_patterns, labels, cv=cv, scoring=["accuracy", "f1_macro"])

    accuracy = results["test_accuracy"]
    f1 = results["test_f1_macro"]

    print(f"\n{name}")
    print("-" * 50)

    print(f"Accuracy for fold: {accuracy}")
    print(f"Mean accuracy: {np.mean(accuracy):.4f}")
    print(f"Accuracy standard deviation: {np.std(accuracy):.4f}")

    print(f"Macro F1 for fold: {f1}")
    print(f"Mean macro F1: {np.mean(f1):.4f}")
    print(f"Macro F1 standard deviation: {np.std(f1):.4f}")
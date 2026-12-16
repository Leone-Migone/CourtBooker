import json
import numpy as np
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_predict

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


# experiments with cross validation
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


# evaluate confidence tresholds

processed_patterns = [preprocess_text(pattern, False) for pattern in patterns]
pipeline = Pipeline([("vectorizer", CountVectorizer(ngram_range=(1, 1),stop_words=None)), ("tfidf", TfidfTransformer()), ("classifier", MultinomialNB())])
probabilities = cross_val_predict(pipeline,processed_patterns,labels,cv=cv,method="predict_proba")
classes = np.unique(labels)

predictions = classes[probabilities.argmax(axis=1)]
# confidence scores are the maximum probabilities for each prediction
confidences = probabilities.max(axis=1)

# compare confidence thresholds using out of fold predictions
thresholds = [0.0, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]

for threshold in thresholds:
    correct = 0
    incorrect = 0
    rejected = 0

    for i in range(len(predictions)):
        # if the confidence is below the threshold, reject the prediction
        if confidences[i] < threshold:
            rejected += 1
        elif predictions[i] == labels[i]:
            correct += 1
        else:
            incorrect += 1

    accepted = correct + incorrect
    covered= accepted / len(predictions)

    if accepted > 0:
        accepted_accuracy = correct / accepted
    else:
        accepted_accuracy = 0

    print(f"\nThreshold: {threshold}")
    print(f"Correct: {correct}")
    print(f"Incorrect: {incorrect}")
    print(f"Rejected: {rejected}")
    print(f"Coverage: {covered:.2%}")
    print(f"Accepted accuracy: {accepted_accuracy:.2%}")


    # evaluate confidence tresholds

processed_patterns = [preprocess_text(pattern, False) for pattern in patterns]
pipeline = Pipeline([("vectorizer", CountVectorizer(ngram_range=(1, 1),stop_words=None)), ("tfidf", TfidfTransformer()), ("classifier", MultinomialNB())])
probabilities = cross_val_predict(pipeline,processed_patterns,labels,cv=cv,method="predict_proba")
classes = np.unique(labels)

predictions = classes[probabilities.argmax(axis=1)]
# confidence scores are the maximum probabilities for each prediction
confidences = probabilities.max(axis=1)

# evaluate tresholds further to find the best one for chatbot
thresholds = [ 0.23 ,0.24 ,0.25, 0.26, 0.27, 0.28, 0.29]

for threshold in thresholds:
    correct = 0
    incorrect = 0
    rejected = 0

    for i in range(len(predictions)):
        # if the confidence is below the threshold, reject the prediction
        if confidences[i] < threshold:
            rejected += 1
        elif predictions[i] == labels[i]:
            correct += 1
        else:
            incorrect += 1

    accepted = correct + incorrect
    covered= accepted / len(predictions)

    if accepted > 0:
        accepted_accuracy = correct / accepted
    else:
        accepted_accuracy = 0

    print(f"\nThreshold: {threshold}")
    print(f"Correct: {correct}")
    print(f"Incorrect: {incorrect}")
    print(f"Rejected: {rejected}")
    print(f"Coverage: {covered:.2%}")
    print(f"Accepted accuracy: {accepted_accuracy:.2%}")
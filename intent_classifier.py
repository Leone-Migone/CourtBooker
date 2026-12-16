import json
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
import nltk

# comment out after first run to avoid downloading every time, uncommented them for submission
nltk.download("wordnet")
nltk.download("omw-1.4")

def preprocess_text(text):
    tokens = word_tokenize(text.lower())
    return " ".join(tokens)


with open("./data/intents.json") as file:
    data = json.load(file)

patterns = []
labels = []

# tokenize the patterns and store them along with their corresponding labels
for intent in data["intents"]:
    for pattern in intent["patterns"]:
        clean_pattern = preprocess_text(pattern)
        patterns.append(clean_pattern)
        labels.append(intent["label"])


X_train, X_test, y_train, y_test = train_test_split(patterns, labels, test_size=0.24, random_state=42, stratify = labels)

# Create a CountVectorizer and TfidfTransformer to convert the text data into numerical features
count_vectorizer = CountVectorizer(ngram_range=(1, 1), stop_words=None)  
X_train_counts = count_vectorizer.fit_transform(X_train)

tfidf_transformer = TfidfTransformer()
X_train_tfidf = tfidf_transformer.fit_transform(X_train_counts) 

# Train a Multinomial Naive Bayes classifier
classifier = MultinomialNB().fit(X_train_tfidf, y_train)




def predict_intent(text):
    text = preprocess_text(text)

    count_vector = count_vectorizer.transform([text])
    tfidf = tfidf_transformer.transform(count_vector)

    probabilities = classifier.predict_proba(tfidf)[0]
    # get the confidence of the prediction
    confidence = max(probabilities)
    # get intent with highest probability 
    predicted_intent = classifier.classes_[probabilities.argmax()]

    # reject predictions with low confidence
    if confidence < 0.27:
        return None, confidence
    
    return predicted_intent, confidence




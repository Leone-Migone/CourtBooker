import json
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
import nltk
#nltk.download("wordnet")
#nltk.download("omw-1.4")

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

# mention not removing stop words as they might be important for the context of the patterns in report

X_train, X_test, y_train, y_test = train_test_split(patterns, labels, test_size=0.24, random_state=42, stratify = labels)

# Create a CountVectorizer and TfidfTransformer to convert the text data into numerical features
#not removing stop words as they might be important for the context of the patterns in report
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

    # if the confidence is below a certain threshold, return None and ask for more information
    if confidence < 0.27:
        return None, confidence
    
    return predicted_intent, confidence




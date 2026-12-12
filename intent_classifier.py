import json
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import nltk
from nltk.stem import WordNetLemmatizer

#nltk.download("wordnet")
#nltk.download("omw-1.4")

lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    tokens = word_tokenize(text.lower())
    lemmatized_tokens = [lemmatizer.lemmatize(token) for token in tokens]
    return " ".join(lemmatized_tokens)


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
count_vectorizer = CountVectorizer(ngram_range=(1, 2), stop_words=None)  
X_train_counts = count_vectorizer.fit_transform(X_train)

tfidf_transformer = TfidfTransformer()
X_train_tfidf = tfidf_transformer.fit_transform(X_train_counts) 

# Train a Multinomial Naive Bayes classifier
classifier = MultinomialNB().fit(X_train_tfidf, y_train)

# Transform the test data using the same vectorizer and transformer
X_new_counts = count_vectorizer.transform(X_test)
X_new_tfidf = tfidf_transformer.transform(X_new_counts)

def evaluate_model():
    # Make predictions on the test data
    predicted = classifier.predict(X_new_tfidf)
    print("Classification Report:")
    print(classification_report(y_test, predicted))
    print("Accuracy Score:", accuracy_score(y_test, predicted))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predicted))
    # try some more trial patterns to see how the model performs
    trial_patterns = [ "I'd like to reserve a court for tomorrow evening.","Do you have anything free after 6", "I can't make my game anymore", "When's my next session", "What am I able to do here?" ]
    trial_vectors = count_vectorizer.transform([preprocess_text(pattern) for pattern in trial_patterns])
    trial_tfidf = tfidf_transformer.transform(trial_vectors)
    trial_predictions = classifier.predict(trial_tfidf)
    print("Trial Predictions:")
    for pattern, prediction in zip(trial_patterns, trial_predictions):
        print(f"Pattern: {pattern} -> Predicted Intent: {prediction}")  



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
    if confidence < 0.30:
        return None, confidence
    
    return predicted_intent, confidence



if __name__ == "__main__":
    evaluate_model()


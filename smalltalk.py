import json
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

#load dataset
with open("./data/smalltalk.json") as file:
    data = json.load(file)

patterns = []
responses = []

for topic in data:
    for pattern in topic["patterns"]:
        patterns.append(pattern)
        responses.append(topic["responses"])

vectorizer = TfidfVectorizer()
pattern_vectors = vectorizer.fit_transform(patterns)

def handle_small_talk(text):
    user_vector = vectorizer.transform([text])

    similarities = cosine_similarity(user_vector, pattern_vectors)[0]

    bestscore_index = similarities.argmax()

    if similarities[bestscore_index] < 0.3:
        return None

    return random.choice(responses[bestscore_index])


if __name__ == "__main__":
    while True:
        text = input("You: ")
        print(handle_small_talk(text))
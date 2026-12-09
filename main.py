import json
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.metrics import classification_report, accuracy_score
import re
from datetime import datetime, timedelta
from qa import answer_question
from bookings import (
    check_availability,
    create_booking,
    get_bookings,
    cancel_booking
)

with open("./data/intents.json") as file:
    data = json.load(file)

patterns = []
labels = []

# tokenize the patterns and store them along with their corresponding labels
for intent in data["intents"]:
    print(f"Intent: {intent['label']}")
    for pattern in intent["patterns"]:
        tokens = word_tokenize(pattern)
        print(f"Pattern: {pattern} -> Tokens: {tokens}")
        clean_pattern = " ".join(tokens)
        patterns.append(clean_pattern)
        labels.append(intent["label"])

# mention not removing stop words as they might be important for the context of the patterns in report

X_train, X_test, y_train, y_test = train_test_split(patterns, labels, test_size=0.24, random_state=42, stratify = labels)

# Create a CountVectorizer and TfidfTransformer to convert the text data into numerical features
count_vectorizer = CountVectorizer()
X_train_counts = count_vectorizer.fit_transform(X_train)

tfidf_transformer = TfidfTransformer()
X_train_tfidf = tfidf_transformer.fit_transform(X_train_counts) 

# Train a Multinomial Naive Bayes classifier
classifier = MultinomialNB().fit(X_train_tfidf, y_train)

# Transform the test data using the same vectorizer and transformer
X_new_counts = count_vectorizer.transform(X_test)
X_new_tfidf = tfidf_transformer.transform(X_new_counts)

# Make predictions on the test data
predicted = classifier.predict(X_new_tfidf)

print("Classification Report:")
print(classification_report(y_test, predicted))
print("Accuracy Score:", accuracy_score(y_test, predicted))

# try some more trial patterns to see how the model performs
trial_patterns = [ "I'd like to reserve a court for tomorrow evening.","Do you have anything free after 6", "I can't make my game anymore", "When's my next session", "What am I able to do here?" ]
trial_vectors = count_vectorizer.transform(trial_patterns)
trial_tfidf = tfidf_transformer.transform(trial_vectors)
trial_predictions = classifier.predict(trial_tfidf)

print("Trial Predictions:")
for pattern, prediction in zip(trial_patterns, trial_predictions):
    print(f"Pattern: {pattern} -> Predicted Intent: {prediction}")  


SPORTS = ["tennis", "badminton", "football"]

# map number words to their corresponding integer
NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5
}



def predict_intent(text):
    count_vector = count_vectorizer.transform([text])
    tfidf = tfidf_transformer.transform(count_vector)

    probabilities = classifier.predict_proba(tfidf)[0]
    # get the confidence of the prediction
    confidence = max(probabilities)
    # get intent with highest probability 
    predicted_intent = classifier.classes_[probabilities.argmax()]

    # if the confidence is below a certain threshold, return None and ask for more information
    if confidence < 0.35:
        return None, confidence
    
    return predicted_intent, confidence

def extract_slots(text):
    slots = {
        "sport": None,
        "date": None,
        "time": None,
        "duration": None
    }

    text = text.lower().strip()

    #extract sport
    for sport in SPORTS:
        if re.search(rf"\b{sport}\b", text):
            slots["sport"] = sport
            break

    #Extract date
    today = datetime.now().date()

    if re.search(r"\btomorrow\b", text):
        slots["date"] = (today + timedelta(days=1)).isoformat()

    elif re.search(r"\btoday\b", text):
        slots["date"] = today.isoformat()

    else:
        weekdays = [
            "monday", "tuesday", "wednesday",
            "thursday", "friday", "saturday", "sunday"
        ]

        for i, day in enumerate(weekdays):
            if re.search(rf"\b{day}\b", text):
                days_ahead = (i - today.weekday()) % 7
                slots["date"] = (
                    today + timedelta(days=days_ahead)
                ).isoformat()
                break

    #Extract time
    time_match = re.search(
        r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b",
        text
    )

    if time_match:
        hour = int(time_match.group(1))
        minute = int(time_match.group(2) or 0)
        period = time_match.group(3)

        if 1 <= hour <= 12 and 0 <= minute <= 59:
            hour = hour % 12
            if period == "pm":
                hour += 12

            slots["time"] = f"{hour:02d}:{minute:02d}"

    else:
        time_match = re.search(
            r"\b(\d{1,2}):(\d{2})\b",
            text
        )

        if time_match:
            hour = int(time_match.group(1))
            minute = int(time_match.group(2))

            if 0 <= hour <= 23 and 0 <= minute <= 59:
                slots["time"] = f"{hour:02d}:{minute:02d}"

    # extract duration
    duration_match = re.search(
        r"\b(\d+|one|two|three|four|five)\s*(hours?|hrs?|minutes?|mins?)\b",
        text
    )

    # if duration found convert it to minutes if neededand store in slots
    if duration_match:
        amount_text = duration_match.group(1)
        unit = duration_match.group(2)

        amount = NUMBER_WORDS.get(amount_text)
        if amount is None:
            amount = int(amount_text)

        if unit.startswith(("hour", "hr")):
            slots["duration"] = amount * 60
        else:
            slots["duration"] = amount

    return slots



examples = [
    "I'd like to book a tennis court tomorrow at 5pm for two hours",
    "Can I reserve badminton on Friday at 14:30?",
    "Book football today at 7 pm for 90 minutes",
    "I want a squash court on Monday",
]

for sentence in examples:
    print(sentence)
    intent, confidence = predict_intent(sentence)
    print(confidence,intent)
    if intent is None:
        print("I'm not sure what you mean. Could you please provide more details?")
    elif intent == "BOOK_COURT":
        print(extract_slots(sentence))
    

# conversation state to keep track of name
conversation = {
    "name": None,
    "state": None,
    "intent": None,
    "awaiting_name": False,
    "awaiting_slots": False,
    "selected_booking_id": None,
    "slots": {
        "sport": None,
        "date": None,
        "time": None,
        "duration": None
    }
} 


prompts_for_slots = {
    "sport": "Which sport would you like to play? We have tennis, badminton, and football.",
    "date": "When would you like to book the court?",
    "time": "What time would you like to book the court?",
    "duration": "How long would you like to book the court for?"
}

# check for missing slots and return the first missing slot and its corresponding prompt to ask the user to input it
def missing_slots_handler(slots):
    for slot, q in prompts_for_slots.items():
        if slots[slot] is None:
            return slot,q
    return None, None   

# reset the conversation state
def reset_conversation():
    conversation["intent"] = None
    conversation["state"] = None
    conversation["awaiting_slots"] = False
    conversation["slots"] = {
        "sport": None,
        "date": None,
        "time": None,
        "duration": None
    }

def handle_booking(user_input):
    # extract slots from user input
    extracted_slots = extract_slots(user_input)

    # update only slots with value
    for slot, value in extracted_slots.items():
        if value is not None:
            conversation["slots"][slot] = value
    

    # check for missing slots
    missing_slot, prompt = missing_slots_handler(conversation["slots"])

    if missing_slot:
        conversation["awaiting_slots"] = True
        return prompt

    conversation["awaiting_slots"] = False
    slots = conversation["slots"]

    # If the user only wants to check availability
    if conversation["intent"] == "CHECK_AVAILABILITY":
        available = check_availability(
            slots["sport"],
            slots["date"],
            slots["time"],
            slots["duration"]
        )

        reset_conversation()

        if available:
            return (
                f"Good news! The {slots['sport']} court is available "
                f"on {slots['date']} at {slots['time']} "
                f"for {slots['duration']} minutes."
            )

        return (
            f"Sorry, the {slots['sport']} court is unavailable "
            f"at that time, or the requested time is invalid."
        )

    # Otherwise, continue with the normal booking process
    conversation["state"] = "AWAITING_CONFIRMATION"

    return (
        f"Perfect, you would like to book {slots['sport']} "
        f"on {slots['date']} at {slots['time']} "
        f"for {slots['duration']} minutes. "
        f"Do you confirm? (yes/no)"
    )


def chatbot_response(user_input):
    text = user_input.strip()
    lower_text = text.lower()

    # Handle greetings
    if lower_text in ["hi", "hello", "hey", "good morning", "good afternoon", "good evening"]:
        if conversation["name"] is None:
            conversation["awaiting_name"] = True
            return "Hello! Welcome to the Sports Centre Booking System. What's your name?"

        return f"Hello {conversation['name']}! How can I help you?"

    #Handle name 
    name_match = re.search(
        r"\b(?:my name is|call me|i am|i'm|im)\s+([a-zA-Z]+)\b",
        text,
        re.IGNORECASE
    )
    
    if name_match:
        conversation["name"] = name_match.group(1).capitalize()
        conversation["awaiting_name"] = False

        return f"Nice to meet you, {conversation['name']}!"


    #Recall the user's name
    if lower_text in ["what is my name?", "what is my name",
                      "what's my name?", "what's my name", "whats my name?"]:
        if conversation["name"]:
            return f"Your name is {conversation['name']}."
        conversation["awaiting_name"] = True
        return "I don't know your name yet. What should I call you?"
    
    #Handle answers to "What's your name?"
    if conversation["awaiting_name"]:
        if re.fullmatch(r"[a-zA-Z]+", text):
            conversation["name"] = text.capitalize()
            conversation["awaiting_name"] = False

            return f"Nice to meet you, {conversation['name']}!"

        return "Sorry, could you tell me just your first name?"


    if conversation["state"] == "SLOTS_COLLECTION":
        return handle_booking(text)

    if conversation["state"] == "AWAITING_CANCELLATION_ID":
        try:
            booking_id = int(text.strip())
        except ValueError:
            return "Please enter a valid booking ID (a number)."

        name = conversation["name"]

        # Check whether this booking belongs to the user
        bookings = get_bookings(name)
        selected_booking = next(
            (booking for booking in bookings if booking["id"] == booking_id),
            None
        )

        if selected_booking is None:
            return "I couldn't find that booking. Please enter an ID from the list."

        conversation["selected_booking"] = booking_id
        conversation["state"] = "AWAITING_CANCELLATION_CONFIRMATION"

        return (
            f"Are you sure you want to cancel your "
            f"{selected_booking['sport']} booking on "
            f"{selected_booking['start_time']}? (yes/no)"
        )

    if conversation["state"] == "AWAITING_CANCELLATION_CONFIRMATION":
        if text.lower().strip() == "yes":
            booking_id = conversation["selected_booking"]
            name = conversation["name"]
    
            success = cancel_booking(booking_id, name)
    
            reset_conversation()
            conversation["selected_booking"] = None
    
            if success:
                return "Your booking has been successfully cancelled."
    
            return "Sorry, I couldn't cancel that booking."
    
        elif text.lower().strip() == "no":
            reset_conversation()
            conversation["selected_booking"] = None
            return "Cancellation aborted. Your booking is unchanged."
    
        else:
            return "Please answer yes or no."
    
    # handles booking confirmations
    if conversation["state"] == "AWAITING_CONFIRMATION":
        if lower_text == "yes": 
            slots = conversation["slots"].copy()
            name = conversation["name"]
            booking_id = create_booking(name,slots["sport"],slots["date"],slots["time"],slots["duration"])

            if booking_id is None:
                conversation["state"] = "SLOTS_COLLECTION"
                conversation["slots"]["time"] = None
                conversation["awaiting_slots"] = "time"
                return (
                "Sorry, that booking time is unavailable or invalid. What other time would you prefer?")
            reset_conversation()
            return (f"booking confirmed for {slots['sport']} on the {slots['date']} at {slots['time']}")
        elif lower_text == "no":
            reset_conversation()
            return("booking request cancelled. How can I help?")
        return "Please answer with yes or no only. Do you want to confirm the booking?"

    
    #classify the intent of the user input
    intent, confidence = predict_intent(text)
    print(f"DEBUG: Intent = {intent}, Confidence = {confidence:.3f}")

    if intent == "HELP":
        return (
            "I can help you book sports courts, check availability, "
            "cancel reservations, and view your bookings. "
            "What would you like to do?"
        )

    if intent == "SMALL_TALK":
        return "I'm doing well, thanks for asking! How can I help you?"
    
    
    # try retrieving  answer from the QA dataset
    answer = answer_question(user_input)
    
    if answer is not None:
        return answer
    # temps for other intents
    
    if intent == "BOOK_COURT":
        reset_conversation()
        conversation["state"] = "SLOTS_COLLECTION"
        conversation["intent"] = "BOOK_COURT"
        return handle_booking(text)
    
    if intent == "CHECK_AVAILABILITY":
        reset_conversation()
        conversation["state"] = "SLOTS_COLLECTION"
        conversation["intent"] = "CHECK_AVAILABILITY"
        return handle_booking(text)
    
    if intent == "CANCEL_BOOKING":
        name = conversation["name"]
    
        if not name:
            return "I need your name before I can find your bookings."
    
        bookings = get_bookings(name)
    
        if not bookings:
            return "You don't have any bookings to cancel."
    
        response = "Which booking would you like to cancel?\n\n"
    
        for booking in bookings:
            response += (
                f"ID: {booking['id']} | "
                f"{booking['sport'].capitalize()} | "
                f"{booking['start_time']} to "
                f"{booking['end_time'][11:16]}\n"
            )
    
        response += "\nPlease enter the booking ID."
        conversation["state"] = "AWAITING_CANCELLATION_ID"
    
        return response

    if intent == "VIEW_BOOKINGS":
        name = conversation["name"]
        bookings = get_bookings(name)
        if not bookings:
            return "You have no bookings."

        response = "Your bookings:\n\n"
        for booking in bookings:
            response += (
                f"\nID: {booking['id']} | "
                f"{booking['sport'].capitalize()} | "
                f"{booking['start_time']} to "
                f"{booking['end_time'][11:16]}"
            )

        return response

    if intent == "INFORMATIONS":
        return "What would you like to know about our sports centre?"

    if intent == "HELP":
        return "I can help you book sports courts, check availability, cancel reservations, and view your bookings, What would you like to do?"
        
    return "Sorry, I didn't understand. Could you rephrase that?"

def main():
    print("Welcome to the Sports Centre Chatbot!")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ["exit", "quit", "bye"]:
            print("Bot: Goodbye!")
            break

        if not user_input:
            continue

        response = chatbot_response(user_input)
        print(f"Bot: {response}")


if __name__ == "__main__":
    main()
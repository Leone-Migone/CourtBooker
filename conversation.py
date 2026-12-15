import re

from matplotlib import text
from qa import answer_question
from intent_classifier import predict_intent
from slots_extraction import extract_slots
from smalltalk import handle_small_talk
from datetime import datetime, timedelta, time as d_time
from bookings import (
    check_availability,
    create_booking,
    get_bookings,
    cancel_booking
)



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
    "date": "When would you like to book the court?"
            " You can enter today, tomorrow, a specific date in dd/mm/yyyy format, or a weekday name.",
    "time": "What time would you like to book? We are open from 9am to 8pm.",
    "duration": "Would you like to book for 1 hour or 2 hours?"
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
    conversation["awaiting_name"] = False
    conversation["selected_booking_id"] = None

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

    # duration validation
    if slots["duration"] not in (60, 120):
        slots["duration"] = None
        return "Bookings must be either 1 or 2 hours. Which would you prefer?"

    start = datetime.fromisoformat(f"{slots['date']}T{slots['time']}")

    end = start + timedelta(minutes=slots["duration"])
    # check if the booking is in the past
    if start <= datetime.now():
        slots["date"] = None
        slots["time"] = None
        return "You cannot book a court in the past enter another date."

    # check is when the center is not open and if it covers two days
    if (end.date() != start.date() or start.time() < d_time(9, 0) or end.time() > d_time(20, 0)):
        slots["time"] = None

        return ("The sports centre is open from 9am to 8pm. Please choose another time that accommodates your booking duration.")
        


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

    if conversation["name"] is None:
        conversation["awaiting_name"] = True
        conversation["state"] = "AWAITING_BOOKING_NAME"
        return "Before I confirm your booking, what is your name?"

    # Otherwise, continue with the normal booking process
    conversation["state"] = "AWAITING_CONFIRMATION"

    return (
        f"Perfect {conversation['name']}! now i have all the details needed for your booking. \n You would like to book {slots['sport']} "
        f"on {slots['date']} at {slots['time']} "
        f"for {slots['duration']} minutes. "
        f"Do you confirm? (yes/no)"
    )



def handle_view_bookings():
    name = conversation["name"]
    bookings = get_bookings(name)

    if not bookings:
        return personalised_response("you have no bookings.")

    response = "Your bookings:\n\n"

    for booking in bookings:
        response += (
            f"ID: {booking['id']} | "
            f"{booking['sport'].capitalize()} | "
            f"{booking['start_time']} to "
            f"{booking['end_time'][11:16]}\n"
        )

    return response


def get_greeting():
    hour = datetime.now().hour

    if 5 <= hour < 12:
        return "Good morning"
    elif 12 <= hour < 18:
        return "Good afternoon"
    else:
        return "Good evening"

def chatbot_response(user_input):
    text = user_input.strip()
    lower_text = text.lower()

    abort_words = ["cancel", "abort", "stop", "exit", "quit", "never mind", "forget it", "no thanks"]

    if lower_text in abort_words:
        if conversation["state"] is not None or conversation["awaiting_name"]:
            reset_conversation()
            return "Okay, I've cancelled the current operation. How can I help you?"
            
    # Handle greetings
    if lower_text in ["hi", "hello", "hey", "good morning", "good afternoon", "good evening"]:
        greeting = get_greeting()
        if conversation["name"] is None:
            conversation["awaiting_name"] = True
            return f"{greeting}! Welcome to the Sports Centre Booking System. What's your name?"

        return f"{greeting} {conversation['name']}! How can I help you?"

    #Handle name 
    name_match = re.search(
        r"\b(?:my name is|call me|i am|i'm|im)\s+"
        r"([a-zA-Z]+(?:[ -][a-zA-Z]+)*)\s*[.!?]?$",
        text,
        re.IGNORECASE
    )
    
    if name_match:
        # title instead of capitalize to handle names with hyphens or spaces
        conversation["name"] = name_match.group(1).title()
        conversation["awaiting_name"] = False

        #resume pending booking or view bookings process if the user was in the middle of a booking process
        if conversation["state"] == "AWAITING_BOOKING_NAME":
            return handle_booking("")

        if conversation["state"] == "AWAITING_VIEW_NAME":
            reset_conversation()
            return handle_view_bookings()

        return f"Nice to meet you, {conversation['name']}!"


    #Recall the user's name
    if lower_text in ["what is my name?", "what is my name",
                      "what's my name?", "what's my name", "whats my name?"]:
        if conversation["name"]:
            return f"Your name is {conversation['name']}."
        conversation["awaiting_name"] = True
        return "I don't know your name yet. What should I call you?"
    
    #Handle answers to "Whats your name?"
    if conversation["awaiting_name"]:
        if re.fullmatch(r"[a-zA-Z]+(?:[ -][a-zA-Z]+)*", text):
            conversation["name"] = text.title()
            conversation["awaiting_name"] = False

            #resume pending booking if the user was in the middle of a booking process
            if conversation["state"] == "AWAITING_BOOKING_NAME":
                return handle_booking("")
            if conversation["state"] == "AWAITING_VIEW_NAME":
                reset_conversation()
                return handle_view_bookings()
            return f"Nice to meet you, {conversation['name']}!"

        return "Sorry, please enter your name using only letters, spaces, or hyphens. What should I call you?"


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

        conversation["selected_booking_id"] = booking_id
        conversation["state"] = "AWAITING_CANCELLATION_CONFIRMATION"

        return (
            f"Are you sure you want to cancel your "
            f"{selected_booking['sport']} booking on "
            f"{selected_booking['start_time']}? (yes/no)"
        )

    if conversation["state"] == "AWAITING_CANCELLATION_CONFIRMATION":
        if text.lower().strip() == "yes":
            booking_id = conversation["selected_booking_id"]
            name = conversation["name"]
    
            success = cancel_booking(booking_id, name)
    
            reset_conversation()
            conversation["selected_booking_id"] = None
    
            if success:
                return "Your booking has been successfully cancelled."
    
            return "Sorry, I couldn't cancel that booking."
    
        elif text.lower().strip() == "no":
            reset_conversation()
            conversation["selected_booking_id"] = None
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
                conversation["awaiting_slots"] = True
                return (
                "Sorry, that booking time is unavailable or invalid. What other time would you prefer?")
            reset_conversation()
            return (f"booking confirmed for {slots['sport']} on the {slots['date']} at {slots['time']}")
        elif lower_text == "no":
            reset_conversation()
            return("booking request cancelled. How can I help?")
        return "Please answer with yes or no only. Do you want to confirm the booking?"


    # Check for highly relevant informational questions
    answer = answer_question(text, threshold=0.85)

    if answer is not None:
        return answer

    #classify the intent of the user input
    intent, confidence = predict_intent(text)
    #print(f"DEBUG: Intent = {intent}, Confidence = {confidence:.3f}")

    if intent == "HELP":
        return (
            "I can help you book sports courts, check availability, "
            "cancel reservations, and view your bookings. "
            "What would you like to do?"
        )

    if intent == "SMALL_TALK":
        response = handle_small_talk(text)

        if response is not None:
            return response

        return "Sorry, I didn't understand. Could you rephrase that?"
    
        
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
            return personalised_response("You don't have any bookings to cancel.")
    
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
        if conversation["name"] is None:
            conversation["awaiting_name"] = True
            conversation["state"] = "AWAITING_VIEW_NAME"
            return "What is your name so I can find your bookings?"
        return handle_view_bookings()

    if intent == "INFORMATIONS" or intent is None:
        answer = answer_question(user_input)

        if answer is not None:
         return answer

    if intent is None:
        response = handle_small_talk(text)

        if response is not None:
            return response

    return "Sorry, I didn't understand. Could you rephrase that?"

# add name to the response if provided
def personalised_response(message):
    name = conversation["name"]

    if name:
        return f"{name}, {message}"

    return message
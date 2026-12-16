from conversation import chatbot_response

def main():
    print("Welcome to CourtBooker, your Sports Centre assistant!")
    print("I can help you book a court, check availability, view or cancel bookings,")
    print("and answer questions about the centre.")
    print("Type 'help' for available actions or 'exit' to quit.\n")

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
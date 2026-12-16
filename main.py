from conversation import chatbot_response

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
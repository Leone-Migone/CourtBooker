import re
from datetime import datetime, timedelta

SPORTS = ["tennis", "badminton", "football"]

NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5
}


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

    #look for date in dd/mm/yyyy format
    date_match = re.search(r"\b\d{1,2}/\d{1,2}/\d{4}\b", text)

    if date_match:
        try:
            parsed_date = datetime.strptime(
                date_match.group(), "%d/%m/%Y"
            ).date()

            slots["date"] = parsed_date.isoformat()

        except ValueError:
            slots["date"] = None

    #tomorrow, today, or weekday names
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

    # if duration found, convert it to minutes if needed, and store in slots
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

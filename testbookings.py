
from bookings import (
    create_booking,
    check_availability,
    get_bookings,
    cancel_booking
)
from datetime import date, timedelta

# Manual test using the bookings database run separately from main.py

tomorrow = (date.today() + timedelta(days=1)).isoformat()

# Create a booking
booking_id = create_booking(
    "Leo", "tennis", tomorrow, "17:00", 60
)

print("Booking ID:", booking_id)

# Check overlapping availability
print("17:30 available:",
      check_availability("tennis", tomorrow, "17:30", 60))

# Check a later time
print("18:00 available:",
      check_availability("tennis", tomorrow, "18:00", 60))

# View bookings
print("Bookings:", get_bookings("Leo"))

# Cancel booking
if booking_id is not None:
    print("Cancelled:", cancel_booking(booking_id, "Leo"))


import sqlite3
from datetime import datetime, timedelta, time as d_time
from pathlib import Path



DB_PATH = Path(__file__).resolve().parent / "data" / "bookings.db"
SPORTS = {"tennis", "badminton", "football"}


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH, timeout=10)


def init_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS bookings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                sport TEXT NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT NOT NULL
            )
        """)


def get_interval(date, time, duration):
    start = datetime.fromisoformat(f"{date}T{time}")
    end = start + timedelta(minutes=duration)
    return start, end


def validate_request(sport, date, time, duration):
    if sport not in SPORTS:
        return False

    if duration not in (60, 120):
        return False

    try:
        start, end = get_interval(date, time, duration)
    except (ValueError, TypeError):
        return False

    if start <= datetime.now():
        return False
        
    # Do not allow bookings extending into the next day
    if end.date() != start.date():
        return False

    # Check if the booking is within operating hours 9 AM to 8 PM
    if start.time() < d_time(9, 0):
        return False

    if end.time() > d_time(20, 0):
        return False
    return True


def has_overlap(conn, sport, start, end):
    # A booking overlaps if:
    # existing_start < new_end AND existing_end > new_start
    cursor = conn.execute("""
        SELECT 1 FROM bookings
        WHERE sport = ?
          AND start_time < ?
          AND end_time > ?
        LIMIT 1
    """, (
        sport,
        end.isoformat(timespec="minutes"),
        start.isoformat(timespec="minutes")
    ))

    return cursor.fetchone() is not None


def check_availability(sport, date, time, duration):
    if not validate_request(sport, date, time, duration):
        return False

    start, end = get_interval(date, time, duration)

    with get_connection() as conn:
        return not has_overlap(conn, sport, start, end)


def create_booking(name, sport, date, time, duration):
    if not name or not name.strip():
        return None

    if not validate_request(sport, date, time, duration):
        return None

    start, end = get_interval(date, time, duration)

    with get_connection() as conn:
        # Lock before checking availability and inserting
        conn.execute("BEGIN IMMEDIATE")

        if has_overlap(conn, sport, start, end):
            return None

        cursor = conn.execute("""
            INSERT INTO bookings
                (name, sport, start_time, end_time)
            VALUES (?, ?, ?, ?)
        """, (
            name.strip(),
            sport,
            start.isoformat(timespec="minutes"),
            end.isoformat(timespec="minutes")
        ))

        booking_id = cursor.lastrowid

    return booking_id


def get_bookings(name):
    if not name:
        return []

    with get_connection() as conn:
        conn.row_factory = sqlite3.Row

        cursor = conn.execute("""
            SELECT * FROM bookings
            WHERE name = ? COLLATE NOCASE
            ORDER BY start_time
        """, (name,))

        return [dict(row) for row in cursor.fetchall()]


def cancel_booking(booking_id, name):
    if not name:
        return False

    with get_connection() as conn:
        cursor = conn.execute("""
            DELETE FROM bookings
            WHERE id = ?
              AND name = ? COLLATE NOCASE
        """, (booking_id, name))

        return cursor.rowcount > 0


# Create the table if it doesn't exist
init_database()

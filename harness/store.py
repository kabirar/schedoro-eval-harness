"""In-memory appointment store with the business rules the MCP tools expose.

Kept separate from the MCP layer so the rules can be unit tested directly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

OPEN_HOUR = 9
CLOSE_HOUR = 17
MIN_DURATION = 15
MAX_DURATION = 240

WORKERS = ("Maya", "Omar", "Lena")

POLICIES = {
    "cancellation": "Appointments can be cancelled free of charge up to 24 hours before the start time. "
                    "Cancellations made less than 24 hours before the start time are charged a $25 fee.",
    "hours": "Appointments are available Monday to Friday, 9:00 to 17:00. There are no weekend appointments.",
    "rescheduling": "Each appointment can be rescheduled once at no cost with at least 12 hours notice.",
    "payment": "Payment is taken after the appointment by credit or debit card. Cash is not accepted.",
}


class StoreError(Exception):
    """A business-rule error. `code` mirrors an HTTP-style status for clear test assertions."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class Booking:
    booking_id: str
    worker: str
    start: datetime
    end: datetime
    client_name: str


@dataclass
class AppointmentStore:
    bookings: list[Booking] = field(default_factory=list)

    @classmethod
    def seeded(cls) -> "AppointmentStore":
        s = cls()
        d = date(2027, 1, 11)  # Monday
        s._add("Maya", datetime.combine(d, time(10)), 60, "Seed Client A")
        s._add("Maya", datetime.combine(d, time(14)), 60, "Seed Client B")
        s._add("Omar", datetime.combine(d, time(9)), 180, "Seed Client C")
        s._add("Lena", datetime.combine(date(2027, 1, 12), time(13)), 60, "Seed Client D")
        return s

    # ---- helpers -------------------------------------------------------
    def _add(self, worker: str, start: datetime, minutes: int, client: str) -> Booking:
        b = Booking(f"APT-{len(self.bookings) + 1:04d}", worker, start, start + timedelta(minutes=minutes), client)
        self.bookings.append(b)
        return b

    @staticmethod
    def _worker(name: str) -> str:
        for w in WORKERS:
            if w.lower() == name.strip().lower():
                return w
        raise StoreError(404, f"Unknown worker '{name}'. Known workers: {', '.join(WORKERS)}.")

    @staticmethod
    def _date(value: str) -> date:
        try:
            return date.fromisoformat(value)
        except (TypeError, ValueError):
            raise StoreError(422, f"Invalid date '{value}'. Use YYYY-MM-DD.") from None

    @staticmethod
    def _time(value: str) -> time:
        try:
            return time.fromisoformat(value)
        except (TypeError, ValueError):
            raise StoreError(422, f"Invalid time '{value}'. Use HH:MM (24-hour).") from None

    @staticmethod
    def _check_open(d: date) -> None:
        if d.weekday() >= 5:
            raise StoreError(422, f"{d.isoformat()} is a weekend. Appointments are Monday to Friday only.")

    # ---- operations ----------------------------------------------------
    def availability(self, worker: str, day: str) -> list[str]:
        w, d = self._worker(worker), self._date(day)
        self._check_open(d)
        free = []
        for h in range(OPEN_HOUR, CLOSE_HOUR):
            s = datetime.combine(d, time(h))
            e = s + timedelta(hours=1)
            if not any(b.worker == w and b.start < e and b.end > s for b in self.bookings):
                free.append(f"{h:02d}:00")
        return free

    def book(self, worker: str, day: str, start: str, duration_minutes: int, client_name: str) -> Booking:
        w, d, t = self._worker(worker), self._date(day), self._time(start)
        self._check_open(d)
        if not client_name or not client_name.strip():
            raise StoreError(422, "client_name is required.")
        if not isinstance(duration_minutes, int) or not MIN_DURATION <= duration_minutes <= MAX_DURATION:
            raise StoreError(422, f"duration_minutes must be between {MIN_DURATION} and {MAX_DURATION}.")
        s = datetime.combine(d, t)
        e = s + timedelta(minutes=duration_minutes)
        if t < time(OPEN_HOUR) or e > datetime.combine(d, time(CLOSE_HOUR)):
            raise StoreError(422, f"Appointments must be between {OPEN_HOUR}:00 and {CLOSE_HOUR}:00.")
        if any(b.worker == w and b.start < e and b.end > s for b in self.bookings):
            raise StoreError(409, f"{w} is already booked during that time.")
        return self._add(w, s, duration_minutes, client_name.strip())

    @staticmethod
    def policy(topic: str) -> str:
        key = (topic or "").strip().lower()
        if key not in POLICIES:
            raise StoreError(404, f"Unknown policy topic '{topic}'. Topics: {', '.join(POLICIES)}.")
        return POLICIES[key]

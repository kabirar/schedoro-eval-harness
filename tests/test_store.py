import pytest

from harness.store import AppointmentStore, StoreError


def test_availability_excludes_existing_bookings(store):
    assert store.availability("Maya", "2027-01-11") == ["09:00", "11:00", "12:00", "13:00", "15:00", "16:00"]


def test_worker_names_are_case_insensitive(store):
    assert store.availability("omar", "2027-01-11")[0] == "12:00"


@pytest.mark.parametrize("call, code", [
    (lambda s: s.availability("Bob", "2027-01-11"), 404),
    (lambda s: s.availability("Maya", "11/01/2027"), 422),
    (lambda s: s.availability("Maya", "2027-01-16"), 422),            # Saturday
    (lambda s: s.book("Omar", "2027-01-11", "10:00", 60, "X"), 409),  # double booking
    (lambda s: s.book("Lena", "2027-01-13", "16:30", 60, "X"), 422),  # ends after close
    (lambda s: s.book("Lena", "2027-01-13", "08:00", 60, "X"), 422),  # before open
    (lambda s: s.book("Lena", "2027-01-13", "10:00", 300, "X"), 422), # too long
    (lambda s: s.book("Lena", "2027-01-13", "10:00", 60, "  "), 422), # missing name
    (lambda s: s.book("Lena", "2027-01-13", "10am", 60, "X"), 422),   # bad time format
    (lambda s: s.policy("refunds"), 404),
])
def test_rule_violations_raise_specific_codes(store, call, code):
    with pytest.raises(StoreError) as e:
        call(store)
    assert e.value.code == code


def test_booking_blocks_the_slot_for_later_requests(store):
    b = store.book("Lena", "2027-01-13", "10:00", 90, "Priya Shah")
    assert b.booking_id.startswith("APT-")
    assert "10:00" not in store.availability("Lena", "2027-01-13")
    assert "11:00" not in store.availability("Lena", "2027-01-13")  # 90 minutes overlaps 11:00
    with pytest.raises(StoreError):
        store.book("Lena", "2027-01-13", "11:00", 30, "Someone Else")


def test_adjacent_bookings_do_not_clash(store):
    store.book("Maya", "2027-01-11", "11:00", 60, "Back To Back")  # Maya has 10:00-11:00 already


def test_seeded_stores_are_independent():
    a, b = AppointmentStore.seeded(), AppointmentStore.seeded()
    a.book("Lena", "2027-01-13", "10:00", 60, "Only In A")
    assert "10:00" in b.availability("Lena", "2027-01-13")

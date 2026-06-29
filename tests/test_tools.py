from campusguide.tools import calculate_days_until_raw, lookup_office_raw, lookup_program_raw


def test_calculate_days_until_raw():
    result = calculate_days_until_raw("2030-01-01")
    assert "days" in result or "today" in result


def test_lookup_office_raw():
    result = lookup_office_raw("bursar")
    assert "Bursar" in result


def test_lookup_program_raw():
    result = lookup_program_raw("Data Science core courses")
    assert "Data Science" in result

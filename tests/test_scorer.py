from fraud_stream.scorer import OPEN_FOR, OpenPeriods


def test_a_new_scorer_reads_only_the_periods_still_open():
    periods = OpenPeriods()
    assert periods.begin(7) == 7  # nothing seen: nothing to read again
    for offset in range(5_000):
        periods.add("0-41", offset)
    assert periods.begin(5_000) == 0
    for offset in range(5_000, 6_300):  # both experiments at once, in the middle of a period
        periods.add("burst", offset)
    assert periods.begin(6_300) == 0
    for offset in range(6_300, 6_200 + OPEN_FOR):
        periods.add("0-42", offset)
    assert periods.begin(6_200 + OPEN_FOR) == 5_000  # the first period is over, the experiments only just
    for offset in range(6_200 + OPEN_FOR, 60_000):
        periods.add("0-42", offset)
    assert periods.begin(60_000) == 6_300 and list(periods.span) == ["0-42"]

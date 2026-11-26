import unittest

from reconstruct_capture import find_interruptions


def row(frame_id, timestamp_ms, available=True):
    return dict(frame_id=frame_id, timestamp_ms=timestamp_ms, available=available)


class InterruptionTests(unittest.TestCase):
    def test_wrapping_seeds_and_gap(self):
        rows = [row(0xfffffffe, 0), row(0xffffffff, 100), row(2, 400)]
        event = find_interruptions(rows, 500, True, 10)[0]
        self.assertTrue(event["reconstructable"])
        self.assertEqual(event["estimated_positions"], 2)
        self.assertEqual(event["cause"], "uncertain")

    def test_assumption_required(self):
        rows = [row(1, 0), row(2, 100), row(5, 400)]
        event = find_interruptions(rows, 500, False, 10)[0]
        self.assertFalse(event["reconstructable"])
        self.assertIsNone(event["estimated_positions"])

    def test_missing_seed_and_timestamp_only(self):
        rows = [row(1, 0), row(2, 100, False), row(5, 400), row(6, 1000)]
        events = find_interruptions(rows, 500, True, 10)
        self.assertFalse(events[1]["reconstructable"])
        self.assertEqual(events[1]["estimated_positions"], 2)
        self.assertFalse(events[2]["reconstructable"])
        self.assertIsNone(events[2]["estimated_positions"])

    def test_large_reverse_gap_is_bounded(self):
        rows = [row(10, 0), row(11, 100), row(9, 200)]
        event = find_interruptions(rows, 500, True, 60)[0]
        self.assertFalse(event["reconstructable"])
        self.assertIsNone(event["estimated_positions"])


if __name__ == "__main__":
    unittest.main()

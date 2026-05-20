"""
Tests for tracker_state.py — the ID-aware target selector that wraps
BoT-SORT (or any tracking-by-detection algorithm whose output includes
a stable per-target ID).

Track tuple format (matches what we'll produce in track.py's YOLO thread):
    (x1, y1, x2, y2, conf, track_id)

track_id == None means the underlying tracker has detected something but
has not yet promoted it to a confirmed track. We never commit to those.

Frame coordinates are pixels. Frame size is passed in so center-distance
calculations don't have to be re-derived from the frame each call.
"""

import pytest
from tracker_state import TrackerState, pick_track, _center_distance_sq


# ── Helpers ──────────────────────────────────────────────────────────────────
def make_track(x1, y1, x2, y2, conf=0.9, tid=1):
    """Build a track tuple in the agreed format."""
    return (x1, y1, x2, y2, conf, tid)


FRAME_W = 1280
FRAME_H = 720
FRAME_CX = FRAME_W // 2  # 640
FRAME_CY = FRAME_H // 2  # 360


# ── Pure helper: center distance ─────────────────────────────────────────────
class TestCenterDistance:
    def test_box_at_center_has_zero_distance(self):
        # Box centered exactly on frame center
        d = _center_distance_sq(630, 350, 650, 370, FRAME_W, FRAME_H)
        assert d == 0

    def test_box_in_corner_has_large_distance(self):
        d_corner = _center_distance_sq(0, 0, 50, 50, FRAME_W, FRAME_H)
        d_near = _center_distance_sq(630, 350, 650, 370, FRAME_W, FRAME_H)
        assert d_corner > d_near

    def test_distance_is_symmetric_about_center(self):
        # Equal offset left vs right → equal distance
        d_left = _center_distance_sq(100, 350, 200, 370, FRAME_W, FRAME_H)
        d_right = _center_distance_sq(1080, 350, 1180, 370, FRAME_W, FRAME_H)
        assert d_left == d_right


# ── Empty / edge inputs ──────────────────────────────────────────────────────
class TestEmptyInput:
    def test_no_tracks_returns_none(self):
        state = TrackerState()
        assert pick_track([], state, FRAME_W, FRAME_H) is None

    def test_no_tracks_does_not_increment_miss_counter_when_unlocked(self):
        # If we never had a lock, missing frames are not "misses" of anything
        state = TrackerState()
        pick_track([], state, FRAME_W, FRAME_H)
        assert state.miss_count == 0
        assert state.committed_id is None


# ── tentative (track_id=None) handling ───────────────────────────────────────
class TestTentativeTracks:
    def test_track_id_none_never_committed(self):
        state = TrackerState()
        tentative = make_track(630, 350, 650, 370, tid=None)
        result = pick_track([tentative], state, FRAME_W, FRAME_H)
        # We may return it for display purposes, but must NOT commit
        assert state.committed_id is None

    def test_tentative_track_alongside_confirmed_picks_confirmed(self):
        state = TrackerState()
        tentative = make_track(100, 100, 150, 150, tid=None)
        confirmed = make_track(500, 300, 600, 400, tid=7)
        result = pick_track([tentative, confirmed], state, FRAME_W, FRAME_H)
        assert result is not None
        assert result[5] == 7
        assert state.committed_id == 7

    def test_all_tentative_returns_none_box_for_steering(self):
        # If nothing is confirmed, return None so the camera doesn't chase
        # something the tracker isn't sure about yet
        state = TrackerState()
        tentatives = [
            make_track(100, 100, 150, 150, tid=None),
            make_track(500, 300, 600, 400, tid=None),
        ]
        result = pick_track(tentatives, state, FRAME_W, FRAME_H)
        assert result is None
        assert state.committed_id is None


# ── Initial selection: closest to center ─────────────────────────────────────
class TestInitialSelection:
    def test_single_track_gets_committed(self):
        state = TrackerState()
        track = make_track(500, 300, 600, 400, tid=42)
        result = pick_track([track], state, FRAME_W, FRAME_H)
        assert result == track
        assert state.committed_id == 42

    def test_closest_to_center_wins_over_largest(self):
        # User's pick: "closest to frame center (assumes you aimed first)"
        # A huge box in the corner should LOSE to a small box at center.
        state = TrackerState()
        huge_corner = make_track(0, 0, 400, 400, tid=1)         # big, far from center
        small_center = make_track(630, 350, 660, 380, tid=2)    # small, dead center
        result = pick_track([huge_corner, small_center], state, FRAME_W, FRAME_H)
        assert result[5] == 2
        assert state.committed_id == 2

    def test_closest_to_center_with_three_candidates(self):
        state = TrackerState()
        t1 = make_track(100, 100, 200, 200, tid=1)   # top-left area
        t2 = make_track(600, 340, 700, 400, tid=2)   # near center
        t3 = make_track(1100, 600, 1200, 700, tid=3) # bottom-right
        result = pick_track([t1, t2, t3], state, FRAME_W, FRAME_H)
        assert result[5] == 2


# ── Identity stability: stay locked once committed ───────────────────────────
class TestIdentityStability:
    def test_stays_with_committed_id_when_present(self):
        state = TrackerState(committed_id=5)
        committed = make_track(100, 100, 200, 200, tid=5)   # off-center
        center = make_track(630, 350, 660, 380, tid=99)     # at center, different ID
        result = pick_track([committed, center], state, FRAME_W, FRAME_H)
        assert result[5] == 5
        assert state.committed_id == 5
        assert state.miss_count == 0  # not a miss — we found it

    def test_stays_with_committed_even_if_huge_intruder_appears(self):
        # The "two planes" scenario — another plane enters the frame and
        # is bigger / more central. We must NOT switch.
        state = TrackerState(committed_id=3)
        ours = make_track(700, 400, 750, 450, tid=3)              # small, off-center
        intruder = make_track(500, 300, 800, 600, tid=99)         # huge, near center
        result = pick_track([ours, intruder], state, FRAME_W, FRAME_H)
        assert result[5] == 3

    def test_committed_id_present_resets_miss_counter(self):
        state = TrackerState(committed_id=5, miss_count=10)
        track = make_track(500, 300, 600, 400, tid=5)
        pick_track([track], state, FRAME_W, FRAME_H)
        assert state.miss_count == 0


# ── Coast period (45 frames) when committed ID is missing ────────────────────
class TestCoastingBehavior:
    def test_committed_missing_increments_miss_counter(self):
        state = TrackerState(committed_id=5, miss_count=0)
        other = make_track(500, 300, 600, 400, tid=99)
        result = pick_track([other], state, FRAME_W, FRAME_H)
        # During coast: return None for steering, keep committed_id
        assert result is None
        assert state.committed_id == 5
        assert state.miss_count == 1

    def test_committed_missing_for_few_frames_does_not_reacquire(self):
        state = TrackerState(committed_id=5, miss_count=0)
        other = make_track(500, 300, 600, 400, tid=99)
        for _ in range(10):
            pick_track([other], state, FRAME_W, FRAME_H)
        # Still coasting — haven't given up yet
        assert state.committed_id == 5
        assert state.miss_count == 10

    def test_empty_input_during_coast_also_counts_as_miss(self):
        state = TrackerState(committed_id=5, miss_count=0)
        for _ in range(5):
            pick_track([], state, FRAME_W, FRAME_H)
        assert state.miss_count == 5
        assert state.committed_id == 5

    def test_committed_reappears_within_coast_resumes_lock(self):
        # 30 frames missing, then it comes back — should re-lock seamlessly
        state = TrackerState(committed_id=5, miss_count=0)
        other = make_track(500, 300, 600, 400, tid=99)
        for _ in range(30):
            pick_track([other], state, FRAME_W, FRAME_H)
        assert state.committed_id == 5
        assert state.miss_count == 30

        # Now our target reappears
        ours = make_track(700, 400, 800, 500, tid=5)
        result = pick_track([ours, other], state, FRAME_W, FRAME_H)
        assert result[5] == 5
        assert state.miss_count == 0


# ── Re-acquisition after coast timeout ───────────────────────────────────────
class TestReacquisition:
    def test_after_45_misses_releases_committed_id(self):
        state = TrackerState(committed_id=5, miss_count=44, coast_frames=45)
        other = make_track(500, 300, 600, 400, tid=99)
        # 45th miss — should release the old commitment
        result = pick_track([other], state, FRAME_W, FRAME_H)
        # Re-acquired on the new candidate (closest to center)
        assert state.committed_id == 99
        assert result[5] == 99
        assert state.miss_count == 0

    def test_after_release_picks_closest_to_center_again(self):
        # After coast expires with multiple candidates → closest-to-center policy
        state = TrackerState(committed_id=5, miss_count=44, coast_frames=45)
        corner = make_track(0, 0, 200, 200, tid=10)
        center = make_track(630, 350, 660, 380, tid=20)
        result = pick_track([corner, center], state, FRAME_W, FRAME_H)
        assert result[5] == 20
        assert state.committed_id == 20

    def test_coast_timeout_with_empty_input_releases_lock(self):
        state = TrackerState(committed_id=5, miss_count=44, coast_frames=45)
        result = pick_track([], state, FRAME_W, FRAME_H)
        # Lock released, but no new candidate to commit to
        assert state.committed_id is None
        assert state.miss_count == 0
        assert result is None

    def test_custom_coast_frames_respected(self):
        state = TrackerState(committed_id=5, miss_count=0, coast_frames=10)
        other = make_track(500, 300, 600, 400, tid=99)
        for _ in range(10):
            pick_track([other], state, FRAME_W, FRAME_H)
        # On the 10th miss, the lock releases
        assert state.committed_id == 99


# ── Reset behavior ───────────────────────────────────────────────────────────
class TestReset:
    def test_reset_clears_committed_and_miss(self):
        state = TrackerState(committed_id=5, miss_count=20)
        state.reset()
        assert state.committed_id is None
        assert state.miss_count == 0

    def test_reset_preserves_coast_frames_config(self):
        # coast_frames is config, not runtime state — survives reset
        state = TrackerState(committed_id=5, miss_count=20, coast_frames=90)
        state.reset()
        assert state.coast_frames == 90

    def test_after_reset_acts_like_fresh_state(self):
        state = TrackerState(committed_id=5, miss_count=20)
        state.reset()
        track = make_track(500, 300, 600, 400, tid=42)
        result = pick_track([track], state, FRAME_W, FRAME_H)
        assert result[5] == 42
        assert state.committed_id == 42


# ── Determinism ──────────────────────────────────────────────────────────────
class TestDeterminism:
    def test_same_input_same_output(self):
        # No hidden state in pick_track (other than what we pass in) →
        # two fresh states given identical inputs must produce identical outputs.
        tracks = [
            make_track(100, 100, 200, 200, tid=1),
            make_track(630, 350, 660, 380, tid=2),
            make_track(1100, 600, 1200, 700, tid=3),
        ]
        s1 = TrackerState()
        s2 = TrackerState()
        r1 = pick_track(tracks, s1, FRAME_W, FRAME_H)
        r2 = pick_track(tracks, s2, FRAME_W, FRAME_H)
        assert r1 == r2
        assert s1.committed_id == s2.committed_id

    def test_track_order_does_not_affect_selection(self):
        # Closest-to-center should win regardless of input order
        s1 = TrackerState()
        s2 = TrackerState()
        a = make_track(0, 0, 100, 100, tid=1)
        b = make_track(630, 350, 660, 380, tid=2)
        c = make_track(1180, 700, 1200, 710, tid=3)
        r1 = pick_track([a, b, c], s1, FRAME_W, FRAME_H)
        r2 = pick_track([c, a, b], s2, FRAME_W, FRAME_H)
        assert r1[5] == r2[5] == 2


# ── Defaults ─────────────────────────────────────────────────────────────────
class TestDefaults:
    def test_default_coast_frames_is_45(self):
        # Per the design decision: medium coast (~1.5s @ 30fps = 45 frames)
        state = TrackerState()
        assert state.coast_frames == 45

    def test_default_committed_id_is_none(self):
        assert TrackerState().committed_id is None

    def test_default_miss_count_is_zero(self):
        assert TrackerState().miss_count == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

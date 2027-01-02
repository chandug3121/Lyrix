import pytest

from lyrix.domain.errors import AlignmentError
from lyrix.domain.values import Phrase
from lyrix.stages.align import LyricAligner, fit_phrases, parse_lyrics

PHRASES = [Phrase(10, 14), Phrase(15, 19), Phrase(25, 29), Phrase(30, 34)]


def test_parse_reads_timestamps_and_skips_blank_lines():
    lines = parse_lyrics("[00:12.5] మొదటి\n\n  రెండవ  \n[01:02] మూడవ\n[00:20]   \n")
    assert [(l.text, l.timestamp) for l in lines] == [("మొదటి", 12.5), ("రెండవ", None), ("మూడవ", 62.0)]


def test_parse_rejects_bad_seconds():
    with pytest.raises(AlignmentError):
        parse_lyrics("[00:75] wrong")


def test_fit_phrases_merges_smallest_gap_first():
    merged = fit_phrases(3, PHRASES)
    assert merged == [Phrase(10, 19), Phrase(25, 29), Phrase(30, 34)] or merged == [
        Phrase(10, 14), Phrase(15, 19), Phrase(25, 34)
    ]
    assert len(fit_phrases(1, PHRASES)) == 1
    assert fit_phrases(1, PHRASES)[0] == Phrase(10, 34)


def test_fit_phrases_splits_longest():
    out = fit_phrases(3, [Phrase(0, 2), Phrase(5, 13)])
    assert out == [Phrase(0, 2), Phrase(5, 9), Phrase(9, 13)]


def test_one_line_per_phrase():
    lines = LyricAligner().align("a\nb\nc\nd", PHRASES, 40)
    assert [(l.text, l.start) for l in lines] == [("a", 10), ("b", 15), ("c", 25), ("d", 30)]
    assert lines[0].end == 14


def test_more_lines_than_phrases_splits():
    lines = LyricAligner().align("\n".join("abcde"), PHRASES, 40)
    assert len(lines) == 5
    assert all(l.length >= 0.4 for l in lines)
    starts = [l.start for l in lines]
    assert starts == sorted(starts)


def test_timestamp_anchor_and_untimed_runs():
    lines = LyricAligner().align("intro line\n[00:25] anchored\nafter", PHRASES, 40)
    by_text = {l.text: l for l in lines}
    assert by_text["anchored"].start == 25
    assert by_text["anchored"].end == 29
    assert by_text["intro line"].start == 10  # uses phrases before the anchor
    assert by_text["after"].start == 30


def test_no_phrases_falls_back_to_even_split():
    lines = LyricAligner().align("a\nb", [], 10)
    assert [(l.start, l.end) for l in lines] == [(0, 4.85), (5, 10)]


def test_lines_never_overlap():
    lines = LyricAligner().align("\n".join("abcdefgh"), PHRASES, 40)
    for a, b in zip(lines, lines[1:]):
        assert a.end <= b.start


def test_errors():
    al = LyricAligner()
    with pytest.raises(AlignmentError):
        al.align("   \n", PHRASES, 40)
    with pytest.raises(AlignmentError):
        al.align("[05:00] too late", PHRASES, 40)
    with pytest.raises(AlignmentError):
        al.align("x", PHRASES, 0)


def test_plan_keeps_each_lines_place_in_the_lyrics():
    al = LyricAligner()
    lyrics = "[00:25] typed first\n[00:10] typed second\nlast"
    plan = al.plan(lyrics, PHRASES, 40)
    assert [(p.index, p.line.text, p.stamped) for p in plan] == [
        (1, "typed second", True),
        (2, "last", False),
        (0, "typed first", True),
    ]
    assert [p.line for p in plan] == al.align(lyrics, PHRASES, 40)

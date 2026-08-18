"""Where an answer is cut, and what is thrown away before it is spoken.

Pure text, no audio, no network -- and the layer most likely to be wrong in a way
nobody notices until they hear it. Every case here is something a voice gets
audibly wrong when the splitter is naive: ``config.yaml`` read as two sentences,
``1.5`` with a full stop in the middle of it, a URL spelled out, a row of dashes
pronounced, half an answer silently skipped because it was inside a code fence.

The other half is the pacing rules. A one-word sentence costs a whole round trip to
the provider, so it is merged into its neighbour; a paragraph with no full stop at
all would be several seconds of silence before the first word, so it is broken at
its own commas. Both are asserted here rather than left to be noticed in the field.
"""

from __future__ import annotations

from deskagent.speech.tts.sentences import (
    MAX_SENTENCE_CHARS,
    MIN_SENTENCE_CHARS,
    into_sentences,
    speakable,
)


# ---------------------------------------------------------------------------
# Splitting where a sentence really ends
# ---------------------------------------------------------------------------
class TestSentenceBoundaries:
    def test_splits_at_a_full_stop_followed_by_a_space(self) -> None:
        pieces = into_sentences(
            "Tekan tombol CUE untuk menandai awal lagu. Lalu geser crossfader itu ke kanan sedikit."
        )

        assert len(pieces) == 2
        assert pieces[0].endswith("lagu.")
        assert pieces[1].startswith("Lalu")

    def test_keeps_a_file_name_in_one_piece(self) -> None:
        # The bug this exists for: "config" and "yaml" spoken as two sentences,
        # with a request and a gap between them.
        assert into_sentences("Open config.yaml and change the voice to something else.") == (
            "Open config.yaml and change the voice to something else.",
        )

    def test_keeps_a_decimal_number_in_one_piece(self) -> None:
        assert len(into_sentences("The speed is 1.5 times faster than it was before now.")) == 1

    def test_keeps_a_url_in_one_piece(self) -> None:
        text = "Baca https://example.com/docs/index.html untuk keterangan lengkapnya."
        assert len(into_sentences(text)) == 1

    def test_does_not_split_after_an_abbreviation(self) -> None:
        assert len(into_sentences("Ask Dr. Smith about the crossfader curve settings today.")) == 1

    def test_does_not_split_after_an_initial(self) -> None:
        assert len(into_sentences("It was written by J. R. Tolkien a very long time ago.")) == 1

    def test_does_not_split_after_an_indonesian_abbreviation(self) -> None:
        # dll. genuinely ends sentences too; joining two is worse pacing, while
        # splitting one is an audible stutter. The list errs this way on purpose.
        text = "Ada tombol play, cue, sync, dll. Semuanya ada di bawah deck kiri."
        assert len(into_sentences(text)) == 1

    def test_a_run_of_terminators_ends_one_sentence(self) -> None:
        pieces = into_sentences(
            "Tunggu dulu jangan buru buru dipencet... lalu tekan tombol yang merah itu."
        )

        assert len(pieces) == 2
        assert pieces[0].endswith("...")

    def test_cjk_punctuation_ends_a_sentence_without_a_space(self) -> None:
        # Written with no following whitespace, so the whitespace rule alone would
        # leave a Japanese answer as one enormous piece.
        pieces = into_sentences(
            "この音量スライダーは左右のデッキの音を調整します。次にこの赤いボタンを押して再生を始めてください。"
        )

        assert len(pieces) == 2
        assert pieces[0].endswith("。")

    def test_a_line_break_ends_a_piece_without_any_full_stop(self) -> None:
        # How a model writes a list: no punctuation, but every item is a boundary.
        pieces = into_sentences(
            "- Tombol play menjalankan lagu di deck\n- Tombol cue menandai posisi awal"
        )

        assert len(pieces) == 2
        assert "play" in pieces[0]
        assert "cue" in pieces[1]


# ---------------------------------------------------------------------------
# Markup that must not be read out loud
# ---------------------------------------------------------------------------
class TestSpeakable:
    def test_removes_markup_and_keeps_the_words(self) -> None:
        spoken = speakable(
            "## Deck kiri\n"
            "- **Play** menjalankan lagu\n"
            "- `CUE` menandai posisi\n"
            "See [the docs](https://example.com/d) for more.\n"
        )

        assert "Play menjalankan lagu" in spoken
        assert "CUE menandai posisi" in spoken
        assert "See the docs for more." in spoken
        for noise in ("**", "##", "`", "[", "](", "https://"):
            assert noise not in spoken

    def test_keeps_the_contents_of_a_code_fence(self) -> None:
        # Skipping it silently would leave out the part of the answer the user
        # most needs, which is worse than reading a key name aloud.
        spoken = speakable("Run this:\n```bash\ndeskagent listen\n```\nThen talk.")

        assert "deskagent listen" in spoken
        assert "```" not in spoken
        assert "bash" not in spoken

    def test_drops_lines_that_are_only_decoration(self) -> None:
        assert speakable("Satu\n---\n***\n| --- | --- |\nDua") == "Satu\nDua"

    def test_keeps_snake_case_and_emphasis_apart(self) -> None:
        spoken = speakable("Set *output_device* in the config, not _the other one_.")

        assert "output_device" in spoken
        assert "the other one" in spoken
        assert "*" not in spoken

    def test_collapses_runs_of_whitespace_per_line(self) -> None:
        assert speakable("Satu     dua\n\n\n   tiga  ") == "Satu dua\ntiga"

    def test_nothing_speakable_is_empty(self) -> None:
        assert speakable("   \n**  **\n---\n") == ""
        assert into_sentences("   \n**  **\n---\n") == ()
        assert into_sentences("") == ()


# ---------------------------------------------------------------------------
# Pacing: how long a piece may be, and how short
# ---------------------------------------------------------------------------
class TestLength:
    def test_no_piece_is_longer_than_the_limit(self) -> None:
        text = (
            "Kalau kamu mau mengatur ulang tempo lagu di deck kiri, "
            "pertama tekan tombol sync supaya beat-nya sejajar, "
            "lalu geser pitch fader sedikit sampai angkanya pas, "
            "dan terakhir dengarkan lewat headphone sebelum kamu naikkan volumenya."
        )

        for piece in into_sentences(text, max_chars=60):
            assert len(piece) <= 60

    def test_a_long_piece_breaks_at_its_own_pause(self) -> None:
        text = (
            "Pertama tekan tombol sync supaya beat-nya sejajar, "
            "lalu geser pitch fader sampai angkanya pas benar"
        )
        pieces = into_sentences(text, max_chars=60)

        assert len(pieces) == 2
        # The comma stays with the first half, so the pause lands where the
        # writing already had one.
        assert pieces[0].endswith(",")

    def test_an_unbreakable_run_is_cut_rather_than_dropped(self) -> None:
        # No spaces to break at: cutting mid-word is less bad than losing words.
        pieces = into_sentences("A" * 250)

        assert all(len(piece) <= MAX_SENTENCE_CHARS for piece in pieces)
        assert "".join(pieces) == "A" * 250

    def test_a_short_piece_is_merged_into_its_neighbour(self) -> None:
        # "Ya." on its own would cost a whole round trip to the provider.
        pieces = into_sentences("Ya. Tombol itu memang untuk mengatur volume deck kiri.")

        assert len(pieces) == 1
        assert pieces[0].startswith("Ya.")

    def test_a_short_last_piece_is_merged_backwards(self) -> None:
        pieces = into_sentences(
            "Tombol itu memang untuk mengatur volume deck kiri sekarang. Coba dulu."
        )

        assert len(pieces) == 1
        assert pieces[0].endswith("Coba dulu.")

    def test_merging_never_pushes_a_piece_over_the_limit(self) -> None:
        # The trailing merge is the one that used to: a short final piece was
        # joined backwards without checking what it was joined to.
        text = "x" * 58 + ". Ya."
        pieces = into_sentences(text, max_chars=60)

        assert len(pieces) == 2
        assert all(len(piece) <= 60 for piece in pieces)

    def test_a_tiny_limit_still_returns_every_word(self) -> None:
        pieces = into_sentences("satu dua tiga empat lima", max_chars=1)

        assert pieces
        assert "".join(piece.replace(" ", "") for piece in pieces) == "satuduatigaempatlima"

    def test_the_floor_is_below_the_ceiling(self) -> None:
        assert MIN_SENTENCE_CHARS < MAX_SENTENCE_CHARS

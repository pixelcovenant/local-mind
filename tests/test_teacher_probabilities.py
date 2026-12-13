import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))
from teacher_probabilities import byte_targets, chat_message_targets  # noqa: E402


def piece(written: str, choices: list) -> dict:
    return {
        "bytes": list(written.encode()),
        "top_logprobs": [{"bytes": list(text.encode()), "logprob": math.log(probability)} for text, probability in choices],
    }


class ByteTargetsTest(unittest.TestCase):
    def test_first_byte_sums_choices_that_start_alike(self):
        targets = byte_targets([piece(" Paris", [(" Paris", 0.6), (" a", 0.3), ("!", 0.1)])])
        self.assertEqual(len(targets), len(" Paris"))
        self.assertAlmostEqual(targets[0][ord(" ")], 0.9)
        self.assertAlmostEqual(targets[0][ord("!")], 0.1)

    def test_later_bytes_count_only_choices_that_agree_so_far(self):
        targets = byte_targets([piece(" Paris", [(" Paris", 0.6), (" Pa", 0.2), (" a", 0.2)])])
        # After " ", the choices " Paris" and " Pa" both continue with "P";
        # " a" continues with "a".
        self.assertAlmostEqual(targets[1][ord("P")], 0.8)
        self.assertAlmostEqual(targets[1][ord("a")], 0.2)
        # After " P" only " Paris" and " Pa" agree; both say "a".
        self.assertAlmostEqual(targets[2][ord("a")], 1.0)

    def test_byte_with_one_choice_left_has_no_target(self):
        targets = byte_targets([piece(" Paris", [(" Paris", 0.6), (" Pa", 0.2), (" a", 0.2)])])
        # From "r" on only " Paris" is long enough to say anything.
        self.assertIsNone(targets[3])
        self.assertIsNone(targets[5])

    def test_targets_follow_piece_order(self):
        targets = byte_targets([piece("a", [("a", 0.5), ("b", 0.5)]), piece("c", [("c", 0.9), ("d", 0.1)])])
        self.assertEqual(len(targets), 2)
        self.assertAlmostEqual(targets[1][ord("c")], 0.9)


class ChatMessageTargetsTest(unittest.TestCase):
    def test_message_text_lines_up_with_its_targets(self):
        reply = '[{"speaker": "user", "text": "hi"}, {"speaker": "friend", "text": "yo\\nok"}]'
        # One piece per character, each with a rival choice, so every byte has a target.
        pieces = [piece(character, [(character, 0.7), ("#", 0.3)]) for character in reply]
        messages = chat_message_targets(pieces)
        self.assertEqual([speaker for speaker, _ in messages], ["user", "friend"])
        self.assertEqual(bytes(byte for byte, _ in messages[0][1]), b"hi")
        self.assertAlmostEqual(messages[0][1][0][1][ord("h")], 0.7)
        friend_bytes = bytes(byte for byte, _ in messages[1][1])
        self.assertEqual(friend_bytes, b"yo\nok")
        # The line break was written as an escape, so it has no target.
        self.assertIsNone(messages[1][1][2][1])
        self.assertAlmostEqual(messages[1][1][3][1][ord("o")], 0.7)


if __name__ == "__main__":
    unittest.main()

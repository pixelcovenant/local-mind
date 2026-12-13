"""Turns a teacher's word-piece probabilities into next-byte probabilities.

A teacher writes word pieces (tokens); our model predicts bytes. For every
piece the teacher wrote, llama-server reports the top choices it considered,
each with its log probability and its bytes. From those we work out, for each
byte of the written text, how likely the teacher thought each next byte was:

- At the first byte of a piece, every top choice votes for its own first
  byte with its probability.
- At a later byte of the piece, only the choices that agree with the bytes
  already written still count; each votes for its next byte.
- When fewer than two choices are left, the teacher said nothing useful
  about that byte, so it gets no soft target (training then uses the plain
  next byte, as for any other text).

Only the top choices are known, so the votes are scaled to add up to one.
"""

import json
import math

# Fewer remaining choices than this carry no information beyond the written byte.
LEAST_CHOICES_FOR_A_TARGET = 2


def byte_targets(pieces: list) -> list:
    """Returns one entry per written byte: a {byte: probability} dict, or None.

    pieces: the teacher's written pieces in order, each a dict with
    "bytes" (the written piece) and "top_logprobs" (a list of
    {"bytes": [...], "logprob": float} choices), as llama-server's
    /completion endpoint returns them with n_probs set.
    """
    targets = []
    for piece in pieces:
        written = piece["bytes"]
        choices = [(choice["bytes"], math.exp(choice["logprob"])) for choice in piece["top_logprobs"]]
        for offset in range(len(written)):
            targets.append(target_at(choices, written, offset))
    return targets


def target_at(choices: list, written: list, offset: int) -> dict:
    agreeing = [(choice_bytes, probability) for choice_bytes, probability in choices
                if len(choice_bytes) > offset and choice_bytes[:offset] == written[:offset]]
    if len(agreeing) < LEAST_CHOICES_FOR_A_TARGET:
        return None
    votes = {}
    for choice_bytes, probability in agreeing:
        next_byte = choice_bytes[offset]
        votes[next_byte] = votes.get(next_byte, 0.0) + probability
    total = sum(votes.values())
    return {next_byte: probability / total for next_byte, probability in votes.items()}


def chat_message_targets(pieces: list) -> list:
    """Lines up byte targets with the chat messages inside the teacher's JSON reply.

    The teacher writes a JSON list of {"speaker": ..., "text": ...}. Returns
    one entry per message: (speaker, [(text_byte, target), ...]), where the
    bytes are the message text as decoded from JSON. A character that JSON
    escaped (a line break written as backslash-n, a quote) gets no target,
    because the teacher's votes there were about the escape, not the byte.
    """
    written = []
    targets = byte_targets(pieces)
    for piece in pieces:
        written.extend(piece["bytes"])
    # Strict: a replaced bad byte would shift every later target out of line.
    text = bytes(written).decode("utf-8")
    byte_offsets = character_byte_offsets(text)
    reply_start = text.find("[")
    if reply_start < 0:
        raise ValueError("the reply has no JSON list")
    messages = []
    for speaker, value_start, value_end in json_text_values(text, reply_start):
        messages.append((speaker, decode_with_targets(targets, text, byte_offsets, value_start, value_end)))
    return messages


def json_text_values(text: str, start: int) -> list:
    """Finds each message's speaker and the character span of its "text" value."""
    decoder = json.JSONDecoder()
    messages, _ = decoder.raw_decode(text, start)
    spans = []
    search_from = start
    for message in messages:
        key_at = text.index('"text"', search_from)
        value_start = text.index('"', text.index(":", key_at)) + 1
        _, value_end = json.decoder.scanstring(text, value_start)
        spans.append((message["speaker"], value_start, value_end - 1))
        search_from = value_end
    return spans


def decode_with_targets(targets: list, text: str, byte_offsets: list, value_start: int, value_end: int) -> list:
    decoded = []
    index = value_start
    while index < value_end:
        character = text[index]
        if character == "\\":
            escape_end = index + (6 if text[index + 1] == "u" else 2)
            unescaped = json.loads('"' + text[index:escape_end] + '"')
            decoded.extend((byte, None) for byte in unescaped.encode("utf-8"))
            index = escape_end
            continue
        first_byte = byte_offsets[index]
        for offset, byte in enumerate(character.encode("utf-8")):
            decoded.append((byte, targets[first_byte + offset]))
        index += 1
    return decoded


def character_byte_offsets(text: str) -> list:
    offsets = []
    position = 0
    for character in text:
        offsets.append(position)
        position += len(character.encode("utf-8"))
    return offsets

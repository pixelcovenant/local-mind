#!/usr/bin/env python3
"""Adds the teacher chats to the PMM's conversation training file.

Reads every data/teacher_chats/<teacher>/*.jsonl written by
tools/generate_chats.py and writes, in the prepared folder:
  teacher_chats_train.bin       teacher chats for training
  teacher_chats_validation.bin  about 5% held back, to check the model is
                                learning the style and not memorising chats
  conversation_train.bin        human conversations (oasst_conversation_train.bin,
                                from tools/prepare_conversations.py) followed by
                                the teacher training chats

The chat format matches tools/prepare_conversations.py: 0x01 user turn
starts, 0x02 the model's turn starts, 0x03 turn ends, 0x00 between chats.
The conversation file is written to a temporary name and then renamed, so a
trainer that has the old file open keeps reading it unharmed; training uses
the new file after its next restart.

Usage: python3 -I tools/prepare_teacher_chats.py data/teacher_chats data/prepared
"""

import hashlib
import json
import pathlib
import sys

VALIDATION_PERCENT = 5
USER_TURN = "\x01"
ASSISTANT_TURN = "\x02"
TURN_END = "\x03"
DOCUMENT_SEPARATOR = "\x00"
CONTROL_BYTES = (USER_TURN, ASSISTANT_TURN, TURN_END, DOCUMENT_SEPARATOR)
SPEAKER_MARKERS = {"user": USER_TURN, "friend": ASSISTANT_TURN}
HUMAN_CONVERSATIONS = "oasst_conversation_train.bin"


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 1
    chats_folder = pathlib.Path(sys.argv[1])
    prepared_folder = pathlib.Path(sys.argv[2])
    human_path = prepared_folder / HUMAN_CONVERSATIONS
    if not human_path.is_file():
        print(f"No {human_path}; run tools/prepare_conversations.py first.")
        return 1

    texts = {"train": [], "validation": []}
    counts_by_teacher = {}
    for chats_path in sorted(chats_folder.glob("*/*.jsonl")):
        for line in chats_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            chat = json.loads(line)
            text = format_chat(chat["messages"])
            texts[choose_split(text)].append(text)
            counts_by_teacher[chat["teacher"]] = counts_by_teacher.get(chat["teacher"], 0) + 1

    teacher_bytes = {}
    for split_name, split_texts in texts.items():
        data = "".join(text + DOCUMENT_SEPARATOR for text in split_texts).encode("utf-8")
        write_replacing(prepared_folder / f"teacher_chats_{split_name}.bin", data)
        teacher_bytes[split_name] = data
        print(f"teacher {split_name}: {len(split_texts)} chats, {len(data) / 1e6:.2f} MB")

    human_data = human_path.read_bytes()
    write_replacing(prepared_folder / "conversation_train.bin", human_data + teacher_bytes["train"])
    share = len(teacher_bytes["train"]) / (len(human_data) + len(teacher_bytes["train"]))
    print(f"conversation_train.bin: human conversations plus teacher chats ({share:.1%} teacher)")
    print("chats per teacher: " + ", ".join(f"{name} {count}" for name, count in sorted(counts_by_teacher.items())))
    return 0


def format_chat(messages: list) -> str:
    turns = []
    for message in messages:
        text = message["text"].strip()
        for control in CONTROL_BYTES:
            text = text.replace(control, "")
        turns.append(SPEAKER_MARKERS[message["speaker"]] + text + TURN_END)
    return "".join(turns)


def choose_split(text: str) -> str:
    """By a hash of the chat itself, so a chat stays in its split every time."""
    bucket = int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % 100
    if bucket < VALIDATION_PERCENT:
        return "validation"
    return "train"


def write_replacing(path: pathlib.Path, data: bytes) -> None:
    temporary = path.with_suffix(".bin.new")
    temporary.write_bytes(data)
    temporary.replace(path)


if __name__ == "__main__":
    sys.exit(main())

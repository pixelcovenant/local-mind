#!/usr/bin/env python3
"""Turns OpenAssistant OASST2 conversation trees into the PMM's chat files.

Only English conversations are kept, and only messages written by people:
messages marked synthetic (made by a model) or deleted are left out, along
with everything below them in the tree.

Every path from a tree's first message to a leaf becomes one conversation.
Each turn is marked with control bytes the PMM learns as its chat format:
  0x01 user turn starts, 0x02 assistant turn starts, 0x03 turn ends.
Conversations are separated by a zero byte, like books.

About 5% of trees go to validation, chosen by tree id so a tree is never
split between training and validation.

Usage: python3 tools/prepare_conversations.py data/datasets/oasst2/<trees>.jsonl.gz data/prepared
Writes oasst_conversation_train.bin and conversation_validation.bin;
then run tools/prepare_teacher_chats.py to build conversation_train.bin.
"""

import gzip
import hashlib
import json
import pathlib
import sys

LANGUAGE = "en"
VALIDATION_PERCENT = 5
USER_TURN = "\x01"
ASSISTANT_TURN = "\x02"
TURN_END = "\x03"
DOCUMENT_SEPARATOR = "\x00"
CONTROL_BYTES = (USER_TURN, ASSISTANT_TURN, TURN_END, DOCUMENT_SEPARATOR)
ROLE_MARKERS = {"prompter": USER_TURN, "assistant": ASSISTANT_TURN}
# Training reads conversation_train.bin, which tools/prepare_teacher_chats.py
# builds from this file plus the teacher chats.
OUTPUT_NAMES = {"train": "oasst_conversation_train.bin", "validation": "conversation_validation.bin"}


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 1
    trees_path = pathlib.Path(sys.argv[1])
    output_folder = pathlib.Path(sys.argv[2])
    output_folder.mkdir(parents=True, exist_ok=True)

    conversations = {"train": [], "validation": []}
    with gzip.open(trees_path, "rt", encoding="utf-8") as trees_file:
        for line in trees_file:
            tree = json.loads(line)
            root = tree["prompt"]
            if root["lang"] != LANGUAGE:
                continue
            split_name = choose_split(tree["message_tree_id"])
            for path in conversation_paths(root):
                conversations[split_name].append(format_conversation(path))

    for split_name, texts in conversations.items():
        output_path = output_folder / OUTPUT_NAMES[split_name]
        data = "".join(text + DOCUMENT_SEPARATOR for text in texts).encode("utf-8")
        output_path.write_bytes(data)
        print(f"{split_name}: {len(texts)} conversations, {len(data) / 1e6:.1f} MB -> {output_path}")
    return 0


def choose_split(tree_id: str) -> str:
    bucket = int(hashlib.sha256(tree_id.encode("utf-8")).hexdigest(), 16) % 100
    if bucket < VALIDATION_PERCENT:
        return "validation"
    return "train"


def is_usable(message: dict) -> bool:
    if message.get("deleted"):
        return False
    if message.get("synthetic"):
        return False
    if message["lang"] != LANGUAGE:
        return False
    return message["role"] in ROLE_MARKERS


def conversation_paths(root: dict) -> list:
    """Every path from the root to a leaf, through usable messages only.

    A path must end with an assistant reply, so the PMM always sees a turn
    answered."""
    if not is_usable(root):
        return []
    paths = []
    stack = [[root]]
    while stack:
        path = stack.pop()
        usable_replies = [reply for reply in path[-1].get("replies", []) if is_usable(reply)]
        if not usable_replies:
            if path[-1]["role"] == "assistant":
                paths.append(path)
            continue
        for reply in usable_replies:
            stack.append(path + [reply])
    return paths


def format_conversation(path: list) -> str:
    turns = []
    for message in path:
        text = message["text"].strip()
        for control in CONTROL_BYTES:
            text = text.replace(control, "")
        turns.append(ROLE_MARKERS[message["role"]] + text + TURN_END)
    return "".join(turns)


if __name__ == "__main__":
    sys.exit(main())

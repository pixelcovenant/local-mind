#!/usr/bin/env python3
"""Asks a teacher model to write text-message chats (docs/DATA.md).

The teacher runs locally in llama-server (llama.cpp), which offers an
OpenAI-style chat endpoint on this PC only. This script starts it as its own
user service with a hard memory cap, and only when enough RAM is free: on
2026-12-12 an uncapped teacher (about 10 GB) pushed the PC out of memory and
the system's guard closed the Claude app with everything it had started.
If memory runs short now, only the teacher is stopped. It is always stopped
when the batch ends. Every chat follows the style
rules in content/teacher_chats.json and is one of its conversation kinds:
relaxed small talk, an informative answer, or a chat that switches between
the two. Chats that break the rules are dropped, and the reason is counted.
Kept chats are tagged with their teacher and kind. Topics are used in turn
(shuffled) so they do not repeat before every topic has had a go.

Usage:
  python3 -I tools/generate_chats.py <teacher name> <model file> <chat count> <output.jsonl>
  e.g. python3 -I tools/generate_chats.py gpt-oss-20b \
         data/teachers/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf 20 data/teacher_chats/gpt-oss-20b/test.jsonl

Writes <output.jsonl> (one chat per line) and <output>.txt (easy to read).
Python standard library only.
"""

import json
import pathlib
import random
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
SETTINGS_PATH = PROJECT_ROOT / "content" / "teacher_chats.json"
SERVICE_NAME = "localmind-teacher"
THINKING_END = "</think>"
# tools/teach_loop.py waits and tries again on this exit code.
NOT_ENOUGH_MEMORY_EXIT_CODE = 3
SPEAKERS = ("user", "friend")
BYTES_PER_GIGABYTE = 1024 ** 3


def main() -> int:
    if len(sys.argv) != 5:
        print(__doc__)
        return 1
    teacher = sys.argv[1]
    model_file = pathlib.Path(sys.argv[2]).resolve()
    chat_count = int(sys.argv[3])
    output_path = pathlib.Path(sys.argv[4])
    settings = json.loads(SETTINGS_PATH.read_text())
    if teacher not in settings["teachers"]:
        print(f"No settings for teacher '{teacher}' in {SETTINGS_PATH}")
        return 1
    server_settings = settings["teacher_server"] | settings["teachers"][teacher]
    if not model_file.is_file():
        print(f"No model file at {model_file}")
        return 1
    free_gigabytes = available_memory_gigabytes()
    if free_gigabytes < server_settings["least_free_memory_gigabytes"]:
        print(f"Not starting the teacher: {free_gigabytes:.1f} GB of RAM is free and it needs "
              f"{server_settings['least_free_memory_gigabytes']} GB. Close some programs or run it later.")
        return NOT_ENOUGH_MEMORY_EXIT_CODE
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # A stop request (SIGTERM) becomes an exception, so the teacher server is
    # stopped below instead of being left running.
    signal.signal(signal.SIGTERM, raise_stop_request)
    server = start_teacher_server(model_file, server_settings, output_path.parent)
    try:
        generate(teacher, chat_count, output_path, settings | {"prompt_suffix": server_settings["prompt_suffix"]}, server)
    finally:
        stop_teacher_server()
    return 0


def raise_stop_request(signal_number, frame) -> None:
    raise SystemExit(f"stopped by signal {signal_number}")


def available_memory_gigabytes() -> float:
    for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024 / BYTES_PER_GIGABYTE
    raise RuntimeError("/proc/meminfo has no MemAvailable line")


def start_teacher_server(model_file: pathlib.Path, server_settings: dict, log_folder: pathlib.Path) -> str:
    """Starts llama-server as a capped user service on the CPU and waits until it answers."""
    port = server_settings["port"]
    log_path = (log_folder / f"{SERVICE_NAME}.log").resolve()
    command = [
        "systemd-run", "--user", f"--unit={SERVICE_NAME}", "--collect", "--quiet",
        "-p", f"MemoryMax={server_settings['memory_limit_gigabytes']}G",
        "-p", f"MemorySwapMax={server_settings['swap_limit_gigabytes']}G",
        # Lowest priority: anything the owner runs gets the CPU first.
        "-p", f"Nice={server_settings['nice_level']}", "-p", f"CPUWeight={server_settings['cpu_weight']}",
        "-p", f"StandardOutput=append:{log_path}", "-p", f"StandardError=append:{log_path}",
        "llama-server", "--model", str(model_file), "--host", "127.0.0.1", "--port", str(port),
        # The graphics card stays with training.
        "--device", "none", "-ngl", "0",
        "--threads", str(server_settings["threads"]), "--ctx-size", str(server_settings["context_size"]),
        # Thinking before each chat costs minutes on the CPU and adds nothing to a chat.
        "--reasoning", server_settings["reasoning"],
    ]
    subprocess.run(command, check=True)
    server = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + server_settings["start_timeout_seconds"]
    while time.monotonic() < deadline:
        if server_is_ready(server):
            return server
        if not service_is_running():
            raise RuntimeError(f"the teacher server stopped while loading; see {log_path}")
        time.sleep(server_settings["start_check_seconds"])
    stop_teacher_server()
    raise RuntimeError(f"the teacher server did not start in time; see {log_path}")


def server_is_ready(server: str) -> bool:
    try:
        with urllib.request.urlopen(f"{server}/health", timeout=5) as response:
            return json.loads(response.read()).get("status") == "ok"
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return False


def service_is_running() -> bool:
    result = subprocess.run(["systemctl", "--user", "is-active", "--quiet", SERVICE_NAME])
    return result.returncode == 0


def stop_teacher_server() -> None:
    if service_is_running():
        subprocess.run(["systemctl", "--user", "stop", SERVICE_NAME], check=True)


def generate(teacher: str, chat_count: int, output_path: pathlib.Path, settings: dict, server: str) -> None:
    # A new seed each run, so repeated batches do not repeat their topics.
    seed = random.SystemRandom().randrange(2**32)
    print(f"seed {seed}", flush=True)
    generator = random.Random(seed)
    relaxed_topics = TopicCycle(settings["relaxed_topics"], generator)
    information_topics = TopicCycle(settings["information_topics"], generator)
    kinds = settings["conversation_kinds"]
    kept = 0
    dropped = {}
    started = time.monotonic()
    for number in range(chat_count):
        kind = generator.choices(kinds, weights=[entry["share"] for entry in kinds])[0]
        instruction = kind["instruction"].format(relaxed_topic=relaxed_topics.next(),
                                                 information_topic=information_topics.next())
        # Varying the user's mood and way of texting gives many different chats
        # from the same topics.
        instruction += " " + settings["user_description"].format(
            mood=generator.choice(settings["user_moods"]),
            texting_style=generator.choice(settings["user_texting_styles"]))
        reply = ask_teacher(server, build_prompt(settings, instruction), settings)
        chat, problem = check_chat(reply, settings)
        if problem:
            dropped[problem] = dropped.get(problem, 0) + 1
            print(f"chat {number + 1}: dropped ({problem})", flush=True)
            continue
        # Written at once, so a long run that is stopped keeps every chat so far.
        append_chat(output_path, {"teacher": teacher, "kind": kind["name"], "instruction": instruction, "messages": chat})
        kept += 1
        print(f"chat {number + 1}: kept ({len(chat)} messages, {kind['name']})", flush=True)

    minutes = (time.monotonic() - started) / 60
    print(f"\nKept {kept} of {chat_count} chats in {minutes:.1f} minutes. Dropped: {dropped or 'none'}")
    print(f"Read them in {output_path.with_suffix('.txt')}")


class TopicCycle:
    """Hands out topics in a shuffled order, reshuffling once all are used."""

    def __init__(self, topics: list, generator: random.Random):
        self.topics = list(topics)
        self.generator = generator
        self.waiting = []

    def next(self) -> str:
        if not self.waiting:
            self.waiting = list(self.topics)
            self.generator.shuffle(self.waiting)
        return self.waiting.pop()


def build_prompt(settings: dict, instruction: str) -> str:
    rules = [rule.format(fewest_turns=settings["fewest_turns"], most_turns=settings["most_turns"])
             for rule in settings["style_rules"]]
    return "\n".join(rules) + f"\n{instruction}\n" + settings["output_instructions"] + settings["prompt_suffix"]


def ask_teacher(server: str, prompt: str, settings: dict) -> str:
    body = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "temperature": settings["temperature"],
        "max_tokens": settings["max_tokens"],
        # llama-server limits the reply to this shape, so it is always valid JSON.
        "json_schema": chat_schema(settings),
    }).encode()
    request = urllib.request.Request(f"{server}/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=settings["request_timeout_seconds"]) as response:
        answer = json.loads(response.read())
    return answer["choices"][0]["message"]["content"] or ""


def chat_schema(settings: dict) -> dict:
    return {
        "type": "array",
        "minItems": settings["fewest_turns"],
        "maxItems": settings["most_turns"],
        "items": {
            "type": "object",
            "properties": {"speaker": {"enum": list(SPEAKERS)}, "text": {"type": "string"}},
            "required": ["speaker", "text"],
        },
    }


def merge_double_texts(messages: list) -> list:
    """Joins back-to-back messages from one speaker, the way a double text reads."""
    merged = []
    for message in messages:
        if merged and merged[-1]["speaker"] == message["speaker"]:
            merged[-1] = {"speaker": message["speaker"], "text": merged[-1]["text"] + "\n" + message["text"]}
        else:
            merged.append(dict(message))
    return merged


def check_chat(reply: str, settings: dict) -> tuple:
    """Returns (messages, None) for a usable chat, or (None, reason) for one to drop."""
    # A model that thinks aloud first may mention brackets there; only the
    # answer after the thinking is the chat.
    thinking_end = reply.rfind(THINKING_END)
    if thinking_end >= 0:
        reply = reply[thinking_end + len(THINKING_END):]
    start = reply.find("[")
    end = reply.rfind("]")
    if start < 0 or end < start:
        return None, "no JSON list"
    try:
        messages = json.loads(reply[start:end + 1])
    except json.JSONDecodeError:
        return None, "broken JSON"
    if not isinstance(messages, list):
        return None, "no JSON list"
    for message in messages:
        if not isinstance(message, dict) or message.get("speaker") not in SPEAKERS:
            return None, "unknown speaker"
        if not isinstance(message.get("text"), str):
            return None, "empty message"
    messages = merge_double_texts(messages)
    if len(messages) < settings["fewest_turns"]:
        return None, "too short"
    for index, message in enumerate(messages):
        if message["speaker"] != SPEAKERS[index % 2]:
            return None, "speakers out of turn"
        text = message.get("text")
        if not isinstance(text, str) or not text.strip():
            return None, "empty message"
        if len(text) > settings["longest_message_characters"]:
            return None, "message too long"
        lowered = text.lower()
        for phrase in settings["banned_phrases"]:
            if phrase in lowered:
                return None, f"banned phrase '{phrase}'"
    return [{"speaker": message["speaker"], "text": message["text"].strip()} for message in messages], None


def append_chat(output_path: pathlib.Path, chat: dict) -> None:
    with open(output_path, "a") as file:
        file.write(json.dumps(chat, ensure_ascii=False) + "\n")
    lines = [f"=== {chat['teacher']}, {chat['kind']}"]
    for message in chat["messages"]:
        name = "You" if message["speaker"] == "user" else "AI"
        lines.append(f"{name}: {message['text']}")
    with open(output_path.with_suffix(".txt"), "a") as file:
        file.write("\n".join(lines) + "\n\n")


if __name__ == "__main__":
    raise SystemExit(main())

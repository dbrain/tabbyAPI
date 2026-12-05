"""
A native chat encoder (Qwen4's) tokenizes each segment of the prompt on its own, data with special
tokens off and the protocol between with them on. The prompt carries its segments in the string, so
it still goes through the chat route's string handling (continue_final_message cuts it, a response
prefix is appended to it) and the encode splits it again.
"""

import re

DATA, PROTOCOL, END = "", "", ""
_SEGMENT = re.compile(f"([{DATA}{PROTOCOL}])([^{END}]*)(?:{END}|$)")


def join(segments) -> str:
    return "".join(
        (PROTOCOL if s.allow_special else DATA) + s.text + END for s in segments if s.text
    )


def split(text: str) -> list[tuple[str, bool]]:
    """(text, encode_special_tokens) runs; unmarked text is protocol"""

    runs, start = [], 0
    for m in _SEGMENT.finditer(text):
        if m.start() > start:
            runs.append((text[start : m.start()], True))
        if m.group(2):
            runs.append((m.group(2), m.group(1) == PROTOCOL))
        start = m.end()
    if start < len(text):
        runs.append((text[start:], True))
    return runs


def is_segmented(text: str) -> bool:
    return DATA in text or PROTOCOL in text

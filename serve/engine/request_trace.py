"""Anonymous request correlation. No request body, model, session, URL or credentials."""
import re
import secrets
import time


def new_id(value=None):
    return value.lower() if isinstance(value, str) and re.fullmatch("[0-9a-fA-F]{16}", value) else secrets.token_hex(8)


def bind(cancel, rid=None, arrived=None):
    if not hasattr(cancel, "_basalt_trace"):
        cancel._basalt_trace = (new_id(rid), arrived if arrived is not None else time.monotonic())
    return cancel._basalt_trace


def trace_id(cancel):
    return bind(cancel)[0]


def trace_keys(cancel):
    rid, arrived = bind(cancel)
    elapsed = max(0, int((time.monotonic()-arrived)*1_000_000))
    return f" req_id={rid} queued_us={elapsed}"


def service_done(cancel, arrived, started, admitted, done, last):
    def elapsed(start, end):
        return max(0, (end-start)*1000) if end is not None else -1
    def duration(key):
        value = last.get(key)
        return float(value) if isinstance(value, (float,int)) and value >= 0 else -1
    return (f"[server] DONE req_id={trace_id(cancel)} queue_ms={elapsed(arrived, started):.3f} "
            f"admit_ms={elapsed(started, admitted):.3f} prompt_ms={duration('prompt_ms'):.3f} "
            f"decode_ms={duration('decode_ms'):.3f} wall_ms={elapsed(arrived, done):.3f} "
            f"cancelled={int(cancel.is_set())}")

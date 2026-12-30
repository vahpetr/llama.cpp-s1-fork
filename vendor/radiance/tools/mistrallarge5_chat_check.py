#!/usr/bin/env python3
"""Check deploy/chat-templates/mistrallarge5.jinja against mistral_common's v15 rendering.

mistral_common is not installed here, so its v15 path is restated below as a string renderer,
rule by rule from its source:

  normalize.py   InstructRequestNormalizerV15: consecutive same-role messages aggregate (text
                 joined "\\n\\n" across messages, "" across chunks of one message), each system
                 message stays in place (V7), tool results sort by the preceding calls' order
                 (V13), settings come from ModelSettingsBuilder.build_settings.
  model_settings_builder.py  reasoning_effort None -> the builder default ("high" in
                 tekken.json), validated against its values (low/high/max).
  instruct.py    V15._encode_settings: [MODEL_SETTINGS] json.dumps(sorted top-level keys)
                 [/MODEL_SETTINGS], empty only for ModelSettings.none() (never, once a default
                 exists). V13: tools and settings before the FIRST user turn; tool calls
                 [TOOL_CALLS]name[ARGS]json.dumps(args) with no [CALL_ID]; results
                 [TOOL_RESULTS]content[/TOOL_RESULTS]; think chunks [THINK]..[/THINK]. V7: system
                 [SYSTEM_PROMPT]..[/SYSTEM_PROMPT]; assistant content then calls then </s>.

The template is rendered with jinja2 and a transformers-style `tojson` (json.dumps,
ensure_ascii=False, insertion order), then compared string for string. Exit status is the number
of mismatches. `--print` shows each render, for the expectations in tests/mistrallarge5_chat_test.cpp.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jinja2

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "deploy" / "chat-templates" / "mistrallarge5.jinja"
EFFORTS = ("low", "high", "max")


def mc_render(messages, tools=None, reasoning_effort=None, json_schema=None) -> str:
    effort = reasoning_effort if reasoning_effort is not None else "high"
    if effort not in EFFORTS:
        raise ValueError(f"reasoning_effort should be one of {EFFORTS}")
    settings = {"reasoning_effort": effort}
    if json_schema is not None:
        settings["json_schema"] = json_schema
    settings = {k: settings[k] for k in sorted(settings)}
    settings_s = "[MODEL_SETTINGS]" + json.dumps(settings, ensure_ascii=False) + "[/MODEL_SETTINGS]"
    tools_s = ""
    if tools:
        dumped = []
        for t in tools:
            f = t["function"]
            dumped.append({"type": "function", "function": {
                "name": f["name"], "description": f.get("description") or "",
                "parameters": f.get("parameters") or {}}})
        tools_s = "[AVAILABLE_TOOLS]" + json.dumps(dumped, ensure_ascii=False) + "[/AVAILABLE_TOOLS]"

    # Aggregate.
    groups: list[tuple[str, list[dict]]] = []
    for m in messages:
        role = "system" if m["role"] == "developer" else m["role"]
        if groups and groups[-1][0] == role and role != "system":
            groups[-1][1].append(m)
        else:
            groups.append((role, [m]))

    out = "<s>"
    first_user = True
    last_calls: list[dict] = []
    for role, ms in groups:
        if role == "system":
            out += "[SYSTEM_PROMPT]" + ms[0]["content"] + "[/SYSTEM_PROMPT]"
        elif role == "user":
            if first_user:
                out += tools_s + settings_s
                first_user = False
            out += "[INST]" + "\n\n".join(m["content"] for m in ms if m["content"]) + "[/INST]"
        elif role == "assistant":
            body, text_open, calls = "", False, []
            for m in ms:
                if m.get("reasoning_content"):
                    body += "[THINK]" + m["reasoning_content"] + "[/THINK]"
                    text_open = False
                if m.get("content"):
                    body += ("\n\n" if text_open else "") + m["content"]
                    text_open = True
                calls += m.get("tool_calls") or []
            for c in calls:
                args = c["function"]["arguments"]
                args = json.loads(args) if isinstance(args, str) else args
                body += "[TOOL_CALLS]" + c["function"]["name"] + "[ARGS]" + \
                    json.dumps(args, ensure_ascii=False)
            out += body + "</s>"
            last_calls = calls
        elif role == "tool":
            order = {c.get("id"): i for i, c in enumerate(last_calls)}
            idx = {id(m): i for i, m in enumerate(ms)}
            for m in sorted(ms, key=lambda m: (order.get(m.get("tool_call_id"), float("inf")), idx[id(m)])):
                out += "[TOOL_RESULTS]" + m["content"] + "[/TOOL_RESULTS]"
            last_calls = []
    return out


def jinja_render(messages, tools=None, **kw) -> str:
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True,
                             extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda x, **_: json.dumps(x, ensure_ascii=False)

    def raise_exception(msg):
        raise ValueError(msg)

    env.globals["raise_exception"] = raise_exception
    t = env.from_string(TEMPLATE.read_text(encoding="utf-8"))
    return t.render(messages=messages, tools=tools, bos_token="<s>", eos_token="</s>",
                    add_generation_prompt=True, **kw)


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                    "days": {"type": "integer"}},
                   "required": ["city"]}}}
PING = {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}

CASES = {
    "single": dict(messages=[{"role": "user", "content": "Hello"}]),
    "system_low": dict(messages=[{"role": "system", "content": "Be terse."},
                                 {"role": "user", "content": "Hi"}], reasoning_effort="low"),
    "max": dict(messages=[{"role": "user", "content": "Prove it."}], reasoning_effort="max"),
    "multi_user": dict(messages=[{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]),
    "history_think": dict(messages=[
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4", "reasoning_content": "Add."},
        {"role": "user", "content": "Times 3?"}]),
    "tools_parallel": dict(messages=[
        {"role": "system", "content": "Use tools."},
        {"role": "user", "content": "Weather in Paris and ping?"},
        {"role": "assistant", "content": "", "reasoning_content": "Two calls.", "tool_calls": [
            {"id": "abc123def", "type": "function",
             "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}},
            {"id": "zzz999yyy", "type": "function", "function": {"name": "ping", "arguments": {}}}]},
        {"role": "tool", "tool_call_id": "zzz999yyy", "content": "pong"},
        {"role": "tool", "tool_call_id": "abc123def", "content": "{\"temp\": 21}"}],
        tools=[WEATHER, PING], reasoning_effort="high"),
    "content_and_call": dict(messages=[
        {"role": "user", "content": "Ping."},
        {"role": "assistant", "content": "Sure.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "ping", "arguments": {}}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "pong"},
        {"role": "assistant", "content": "Done: pong."},
        {"role": "user", "content": "Again, café ☕"}], tools=[PING]),
    "json_schema": dict(messages=[{"role": "user", "content": "JSON please"}],
                        json_schema={"type": "object", "properties": {"b": {}, "a": {}}}),
}


def main() -> int:
    show = "--print" in sys.argv
    bad = 0
    for name, case in CASES.items():
        kw = dict(case)
        msgs, tools = kw.pop("messages"), kw.pop("tools", None)
        want = mc_render(msgs, tools, **kw)
        got = jinja_render(msgs, tools, **kw)
        ok = want == got
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
        if show or not ok:
            print("  mistral_common:", json.dumps(want, ensure_ascii=False))
            if not ok:
                print("  template:      ", json.dumps(got, ensure_ascii=False))
    # The template refuses a level mistral_common refuses.
    for word in ("none", "medium", "xhigh"):
        try:
            jinja_render([{"role": "user", "content": "x"}], reasoning_effort=word)
            print(f"FAIL reasoning_effort={word} was accepted")
            bad += 1
        except ValueError:
            print(f"ok   reasoning_effort={word} refused")
    # enable_thinking false (Radiance's spelling of "none") renders the lowest level.
    off = jinja_render([{"role": "user", "content": "x"}], enable_thinking=False)
    if '"reasoning_effort": "low"' not in off:
        print("FAIL enable_thinking=false does not render low")
        bad += 1
    else:
        print("ok   enable_thinking=false -> low")
    return bad


if __name__ == "__main__":
    sys.exit(main())

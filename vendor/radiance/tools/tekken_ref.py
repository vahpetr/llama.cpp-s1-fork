#!/usr/bin/env python3
"""An independent Tekken (tiktoken-style) reference encoder, and a corpus to check Radiance with.

Reads tekken.json directly -- not the tokenizer.json tools/tekken_to_hf.py writes -- and encodes
the way tiktoken does (mistral_common Tekkenizer -> tiktoken.Encoding): split the text with the
v15 pattern, return a piece that is itself a token, otherwise merge the adjacent pair whose bytes
have the lowest rank until none is a token (tiktoken `_byte_pair_merge`). Shares no code with the
converter or with core/text.

The pattern is not run through a regex engine (Python's `re` has no \\p{..} and `regex` is not
installed): each alternative is a hand-written scanner that reproduces the backtracking a
leftmost-first engine does for it. The pattern text is checked against the one implemented, so
another Tekken version is refused rather than mis-split.

  \\p{..}   Python unicodedata general categories (Unicode %s here).
  \\s       the Unicode White_Space property, which is what tiktoken's Rust regex means by it.

usage:
  tekken_ref.py TEKKEN_JSON --selftest
      encode/decode round trip over the built-in corpus, plus fixed expectations.
  tekken_ref.py TEKKEN_JSON --corpus DIR
      write DIR/<name>.txt and the reference ids DIR/special/<name>.txt.ids (special tokens in
      the text are parsed) and DIR/user/<name>.txt.ids (they are text), little-endian int32,
      for `rad-tokcheck --hf-dir DIR/special` and `rad-tokcheck --user --hf-dir DIR/user`.
  tekken_ref.py TEKKEN_JSON --encode TEXT [--special]
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import struct
import sys
import unicodedata
from pathlib import Path

__doc__ = __doc__ % unicodedata.unidata_version

V15_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|"
    r"\s*[\r\n]+|\s+(?!\S)|\s+"
)

# Unicode White_Space (PropList.txt), tiktoken's \s.
WHITE_SPACE = set(range(0x09, 0x0E)) | {0x20, 0x85, 0xA0, 0x1680} | set(range(0x2000, 0x200B)) | \
    {0x2028, 0x2029, 0x202F, 0x205F, 0x3000}


def cat(c: str) -> str:
    return unicodedata.category(c)


def is_L(c): return cat(c)[0] == "L"
def is_N(c): return cat(c)[0] == "N"
def is_s(c): return ord(c) in WHITE_SPACE
def is_upperish(c): return cat(c) in ("Lu", "Lt", "Lm", "Lo") or cat(c)[0] == "M"
def is_lowerish(c): return cat(c) in ("Ll", "Lm", "Lo") or cat(c)[0] == "M"
def is_prefix(c): return c not in "\r\n" and not is_L(c) and not is_N(c)
def is_punct(c): return not is_s(c) and not is_L(c) and not is_N(c)


def _alt_word_lower(t: str, p: int) -> int:
    """`[^\\r\\n\\p{L}\\p{N}]?[upper]*[lower]+` at p: the end, or -1. A* gives back characters
    until B+ matches; the optional prefix is tried taken first."""
    n = len(t)
    starts = ([p + 1] if p < n and is_prefix(t[p]) else []) + [p]
    for q in starts:
        a = q
        while a < n and is_upperish(t[a]):
            a += 1
        for k in range(a, q - 1, -1):
            if k < n and is_lowerish(t[k]):
                e = k
                while e < n and is_lowerish(t[e]):
                    e += 1
                return e
    return -1


def _alt_word_upper(t: str, p: int) -> int:
    """`[^\\r\\n\\p{L}\\p{N}]?[upper]+[lower]*`: A+ greedy, B* always succeeds."""
    n = len(t)
    starts = ([p + 1] if p < n and is_prefix(t[p]) else []) + [p]
    for q in starts:
        a = q
        while a < n and is_upperish(t[a]):
            a += 1
        if a == q:
            continue
        while a < n and is_lowerish(t[a]):
            a += 1
        return a
    return -1


def _alt_digits(t: str, p: int) -> int:
    """`\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))`: the run's head that leaves a multiple of three."""
    n = len(t)
    e = p
    while e < n and is_N(t[e]):
        e += 1
    run = e - p
    if run == 0:
        return -1
    k = run % 3 or 3
    return p + k


def _alt_punct(t: str, p: int) -> int:
    """` ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*`."""
    n = len(t)
    starts = ([p + 1] if p < n and t[p] == " " else []) + [p]
    for q in starts:
        e = q
        while e < n and is_punct(t[e]):
            e += 1
        if e == q:
            continue
        while e < n and t[e] in "\r\n/":
            e += 1
        return e
    return -1


def _alt_ws_newline(t: str, p: int) -> int:
    """`\\s*[\\r\\n]+`: up to and including the last newline of the whitespace run."""
    n = len(t)
    w = p
    while w < n and is_s(t[w]):
        w += 1
    for k in range(w - 1, p - 1, -1):
        if t[k] in "\r\n":
            return k + 1
    return -1


def _alt_ws_not_before_text(t: str, p: int) -> int:
    """`\\s+(?!\\S)`: the run, less its last character when text follows it."""
    n = len(t)
    w = p
    while w < n and is_s(t[w]):
        w += 1
    if w == p:
        return -1
    if w == n:
        return w
    return w - 1 if w - 1 > p else -1


def _alt_ws(t: str, p: int) -> int:
    n = len(t)
    w = p
    while w < n and is_s(t[w]):
        w += 1
    return w if w > p else -1


ALTS = (_alt_word_lower, _alt_word_upper, _alt_digits, _alt_punct, _alt_ws_newline,
        _alt_ws_not_before_text, _alt_ws)


def pretokenize(text: str) -> list[str]:
    out, p = [], 0
    while p < len(text):
        for alt in ALTS:
            e = alt(text, p)
            if e > p:
                out.append(text[p:e])
                p = e
                break
        else:
            # No alternative matches (cannot happen: every character is L, N, \s or punctuation,
            # and each class has an alternative). tiktoken skips an unmatched byte; keep it.
            out.append(text[p])
            p += 1
    return out


class Tekken:
    def __init__(self, path: Path):
        with open(path, "rb") as f:
            t = json.load(f)
        cfg = t["config"]
        if cfg["pattern"] != V15_PATTERN:
            sys.exit("tekken_ref: this tekken.json's pattern is not the v15 one implemented here")
        self.n_special = int(cfg["default_num_special_tokens"])
        n_ranks = int(cfg["num_vocab_tokens"]) - self.n_special
        self.ranks: dict[bytes, int] = {}
        self.bytes_of: list[bytes] = [b""] * n_ranks
        for e in t["vocab"]:
            r = int(e["rank"])
            if r < n_ranks:
                b = base64.b64decode(e["token_bytes"])
                self.ranks[b] = r
                self.bytes_of[r] = b
        self.special = [f"<SPECIAL_{i}>" for i in range(self.n_special)]
        for e in t["special_tokens"]:
            self.special[int(e["rank"])] = e["token_str"]
        self.special_id = {s: i for i, s in enumerate(self.special)}
        # Longest first, so "[/INST]" is not read as a shorter token that prefixes it.
        self.special_by_len = sorted(self.special, key=len, reverse=True)

    def bpe(self, piece: bytes) -> list[int]:
        r = self.ranks.get(piece)
        if r is not None:
            return [r + self.n_special]
        parts = [piece[i:i + 1] for i in range(len(piece))]
        while len(parts) > 1:
            best, at = None, -1
            for i in range(len(parts) - 1):
                rr = self.ranks.get(parts[i] + parts[i + 1])
                if rr is not None and (best is None or rr < best):
                    best, at = rr, i
            if best is None:
                break
            parts[at:at + 2] = [parts[at] + parts[at + 1]]
        return [self.ranks[p] + self.n_special for p in parts]

    def encode_text(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in pretokenize(text):
            ids += self.bpe(piece.encode("utf-8"))
        return ids

    def encode(self, text: str, parse_special: bool) -> list[int]:
        if not parse_special:
            return self.encode_text(text)
        ids: list[int] = []
        p = start = 0
        while p < len(text):
            hit = None
            if text[p] in "<[":
                for s in self.special_by_len:
                    if text.startswith(s, p):
                        hit = s
                        break
            if hit is None:
                p += 1
                continue
            ids += self.encode_text(text[start:p])
            ids.append(self.special_id[hit])
            p = start = p + len(hit)
        ids += self.encode_text(text[start:])
        return ids

    def decode(self, ids: list[int]) -> str:
        out = bytearray()
        for i in ids:
            if i < self.n_special:
                out += self.special[i].encode("utf-8")
            else:
                out += self.bytes_of[i - self.n_special]
        return out.decode("utf-8", errors="replace")


def corpus() -> dict[str, str]:
    """Varied text. Codepoints come from long-assigned blocks so the reference's Unicode version
    and Oniguruma's agree on their categories."""
    c: dict[str, str] = {}
    c["prose"] = (
        "The quick brown fox jumps over the lazy dog. It's 3:45pm and we're late -- aren't we?\n"
        "Don't panic; I'll handle it.  Two  spaces, three   spaces, tab\there, trailing   \n"
        "  leading spaces\r\nWindows line\r\n\r\nblank lines above\n\n\n   \n  end\n")
    c["camel"] = ("getHTTPResponseCode parseXMLDocument iPhone McDonald MacBookPro ALLCAPS lowercase "
                  "Title_Case snake_case kebab-case HTTPSConnection IOError aB Ab AB ab éÉ ÀBC ÉcoleÉ")
    c["numbers"] = " ".join(["0", "12", "123", "1234", "12345", "123456", "1234567", "3.14159",
                             "1,000,000", "2026-12-17", "v1.2.3", "0x1F600", "١٢٣٤٥", "۱۲۳",
                             "½ ¾ ²³", "Ⅻ", "99999999999", "a1b22c333d4444"]) + "\n"
    c["code"] = (
        "def f(x: int) -> list[int]:\n    return [i*i for i in range(x) if i % 2 == 0]\n\n"
        "for (int i = 0; i < n; ++i) { a[i] += b[i]; }  // comment\n"
        "#include <vector>\nstd::vector<int> v{1, 2, 3};\n"
        "https://example.com/path/to/file.json?q=1&r=two#frag\n/usr/local/bin/ //// \\\\ ///\n"
        '{"key": "value", "n": 42, "arr": [1, 2.5, null, true], "nested": {"a": {}}}\n'
        "SELECT * FROM t WHERE x <> 'y';\n<div class=\"a\">&amp;</div>\n")
    c["multilingual"] = (
        "Français : élève, garçon, cœur. Deutsch: Straße, Größe. Español: ¿Qué tal? ¡Hola!\n"
        "Русский текст: Привет, мир! Ελληνικά: Γειά σου Κόσμε.\n"
        "中文：你好，世界！日本語：こんにちは、世界。カタカナ・ベ\n한국어: 안녕하세요 세계\n"
        "العربية: مرحبا بالعالم\nעברית: שלום עולם\nहिन्दी: नमस्ते दुनिया\nไทย: สวัสดีชาวโลก\n"
        "Tiếng Việt: Xin chào thế giới\n")
    c["marks_emoji"] = (
        "é à́ ño Z̵a̶l̷g̸o ́lead\n"
        "😀 👍🏽 👨‍👩‍👧‍👦 🇫🇷 ❤️ ✨🎉 ☃ ★☆ ∑∫√ ≤≥≠ → ⇒ ‰ € £ ¥ ©®™\n")
    c["whitespace"] = ("a b c　d e f \t\t\n\t \n \r \r\n\u000b\u000c x"
                       "\u0085y z w   \n\n  ")
    c["punct"] = ("!!! ??? ... --- *** ::: ;;; ,,, ''' \"\"\" ``` ((( ))) [[[ ]]] {{{ }}} <<< >>> "
                  "@@@ ### $$$ %%% ^^^ &&& ||| ~~~ ___ +++ === ... !?/\n/\n// a/b\n")
    c["specials"] = (
        "<s>[SYSTEM_PROMPT]You are terse.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{\"type\": \"function\", "
        "\"function\": {\"name\": \"get_weather\"}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": "
        "\"high\"}[/MODEL_SETTINGS][INST]Weather in Paris?[/INST][THINK]Need the tool.[/THINK]"
        "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>[TOOL_RESULTS]{\"temp\": 21}"
        "[/TOOL_RESULTS]It is 21 °C.</s>[INST]and [INST without close, [/INST [IMG][IMG_BREAK]"
        "[IMG_END]<SPECIAL_20><SPECIAL_999><SPECIAL_1000><pad><unk>[CALL_ID]x[/THINK]")
    rng = random.Random(1217)
    pools = [range(0x20, 0x7F), range(0xA0, 0x250), range(0x370, 0x3FF), range(0x400, 0x4FF),
             range(0x590, 0x5FF), range(0x600, 0x6FF), range(0x900, 0x97F), range(0x3040, 0x30FF),
             range(0x4E00, 0x4FFF), range(0xAC00, 0xAD00), range(0x1F600, 0x1F64F),
             range(0x2000, 0x206F), range(0x300, 0x36F), range(0x30, 0x3A)]
    for k in range(4):
        out = []
        for _ in range(4000):
            pool = pools[rng.randrange(len(pools))]
            ch = chr(rng.choice(pool))
            if cat(ch) in ("Cn", "Cs", "Co"):
                continue
            out.append(ch)
            if rng.random() < 0.15:
                out.append(rng.choice([" ", " ", "  ", "\n", "\t", "\r\n", " \n"]))
        c[f"fuzz{k}"] = "".join(out)
    return c


def selftest(tk: Tekken) -> int:
    fails = 0

    def expect(what, got, want):
        nonlocal fails
        if got != want:
            fails += 1
            print(f"FAIL {what}: got {got!r} want {want!r}")

    # Pre-tokeniser shapes the pattern implies.
    expect("digits", pretokenize("1234567"), ["1", "234", "567"])
    expect("digits+word", pretokenize("abc12345"), ["abc", "12", "345"])
    expect("camel", pretokenize("getHTTPResponse"), ["get", "HTTPResponse"])
    expect("prefix", pretokenize(" Hello world"), [" Hello", " world"])
    expect("ws before word", pretokenize("a   b"), ["a", "  ", " b"])
    expect("newlines", pretokenize("a \n\n b"), ["a", " \n\n", " b"])
    expect("punct slash", pretokenize("x ./\n/y"), ["x", " ./\n/", "y"])
    expect("trailing ws", pretokenize("a  "), ["a", "  "])
    # Ids from the spec's table (mtp_vision_io.md section 3).
    for s, i in (("<s>", 1), ("</s>", 2), ("[INST]", 3), ("[/INST]", 4), ("[TOOL_CALLS]", 9),
                 ("[ARGS]", 32), ("[THINK]", 34), ("[/THINK]", 35), ("[MODEL_SETTINGS]", 36),
                 ("[/MODEL_SETTINGS]", 37), ("[SYSTEM_PROMPT]", 17)):
        expect(f"special {s}", tk.encode(s, True), [i])
    expect("special as text", len(tk.encode("[INST]", False)) > 1, True)
    n = 0
    for name, text in corpus().items():
        for ps in (True, False):
            ids = tk.encode(text, ps)
            back = tk.decode(ids)
            n += len(ids)
            if back != text:
                fails += 1
                print(f"FAIL round trip {name} parse_special={ps}")
            if not ps and any(i < tk.n_special for i in ids):
                fails += 1
                print(f"FAIL {name}: a special id from text with parse_special off")
    print(f"tekken_ref selftest: {n} ids encoded, {fails} failures")
    return 1 if fails else 0


def write_corpus(tk: Tekken, out: Path) -> None:
    (out / "special").mkdir(parents=True, exist_ok=True)
    (out / "user").mkdir(parents=True, exist_ok=True)
    for name, text in corpus().items():
        f = f"{name}.txt"
        (out / f).write_bytes(text.encode("utf-8"))
        for sub, ps in (("special", True), ("user", False)):
            ids = tk.encode(text, ps)
            (out / sub / f"{f}.ids").write_bytes(struct.pack(f"<{len(ids)}i", *ids))
    print(f"tekken_ref: corpus written to {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tekken", type=Path)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--corpus", type=Path)
    ap.add_argument("--encode")
    ap.add_argument("--special", action="store_true")
    a = ap.parse_args()
    tk = Tekken(a.tekken)
    rc = 0
    if a.selftest:
        rc |= selftest(tk)
    if a.corpus:
        write_corpus(tk, a.corpus)
    if a.encode is not None:
        ids = tk.encode(a.encode, a.special)
        print(ids)
        print([tk.decode([i]) for i in ids])
    return rc


if __name__ == "__main__":
    sys.exit(main())

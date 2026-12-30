#include "text/chatparse.h"
#include "text/chatfmt.h"
#include "rad_internal.h"

/* Bind time only: the schema resolution that decides which arguments are strings. The grammar
 * generator uses the same function, so parser and grammar agree on every type. Nothing from
 * vendor/ runs while a reply is read. */
#include "llama/common/json-schema-to-grammar.h"

#include "util/json.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <deque>
#include <set>
#include <unordered_map>

namespace rad {

using ojson = Json;

namespace {

/* The whitespace a reasoning block may consist of and still count as empty. */
inline bool is_blank(unsigned char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }

/* ================================================================== delimiter automaton
 *
 * A deterministic Aho-Corasick automaton over a few delimiters. The state is the longest suffix
 * of the scanned text that is a prefix of some delimiter, so its depth is the number of trailing
 * bytes a streaming scan must hold, and a state whose string is a delimiter is a match.
 *
 * Reporting matches this way is exact only because chat_format_check refuses delimiter sets in
 * which one delimiter occurs inside another at a non-zero offset. A match then ends at the first
 * byte where any delimiter completes with no earlier-starting match in progress, so matches come
 * out in start order, the order the grammar reads them. */
class Dfa {
public:
    void build(const std::vector<std::string>& pats, bool propagate_fail = false) {
        pats_ = pats;
        struct Node { int next[256]; int depth; int word; };
        std::vector<Node> t(1);
        std::fill(std::begin(t[0].next), std::end(t[0].next), -1);
        t[0].depth = 0; t[0].word = -1;
        for (size_t i = 0; i < pats.size(); ++i) {
            int cur = 0;
            for (unsigned char c : pats[i]) {
                if (t[(size_t)cur].next[c] < 0) {
                    Node n;
                    std::fill(std::begin(n.next), std::end(n.next), -1);
                    n.depth = t[(size_t)cur].depth + 1;
                    n.word  = -1;
                    t.push_back(n);
                    t[(size_t)cur].next[c] = (int)t.size() - 1;
                }
                cur = t[(size_t)cur].next[c];
            }
            if (cur != 0 && t[(size_t)cur].word < 0) t[(size_t)cur].word = (int)i;
        }
        const size_t n = t.size();
        tr_.assign(n * 256, 0);
        depth_.assign(n, 0);
        word_.assign(n, -1);
        std::vector<int> fail(n, 0), order;
        order.reserve(n);
        for (int c = 0; c < 256; ++c) {
            const int v = t[0].next[c];
            if (v > 0) { fail[(size_t)v] = 0; tr_[(size_t)c] = (uint16_t)v; order.push_back(v); }
        }
        for (size_t k = 0; k < order.size(); ++k) {
            const int u = order[k];
            for (int c = 0; c < 256; ++c) {
                const int v = t[(size_t)u].next[c];
                const uint16_t via = tr_[(size_t)fail[(size_t)u] * 256 + (size_t)c];
                if (v > 0) {
                    fail[(size_t)v] = via;
                    tr_[(size_t)u * 256 + (size_t)c] = (uint16_t)v;
                    order.push_back(v);
                } else {
                    tr_[(size_t)u * 256 + (size_t)c] = via;
                }
            }
        }
        if (propagate_fail) {
            for (int v : order)
                if (t[(size_t)v].word < 0) t[(size_t)v].word = t[(size_t)fail[(size_t)v]].word;
        }
        for (size_t i = 0; i < n; ++i) {
            depth_[i] = (uint16_t)t[i].depth;
            word_[i]  = (int16_t)t[i].word;
        }
        std::fill(std::begin(first_), std::end(first_), false);
        n_first_ = 0;
        for (const std::string& p : pats)
            if (!p.empty() && !first_[(unsigned char)p[0]]) {
                first_[(unsigned char)p[0]] = true;
                only_ = (unsigned char)p[0];
                ++n_first_;
            }
    }

    uint16_t step(uint16_t s, unsigned char c) const { return tr_[(size_t)s * 256 + c]; }
    size_t   depth(uint16_t s) const { return depth_[s]; }
    int      word(uint16_t s) const { return word_[s]; }
    bool     is_first(unsigned char c) const { return first_[c]; }
    const std::string& pattern(int i) const { return pats_[(size_t)i]; }

    /* The first byte in [p, e) that can begin a delimiter. Plain text between delimiters is
     * skipped here without running the automaton at all. */
    const char* skip(const char* p, const char* e) const {
        if (n_first_ == 1) {
            const void* q = std::memchr(p, only_, (size_t)(e - p));
            return q ? (const char*)q : e;
        }
        if (n_first_ == 0) return e;
        while (p < e && !first_[(unsigned char)*p]) ++p;
        return p;
    }

private:
    std::vector<std::string> pats_;
    std::vector<uint16_t>    tr_;
    std::vector<uint16_t>    depth_;
    std::vector<int16_t>     word_;
    bool                     first_[256] = {};
    int                      n_first_ = 0;
    unsigned char            only_ = 0;
};

/* ================================================================== JSON
 *
 * A JSON value, recognised one byte at a time with an explicit stack. It accepts exactly what the
 * format's grammar accepts as a JSON-typed argument, quirks included, because the answer decides
 * whether the argument is typed or text:
 *
 *   * no whitespace before the value (St::ValJson strips at most one format-punctuation leading
 *     newline when lead_newline() is true before feeding JsonScan), any whitespace after and
 *     inside it;
 *   * a number may not be followed by a character that could have continued it (`01`, `1.`, `1-`
 *     are not numbers), while `true` and `null` may be followed by anything;
 *   * a raw control character or a non-JSON escape fails a string, as the schema's string rule
 *     does (a client's JSON parser rejects a raw newline in a string).
 *
 * An accepted value is still checked whole by a JSON parser before it is written as JSON
 * (json_value_done), since the grammar admits a few spellings a client cannot read.
 *
 * push() returns More while the bytes are still a JSON value or its trailing whitespace, Fail at
 * the first byte that cannot be, and Done at the first byte after a complete value, which is not
 * consumed. */
class JsonScan {
public:
    enum Res : uint8_t { More, Fail, Done };

    void reset(uint8_t root_types = COMMON_SCHEMA_TYPE_ALL) {
        st_ = Value; stack_.clear(); lit_ = nullptr; lpos_ = 0; need_ = 0;
        root_types_ = root_types;
    }

    Res push(unsigned char c) {
        for (;;) {
            switch (st_) {
            case Value:
                return start_value(c);
            case ValueWs:
                if (is_ws(c)) return More;
                st_ = Value;
                continue;
            case Str:
                if (need_ > 0) {
                    if ((c & 0xC0) != 0x80) return Fail;
                    --need_;
                    return More;
                }
                if (c == '"') { st_ = key_ ? KeyAfter : After; return More; }
                if (c == '\\') { st_ = StrEsc; return More; }
                if (c < 0x20) return Fail;
                if (c < 0x80) return More;
                if (!(c & 0x40)) return Fail;
                if (!(c & 0x20)) { need_ = 1; return More; }
                if (!(c & 0x10)) { need_ = 2; return More; }
                if (!(c & 0x08)) { need_ = 3; return More; }
                return Fail;
            case StrEsc:
                if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' ||
                    c == 'r' || c == 't') { st_ = Str; return More; }
                if (c == 'u') { st_ = StrHex; need_ = 4; return More; }
                return Fail;
            case StrHex:
                if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')))
                    return Fail;
                if (--need_ == 0) st_ = Str;
                return More;
            case NumMinus:
                if (c == '0') { st_ = NumZero; return More; }
                if (c >= '1' && c <= '9') { st_ = NumInt; return More; }
                return Fail;
            case NumZero:
                if (c == '.') {
                    if (stack_.empty() && !(root_types_ & COMMON_SCHEMA_TYPE_NUMBER)) return Fail;
                    st_ = NumDot; return More;
                }
                if (c == 'e' || c == 'E') {
                    if (stack_.empty() && !(root_types_ & COMMON_SCHEMA_TYPE_NUMBER)) return Fail;
                    st_ = NumE; return More;
                }
                if (num_continues(c)) return Fail;
                st_ = After;
                continue;
            case NumInt:
                if (c >= '0' && c <= '9') return More;
                if (c == '.') {
                    if (stack_.empty() && !(root_types_ & COMMON_SCHEMA_TYPE_NUMBER)) return Fail;
                    st_ = NumDot; return More;
                }
                if (c == 'e' || c == 'E') {
                    if (stack_.empty() && !(root_types_ & COMMON_SCHEMA_TYPE_NUMBER)) return Fail;
                    st_ = NumE; return More;
                }
                if (num_continues(c)) return Fail;
                st_ = After;
                continue;
            case NumDot:
                if (c >= '0' && c <= '9') { st_ = NumFrac; return More; }
                return Fail;
            case NumFrac:
                if (c >= '0' && c <= '9') return More;
                if (c == 'e' || c == 'E') { st_ = NumE; return More; }
                if (num_continues(c)) return Fail;
                st_ = After;
                continue;
            case NumE:
                if (c == '+' || c == '-') { st_ = NumSign; return More; }
                if (c >= '0' && c <= '9') { st_ = NumExp; return More; }
                return Fail;
            case NumSign:
                if (c >= '0' && c <= '9') { st_ = NumExp; return More; }
                return Fail;
            case NumExp:
                if (c >= '0' && c <= '9') return More;
                if (num_continues(c)) return Fail;
                st_ = After;
                continue;
            case Lit:
                if ((unsigned char)lit_[lpos_] != c) return Fail;
                if (lit_[++lpos_] == '\0') st_ = After;
                return More;
            case After:
                if (is_ws(c)) return More;
                if (stack_.empty()) return Done;
                if (stack_.back() == '{') {
                    if (c == ',') { st_ = ObjKeyWs; return More; }
                    if (c == '}') { stack_.pop_back(); st_ = After; return More; }
                    return Fail;
                }
                if (c == ',') { st_ = ValueWs; return More; }
                if (c == ']') { stack_.pop_back(); st_ = After; return More; }
                return Fail;
            case ObjOpen:
                if (is_ws(c)) return More;
                if (c == '}') { stack_.pop_back(); st_ = After; return More; }
                if (c == '"') { st_ = Str; key_ = true; need_ = 0; return More; }
                return Fail;
            case ObjKeyWs:
                if (is_ws(c)) return More;
                if (c == '"') { st_ = Str; key_ = true; need_ = 0; return More; }
                return Fail;
            case KeyAfter:
                if (is_ws(c)) return More;
                if (c == ':') { st_ = ValueWs; return More; }
                return Fail;
            case ArrOpen:
                if (is_ws(c)) return More;
                if (c == ']') { stack_.pop_back(); st_ = After; return More; }
                st_ = Value;
                continue;
            }
            return Fail;
        }
    }

private:
    enum St : uint8_t {
        Value, ValueWs, Str, StrEsc, StrHex, NumMinus, NumZero, NumInt, NumDot, NumFrac, NumE,
        NumSign, NumExp, Lit, After, ObjOpen, ObjKeyWs, KeyAfter, ArrOpen,
    };
    /* Deeper than any schema describes. The recognizer does not recurse, so this bounds memory
     * rather than the stack; a value nested past it is read as text. */
    static constexpr size_t kMaxDepth = 1u << 16;

    static bool num_continues(unsigned char c) {
        return (c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-';
    }

    Res start_value(unsigned char c) {
        const uint8_t allowed = stack_.empty() ? root_types_ : uint8_t(COMMON_SCHEMA_TYPE_ALL);
        switch (c) {
        case '{':
            if (!(allowed & COMMON_SCHEMA_TYPE_OBJECT) || stack_.size() >= kMaxDepth) return Fail;
            stack_.push_back('{'); st_ = ObjOpen; return More;
        case '[':
            if (!(allowed & COMMON_SCHEMA_TYPE_ARRAY) || stack_.size() >= kMaxDepth) return Fail;
            stack_.push_back('['); st_ = ArrOpen; return More;
        case '"':
            if (!(allowed & COMMON_SCHEMA_TYPE_STRING)) return Fail;
            st_ = Str; key_ = false; need_ = 0; return More;
        case '-':
            if (!(allowed & (COMMON_SCHEMA_TYPE_INTEGER | COMMON_SCHEMA_TYPE_NUMBER))) return Fail;
            st_ = NumMinus; return More;
        case '0':
            if (!(allowed & (COMMON_SCHEMA_TYPE_INTEGER | COMMON_SCHEMA_TYPE_NUMBER))) return Fail;
            st_ = NumZero; return More;
        case 't':
            if (!(allowed & COMMON_SCHEMA_TYPE_BOOLEAN)) return Fail;
            st_ = Lit; lit_ = "true";  lpos_ = 1; return More;
        case 'f':
            if (!(allowed & COMMON_SCHEMA_TYPE_BOOLEAN)) return Fail;
            st_ = Lit; lit_ = "false"; lpos_ = 1; return More;
        case 'n':
            if (!(allowed & COMMON_SCHEMA_TYPE_NULL)) return Fail;
            st_ = Lit; lit_ = "null";  lpos_ = 1; return More;
        default:
            if (c >= '1' && c <= '9') {
                if (!(allowed & (COMMON_SCHEMA_TYPE_INTEGER | COMMON_SCHEMA_TYPE_NUMBER)))
                    return Fail;
                st_ = NumInt; return More;
            }
            return Fail;
        }
    }

    St                st_ = Value;
    uint8_t           root_types_ = COMMON_SCHEMA_TYPE_ALL;
    std::vector<char> stack_;
    const char*       lit_ = nullptr;
    size_t            lpos_ = 0;
    int               need_ = 0;
    bool              key_ = false;
};

/* ================================================================== JSON text helpers */

/* A string's JSON encoding without its quotes, byte for byte what Json::dump writes:
 * two-character escapes where JSON has one, \u00XX in lower-case hex for other control
 * characters, and everything else (DEL and UTF-8 included) verbatim. */
void json_escape_into(std::string& out, const char* p, size_t n) {
    const char* run = p;
    const char* e = p + n;
    for (; p < e; ++p) {
        const unsigned char c = (unsigned char)*p;
        if (c >= 0x20 && c != '"' && c != '\\') continue;
        out.append(run, (size_t)(p - run));
        run = p + 1;
        switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            out += "\\u00";
            out += kHexDigits[c >> 4];
            out += kHexDigits[c & 15];
        }
    }
    out.append(run, (size_t)(e - run));
}

std::string json_quote(std::string_view s) {
    std::string out = "\"";
    json_escape_into(out, s.data(), s.size());
    out += '"';
    return out;
}

/* How many trailing bytes of `s` (from `from` on) form an unfinished UTF-8 sequence. A delta
 * becomes a JSON string on the wire, where half a code point is malformed. */
size_t utf8_tail(const std::string& s, size_t from) {
    const size_t n = s.size();
    for (size_t back = 1; back <= 3 && back <= n - from; ++back) {
        const unsigned char c = (unsigned char)s[n - back];
        if ((c & 0xC0) == 0x80) continue;
        size_t need = 1;
        if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        return back < need ? back : 0;
    }
    return 0;
}

/* The grammar's value transforms, on a whole value: used for values short enough to hold entire
 * and for the held ends of long ones. */
std::string_view strip_leading_newline(std::string_view v) {
    if (!v.empty() && v.front() == '\n') v.remove_prefix(1);
    else if (v.size() >= 2 && v[0] == '\r' && v[1] == '\n') v.remove_prefix(2);
    return v;
}

std::string_view strip_trailing_newline(std::string_view v) {
    if (!v.empty() && v.back() == '\n') {
        v.remove_suffix(1);
        if (!v.empty() && v.back() == '\r') v.remove_suffix(1);
    }
    return v;
}

constexpr std::string_view kCdOpen  = "<![CDATA[";
constexpr std::string_view kCdClose = "]]>";
/* A response-format document may be fenced as a Markdown code block. */
constexpr std::string_view kFenceOpen  = "```json";
constexpr std::string_view kFenceClose = "```";

/* A CDATA section is punctuation, not content; its two ends are stripped independently. A value
 * still arriving holds back what could become the opener, and a trailing `]` or `]]` that could
 * start the closer. */
void strip_cdata_close(std::string_view& v, bool partial) {
    if (v.size() >= kCdClose.size() &&
        v.compare(v.size() - kCdClose.size(), kCdClose.size(), kCdClose) == 0) {
        v.remove_suffix(kCdClose.size());
        return;
    }
    if (!partial) return;
    size_t hold = 0;
    while (hold + 1 < kCdClose.size() && v.size() > hold && v[v.size() - 1 - hold] == ']') ++hold;
    v.remove_suffix(hold);
}

void unwrap_cdata(std::string_view& v, bool partial) {
    if (v.size() < kCdOpen.size()) {
        if (partial && !v.empty() && kCdOpen.compare(0, v.size(), v) == 0) v = std::string_view();
        return;
    }
    if (v.compare(0, kCdOpen.size(), kCdOpen) != 0) return;
    v.remove_prefix(kCdOpen.size());
    strip_cdata_close(v, partial);
}

/* An argument name as the grammar reads it: without one leading whitespace character and all
 * trailing ones. */
std::string_view trim_arg_name(std::string_view v) {
    if (!v.empty() && is_ws((unsigned char)v.front())) v.remove_prefix(1);
    while (!v.empty() && is_ws((unsigned char)v.back())) v.remove_suffix(1);
    return v;
}

std::string_view trim_trailing_ws(std::string_view v) {
    while (!v.empty() && is_ws((unsigned char)v.back())) v.remove_suffix(1);
    return v;
}

/* ================================================================== an argument value
 *
 * One value's bytes, as the delimiters bound them, turned into its JSON encoding in the arguments
 * object: a string (quoted, escaped), or raw JSON text (a value that parsed as JSON, or a
 * non-string argument that did not).
 *
 * A non-string argument that did not parse is converted to JSON, never passed through: one bare
 * token makes the client's arguments object unparseable, and the call cannot be reported at all.
 * The grammar admits text for a typed argument, and models write Python there: `True`, `False`,
 * `None` and single-quoted containers.
 *
 *   * Scalar: held while it could still be a Python literal (`True` as true, `False`, `None` as
 *     null) or a JSON number or literal, up to kScalar bytes, then written as that. Anything
 *     else, or longer, streams as a JSON string of its text. An empty value is null.
 *   * Container (first byte after at most four blanks is `[` or `{`): held whole, because only at
 *     its end is it known whether it is JSON once its quotes and Python literals are normalised.
 *     If it is not, it becomes a JSON string of its text.
 *   * A value the reply was cut off inside is written as it arrived, since there is no end to
 *     read and its call is incomplete. A value the JSON scanner accepted (json_value_done) is
 *     written as is.
 *
 * The transforms touch only the ends (one newline at each end, the CDATA opener and closer), so
 * the middle streams through and only the first kHead bytes (until the head is decided) and the
 * last kTail are held. */
class ValueOut {
public:
    enum Mode : uint8_t { String, Raw };
    static constexpr size_t kHead = 16;   /* a newline pair and the CDATA opener, and the tail */
    static constexpr size_t kTail = 5;    /* a newline pair and the CDATA closer */
    /* The longest scalar held while it could still be a literal or a number: a few blanks and
     * a 64-bit integer, or a double in its shortest round-trip spelling. */
    static constexpr size_t kScalar = 28;

    /* `lead`, `trail`: a newline at that end is punctuation. `json`: the value already parsed as
     * JSON, so a Raw scalar is written as it is. */
    void begin(Mode m, bool cdata, bool lead, bool trail, std::string& out, bool json = false) {
        mode_ = m; cdata_ = cdata; lead_ = lead; trail_ = trail; json_ = json; str_ = false;
        buf_.clear(); head_ = false; opened_ = false;
        container_ = false;
        scalar_.clear(); cont_.clear();
        if (mode_ == String) out += '"';
    }

    void add(const char* p, size_t n, std::string& out) {
        buf_.append(p, n);
        if (!head_) {
            if (buf_.size() < kHead) return;
            std::string_view v(buf_);
            size_t drop = 0;
            if (lead_) drop = v.size() - strip_leading_newline(v).size();
            if (cdata_ && v.compare(drop, kCdOpen.size(), kCdOpen) == 0) {
                opened_ = true;
                drop += kCdOpen.size();
            }
            buf_.erase(0, drop);
            head_ = true;
        }
        if (buf_.size() > kTail) {
            const size_t k = buf_.size() - kTail;
            emit(buf_.data(), k, out);
            buf_.erase(0, k);
        }
    }

    void finish(bool partial, std::string& out) {
        std::string_view v(buf_);
        if (!head_) {
            if (lead_) v = strip_leading_newline(v);
            if (trail_ && !partial) v = strip_trailing_newline(v);
            if (cdata_) unwrap_cdata(v, partial);
        } else {
            if (trail_ && !partial) v = strip_trailing_newline(v);
            if (opened_) strip_cdata_close(v, partial);
        }
        emit(v.data(), v.size(), out);
        if (mode_ == Raw && !json_) {
            if (container_) container_out(partial, out);
            else if (str_) { if (!partial) out += '"'; }
            else if (partial) { out += scalar_; scalar_.clear(); }   /* cut off: as it arrived */
            else scalar_out(out);
        }
        buf_.clear();
    }

    /* Bytes held while the value's ends are decided, and a scalar while it could be a literal. */
    size_t held() const { return buf_.size() + scalar_.size(); }
    /* A container, held whole until its end. */
    size_t held_container() const { return cont_.size(); }

private:
    void emit(const char* p, size_t n, std::string& out) {
        if (n == 0) return;
        if (mode_ == String) { json_escape_into(out, p, n); return; }
        if (json_) { out.append(p, n); return; }
        if (str_) { json_escape_into(out, p, n); return; }
        if (container_) { cont_.append(p, n); return; }
        scalar_.append(p, n);
        size_t ws = 0;
        while (ws < scalar_.size() && is_ws((unsigned char)scalar_[ws])) ++ws;
        if (ws <= 4 && ws < scalar_.size() && (scalar_[ws] == '[' || scalar_[ws] == '{')) {
            container_ = true;
            cont_.assign(scalar_, ws, std::string::npos);
            scalar_.clear();
            return;
        }
        if (scalar_.size() > kScalar || !scalar_prefix(scalar_)) {
            out += '"';
            json_escape_into(out, scalar_.data(), scalar_.size());
            scalar_.clear();
            str_ = true;
        }
    }

    /* Could `v` still become a Python or JSON literal or a JSON number, after at most a few
     * bytes of blanks on either side? */
    static bool scalar_prefix(std::string_view v) {
        size_t ws = 0;
        while (ws < v.size() && is_ws((unsigned char)v[ws])) ++ws;
        if (ws > 4) return false;
        v.remove_prefix(ws);
        size_t tw = 0;
        while (tw < v.size() && is_ws((unsigned char)v[v.size() - 1 - tw])) ++tw;
        if (tw > 4) return false;
        if (tw > 0 && tw == v.size()) return true;
        v.remove_suffix(tw);
        if (v.empty()) return true;
        for (std::string_view l : { std::string_view("True"), std::string_view("False"),
                                    std::string_view("None"), std::string_view("true"),
                                    std::string_view("false"), std::string_view("null") })
            if (v.size() <= l.size() && l.compare(0, v.size(), v) == 0) return true;
        return number_prefix(v);
    }

    /* A prefix of -?(0|[1-9][0-9]*)(.[0-9]+)?([eE][+-]?[0-9]+)? */
    static bool number_prefix(std::string_view v) {
        size_t i = 0;
        if (i < v.size() && v[i] == '-') ++i;
        if (i == v.size()) return true;
        if (v[i] == '0') ++i;
        else if (v[i] >= '1' && v[i] <= '9') while (i < v.size() && std::isdigit((unsigned char)v[i])) ++i;
        else return false;
        if (i < v.size() && v[i] == '.') {
            ++i;
            while (i < v.size() && std::isdigit((unsigned char)v[i])) ++i;
        }
        if (i < v.size() && (v[i] == 'e' || v[i] == 'E')) {
            ++i;
            if (i < v.size() && (v[i] == '+' || v[i] == '-')) ++i;
            while (i < v.size() && std::isdigit((unsigned char)v[i])) ++i;
        }
        return i == v.size();
    }

    /* A Python literal is JSON's under another spelling; anything else is as written. */
    static const char* json_literal(std::string_view w) {
        if (w == "True") return "true";
        if (w == "False") return "false";
        if (w == "None") return "null";
        return nullptr;
    }

    void scalar_out(std::string& out) {
        std::string_view v = trim_trailing_ws(scalar_);
        while (!v.empty() && is_ws((unsigned char)v.front())) v.remove_prefix(1);
        if (v.empty()) out += "null";
        else if (const char* lit = json_literal(v)) out += lit;
        else if (Json::accept(v)) out.append(v.data(), v.size());
        else out += json_quote(scalar_);
        scalar_.clear();
    }

    /* The held container, normalised; JSON if that made it JSON, else a JSON string of its text.
     * One the reply was cut off inside is written normalised as far as it arrived. */
    void container_out(bool partial, std::string& out) {
        std::string j;
        j.reserve(cont_.size() + 8);
        normalise(cont_, j);
        if (partial || Json::accept(j)) out += j;
        else out += json_quote(cont_);
        cont_.clear();
    }

    /* Python-style quoting to JSON: a single-quoted string becomes a double-quoted one, with the
     * quotes inside it re-escaped to match and its raw control characters escaped, and a bare
     * Python literal outside every string is respelled as JSON's. Whatever is no JSON after that
     * is left as written, for the JSON parser to refuse. */
    static void normalise(std::string_view v, std::string& out) {
        bool in_single = false, in_double = false;
        for (size_t i = 0; i < v.size(); ++i) {
            const char c = v[i];
            if (in_single || in_double) {
                if (c == '\\' && i + 1 < v.size()) {
                    const char d = v[++i];
                    if (d == '\'') out += '\'';          /* `\'` is a quote in either quoting */
                    else if (in_single && d == '"') out += "\\\"";
                    else { out += '\\'; out += d; }
                } else if (c == (in_single ? '\'' : '"')) {
                    in_single = in_double = false;
                    out += '"';
                } else if (c == '"') {
                    out += "\\\"";
                } else if ((unsigned char)c < 0x20) {
                    /* A raw line break or tab inside a string, which JSON spells as an escape. */
                    json_escape_into(out, &c, 1);
                } else {
                    out += c;
                }
                continue;
            }
            if (std::isalnum((unsigned char)c) || c == '_') {
                size_t e = i + 1;
                while (e < v.size() && (std::isalnum((unsigned char)v[e]) || v[e] == '_')) ++e;
                const std::string_view w = v.substr(i, e - i);
                if (const char* lit = json_literal(w)) out += lit;
                else out.append(w.data(), w.size());
                i = e - 1;
                continue;
            }
            if (c == '\'') in_single = true;
            else if (c == '"') in_double = true;
            out += c == '\'' ? '"' : c;
        }
    }

    Mode        mode_ = String;
    bool        cdata_ = true, lead_ = true, trail_ = true;
    std::string buf_;
    bool        head_ = false, opened_ = false;
    bool        container_ = false;
    std::string scalar_;         /* a scalar while it could still be a Python literal */
    std::string cont_;           /* a container, held whole */
    bool        json_ = false;   /* the value parsed as JSON: written as it is */
    bool        str_ = false;    /* the scalar is no literal and streams as a JSON string */
};

/* ================================================================== the answer text
 *
 * Content is trimmed at the end: trailing spaces and newlines, then one turn terminator. On a
 * stream that means holding the trailing whitespace and any whole or partial terminator until a
 * non-whitespace byte follows. The terminator automaton tracks the longest suffix that could
 * still become one. */
class ContentOut {
public:
    void init(const Dfa* terms, const std::vector<std::string>* list) {
        terms_ = terms;
        list_ = list;
        std::fill(std::begin(stop_), std::end(stop_), false);
        stop_[(unsigned char)' '] = true;
        stop_[(unsigned char)'\n'] = true;
        if (terms_) {
            for (int c = 0; c < 256; ++c)
                if (terms_->is_first((unsigned char)c)) stop_[c] = true;
        }
    }

    void add(const char* p, size_t n, std::string& full) {
        size_t i = 0;
        if (ws_ == 0 && ts_ == 0 && pend_.empty()) {
            while (i < n && !stop_[(unsigned char)p[i]]) ++i;
            if (i > 0) {
                full.append(p, i);
                if (i == n) return;
            }
        }
        for (size_t j = i; j < n; ++j) {
            const unsigned char c = (unsigned char)p[j];
            if (c == ' ' || c == '\n') {
                if (ws_ == 0)
                    term_ = terms_ && terms_->word(ts_) >= 0 ? terms_->depth(ts_) : 0;
                ++ws_;
            } else {
                ws_ = 0;
            }
            if (terms_) ts_ = terms_->step(ts_, c);
        }
        pend_.append(p + i, n - i);
        const size_t hold = ws_ ? ws_ + term_ : (terms_ ? terms_->depth(ts_) : 0);
        if (pend_.size() > hold) {
            full.append(pend_, 0, pend_.size() - hold);
            pend_.erase(0, pend_.size() - hold);
        }
    }

    /* The exact trim: trailing spaces and newlines, then the first terminator in the list that
     * ends what is left. */
    void finish(std::string& full) {
        trim(pend_);
        full += pend_;
        pend_.clear();
    }

    size_t held_space() const { return std::min(ws_, pend_.size()); }
    /* What is held: the content after `full` so far, untrimmed. */
    const std::string& pending() const { return pend_; }
    /* The same trim, on a whole text. */
    void trim(std::string& s) const {
        while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
        if (list_)
            for (const std::string& t : *list_)
                if (!t.empty() && s.size() >= t.size() &&
                    s.compare(s.size() - t.size(), t.size(), t) == 0) {
                    s.erase(s.size() - t.size());
                    break;
                }
    }
    size_t held_other() const { return pend_.size() - held_space(); }

private:
    const Dfa*                      terms_ = nullptr;
    const std::vector<std::string>* list_ = nullptr;
    std::string                     pend_;
    size_t                          ws_ = 0, term_ = 0;
    uint16_t                        ts_ = 0;
    bool                            stop_[256] = {};
};

}  /* namespace */

/* ================================================================== the compiled format */

struct ReplyFormat::Impl {
    ChatFormat  f;
    /* Each tag split into its core and the whitespace around it that is optional to match. */
    std::string open_core, open_trail, close_core, close_trail, ns_core, ns_trail, end_core,
                end_trail, co_core, co_trail, call_close_core, section_open_core,
                section_close_core;
    bool        track_fences = false;
    /* What begins a call in content. First the format's own opener: call_open's core, or
     * name_prefix when calls are not wrapped. A wrapped format also takes name_prefix alone,
     * second, since models often write a call without its wrapper; a wrapper written without
     * its trailing whitespace is read too. */
    std::vector<std::string> openers, text_markers;
    size_t section_open_hit = (size_t)-1, section_close_hit = (size_t)-1;
    size_t think_open_hit = (size_t)-1, think_close_hit = (size_t)-1;
    size_t body_section_close_hit = (size_t)-1;
    /* What ends an argument name: arg_name_suffix and arg_value_prefix, back to back. With
     * typed tags (arg_json_value_prefix) also `name_end_json`, which opens a JSON value; the
     * arg_name automata report it as pattern 1. */
    std::string name_end, name_end_json;
    /* The same, whitespace-trimmed. A loose call is one the grammar never opened, so it was
     * written unconstrained; its argument tags, like its name and close, are read with their
     * surrounding whitespace optional. */
    std::string name_end_core, name_end_json_core, value_core;
    /* call_close's core, when distinct from what else may follow inside a call, so a wrapped
     * call missing its own close is ended by its wrapper's. */
    std::string cc_core;
    /* Tagged family that writes a value on lines of its own (Qwen's), with an argument tag and a
     * call end: a text value's suffix closes the value only where what follows fits the call
     * (St::ValClose), so a value may hold its own suffix. */
    bool look_close = false;
    Dfa think, think_breaks, text, arg_name, value, junk, arg_name_loose, value_loose, cdata_end;
    size_t longest = 0;       /* the longest delimiter */

    /* Object family. `object`: a call's arguments are one object. `ns_object`: the object's own
     * `{` ends the name (name_suffix empty), and ns_core is "{". */
    bool object = false, ns_object = false;
    /* A call is one JSON object with its name inside (Hermes, Llama 3). */
    bool json_call = false;
    /* The same with no tags (Llama 3's `{"name": "NAME", "parameters": {...}}`), which an answer
     * in JSON also begins like. Only a declared tool's name makes it a call; any other object is
     * content, and within the format. */
    bool bare_json = false;
    /* Tagged family, no core in name_suffix (empty, or whitespace alone): a call's name ends
     * where arg_prefix or end_core begins, and that tag is the first of the call's body. */
    bool name_open = false;
    /* Where a key or value may begin, besides the object's punctuation: the dialect string's
     * opener, and the call's close and end (written there by a reply that leaves its object
     * unclosed). Matched anchored, by first byte; chat_format_check keeps them distinct. */
    enum : uint8_t { LitString, LitClose, LitEnd };
    std::vector<std::string> obj_lits;
    std::vector<uint8_t>     obj_lit_kind;
    /* A dialect string runs to its close. A bare value ends at `,` `}` `]` and a bare key at `:`
     * `,` `}` (patterns 0..2), or at the call's close or end, whose pattern indices are below
     * (-1: none). */
    Dfa obj_str, obj_bare, obj_key;
    /* A value opened with a plain `"` (or `'`, obj_sqstr) in a dialect with strings of its own:
     * read verbatim, like the dialect's strings, up to a quote after which the object's syntax
     * continues. Patterns: the quote, the escaped quote, the dialect's string close, the call's
     * close (if any). */
    Dfa obj_qstr, obj_sqstr;
    int bare_cc = -1, key_cc = -1;

    /* reasoning_anywhere: content is also scanned for a later block's opener and a stray close,
     * after the call openers (text_think) or alone when the request has no calls (think_only). */
    Dfa text_think, think_only;
    /* Harmony (GPT-OSS): header terminator and body terminator automata. */
    Dfa harmony_hdr, harmony_body;
};

ReplyFormat::ReplyFormat() : impl_(std::make_unique<Impl>()) {}
ReplyFormat::~ReplyFormat() = default;
const ChatFormat& ReplyFormat::format() const { return impl_->f; }

static void split_ws(const std::string& tag, std::string* core, std::string* trail) {
    size_t a = 0, b = tag.size();
    while (a < b && is_ws((unsigned char)tag[a])) ++a;
    while (b > a && is_ws((unsigned char)tag[b - 1])) --b;
    *core = tag.substr(a, b - a);
    *trail = tag.substr(b);
}

int ReplyFormat::compile(const ChatFormat& f, std::shared_ptr<const ReplyFormat>* out,
                         std::string* why) {
    const int st = chat_format_check(f, why);
    if (st < 0) return st;
    std::shared_ptr<ReplyFormat> r(new ReplyFormat());
    Impl& m = *r->impl_;
    m.f = f;
    if (f.harmony()) {
        m.harmony_hdr.build({ "<|message|>", "<|end|>", "<|call|>", "<|return|>" });
        m.harmony_body.build({ "<|end|>", "<|call|>", "<|return|>", "<|start|>" });
        m.longest = std::string("<|constrain|>").size();
        *out = std::move(r);
        return RAD_OK;
    }
    split_ws(f.reasoning_open, &m.open_core, &m.open_trail);
    split_ws(f.reasoning_close, &m.close_core, &m.close_trail);
    split_ws(f.name_suffix, &m.ns_core, &m.ns_trail);
    split_ws(f.call_end, &m.end_core, &m.end_trail);
    split_ws(f.call_open, &m.co_core, &m.co_trail);
    {
        std::string cc_trail;
        split_ws(f.call_close, &m.call_close_core, &cc_trail);
    }
    m.track_fences = (f.name == "plugin:museglimmer");
    if (f.call_open.empty()) m.openers = { f.name_prefix };
    else m.openers = { m.co_core, f.name_prefix };
    m.text_markers = m.openers;
    if (!f.section_open.empty()) {
        std::string section_trail;
        split_ws(f.section_open, &m.section_open_core, &section_trail);
        split_ws(f.section_close, &m.section_close_core, &section_trail);
        m.section_open_hit = m.text_markers.size();
        m.text_markers.push_back(m.section_open_core);
        m.section_close_hit = m.text_markers.size();
        m.text_markers.push_back(m.section_close_core);
    }
    m.name_end = f.arg_name_suffix + f.arg_value_prefix;
    if (f.typed_tags()) m.name_end_json = f.arg_name_suffix + f.arg_json_value_prefix;
    m.object = f.has_tools() && f.object_args();
    /* A suffix with no core of its own ends the name at whitespace, and the name then runs to
     * the first argument tag or the call's end, as it does without a suffix (Ling 3.0). */
    m.name_open = f.has_tools() && !m.object && m.ns_core.empty();
    m.json_call = m.object && f.name_prefix[0] == '{';
    m.bare_json = m.json_call && f.call_open.empty();
    if (m.object && f.name_suffix.empty()) {
        m.ns_object = true;
        m.ns_core = "{";
        m.ns_trail.clear();
    }

    if (f.has_reasoning()) {
        m.think.build({ m.close_core });
        std::vector<std::string> b{ m.close_core };
        for (const std::string& s : f.reasoning_breaks) b.push_back(s);
        m.think_breaks.build(b);
    }
    if (f.reasoning_anywhere && f.has_reasoning()) {
        std::vector<std::string> t = m.text_markers;
        m.think_open_hit = t.size();
        t.push_back(m.open_core);
        m.think_close_hit = t.size();
        t.push_back(m.close_core);
        m.text_think.build(t);
        m.think_only.build({ m.open_core, m.close_core });
    }
    if (m.object) {
        m.text.build(m.text_markers);
        std::string trail;
        split_ws(f.call_close, &m.cc_core, &trail);
        std::vector<std::string> bare{ ",", "}", "]" }, key{ ":", ",", "}" };
        if (!f.object_string_open.empty()) {
            m.obj_lits.push_back(f.object_string_open);
            m.obj_lit_kind.push_back(Impl::LitString);
            /* The call's close inside a string: where a model left the string unclosed. */
            std::vector<std::string> sp{ f.object_string_close };
            std::vector<std::string> qp{ "\"", "\\\"", f.object_string_close };
            std::vector<std::string> sq{ "'", "\\'", f.object_string_close };
            if (!m.cc_core.empty()) {
                sp.push_back(m.cc_core);
                qp.push_back(m.cc_core);
                sq.push_back(m.cc_core);
            }
            m.obj_str.build(sp);
            m.obj_qstr.build(qp);
            m.obj_sqstr.build(sq);
        }
        if (!m.cc_core.empty()) {
            m.obj_lits.push_back(m.cc_core);
            m.obj_lit_kind.push_back(Impl::LitClose);
            m.bare_cc = (int)bare.size(); bare.push_back(m.cc_core);
            m.key_cc = (int)key.size(); key.push_back(m.cc_core);
        }
        /* A call that is itself a JSON object ends with that object's brace, which inside the
         * arguments is their own (chat_format_check). */
        if (!m.end_core.empty() && m.end_core != m.cc_core && m.end_core != "}") {
            m.obj_lits.push_back(m.end_core);
            m.obj_lit_kind.push_back(Impl::LitEnd);
            bare.push_back(m.end_core);
            key.push_back(m.end_core);
        }
        m.obj_bare.build(bare);
        m.obj_key.build(key);
    } else if (f.has_tools()) {
        m.text.build(m.text_markers);
        std::string trail;
        split_ws(m.name_end, &m.name_end_core, &trail);
        split_ws(m.name_end_json, &m.name_end_json_core, &trail);
        split_ws(f.arg_value_suffix, &m.value_core, &trail);
        if (f.typed_tags()) {
            m.arg_name.build({ m.name_end, m.name_end_json });
            m.arg_name_loose.build({ m.name_end_core, m.name_end_json_core });
        } else {
            m.arg_name.build({ m.name_end });
            m.arg_name_loose.build({ m.name_end_core });
        }
        m.value.build({ f.arg_value_suffix });
        m.value_loose.build({ m.value_core });
        m.cdata_end.build({ std::string(kCdClose) });
        split_ws(f.call_close, &m.cc_core, &trail);
        auto apart = [](const std::string& a, const std::string& b) {
            return a.find(b) == std::string::npos && b.find(a) == std::string::npos;
        };
        if (!apart(m.cc_core, f.arg_prefix) || !apart(m.cc_core, m.end_core)) m.cc_core.clear();
        m.look_close = f.value_newlines && !f.arg_prefix.empty() && !m.end_core.empty();
        std::vector<std::string> junk{ f.arg_prefix, m.end_core };
        if (!m.cc_core.empty()) junk.push_back(m.cc_core);
        if (!m.section_close_core.empty()) {
            m.body_section_close_hit = junk.size();
            junk.push_back(m.section_close_core);
        }
        m.junk.build(junk);
    }
    const std::string* const delims[] = { &f.reasoning_open, &f.reasoning_close, &f.section_open,
                                          &f.section_close, &f.call_open, &f.call_close,
                                          &f.name_prefix, &f.name_suffix,
                                          &f.call_end, &f.arg_prefix, &m.name_end,
                                          &m.name_end_json, &f.arg_value_suffix,
                                          &f.object_string_open,
                                          &f.object_string_close };
    for (const std::string* s : delims) m.longest = std::max(m.longest, s->size());
    for (const std::string& s : f.reasoning_breaks) m.longest = std::max(m.longest, s.size());
    *out = std::move(r);
    return RAD_OK;
}

/* ================================================================== the bound request */

namespace {
struct Param {
    enum Mode : uint8_t { String, Json, Mixed };
    Mode    mode = String;    /* String: always text; Json: JSON/Python; Mixed: allowed JSON or text */
    uint8_t json_types = 0;   /* Mixed: bitmask of allowed non-string common_schema_type */
};
struct Tool {
    std::string name;
    std::unordered_map<std::string, Param> params;
    /* The declared names in the order the grammar tries them: required ones, then the rest,
     * each in schema order. */
    std::vector<std::string> arms;
    bool has_props = false;
    bool has_required = false;
};

/* Deciding whether a value's suffix closed the value (St::ValClose) reads ahead over the
 * whitespace the grammar's `space` admits (a blank, or up to two newlines and twenty blanks),
 * then the next argument's tag or the call's close. A name is read up to the longest declared
 * one or this long, whichever is longer. */
constexpr size_t kCloseWs   = 24;
constexpr size_t kLookName  = 64;

/* DeepSeek-V4.1's unconstrained output has been seen to write DSML tags with the typed argument
 * tags but without the `invoke` prefix on the first call (`<skill_view">`), or with a bare
 * `<invoke name="...">` instead of the format's `name_prefix`. The grammar only opens a call at
 * `name_prefix`, so such a reply otherwise becomes plain content: no `tool_calls`, finish reason
 * `stop`. This fallback reads the tags after the reply is complete, when the normal parser found
 * no call at all. It accepts the format's DSML marker on any tag, whitespace around it, a bare
 * `<tool_name">` opener, and both `string="true"`/`string="false"` argument tags. It is a reply
 * parser concern, not a per-model special case: any format declaring tools and typed tags can
 * reach it, and it only runs when the request sent tools and the normal read found no calls. */
constexpr std::string_view kDsml = "\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C";

bool tool_declared(const std::vector<Tool>& tools, std::string_view name) {
    for (const Tool& t : tools)
        if (t.name == name) return true;
    return false;
}

/* At `at` a call opener: `<... invoke name="NAME">`, or the observed bare `<NAME">`. `body` is
 * just after the tag's `>`. */
bool loose_call_open(std::string_view s, size_t at, const std::vector<Tool>& tools,
                     std::string& name, size_t& body) {
    if (at >= s.size() || s[at] != '<') return false;
    size_t p = at + 1;
    if (s.compare(p, kDsml.size(), kDsml) == 0) {
        p += kDsml.size();
        while (p < s.size() && is_ws((unsigned char)s[p])) ++p;
    }
    const size_t tag_end = s.find_first_of("<>", p);
    if (tag_end == std::string_view::npos || s[tag_end] != '>') return false;
    const std::string_view tag = s.substr(0, tag_end);
    if (p + 7 <= tag.size() && tag.compare(p, 7, "invoke ") == 0) {
        const size_t q = tag.find("name=\"", p);
        if (q == std::string_view::npos || q + 6 >= tag.size()) return false;
        const size_t e = tag.find('"', q + 6);
        if (e == std::string_view::npos) return false;
        name.assign(tag.substr(q + 6, e - (q + 6)));
        if (!tool_declared(tools, name)) return false;
        body = tag_end + 1;
        return true;
    }
    size_t q = p;
    while (q < tag.size() && (isalnum((unsigned char)tag[q]) || tag[q] == '_' || tag[q] == '.' ||
                              tag[q] == ':' || tag[q] == '-')) ++q;
    if (q == p) return false;
    name.assign(tag.substr(p, q - p));
    if (!tool_declared(tools, name)) return false;
    while (q < tag.size() && is_ws((unsigned char)tag[q])) ++q;
    if (q < tag.size() && tag[q] != '"') return false;
    body = tag_end + 1;
    return true;
}

/* Find `</tag>` or `</｜DSML｜[ws]tag>` starting at `from`. */
size_t find_dsml_close(std::string_view s, size_t from, std::string_view tag,
                       size_t* after_name = nullptr) {
    for (size_t pos = s.find("</", from); pos != std::string_view::npos;
         pos = s.find("</", pos + 2)) {
        size_t p = pos + 2;
        if (s.compare(p, kDsml.size(), kDsml) == 0) {
            p += kDsml.size();
            while (p < s.size() && is_ws((unsigned char)s[p])) ++p;
        }
        if (p + tag.size() <= s.size() && s.compare(p, tag.size(), tag) == 0) {
            const size_t after = p + tag.size();
            if (after == s.size() || s[after] == '>' || is_ws((unsigned char)s[after])) {
                if (after_name) *after_name = after;
                return pos;
            }
        }
    }
    return std::string_view::npos;
}

/* The argument tag after `at`: `<... parameter name="ARG" string="true|false">value</parameter>`.
 * The value is returned with its tag removed; `is_text` follows the tag's `string` attribute. */
bool loose_argument(std::string_view s, size_t at, size_t end, std::string& name,
                    std::string& value, bool& is_text, size_t& next_arg) {
    const std::string_view sub = s.substr(0, std::min(end, s.size()));
    const size_t p = sub.find("parameter", at);
    if (p == std::string_view::npos) return false;
    const size_t q = sub.find("name=\"", p);
    if (q == std::string_view::npos || q + 6 >= sub.size()) return false;
    const size_t e = sub.find('"', q + 6);
    if (e == std::string_view::npos) return false;
    name.assign(sub.substr(q + 6, e - (q + 6)));
    const size_t close = sub.find('>', e);
    if (close == std::string_view::npos) return false;
    size_t tail_after = 0;
    const size_t tail = find_dsml_close(sub, close + 1, "parameter", &tail_after);
    if (tail == std::string_view::npos) return false;
    const size_t gt = sub.find('>', tail_after);
    next_arg = (gt == std::string_view::npos) ? sub.size() : gt + 1;
    is_text = true;
    const size_t type = sub.find("string=\"", e);
    if (type != std::string_view::npos && type < close) {
        const size_t type_end = sub.find('"', type + 8);
        if (type_end != std::string_view::npos && type_end < close)
            is_text = sub.compare(type + 8, type_end - (type + 8), "false") != 0;
    }
    value.assign(sub.substr(close + 1, tail - (close + 1)));
    return true;
}

/* Read a DSML reply the normal parser missed. Returns true and fills `msg.calls`/`msg.content`
 * when a declared tool call was found. */
bool parse_loose_dsml(ReplyMessage& msg, const std::vector<Tool>& tools) {
    const std::string_view s(msg.content);
    size_t first = std::string_view::npos;
    for (size_t at = s.find('<'); at != std::string_view::npos; at = s.find('<', at + 1)) {
        std::string name;
        size_t body = 0;
        if (loose_call_open(s, at, tools, name, body)) { first = at; break; }
    }
    if (first == std::string_view::npos) return false;
    size_t section_end_after = 0;
    size_t section_end = find_dsml_close(s, first, "calls", &section_end_after);
    {
        size_t fc_after = 0;
        const size_t fc_end = find_dsml_close(s, first, "function_calls", &fc_after);
        if (fc_end != std::string_view::npos &&
            (section_end == std::string_view::npos || fc_end < section_end)) {
            section_end = fc_end;
            section_end_after = fc_after;
        }
    }
    const size_t last_end = find_dsml_close(s, first, "invoke");
    if (section_end == std::string_view::npos && last_end == std::string_view::npos) return false;

    std::vector<ReplyCall> calls;
    size_t last_call_after = first; /* past the last parsed call's closing tag name */
    size_t p = first;
    while (p != std::string_view::npos && p < s.size()) {
        std::string name;
        size_t body = 0;
        if (!loose_call_open(s, p, tools, name, body)) break;
        size_t call_end_after = 0;
        const size_t call_end = find_dsml_close(s, body, "invoke", &call_end_after);
        if (call_end == std::string_view::npos || (section_end != std::string_view::npos && call_end > section_end)) break;
        std::string args = "{";
        bool first_arg = true;
        size_t arg = body;
        while (true) {
            std::string aname, avalue;
            bool is_text = true;
            size_t next_arg = call_end;
            if (!loose_argument(s, arg, call_end, aname, avalue, is_text, next_arg)) break;
            if (!first_arg) args += ',';
            args += json_quote(aname);
            args += ':';
            if (is_text) {
                args += json_quote(avalue);
            } else if (Json::accept(avalue)) {
                args += avalue;
            } else {
                ValueOut vo;
                std::string norm_val;
                vo.begin(ValueOut::Raw, /*cdata=*/false, /*lead=*/false, /*trail=*/false, norm_val);
                vo.add(avalue.data(), avalue.size(), norm_val);
                vo.finish(/*partial=*/false, norm_val);
                args += norm_val;
            }
            first_arg = false;
            if (next_arg <= arg) break;
            arg = next_arg;
        }
        args += '}';
        ReplyCall c;
        c.name = name;
        c.arguments = std::move(args);
        c.closed = true;
        calls.push_back(std::move(c));
        last_call_after = call_end_after;
        const size_t call_gt = s.find('>', call_end_after);
        const size_t next_from = call_gt == std::string_view::npos ? s.size() : call_gt + 1;
        const size_t next_call = s.find('<', next_from);
        if (next_call == std::string_view::npos || (section_end != std::string_view::npos && next_call > section_end)) break;
        p = next_call;
    }
    if (calls.empty()) return false;
    /* The calls are cut out, together with their section's close when there is one. */
    size_t end = s.find('>', section_end != std::string_view::npos ? section_end_after : last_call_after);
    end = end == std::string_view::npos ? s.size() : end + 1;
    msg.content = std::string(s.substr(0, first)) + std::string(s.substr(end));
    size_t b = 0, e2 = msg.content.size();
    while (b < e2 && is_ws((unsigned char)msg.content[b])) ++b;
    while (e2 > b && is_ws((unsigned char)msg.content[e2 - 1])) --e2;
    msg.content = msg.content.substr(b, e2 - b);
    msg.calls = std::move(calls);
    return true;
}
}  /* namespace */

struct ReplyParser::Impl {
    std::shared_ptr<const ReplyFormat> fmt;
    ReplyOptions opt;
    std::string  tail;             /* the part of the generation prompt the reply continues */
    bool         calls = false;    /* the request sent tools and the format has calls */
    bool         breaks = false;   /* an unclosed reasoning block ends at a call */
    /* ...but only once the block is known never to close: a call opener in an open block is held
     * until the block's close (it was reasoning, a call quoted while thinking) or the reply's end
     * (it was a call, after a close the model skipped). A format whose reasoning sits between
     * calls (ChatFormat::reasoning_anywhere) reads the call at once, as before. */
    bool         defer = false;
    bool         pure = false;     /* no reasoning, calls or document: every byte is content */
    /* A reasoning block may open later in the reply too (ChatFormat::reasoning_anywhere), and
     * this request extracts reasoning. */
    bool         anywhere = false;
    std::vector<Tool> tools;
    std::unordered_map<std::string, size_t> by_name;
    size_t       longest_param = 0; /* the longest declared argument name, of any tool */
    size_t       longest_tool = 0;  /* and the longest tool name */
    std::vector<std::string> terminators;
    Dfa          terms;
};

ReplyParser::ReplyParser() : impl_(std::make_unique<Impl>()) {}
ReplyParser::~ReplyParser() = default;
const ChatFormat& ReplyParser::format() const { return impl_->fmt->format(); }

size_t ReplyParser::hold_bound() const {
    size_t term = 0;
    for (const std::string& t : impl_->terminators) term = std::max(term, t.size());
    /* The message frame holds a header and the opener after it, or name_suffix. */
    const ReplyFormat::Impl& F = impl_->fmt->impl();
    size_t frame = 0;
    if (!F.f.message_open.empty())
        frame = F.f.message_open.size() + std::max(F.open_core.size(), F.f.content_open.size());
    /* A value's suffix held while what follows decides it (St::ValClose): whitespace, then the
     * next argument's tag and name, or the call's close, whitespace, and the wrapper's close or
     * the next call's opener, whitespace and name. */
    size_t look = 0;
    if (F.look_close) {
        const size_t next_call = F.co_core.size() + kCloseWs + F.f.name_prefix.size() +
                                 impl_->longest_tool + F.ns_core.size();
        look = F.f.arg_value_suffix.size() + kCloseWs +
               std::max(F.f.arg_prefix.size() + std::max(impl_->longest_param, kLookName) +
                            std::max(F.name_end_core.size(), F.name_end_json_core.size()),
                        F.end_core.size() + kCloseWs +
                            std::max({ F.cc_core.size(), F.section_close_core.size(), next_call }));
    }
    const size_t think_hold_cap = impl_->defer ? (size_t(32) << 10) : 0;
    const size_t muse_hold_cap =
        !impl_->pure && impl_->opt.extract_reasoning &&
                F.f.reasoning_open == "to=self<|message|>" &&
                F.f.content_open == "to=user<|message|>"
            ? size_t(184) + F.section_open_core.size() : 0;
    return F.longest + frame + std::max(term, kFenceOpen.size()) + ValueOut::kHead + 1 +
           3 * 3 + ValueOut::kScalar + look + think_hold_cap + muse_hold_cap;
}

bool ReplyParser::holds_calls_in_reasoning() const { return impl_->defer; }

ReasoningMarkers ReplyParser::reasoning() const {
    const ReplyFormat::Impl& F = impl_->fmt->impl();
    ReasoningMarkers m;
    if (!F.f.has_reasoning()) return m;
    m.open  = F.open_core;
    m.close = F.close_core;
    m.frame = F.f.message_open;
    /* `tail` starts at the opener when the prompt holds one; a prompt that also closed the block
     * (thinking off) leaves the reply after it. With no opener the stream starts in the block
     * (after_lead). */
    const std::string& t = impl_->tail;
    m.starts_open = F.open_core.empty() ||
                    (!t.empty() && t.find(F.close_core, F.open_core.size()) == std::string::npos);
    return m;
}

/* Read the tools the way the grammar generator reads them, so a name or a type means the same
 * thing to the parser as to the grammar that constrained the reply. */
static int bind_tools(const ReplyFormat::Impl& F, const ojson& tools, ReplyParser::Impl* P,
                      std::string* why) {
    for (const auto& tool : tools) {
        if (!chat_function_tool(tool)) continue;
        try {
            const auto& func = tool.at("function");
            Tool t;
            t.name = func.at("name").get<std::string>();
            P->longest_tool = std::max(P->longest_tool, t.name.size());
            auto params = func.contains("parameters") ? func.at("parameters") : ojson::object();
            const auto properties = params.contains("properties") ? params.at("properties")
                                                                 : ojson::object();
            std::set<std::string> required;
            if (params.contains("required")) params.at("required").get_to(required);
            common_schema_info info;
            info.resolve_refs(params);
            std::vector<std::string> optional;
            for (const auto& [pname, pschema] : properties.items()) {
                /* An optional argument no value satisfies has no grammar arm and is read by the
                 * undeclared arm as text (chatfmt.cpp); the parser does the same. */
                if (!required.count(pname) && info.unsatisfiable(pschema)) continue;
                Param p;
                if (F.f.other_value == ChatValue::Json) {
                    const uint8_t types = info.allowed_types(pschema);
                    const uint8_t non_string = types & ~COMMON_SCHEMA_TYPE_STRING;
                    /* Unconstrained schemas (`{}`, `{"description": "..."}` -> ALL) keep the pure
                     * JSON path (preserving quoted strings and Python coercion). */
                    if (!(types & COMMON_SCHEMA_TYPE_STRING) || types == COMMON_SCHEMA_TYPE_ALL) {
                        p.mode = Param::Json;
                    } else if (non_string != COMMON_SCHEMA_TYPE_NONE) {
                        p.mode = Param::Mixed;
                        p.json_types = non_string;
                    }
                }
                t.has_props = true;
                if (required.count(pname)) {
                    t.has_required = true;
                    t.arms.push_back(pname);
                } else {
                    optional.push_back(pname);
                }
                /* A name its own delimiter could end early would be read as a different name.
                 * Object keys are delimited by the object's punctuation instead, and a key
                 * containing it is written as a string. */
                for (const std::string* ne : { &F.name_end, &F.name_end_json }) {
                    if (ne->empty()) continue;
                    const std::string probe = pname + *ne;
                    if (!F.object && probe.find(*ne) != pname.size()) {
                        *why = "parameter '" + pname + "' of tool '" + t.name + "' contains '" +
                               *ne + "', which this model's tool-call format uses to end an "
                               "argument name";
                        return RAD_E_INVAL;
                    }
                }
                t.params.emplace(pname, p);
                P->longest_param = std::max(P->longest_param, pname.size());
            }
            t.arms.insert(t.arms.end(), optional.begin(), optional.end());
            if (F.name_open) {
                for (const std::string* d : { &F.f.arg_prefix, &F.end_core })
                    if ((t.name + *d).find(*d) != t.name.size()) {
                        *why = "tool '" + t.name + "' has a name running into '" + *d +
                               "', which this model's tool-call format uses to end a function "
                               "name";
                        return RAD_E_INVAL;
                    }
            } else if (t.name.find(F.ns_core) != std::string::npos ||
                (!F.ns_object &&
                 (t.name + F.f.name_suffix).find(F.f.name_suffix) != t.name.size())) {
                *why = "tool '" + t.name + "' has a name containing '" + F.ns_core +
                       "', which this model's tool-call format uses to end a function name";
                return RAD_E_INVAL;
            }
            if (!P->by_name.count(t.name)) P->by_name.emplace(t.name, P->tools.size());
            P->tools.push_back(std::move(t));
        } catch (const std::exception& e) {
            *why = std::string("a tool definition could not be read: ") + e.what();
            return RAD_E_INVAL;
        }
    }
    return RAD_OK;
}

int ReplyParser::create(std::shared_ptr<const ReplyFormat> fmt, const ReplyOptions& opt,
                        std::shared_ptr<const ReplyParser>* out, std::string* why) {
    std::string dummy;
    if (!why) why = &dummy;
    if (!fmt) { *why = "no reply format"; return RAD_E_INVAL; }
    std::shared_ptr<ReplyParser> r(new ReplyParser());
    Impl& P = *r->impl_;
    const ReplyFormat::Impl& F = fmt->impl();
    P.fmt = fmt;
    P.opt = opt;
    P.opt.tools = nullptr;

    const bool want_calls = opt.tools && opt.tools->is_array() && !opt.tools->empty();
    if (want_calls && !F.f.has_tools()) {
        *why = "this model's reply format has no tool calls";
        return RAD_E_UNSUPPORTED;
    }
    if (want_calls) {
        if (F.f.harmony()) {
            for (const auto& tool : *opt.tools) {
                if (!chat_function_tool(tool)) continue;
                try {
                    const auto& func = tool.at("function");
                    Tool t;
                    t.name = func.at("name").get<std::string>();
                    if (!P.by_name.count(t.name)) P.by_name.emplace(t.name, P.tools.size());
                    P.tools.push_back(std::move(t));
                } catch (const std::exception& e) {
                    *why = std::string("a tool definition could not be read: ") + e.what();
                    return RAD_E_INVAL;
                }
            }
        } else {
            const int st = bind_tools(F, *opt.tools, &P, why);
            if (st < 0) return st;
        }
    }
    /* A response format replaces the call grammar outright; the calls are not parsed. */
    P.calls  = want_calls && !opt.response_format;
    if (F.f.harmony()) {
        for (const std::string& t : opt.terminators)
            if (!t.empty()) P.terminators.push_back(t);
        P.terms.build(P.terminators, /*propagate_fail=*/true);
        *out = std::move(r);
        return RAD_OK;
    }
    P.breaks = want_calls && F.f.has_reasoning() && !F.f.reasoning_breaks.empty();
    P.defer  = P.breaks && !F.f.reasoning_anywhere && !F.close_core.empty();
    P.pure   = !F.f.has_reasoning() && !want_calls && !opt.response_format &&
               F.f.content_open.empty();
    P.anywhere = F.f.reasoning_anywhere && F.f.has_reasoning() && opt.extract_reasoning &&
                 !opt.response_format;

    if (F.f.has_reasoning()) {
        switch (F.f.reasoning_in_prompt) {
        case ChatThink::FromPrompt:
            if (!F.f.reasoning_open.empty() && !opt.generation_prompt.empty()) {
                const size_t at = opt.generation_prompt.find(F.f.reasoning_open);
                if (at != std::string::npos) P.tail = opt.generation_prompt.substr(at);
            }
            break;
        case ChatThink::Always: P.tail = F.f.reasoning_open; break;
        case ChatThink::Never:  break;
        }
    }
    for (const std::string& t : opt.terminators)
        if (!t.empty()) P.terminators.push_back(t);
    P.terms.build(P.terminators, /*propagate_fail=*/true);
    *out = std::move(r);
    return RAD_OK;
}

/* ================================================================== the stream */

namespace {
enum class St : uint8_t {
    LeadWs,       /* whitespace before the reply proper: dropped */
    ThinkOpen,    /* the core of reasoning_open */
    ThinkOpenWs,  /* the optional whitespace that ends reasoning_open */
    ContentOpen,  /* content_open, the header of a reply that does not reason */
    Think,        /* reasoning text */
    ThinkHeld,    /* a call opener in an open block: held until the block closes or the reply
                     ends (ReplyParser::Impl::defer) */
    ThinkCloseWs, /* the optional whitespace that ends reasoning_close */
    Text,         /* content, watching for the call opener when calls are on */
    OpenCoTail,   /* the whitespace that ends call_open, after its core */
    OpenWs,       /* after call_open: whitespace */
    OpenPrefix,   /* name_prefix, after call_open */
    OpenName,     /* the function name, to the core of name_suffix (or, without one, to the
                     first argument or the call's end) */
    OpenTail,     /* the whitespace that ends name_suffix */
    OpenPeek,     /* a loose call's name is read: whitespace, then an argument or the close */
    OpenPeekArg,  /* ... and the first argument's name, which must close as a name */
    Body,         /* inside a call: whitespace, then an argument or the call's end */
    BodyLit,      /* arg_prefix or call_end */
    ArgName,      /* an argument name, to its end */
    ValStart,
    ValCdata,
    ValText,      /* a string (or raw) value, to arg_value_suffix */
    ValClose,     /* after that suffix: does the call go on, or was it the value's text? */
    ValJson,      /* a JSON-typed value */
    ValJsonEnd,   /* arg_value_suffix, exactly, after a complete JSON value */
    EndTail,      /* the whitespace that ends call_end */
    Junk,         /* text inside a call that is no argument: content */
    AfterEnd,     /* after call_end: whitespace, then call_close */
    AfterEndLit,  /* call_close */
    AfterCall,    /* after a call: whitespace, dropped */
    RfWs,         /* before the document: whitespace, dropped */
    RfFence,      /* "```json" */
    RfFenceWs,    /* whitespace after the fence, dropped */
    RfJson,       /* the document */
    RfClose,      /* "```" */
    RfEnd,        /* after the closing fence */
    RfRaw,        /* a reply that is not the document it was asked for: content */
    ObjStart,     /* after a name_suffix: whitespace, then the argument object's `{` */
    ObjKey,       /* where a key may begin, or the object's `}` */
    ObjKeyBare,   /* a bare key, to its `:` */
    ObjColon,     /* after a quoted key: whitespace, then `:` */
    ObjValue,     /* where a value may begin, or an empty array's `]` */
    ObjLit,       /* the dialect's string opener, or the call's close or end, being matched */
    ObjStr,       /* a dialect string, to its close */
    ObjQStr,      /* a value opened with a plain quote in a dialect with strings of its own */
    ObjQLook,     /* after a plain quote there: does the object's syntax go on? */
    ObjJStr,      /* a JSON string, to its quote */
    ObjBare,      /* a bare value: a number, a literal, or a word read as a string */
    ObjAfter,     /* after a value: whitespace, then `,` or a closing bracket */
    ObjEnd,       /* after the object: whitespace, then call_end */
};

/* A function name the grammar does not know is still read as a call, up to this long. */
constexpr size_t kMaxLooseName = 1024;
/* And what a loose opener may hold in all before it is known to be a call. */
constexpr size_t kMaxLooseHold = 2 * kMaxLooseName;
}  /* namespace */

struct ReplyStream::Impl {
    const ReplyParser::Impl& P;
    const ReplyFormat::Impl& F;
    explicit Impl(const ReplyParser::Impl& p) : P(p), F(p.fmt->impl()) {
        content.init(P.terminators.empty() ? nullptr : &P.terms, &P.terminators);
        st = P.pure ? St::Text : St::LeadWs;
        harmony_init();
        muse_init();
        frame_init();
        if (P.anywhere) {
            text_dfa = P.calls ? &F.text_think : &F.think_only;
            n_open = P.calls ? F.openers.size() : 0;
        } else if (P.calls) {
            text_dfa = &F.text;
            n_open = F.openers.size();
        }
    }

    /* What content is scanned with: the call openers when calls are on, then (reasoning_anywhere)
     * a later block's opener and a stray close. Null when every byte is content. */
    const Dfa* text_dfa = nullptr;
    size_t     n_open = 0;

    ReplyMessage msg;
    ContentOut   content;
    bool         think_text = false;    /* the reasoning has had a non-blank byte */
    /* Answer messages whose content_open header was read and whose content_close has not come
     * yet. Counted only for a format that declares content_close; without one it stays zero and
     * every reasoning close in the answer leaves the format, as it always did. */
    int          open_answers = 0;
    std::string  think_pend;            /* its leading blanks, until then */
    std::vector<ReplyEvent>* out = nullptr;

    St   st;
    /* St::ThinkHeld: the bytes from the call opener on, and how far the close has been searched
     * for. `held_off`: the held bytes are being read again as the call they turned out to be. */
    std::string held, held_marker;
    size_t      held_from = 0;      /* where the search for the next tag resumes */
    size_t      held_done = 0;      /* just past the last held call's close; 0: none closed yet */
    size_t      held_open = 0;      /* just past the opener that set held_in_call */
    bool        held_in_call = false, held_in_arg = false, held_off = false;
    bool strict = true, finished = false, fed_tail = false;
    bool post_call = false;             /* content after a call */
    bool section_active = false;
    size_t section_calls_at_open = 0;
    /* The last completed inner call is not executable until another call starts or the outer
     * section closes. Deferring CallEnd keeps truncation consistent with the one-shot parse. */
    size_t pending_section_call = (size_t)-1;

    /* delimiter scan */
    uint16_t    ds = 0;
    std::string hold;
    /* literal match */
    std::string lhold;
    size_t      lpos = 0, trail = 0;
    /* a call being opened */
    St          origin = St::Text;
    /* `loose`: opened by something the grammar does not open a call with (name_prefix alone, or
     * call_open without its trailing whitespace). Such an opener is also ordinary text often
     * enough ("the `<function=f>` syntax") that it becomes a call only once an argument or the
     * call's close follows the name tag. Until then it is held; if it is not a call it is
     * content, as the grammar says, and the reply stays strict. `wrapped`: opened with
     * call_open, so its close is followed by call_close. */
    bool        loose = false, wrapped = false;
    size_t      tag_end = 0;            /* where a loose call's name tag ends in `att` */
    bool        name_lt = false;        /* a loose call's argument name holds a '<' */
    std::string att, name;
    int         tool = -1;
    /* the open call */
    size_t      argc = 0, calls = 0;
    int         depth = 0;              /* unclosed braces in the arguments so far */
    bool        in_str = false, esc = false;
    const Param* param = nullptr;
    /* The argument's tag was the JSON one (typed tags): its value is read as JSON. */
    bool        json_tag = false;
    /* a value */
    ValueOut    val;
    ValueOut::Mode vmode = ValueOut::String;
    uint8_t     val_mixed_types = 0;    /* Mixed union: allowed non-string JSON types */
    bool        val_lead_done = false;  /* St::ValJson: optional leading newline already read */
    JsonScan    js;
    std::string vheld;
    size_t      vs_pos = 0;
    /* The bytes after a value's suffix while they decide what it was (St::ValClose), and the
     * argument names the open call has given, which a later tag cannot start again. */
    std::string vtail;
    std::vector<std::string> given;
    bool        fenced = false;

    /* The argument object being read: its open brackets; whether a key (not a value) is being
     * read; a separator read but not yet written (written only once the next member shows the
     * object continues, so a trailing one never reaches the JSON); whether the container was
     * just opened; and whether a key's `:` went out with no value yet. */
    std::vector<char> ostack;
    bool        okey = false, ocomma = false, ofirst = false, vpending = false;
    bool        key_long = false;      /* an unquoted key too long to hold: its text is out */
    /* A bare value's first bytes, to tell at its end whether it was a JSON number or literal
     * (which the grammar admits) or a word read as a string (which it does not). */
    std::string bare_txt;
    /* A high surrogate's escape, held until the low one shows it is a pair. The escape being
     * read (the backslash and a "u" escape's four hex digits) is in vheld. */
    std::string jhi;
    /* Inside a string: `srun` holds its trailing run of whitespace, closing brackets and quotes
     * (the brackets are the object's own if the call's close follows); `nq`, `nb`, `ns` count the
     * double quotes, backticks and single quotes it has written; `qtail` holds the bytes after a
     * plain quote while they decide what it was; `qmode` is how a plain-quoted value writes its
     * quotes: 0 not yet seen, 1 as \" (one is unescaped), 2 as they are. */
    std::string srun, qtail;
    size_t      nq = 0, nb = 0, ns = 0;
    uint8_t     qmode = 0;
    char        qc = '"';

    /* published offsets, for the deltas */
    size_t sent_r = 0, sent_c = 0, sent_a = 0;
    int    cur = -1;                    /* the channel last published: 0 r, 1 c, 2 args */

    /* Bytes to read again, ahead of the rest. They are always the last bytes read, so each
     * segment knows its first byte's position in the stream (the generation prompt's tail, then
     * the reply). */
    struct Seg { const char* p; size_t n; size_t at; };
    std::vector<Seg>        stack;
    const char*             seg_p = nullptr;   /* the segment being read */
    size_t                  seg_at = 0;        /* and where its first byte is in the stream */
    size_t                  fed = 0;           /* the bytes the stream has been given */
    size_t                  att_at = 0;        /* where the opener being tried begins */
    size_t here(const char* p) const { return seg_at + (size_t)(p - seg_p); }
    std::deque<std::string> owned;
    std::string             refeed;
    /* every byte ever queued in refeed, but for the tags read ahead past a value's suffix that
     * closed it (vc_done) */
    size_t                  reread = 0;

    void lenient() { strict = false; }

    /* ------------------------------------------------------------ output channels */

    void event(ReplyEvent::Kind k, uint32_t call, std::string_view text) {
        if (!out) return;
        if ((k == ReplyEvent::Reasoning || k == ReplyEvent::Content || k == ReplyEvent::CallArgs) &&
            !out->empty() && out->back().kind == k && out->back().call == call) {
            out->back().text.append(text);
            return;
        }
        ReplyEvent e;
        e.kind = k;
        e.call = call;
        e.text.assign(text);
        out->push_back(std::move(e));
    }

    void publish(int ch, bool all) {
        std::string* s; size_t* sent; ReplyEvent::Kind k; uint32_t call = 0;
        if (ch == 0) { s = &msg.reasoning; sent = &sent_r; k = ReplyEvent::Reasoning; }
        else if (ch == 1) { s = &msg.content; sent = &sent_c; k = ReplyEvent::Content; }
        else {
            if (msg.calls.empty()) return;
            s = &msg.calls.back().arguments; sent = &sent_a; k = ReplyEvent::CallArgs;
            call = (uint32_t)msg.calls.size() - 1;
        }
        const size_t end = all ? s->size() : s->size() - utf8_tail(*s, *sent);
        if (end > *sent) {
            event(k, call, std::string_view(*s).substr(*sent, end - *sent));
            *sent = end;
        }
    }

    void touch(int ch) {
        if (cur != ch && cur >= 0) publish(cur, false);
        cur = ch;
    }

    void append_reasoning(const char* p, size_t n) {
        if (n == 0) return;
        if (think_text) { msg.reasoning.append(p, n); return; }
        for (size_t i = 0; i < n; ++i)
            if (!is_blank((unsigned char)p[i])) { think_text = true; break; }
        think_pend.append(p, n);
        if (think_text) { msg.reasoning += think_pend; think_pend.clear(); }
    }

    void publish_all() {
        if (cur >= 0) publish(cur, true);
        publish(0, true);
        publish(1, true);
        publish(2, true);
    }

    void think_out(const char* p, size_t n) {
        if (n == 0) return;
        touch(0);
        append_reasoning(p, n);
    }

    /* Markdown code fences in the answer: a call opener or section opener that arrives while a
     * ``` fence is open is quoted text, not a call (a model asked to show a call writes its native
     * call syntax inside a fence; Muse Glimmer 1.5 does this with <atem:function_calls>). The
     * fence state is the parity of ``` runs in the content emitted so far. */
    bool in_fence = false;
    int fence_ticks = 0;
    void track_fence(const char* p, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            if (p[i] == '`') { if (++fence_ticks == 3) { in_fence = !in_fence; fence_ticks = 0; } }
            else fence_ticks = 0;
        }
    }

    void text_out(const char* p, size_t n) {
        if (n == 0) return;
        if (F.track_fences) track_fence(p, n);
        if (post_call && (!F.f.call_open.empty() || !P.opt.parallel_tool_calls)) lenient();
        touch(1);
        content.add(p, n, msg.content);
    }

    void args_out(std::string_view s) {
        std::string& a = msg.calls.back().arguments;
        for (char ch : s) {
            if (esc) { esc = false; continue; }
            if (ch == '\\' && in_str) { esc = true; continue; }
            if (ch == '"') { in_str = !in_str; continue; }
            if (!in_str) { if (ch == '{') ++depth; else if (ch == '}') --depth; }
        }
        touch(2);
        a.append(s);
    }

    /* The value encoder writes into a scratch string; the arguments see it through args_out so
     * the brace count stays right. */
    std::string scratch;
    void flush_scratch() { if (!scratch.empty()) { args_out(scratch); scratch.clear(); } }

    /* ------------------------------------------------------------ scanning */

    /* Scan text under `d` from the current state, handing plain text to `sink`. Returns the
     * position after a matched delimiter with *hit its index, or `e` with *hit = -1. */
    template <class Sink>
    const char* scan(const Dfa& d, const char* p, const char* e, int* hit, Sink&& sink) {
        *hit = -1;
        while (p < e) {
            if (ds == 0) {
                const char* q = d.skip(p, e);
                if (q > p) sink(p, (size_t)(q - p));
                p = q;
                if (p == e) break;
            }
            const unsigned char c = (unsigned char)*p++;
            const uint16_t ns = d.step(ds, c);
            const size_t keep = d.depth(ns);
            const size_t win = hold.size() + 1;
            if (keep < win) {
                const size_t rel = win - keep;
                if (rel <= hold.size()) {
                    sink(hold.data(), rel);
                    hold.erase(0, rel);
                    hold.push_back((char)c);
                } else {
                    if (!hold.empty()) sink(hold.data(), hold.size());
                    hold.clear();
                    const char cc = (char)c;
                    sink(&cc, 1);
                }
            } else {
                hold.push_back((char)c);
            }
            ds = ns;
            if (d.word(ds) >= 0) {
                *hit = d.word(ds);
                ds = 0;
                hold.clear();
                return p;
            }
        }
        return p;
    }

    void read_again(std::string_view bytes) {
        refeed.append(bytes);
        reread += bytes.size();
    }

    /* ------------------------------------------------------------ calls */

    bool declared_prefix(std::string_view n) const {
        for (const Tool& t : P.tools) {
            const std::string full = t.name + (F.ns_object ? F.ns_core : F.f.name_suffix);
            if (full.size() >= n.size() && full.compare(0, n.size(), n) == 0) return true;
        }
        return false;
    }

    /* A suffixless name (ReplyFormat::Impl::name_open) ends where arg_prefix or end_core begins.
     * Returns which one ended it (0, 1), with *len the name's length before it; or -1, with *len
     * the bytes that are the name's for certain, the rest possibly beginning either. */
    int name_stop(size_t* len) const {
        const std::string* const stops[] = { &F.f.arg_prefix, &F.end_core };
        size_t pend = 0;
        for (int i = 0; i < 2; ++i) {
            const std::string& t = *stops[i];
            if (name.size() >= t.size() && name.compare(name.size() - t.size(), t.size(), t) == 0) {
                *len = name.size() - t.size();
                return i;
            }
            for (size_t k = std::min(t.size() - 1, name.size()); k > pend; --k)
                if (name.compare(name.size() - k, k, t, 0, k) == 0) { pend = k; break; }
        }
        *len = name.size() - pend;
        return -1;
    }

    /* Could these bytes, after any leading whitespace, still be a function name? One holds no
     * '<' and no whitespace before more text, unless a declared name does. Without a tag of its
     * own to close it, a name read from prose that mentions the opener would otherwise be held
     * up to kMaxLooseName bytes. */
    bool name_plausible(std::string_view n) const {
        size_t i = 0;
        while (i < n.size() && is_ws((unsigned char)n[i])) ++i;
        bool gap = false;
        for (; i < n.size(); ++i) {
            const unsigned char c = (unsigned char)n[i];
            if (c == '<') return declared_prefix(n);
            if (is_ws(c)) gap = true;
            else if (gap) return declared_prefix(n);
        }
        return true;
    }

    /* OpenName for a suffixless name. The tag that ends it is read here, as the first of the
     * call's body: an argument's opener, or the call's end. Whitespace around the name is
     * dropped; before it, the grammar does not admit it. */
    const char* open_name_byte(const char* p) {
        size_t len = 0;
        const int stop = name_stop(&len);
        if (stop < 0) {
            if (len > kMaxLooseName || !name_plausible(std::string_view(name).substr(0, len)))
                fail_attempt();
            return p + 1;
        }
        size_t a = 0;
        while (a < len && is_ws((unsigned char)name[a])) ++a;
        const std::string nm(trim_trailing_ws(std::string_view(name).substr(a, len - a)));
        auto it = P.by_name.find(nm);
        tool = it == P.by_name.end() ? -1 : (int)it->second;
        if (tool < 0 && (nm.empty() || nm.find('<') != std::string::npos)) {
            fail_attempt();
            return p + 1;
        }
        name = nm;
        begin_call(a == 0);
        lpos = 0;
        lhold.clear();
        if (stop == 0) {
            start_arg();
        } else {
            finish_call_strictness();
            end_core_done();
        }
        return p + 1;
    }

    void complete_section_call() {
        if (pending_section_call == (size_t)-1) return;
        msg.calls[pending_section_call].closed = true;
        event(ReplyEvent::CallEnd, (uint32_t)pending_section_call, {});
        pending_section_call = (size_t)-1;
    }

    void open_section() {
        if (section_active) { lenient(); return; }
        section_active = true;
        section_calls_at_open = calls;
    }

    void close_section() {
        if (!section_active) { lenient(); return; }
        if (calls == section_calls_at_open) lenient();
        complete_section_call();
        section_active = false;
    }

    /* A section close before call_end leaves the last call incomplete: it must never be exposed
     * as an executable tool call. Keep its bytes available to content_with_open_call(). */
    void abandon_call_at_section_close() {
        lenient();
        if (cur == 2) publish(2, true);
        cur = -1;
        section_active = false;
        post_call = false;
        ds = 0;
        hold.clear();
        lhold.clear();
        st = St::Text;
    }

    /* The call opener has matched at `att`; whether a call follows is decided below. */
    void begin_attempt(St from) {
        origin = from;
        name.clear();
        tool = -1;
        lpos = 0;
        loose = false;
        wrapped = !F.f.call_open.empty();
        if (!P.calls) { fail_attempt(); return; }
        st = F.f.call_open.empty() ? St::OpenName : St::OpenWs;
    }

    /* An opener matched in content. In a wrapped format the first is call_open's core, whose
     * trailing whitespace decides whether the grammar opened a call; the second is name_prefix
     * without the wrapper, which is always loose. */
    void begin_text_attempt(int which) {
        origin = St::Text;
        name.clear();
        tool = -1;
        lpos = 0;
        trail = 0;
        att = F.openers[(size_t)which];
        if (F.f.call_open.empty()) {
            loose = false;
            wrapped = false;
            st = St::OpenName;
        } else if (which == 0) {
            loose = false;
            wrapped = true;
            st = St::OpenCoTail;
        } else {
            loose = true;
            wrapped = false;
            st = St::OpenName;
        }
    }

    /* Whitespace after a loose opener: any byte at or below a space, which covers a model's stray
     * control characters. */
    static bool loose_ws(unsigned char c) { return c <= ' '; }
    /* A reasoning close in the answer, with no reasoning block open: the content_close of an answer
     * message still open (chat_format_check allows content_close only as reasoning_close), or else
     * outside the format. Either way not part of the answer. */
    void close_with_no_block() {
        if (open_answers > 0) --open_answers;
        else lenient();
    }
    /* The answer's header was read: its declared close is now in the format, once. */
    void answer_opened() {
        if (!F.f.content_close.empty()) ++open_answers;
    }

    /* Not a call after all: the opener's first byte is text of the region it was found in, and
     * everything after it is read again from there. */
    void fail_attempt() {
        /* The grammar committed to a call at its own opener, so a call that does not follow
         * leaves it; a loose opener that turns out to be text is text, within it. */
        if (!loose && !F.bare_json) lenient();
        loose = false;
        st = origin;
        ds = 0;
        hold.clear();
        lhold.clear();
        if (origin == St::Think) think_out(att.data(), 1);
        else text_out(att.data(), 1);
        read_again(std::string_view(att).substr(1));
        att.clear();
    }

    void begin_call(bool exact) {
        complete_section_call();
        if (!exact || tool < 0) lenient();
        if (!P.opt.parallel_tool_calls && calls > 0) lenient();
        if (cur >= 0) publish(cur, false);
        if (cur == 2) publish(2, true);
        const std::string_view nm = trim_trailing_ws(std::string_view(name).substr(
            0, name.size() - F.ns_core.size()));
        ReplyCall c;
        c.name.assign(nm);
        c.at = fr_raw(att_at >= P.tail.size() ? att_at - P.tail.size() : 0);
        c.content_at = msg.content.size();
        c.content_held = content.pending();
        msg.calls.push_back(std::move(c));
        sent_a = 0;
        cur = -1;
        event(ReplyEvent::CallBegin, (uint32_t)msg.calls.size() - 1, msg.calls.back().name);
        depth = 0; in_str = false; esc = false;
        argc = 0;
        given.clear();
        ++calls;
        att.clear();
        post_call = false;
        if (F.object) {
            /* The arguments are the object's, and its `{` is written now: a reply that ends
             * here is a call with no arguments yet, as in the tagged family. */
            obj_out("{");
            ostack.assign(1, '{');
            okey = ocomma = vpending = false;
            ofirst = true;
            jhi.clear();
            st = F.ns_object ? St::ObjKey : St::ObjStart;
            return;
        }
        args_out("{");
        st = St::Body;
    }

    /* ------------------------------------------------------------ the argument object
     *
     * The object family's argument object, read as it streams and written as JSON as it is read:
     * brackets and separators as they come, a key once its `:` shows it is one, a string as its
     * bytes arrive, and a bare value like a typed tagged value (ValueOut, Raw): held while it
     * could still be a literal or a number, else a string. Dialect spellings (string delimiters,
     * bare keys) are respelled. Departures from the dialect (a missing or trailing separator, a
     * mismatched bracket, an object cut off by the call's close) are repaired locally and clear
     * strict(). A closed call's arguments are always JSON. */

    void obj_out(std::string_view s) {
        if (s.empty()) return;
        touch(2);
        msg.calls.back().arguments.append(s.data(), s.size());
    }
    void obj_flush() { if (!scratch.empty()) { obj_out(scratch); scratch.clear(); } }

    /* A member or an element begins: the separator before it, if one was read, goes out now. */
    void obj_sep() {
        if (ocomma) { obj_out(","); ocomma = false; }
        ofirst = false;
    }

    /* The outermost bracket closed: what follows the object. */
    void obj_done() {
        if (!F.end_core.empty()) { lpos = 0; lhold.clear(); st = St::ObjEnd; }
        else end_call();
    }

    /* A closing bracket where a key, a value or a separator may stand. A separator before it is
     * dropped, and a bracket of the other kind closes the open container all the same. */
    void obj_close_bracket(char c) {
        if (ocomma) { lenient(); ocomma = false; }
        const char top = ostack.back();
        if ((top == '{') != (c == '}')) lenient();
        if (vpending) { lenient(); obj_out("null"); vpending = false; }
        ostack.pop_back();
        ofirst = false;
        obj_out(top == '{' ? "}" : "]");
        if (ostack.empty()) obj_done();
        else st = St::ObjAfter;
    }

    /* The punctuation after a value. */
    void obj_struct(char c) {
        if (c != ',') { obj_close_bracket(c); return; }
        if (ocomma) lenient();          /* `,,`: one separator */
        ocomma = true;
        ofirst = false;
        okey = ostack.back() == '{';
        st = okey ? St::ObjKey : St::ObjValue;
    }

    bool obj_lit_start(unsigned char c) const {
        for (const std::string& l : F.obj_lits)
            if ((unsigned char)l[0] == c) return true;
        return false;
    }

    /* Bytes that open no string and close no call: a bare key or a bare value. */
    void obj_bare_begin() {
        ds = 0;
        hold.clear();
        if (okey) {
            if (!F.f.object_bare_keys) lenient();
            name.clear();
            key_long = false;
            st = St::ObjKeyBare;
            return;
        }
        obj_sep();
        vpending = false;
        bare_txt.clear();
        val.begin(ValueOut::Raw, /*cdata=*/false, /*lead=*/false, /*trail=*/false, scratch);
        obj_flush();
        st = St::ObjBare;
    }

    /* An unquoted key's bytes, held until its `:` shows it is one. Past kMaxLooseName it is no
     * key a tool declares, most likely prose where the object should be: it goes out from there
     * on as it arrives, still as the key, so the client gets the text and nothing is held. */
    void key_text(const char* q, size_t n) {
        if (!key_long) {
            const size_t k = std::min(n, kMaxLooseName + 1 - name.size());
            name.append(q, k);
            if (name.size() <= kMaxLooseName) return;
            q += k;
            n -= k;
            key_long = true;
            obj_sep();
            obj_out("\"");
            json_escape_into(msg.calls.back().arguments, name.data(), name.size());
            name.clear();
        }
        if (n == 0) return;
        touch(2);
        json_escape_into(msg.calls.back().arguments, q, n);
    }

    static constexpr size_t kBareKeep = 64;   /* longer than any number a model writes */

    /* A bare value ended: one that is no JSON number or literal was read by the recovery rule. */
    void bare_done() {
        const std::string_view v = trim_trailing_ws(bare_txt);
        const bool json = bare_txt.size() < kBareKeep && !v.empty() &&
                          (v == "true" || v == "false" || v == "null" ||
                           ((v[0] == '-' || (v[0] >= '0' && v[0] <= '9')) &&
                            Json::accept(v)));
        if (!json) lenient();
    }

    /* A JSON string, which is the dialect's own only when it declares no string delimiters. */
    void json_string_begin() {
        if (!F.f.object_string_open.empty()) lenient();
        obj_out("\"");
        vheld.clear();
        st = St::ObjJStr;
    }

    /* One of the anchored literals matched where a key or a value may begin. */
    void obj_lit_done(uint8_t kind) {
        if (kind == ReplyFormat::Impl::LitString) {
            obj_sep();
            if (!okey) vpending = false;
            obj_out("\"");
            ds = 0;
            hold.clear();
            str_begin();
            st = St::ObjStr;
            return;
        }
        /* The call's close or end where the object wanted more: the reply left the object
         * unclosed, and the call ends here with it closed. */
        lenient();
        ocomma = false;
        if (kind == ReplyFormat::Impl::LitClose) end_call_at_close();
        else end_core_done();
    }

    /* A JSON string's text goes out as is, with its escapes checked, since a client's JSON parser
     * refuses all three of: a non-JSON escape (written as the backslash and letter as text), a
     * raw control character (escaped), and a surrogate escape that is not half of a pair
     * (written as U+FFFD). */
    void jstr_char(const char* q, size_t n) {
        if (n == 0) return;
        if (!jhi.empty()) { lenient(); jhi.clear(); obj_out("\\ufffd"); }
        touch(2);
        json_escape_into(msg.calls.back().arguments, q, n);
    }

    void jstr_escape_done(const std::string& e) {
        /* e: a complete two-character escape, or a "u" escape with its four digits. */
        if (e.size() == 6) {
            const unsigned long cp = std::strtoul(e.c_str() + 2, nullptr, 16);
            if (cp >= 0xD800 && cp <= 0xDBFF) {
                if (!jhi.empty()) { lenient(); obj_out("\\ufffd"); }
                jhi = e;
                return;
            }
            if (cp >= 0xDC00 && cp <= 0xDFFF) {
                if (jhi.empty()) { lenient(); obj_out("\\ufffd"); return; }
                obj_out(jhi + e);
                jhi.clear();
                return;
            }
        }
        if (!jhi.empty()) { lenient(); jhi.clear(); obj_out("\\ufffd"); }
        obj_out(e);
    }

    static constexpr size_t kRunKeep  = 16;   /* the closers a string's end may hold back */
    static constexpr size_t kLookKeep = 32;   /* what deciding a close may read ahead */

    static bool run_byte(char c) {
        return c == '}' || c == ']' || c == '"' || c == '`' || c == '\'' || is_ws((unsigned char)c);
    }

    void str_begin() { srun.clear(); nq = nb = ns = 0; }
    void str_emit(const char* q, size_t n) {
        if (n == 0) return;
        nq += (size_t)std::count(q, q + n, '"');
        nb += (size_t)std::count(q, q + n, '`');
        ns += (size_t)std::count(q, q + n, '\'');
        touch(2);
        json_escape_into(msg.calls.back().arguments, q, n);
    }
    void str_flush() { str_emit(srun.data(), srun.size()); srun.clear(); }

    /* A string's text: all of it goes out but a trailing run of whitespace and closers. */
    void str_text(const char* q, size_t n) {
        size_t k = n;
        while (k > 0 && run_byte(q[k - 1])) --k;
        if (k > 0) { str_flush(); str_emit(q, k); }
        srun.append(q + k, n - k);
        if (srun.size() > kRunKeep) {
            const size_t out = srun.size() - kRunKeep;
            str_emit(srun.data(), out);
            srun.erase(0, out);
        }
    }

    /* Where the held run stops being text: the closers after that point close every open bracket
     * of the object, innermost first, as a model writes them before the call's close (read from
     * the end, the last closes the outermost). npos if they do not. */
    size_t run_cut() const {
        size_t i = srun.size(), k = 0;
        while (i > 0 && k < ostack.size()) {
            const char c = srun[i - 1];
            if (is_ws((unsigned char)c)) { --i; continue; }
            if (c != (ostack[k] == '{' ? '}' : ']')) break;
            --i;
            ++k;
        }
        return k == ostack.size() && k > 0 ? i : std::string::npos;
    }

    /* The call's close in a string whose held run closes the whole object: the model left the
     * string open, and the call ends here at the first closing bracket run before the call close.
     * The closers are the object's. A quote or backtick just before them that leaves an odd count
     * of its kind in the string was the string's close in the wrong spelling. */
    void cut_begin() {
        const size_t cut = run_cut();
        if (cut == std::string::npos) { str_flush(); str_emit(F.cc_core.data(), F.cc_core.size()); return; }
        lenient();
        size_t keep = cut;
        if (keep > 0 && (srun[keep - 1] == '"' || srun[keep - 1] == '`' || srun[keep - 1] == '\'')) {
            const char c = srun[keep - 1];
            const size_t n = (c == '"' ? nq : c == '`' ? nb : ns) +
                             (size_t)std::count(srun.begin(), srun.begin() + (long)keep, c);
            if (n % 2 == 1) --keep;
        }
        str_emit(srun.data(), keep);
        srun.clear();
        jhi.clear();
        obj_out(okey ? "\":null" : "\"");
        vpending = false;
        ocomma = false;
        /* As after a call's close of its own: a repeated close goes with it. */
        end_call();
    }

    /* After a plain quote in a plain-quoted value: 0 not yet known; 1 it closed the value (the
     * object goes on with a member, an element, its closers or the call's close); 2 it was text. */
    int q_verdict() const {
        const std::string& q = qtail;
        if (q.size() > kLookKeep) return 2;
        const size_t n = q.size();
        size_t i = 0, top = ostack.size();
        auto ws = [&] { while (i < n && is_ws((unsigned char)q[i])) ++i; };
        ws();
        while (i < n && top > 0 && q[i] == (ostack[top - 1] == '{' ? '}' : ']')) { --top; ++i; ws(); }
        if (i == n) return 0;
        const std::string& so = F.f.object_string_open;
        std::string_view r(q.data() + i, n - i);
        if (!F.cc_core.empty()) {
            if (r.starts_with(F.cc_core)) return 1;
            if (std::string_view(F.cc_core).starts_with(r)) return 0;
        }
        if (top == 0 || q[i] != ',') return 2;
        ++i;
        ws();
        if (i == n) return 0;
        r = std::string_view(q.data() + i, n - i);
        const unsigned char c = (unsigned char)q[i];
        if (r.starts_with(so)) return 1;
        if (std::string_view(so).starts_with(r)) return 0;
        if (ostack[top - 1] == '{') {
            if (!(std::isalpha(c) || c == '_')) return 2;
            while (i < n && (std::isalnum((unsigned char)q[i]) || q[i] == '_')) ++i;
            ws();
            if (i == n) return 0;
            return q[i] == ':' ? 1 : 2;
        }
        return (c == '"' || c == '\'' || c == '{' || c == '[' || c == '-' || std::isdigit(c)) ? 1 : 2;
    }

    void q_done(bool closed) {
        std::string again;
        again.swap(qtail);
        if (closed) {
            str_flush();
            obj_string_done();
        } else {
            if (qmode == 0) qmode = 2;
            str_text(&qc, 1);
            st = St::ObjQStr;
        }
        read_again(again);
    }

    /* A string or a key closed. */
    void obj_string_done() {
        if (!jhi.empty()) { lenient(); jhi.clear(); obj_out("\\ufffd"); }
        obj_out("\"");
        st = okey ? St::ObjColon : St::ObjAfter;
    }

    /* The core of call_end has matched. The whitespace the format writes after it is part of the
     * tag, so the call closes once that arrives too (a reply that ends in between leaves the call
     * open, as the grammar does); a reply that goes straight on without it still closes the call. */
    void end_core_done() {
        trail = 0;
        if (F.end_trail.empty() || loose) end_call();
        else st = St::EndTail;
    }

    /* The call's close tag: the arguments object is closed with as many braces as it has open
     * outside strings. A string-typed value is always closed by its own suffix before this can
     * match, so no quote is ever pending here; a raw value that left a string open is passed
     * through as the model wrote it. */
    void end_call() {
        if (F.object) {
            /* What the object left open is closed, so the arguments are JSON: a key whose value
             * never came is null, and each bracket gets its partner. */
            std::string close = vpending ? "null" : "";
            vpending = false;
            for (auto it = ostack.rbegin(); it != ostack.rend(); ++it) close += *it == '{' ? '}' : ']';
            ostack.clear();
            obj_out(close);
        } else {
            std::string close((size_t)std::max(depth, 0), '}');
            args_out(close);
        }
        publish(2, true);
        if (section_active) {
            pending_section_call = msg.calls.size() - 1;
        } else {
            msg.calls.back().closed = true;
            event(ReplyEvent::CallEnd, (uint32_t)msg.calls.size() - 1, {});
        }
        cur = -1;
        lpos = 0;
        lhold.clear();
        if (F.f.call_open.empty()) st = St::AfterCall;
        else if (wrapped) st = St::AfterEnd;
        else after_loose_call();
    }

    /* The wrapper's close inside a wrapped call whose own close is missing ends both the call and
     * the wrapper. Lenient, since the grammar requires call_end first, but it must be read as a
     * close or the next call's arguments would be read into this one. */
    void end_call_at_close() {
        lenient();
        end_call();
        if (loose) after_loose_call();
        else st = St::AfterCall;
    }

    /* A loose call whose argument name runs into a tag was a call only as far as its arguments
     * before it: the call ends there, and the argument's opener and all after it are content. */
    void end_loose_call_at_arg(bool closed_name) {
        std::string replay = F.f.arg_prefix + name;
        if (closed_name) replay += name_end();
        name.clear();
        name_lt = false;
        wrapped = false;
        end_call();
        read_again(replay);
    }

    /* After a loose call the text goes on as content, whitespace included: the grammar never
     * opened the call, so nothing of its punctuation claims the spacing around it. */
    void after_loose_call() {
        loose = false;
        post_call = true;
        ds = 0;
        hold.clear();
        st = St::Text;
    }

    const Tool* cur_tool() const {
        return tool >= 0 ? &P.tools[(size_t)tool] : nullptr;
    }

    /* The argument name is complete. */
    void begin_value() {
        std::string_view nm = trim_arg_name(
            std::string_view(name).substr(0, name.size() - name_end().size()));
        param = nullptr;
        if (const Tool* t = cur_tool()) {
            auto it = t->params.find(std::string(nm));
            const bool exact = nm.size() + name_end().size() == name.size();
            /* The grammar binds a declared name to its own arm by the raw spelling; a name that
             * only trims to a declared one is read by the generic arm, as text. */
            if (it != t->params.end() && exact) {
                param = &it->second;
            } else if (it == t->params.end() && exact) {
                /* A name that repeats its own tag's opening, `<parameter=parameter=command>`: the
                 * grammar's undeclared arm takes it, and the call would reach the tool without
                 * the argument it names. Read as that declared argument, leniently. */
                const std::string_view rep = std::string_view(F.f.arg_prefix).substr(1);
                std::string_view rest = nm;
                while (!rep.empty() && rest.size() > rep.size() &&
                       rest.compare(0, rep.size(), rep) == 0)
                    rest.remove_prefix(rep.size());
                if (rest.size() < nm.size()) {
                    auto jt = t->params.find(std::string(rest));
                    if (jt != t->params.end()) {
                        lenient();
                        nm = rest;
                        param = &jt->second;
                    }
                }
            }
        }
        given.emplace_back(nm);
        std::string key = argc > 0 ? "," : "";
        key += json_quote(nm);
        key += ':';
        args_out(key);
        ++argc;
        name.clear();
        /* With typed tags the reply's own tag says JSON or string, for any name; else the
         * declared schema does. */
        if (F.f.typed_tags() ? json_tag : (param && param->mode != Param::String)) {
            val_mixed_types = F.f.typed_tags()
                                  ? 0
                                  : (param->mode == Param::Mixed ? param->json_types : 0);
            js.reset(val_mixed_types ? val_mixed_types : uint8_t(COMMON_SCHEMA_TYPE_ALL));
            vheld.clear();
            val_lead_done = !lead_newline();
            st = St::ValJson;
        } else {
            val_mixed_types = 0;
            start_text_value(ValueOut::String);
        }
    }

    /* What ends an argument name and a value in the call being read: the tags as the format
     * writes them, or their cores in a loose call. */
    const std::string& name_end() const {
        if (json_tag) return loose ? F.name_end_json_core : F.name_end_json;
        return loose ? F.name_end_core : F.name_end;
    }
    const std::string& value_suffix() const { return loose ? F.value_core : F.f.arg_value_suffix; }

    /* A CDATA section is punctuation around any value the format lets carry one, typed or not. */
    bool cdata() const { return F.f.string_value == ChatValue::Cdata; }

    /* The newline that opens a value is punctuation unless the tag before it has written it
     * already: Qwen's `<parameter=NAME>\n` ends with the newline the template puts before the
     * value, and a second one is the value's own. */
    bool lead_newline() const {
        const std::string& ne = name_end();
        return F.f.value_newlines && (ne.empty() || ne.back() != '\n');
    }

    /* `lit` continues the literal held in lhold (lpos bytes) with `c`. */
    bool extends(const std::string& lit, char c) const {
        return lpos < lit.size() && lit[lpos] == c && lit.compare(0, lpos, lhold) == 0;
    }

    void begin_value_out(ValueOut::Mode m, bool json = false) {
        const std::string& suffix = value_suffix();
        const bool trailing = F.f.value_newlines &&
            (suffix.empty() || (suffix.front() != '\n' && suffix.compare(0, 2, "\r\n") != 0));
        val.begin(m, cdata(), lead_newline(), trailing, scratch, json);
    }

    void start_text_value(ValueOut::Mode m) {
        vmode = m;
        begin_value_out(m);
        flush_scratch();
        ds = 0;
        hold.clear();
        lhold.clear();
        st = cdata() && F.f.value_newlines ? St::ValStart : St::ValText;
    }

    /* A text value is complete: its ends are trimmed and the string closed. */
    void text_value_done() {
        val.finish(false, scratch);
        if (vmode == ValueOut::String) scratch += '"';
        flush_scratch();
        st = St::Body;
    }

    /* `s` against the literal `t`: 1 it starts with it, 0 it is a proper prefix of it, 2 neither
     * (or `t` is empty). */
    static int lit_at(std::string_view s, const std::string& t) {
        if (t.empty()) return 2;
        if (s.size() < t.size()) return t.compare(0, s.size(), s) == 0 ? 0 : 2;
        return s.compare(0, t.size(), t) == 0 ? 1 : 2;
    }

    /* `r`, the text after a value's suffix and its whitespace, against the next argument's tag:
     * 1 it is one, 0 not yet known, 2 it is not. Any arg_prefix is, as before, except one whose
     * name this call has already given: that is a file quoting the format, writing a call to the
     * same tool. A name that does not close within a name's length, or holds a tag, is left to
     * the argument-name states, which read it as they always did. */
    int vc_next_arg(std::string_view r) const {
        const int a = lit_at(r, F.f.arg_prefix);
        if (a != 1) return a;
        r.remove_prefix(F.f.arg_prefix.size());
        size_t at = std::string_view::npos;
        for (const std::string* ne : { &F.name_end_core, &F.name_end_json_core })
            if (!ne->empty()) at = std::min(at, r.find(*ne));
        const std::string_view nm = at == std::string_view::npos ? r : r.substr(0, at);
        if (nm.size() > std::max(P.longest_param, kLookName) ||
            nm.find_first_of("<\n") != std::string_view::npos)
            return 1;
        if (at == std::string_view::npos) return 0;
        const std::string_view key = trim_arg_name(nm);
        for (const std::string& g : given)
            if (g == key) return 2;
        return 1;
    }

    /* `t`, the text after a wrapped call's close and its whitespace, against another call: the
     * opener (or name_prefix alone, as models write it) and the name of a tool the request has.
     * 1 it is one, 0 not yet known, 2 it is not. */
    int vc_next_call(std::string_view t) const {
        if (const int o = lit_at(t, F.co_core); o == 0) {
            return 0;
        } else if (o == 1) {
            size_t k = F.co_core.size();
            const size_t from = k;
            while (k < t.size() && is_ws((unsigned char)t[k])) ++k;
            if (k - from > kCloseWs) return 2;
            if (k == t.size()) return 0;
            t.remove_prefix(k);
        }
        const int np = lit_at(t, F.f.name_prefix);
        if (np != 1) return np;
        t.remove_prefix(F.f.name_prefix.size());
        if (F.ns_core.empty()) return 1;
        const size_t at = t.find(F.ns_core);
        const std::string_view nm = at == std::string_view::npos ? t : t.substr(0, at);
        if (nm.size() > P.longest_tool || nm.find_first_of("<\n") != std::string_view::npos)
            return 2;
        if (at == std::string_view::npos) return 0;
        return P.by_name.count(std::string(trim_trailing_ws(nm))) ? 1 : 2;
    }

    /* After a value's suffix: 0 not yet known; 1 the suffix closed the value, since what follows
     * is the next argument or the call's close (or the wrapper's, or the section's); 2 it was
     * the value's own text, and the value goes on. A wrapped call's close counts only where the
     * wrapper's close or another call follows it, so a value may quote a call, as a file about
     * the format does. */
    int vc_verdict() const {
        const std::string& q = vtail;
        const size_t n = q.size();
        size_t i = 0;
        while (i < n && is_ws((unsigned char)q[i])) ++i;
        if (i > kCloseWs) return 2;
        if (i == n) return 0;
        const std::string_view r(q.data() + i, n - i);
        if (const int a = vc_next_arg(r); a != 2) return a;
        const std::string& fc = F.end_core;
        if (const int f = lit_at(r, fc); f != 2) {
            if (f == 0) return 0;
            if (!wrapped || F.cc_core.empty()) return 1;
            size_t j = i + fc.size();
            const size_t from = j;
            while (j < n && is_ws((unsigned char)q[j])) ++j;
            if (j - from > kCloseWs) return 2;
            if (j == n) return 0;
            const std::string_view t(q.data() + j, n - j);
            const int c = lit_at(t, F.cc_core);
            return c == 2 ? vc_next_call(t) : c;
        }
        int best = 2;
        if (wrapped) best = std::min(best, lit_at(r, F.cc_core));
        best = std::min(best, lit_at(r, F.section_close_core));
        return best;
    }

    /* The bytes after a value's suffix decided it, and are read again either way. Where the
     * suffix was text, that is a near miss of the call syntax, counted in `reread` like any
     * other. Where it closed the value, the bytes are the call's next tags, held only to decide:
     * a well-formed call still counts as read once, and what is held is bounded per value
     * (hold_bound). */
    void vc_done(bool closed) {
        std::string again;
        again.swap(vtail);
        if (closed) {
            text_value_done();
            refeed.append(again);
            return;
        }
        const std::string& vs = value_suffix();
        val.add(vs.data(), vs.size(), scratch);
        flush_scratch();
        st = St::ValText;
        read_again(again);
    }

    /* In St::ValJson, when lead_newline() is true, at most one leading '\n' or '\r\n' is format
     * punctuation and skipped before JsonScan sees the value. Returns: 1 consumed (keep going),
     * 0 not a leading newline (feed c to JsonScan), -1 lone '\r' followed by non-'\n' (fail JSON). */
    int consume_json_lead(unsigned char c) {
        if (vheld.empty()) {
            if (c == '\n') { vheld.push_back('\n'); val_lead_done = true; return 1; }
            if (c == '\r') { vheld.push_back('\r'); return 1; }
            val_lead_done = true;
            return 0;
        }
        /* vheld holds a lone '\r' waiting to see if '\n' follows. */
        val_lead_done = true;
        if (c == '\n') { vheld.push_back('\n'); return 1; }
        return -1;
    }

    /* A JSON-typed value that parsed and then met its suffix: the JSON text and the whitespace
     * after it. A client's JSON parser is slightly stricter than JsonScan's reading of the
     * grammar's JSON (a number past a double's range such as `1e400`, an unpaired UTF-16
     * surrogate escape, a vertical tab or form feed after the value). Such a value is read by the
     * grammar's other arm, as text, so the arguments stay JSON. */
    void json_value_done(std::string_view text) {
        const bool ok = Json::accept(text);
        if (val_mixed_types && !ok) {
            begin_value_out(ValueOut::String);
            val.add(text.data(), text.size(), scratch);
            val.finish(false, scratch);
            scratch += '"';
            flush_scratch();
            return;
        }
        begin_value_out(ValueOut::Raw, /*json=*/ok);
        val.add(text.data(), text.size(), scratch);
        val.finish(false, scratch);
        flush_scratch();
    }

    /* ------------------------------------------------------------ the machine
     *
     * One step consumes at least one byte, or queues bytes to be read again. */
    const char* step(const char* p, const char* e) {
        int hit = -1;
        switch (st) {
        case St::LeadWs:
            while (p < e && is_ws((unsigned char)*p)) ++p;
            if (p < e) st = after_lead();
            return p;

        case St::ThinkOpen: {
            const unsigned char c = (unsigned char)*p;
            if (lpos < F.open_core.size() && (unsigned char)F.open_core[lpos] == c) {
                lhold.push_back((char)c);
                if (++lpos == F.open_core.size()) { lhold.clear(); trail = 0; st = St::ThinkOpenWs; }
                return p + 1;
            }
            /* No block: what was held is read again as whatever follows one. */
            st = after_no_block();
            read_again(lhold);
            lhold.clear();
            return p;
        }

        case St::ContentOpen: {
            const unsigned char c = (unsigned char)*p;
            if (lpos < F.f.content_open.size() && (unsigned char)F.f.content_open[lpos] == c) {
                lhold.push_back((char)c);
                if (++lpos == F.f.content_open.size()) {
                    lhold.clear();
                    answer_opened();
                    st = after_think();
                }
                return p + 1;
            }
            /* Not the header: what was held is content (or the start of the document). */
            st = after_think();
            read_again(lhold);
            lhold.clear();
            return p;
        }

        case St::ThinkOpenWs:
            if (trail >= F.open_trail.size()) {
                st = St::Think; ds = 0; hold.clear(); return p;
            }
            if (*p == F.open_trail[trail]) { ++trail; return p + 1; }
            ++trail;
            return p;

        case St::Think: {
            const Dfa& d = P.breaks ? F.think_breaks : F.think;
            p = scan(d, p, e, &hit, [this](const char* q, size_t n) { think_out(q, n); });
            if (hit == 0) { trail = 0; st = St::ThinkCloseWs; }
            else if (hit > 0 && P.defer && !held_off &&
                     (F.section_open_core.empty() || section_active ||
                      d.pattern(hit) == F.section_open_core)) {
                /* Not yet a call: decided by what follows (ThinkHeld). */
                held = held_marker = d.pattern(hit);
                held_from = held_open = held.size();
                held_done = 0;
                held_in_call = true;
                held_in_arg = false;
                st = St::ThinkHeld;
            }
            else if (hit > 0) {
                const std::string& marker = d.pattern(hit);
                if (!F.section_open_core.empty() && marker == F.section_open_core) {
                    open_section();
                    st = St::Text;
                } else if (!F.section_open_core.empty() && !section_active) {
                    /* A call-looking tag cannot bypass the required outer section, including
                     * when it appears in an unclosed reasoning block. */
                    think_out(marker.data(), marker.size());
                } else {
                    att = marker;
                    att_at = here(p) - att.size();
                    begin_attempt(St::Think);
                }
            }
            return p;
        }

        case St::ThinkHeld: {
            /* The block's close ends the hold: everything held was reasoning, and the close is
             * read again in St::Think. A close inside the held call (an argument's text, up to the
             * call's own close) does not count. Without one, the hold ends at kHeldMax or at the
             * reply's end (finish_all), and the held bytes are read again as the call they are.
             * Only the held bytes are searched, and only for these three tags, and only the first
             * kHeldMax + 1 of them: past the bound the hold has ended whatever follows, so a close
             * beyond it decides nothing, however the bytes were cut into feeds. */
            held.append(p, (size_t)(e - p));
            const std::string_view win =
                std::string_view(held).substr(0, std::min(held.size(), kHeldMax + 1));
            const std::string& end = !F.section_open_core.empty() && held_marker == F.section_open_core
                                         ? F.section_close_core
                                         : (!F.cc_core.empty() ? F.cc_core : F.end_core);
            const bool tagged_args = !F.object && !F.f.arg_prefix.empty() && !F.value_core.empty();
            const std::string& arg_open = F.f.arg_prefix;
            const std::string& arg_close = F.value_core;
            for (;;) {
                const int json = held_in_call ? held_json_call(win) : 2;
                if (json == 0) break;
                if (json == 1) {
                    const size_t at = find_unquoted(win, end, &held_from, &held_in_arg);
                    if (at == std::string::npos) break;
                    held_in_call = false;
                    held_from = held_done = at + end.size();
                    continue;
                }
                if (held_in_call) {
                    if (held_in_arg) {
                        const size_t ac = win.find(arg_close, held_from);
                        if (ac == std::string::npos) {
                            held_from = win.size() >= arg_close.size()
                                            ? win.size() - arg_close.size() + 1 : 0;
                            break;
                        }
                        held_in_arg = false;
                        held_from = ac + arg_close.size();
                        continue;
                    }
                    const size_t at = end.empty() ? held_from : win.find(end, held_from);
                    const size_t ao = tagged_args ? win.find(arg_open, held_from)
                                                  : std::string::npos;
                    if (ao != std::string::npos && (at == std::string::npos || ao < at)) {
                        held_in_arg = true;
                        held_from = ao + arg_open.size();
                        continue;
                    }
                    if (at == std::string::npos) {
                        const size_t keep = tagged_args ? std::max(end.size(), arg_open.size())
                                                        : end.size();
                        held_from = win.size() >= keep ? win.size() - keep + 1 : 0;
                        break;
                    }
                    held_in_call = false;
                    held_from = held_done = at + end.size();
                    continue;
                }
                const size_t c = win.find(F.close_core, held_from);
                const size_t o = win.find(held_marker, held_from);
                if (c != std::string::npos && (o == std::string::npos || c < o)) {
                    think_out(held.data(), c);
                    read_again(std::string_view(held).substr(c));
                    held.clear();
                    st = St::Think;
                    return e;
                }
                if (o != std::string::npos) {
                    held_in_call = true;
                    held_in_arg = false;
                    held_from = held_open = o + held_marker.size();
                    continue;
                }
                const size_t keep = std::max(F.close_core.size(), held_marker.size());
                held_from = win.size() >= keep ? win.size() - keep + 1 : 0;
                break;
            }
            if (held.size() > kHeldMax) release_held();
            return e;
        }

        case St::ThinkCloseWs:
            if (trail >= F.close_trail.size()) { st = after_think(); return p; }
            if (*p == F.close_trail[trail]) { ++trail; return p + 1; }
            ++trail;
            return p;

        case St::Text:
            if (!text_dfa) {
                text_out(p, (size_t)(e - p));
                return e;
            }
            p = scan(*text_dfa, p, e, &hit, [this](const char* q, size_t n) { text_out(q, n); });
            if (hit < 0) return p;
            if (P.anywhere && !P.calls) {
                if (hit == 0) { trail = 0; st = St::ThinkOpenWs; }
                else close_with_no_block();
                return p;
            }
            /* Muse Glimmer only: real calls open their own `to=NAME` turn, so an ATEM block inside
             * a ``` fence in plain/user content is always a quotation. Other formats keep their
             * grammar's reading. */
            if (in_fence && F.track_fences &&
                ((size_t)hit < n_open || (size_t)hit == F.section_open_hit)) {
                const std::string& marker = F.text_markers[(size_t)hit];
                text_out(marker.data(), marker.size());
                return p;
            }
            if ((size_t)hit < n_open) {
                if (!F.section_open_core.empty() && !section_active) {
                    /* The call-looking tag is ordinary content outside the required wrapper. */
                    const std::string& marker = F.text_markers[(size_t)hit];
                    text_out(marker.data(), marker.size());
                } else {
                    att_at = here(p) - F.openers[(size_t)hit].size();
                    begin_text_attempt(hit);
                }
            } else if ((size_t)hit == F.section_open_hit) {
                open_section();
            } else if ((size_t)hit == F.section_close_hit) {
                if (!section_active) {
                    if (!(in_fence && F.track_fences)) lenient();
                    const std::string& marker = F.text_markers[(size_t)hit];
                    text_out(marker.data(), marker.size());
                } else {
                    close_section();
                }
            } else if ((size_t)hit == F.think_open_hit) {
                /* A reasoning block opens again, later in the reply. */
                trail = 0;
                st = St::ThinkOpenWs;
            } else if ((size_t)hit == F.think_close_hit) {
                /* Its close with no block open: not part of the answer. */
                close_with_no_block();
            }
            return p;

        case St::OpenCoTail:
            if (trail < F.co_trail.size() && *p == F.co_trail[trail]) {
                att.push_back(*p);
                if (++trail == F.co_trail.size()) st = St::OpenWs;
                return p + 1;
            }
            /* call_open's core without its whitespace: a loose opener. */
            loose = trail < F.co_trail.size();
            st = St::OpenWs;
            return p;

        case St::OpenWs:
            if (loose) {
                while (p < e && loose_ws((unsigned char)*p)) att.push_back(*p++);
            } else {
                while (p < e && is_ws((unsigned char)*p)) att.push_back(*p++);
            }
            if (p < e) { lpos = 0; st = St::OpenPrefix; }
            return p;

        case St::OpenPrefix: {
            const char c = *p;
            att.push_back(c);
            if (c != F.f.name_prefix[lpos]) { fail_attempt(); return p + 1; }
            if (++lpos == F.f.name_prefix.size()) { name.clear(); st = St::OpenName; }
            return p + 1;
        }

        case St::OpenName: {
            const char c = *p;
            att.push_back(c);
            name.push_back(c);
            if (F.name_open) return open_name_byte(p);
            const size_t k = F.ns_core.size();
            if (name.size() >= k && name.compare(name.size() - k, k, F.ns_core) == 0) {
                std::string nm = name.substr(0, name.size() - k);
                auto it = P.by_name.find(nm);
                if (it == P.by_name.end() && !F.f.call_channel_open.empty()) {
                    /* Channel-addressed formats (e.g. Muse Glimmer) whose template shows
                     * `ns.tool` examples sometimes double a bare tool name as `tool.tool`. */
                    const size_t dot = nm.find('.');
                    if (dot != std::string::npos && dot > 0 && nm.size() == 2 * dot + 1 &&
                        nm.compare(0, dot, nm, dot + 1, dot) == 0) {
                        auto it2 = P.by_name.find(nm.substr(0, dot));
                        if (it2 != P.by_name.end()) {
                            nm.resize(dot);
                            name = nm + F.ns_core;
                            it = it2;
                            lenient();
                        }
                    }
                }
                tool = it == P.by_name.end() ? -1 : (int)it->second;
                if (tool < 0 && (nm.empty() || nm.find('<') != std::string::npos)) {
                    fail_attempt();
                    return p + 1;
                }
                /* The call exists from the moment its opening tag is complete: a reply that ends
                 * right there is a call with no arguments yet. A loose call waits for what
                 * follows the tag. */
                trail = 0;
                lpos = 0;
                lhold.clear();
                tag_end = att.size();
                if (loose && F.object) {
                    /* A call written without its wrapper, in the object family: a declared
                     * tool's name and the object's opening are what make it one. */
                    if (tool < 0) { fail_attempt(); return p + 1; }
                    begin_call(false);
                } else if (loose) st = St::OpenPeek;
                else if (F.ns_trail.empty()) begin_call(true);
                else st = St::OpenTail;
                return p + 1;
            }
            if (name.size() > kMaxLooseName || (c == '<' && !declared_prefix(name)) ||
                ((loose || F.bare_json) && F.object && !declared_prefix(name))) {
                fail_attempt();
                return p + 1;
            }
            return p + 1;
        }

        case St::OpenTail:
            if (trail < F.ns_trail.size() && *p == F.ns_trail[trail]) {
                att.push_back(*p);
                if (++trail == F.ns_trail.size()) begin_call(true);
                return p + 1;
            }
            begin_call(trail == F.ns_trail.size());
            return p;

        case St::OpenPeek: {
            if (lpos == 0) {
                while (p < e && loose_ws((unsigned char)*p) && att.size() <= kMaxLooseHold)
                    att.push_back(*p++);
                if (att.size() > kMaxLooseHold) { fail_attempt(); return p; }
                if (p == e) return p;
            }
            const char c = *p;
            att.push_back(c);
            const std::string& ap = F.f.arg_prefix;
            const std::string& fc = F.end_core;
            const bool a_ok = extends(ap, c);
            const bool f_ok = extends(fc, c);
            if (!a_ok && !f_ok) { fail_attempt(); return p + 1; }
            lhold.push_back(c);
            ++lpos;
            if (a_ok && lpos == ap.size()) {
                lhold.clear();
                st = St::OpenPeekArg;
            } else if (f_ok && lpos == fc.size()) {
                begin_call(false);
                end_call();
            }
            return p + 1;
        }

        case St::OpenPeekArg: {
            /* The first argument's name is where prose that only looks like a call shows itself:
             * a name that runs into a tag is no name. Once the name closes, the call is read by
             * replaying the bytes after the name tag through it. */
            const char c = *p;
            att.push_back(c);
            lhold.push_back(c);
            if (lhold.size() > kMaxLooseName) { fail_attempt(); return p + 1; }
            const std::string* ne = &F.name_end_core;
            auto ends = [&](const std::string& s) {
                return !s.empty() && lhold.size() >= s.size() &&
                       lhold.compare(lhold.size() - s.size(), s.size(), s) == 0;
            };
            if (!ends(*ne) && ends(F.name_end_json_core)) ne = &F.name_end_json_core;
            if (ends(*ne)) {
                const std::string_view nm(lhold.data(), lhold.size() - ne->size());
                if (nm.empty() || nm.find('<') != std::string_view::npos) {
                    fail_attempt();
                    return p + 1;
                }
                const std::string replay = att.substr(tag_end);
                lhold.clear();
                begin_call(false);
                read_again(replay);
            }
            return p + 1;
        }

        case St::Body:
            while (p < e && is_ws((unsigned char)*p)) ++p;
            if (p < e) { lpos = 0; lhold.clear(); st = St::BodyLit; }
            return p;

        case St::BodyLit: {
            const char c = *p;
            const std::string& ap = F.f.arg_prefix;
            const std::string& fc = F.end_core;
            const std::string& cc = F.cc_core;
            const std::string& sc = F.section_close_core;
            const bool a_ok = extends(ap, c);
            const bool f_ok = extends(fc, c);
            const bool c_ok = wrapped && extends(cc, c);
            const bool s_ok = !sc.empty() && extends(sc, c);
            if (!a_ok && !f_ok && !c_ok && !s_ok) {
                lenient();
                st = St::Junk;
                ds = 0;
                hold.clear();
                lhold.push_back(c);
                read_again(lhold);
                lhold.clear();
                return p + 1;
            }
            lhold.push_back(c);
            ++lpos;
            if (a_ok && lpos == ap.size()) { start_arg(); return p + 1; }
            if (f_ok && lpos == fc.size()) { finish_call_strictness(); end_core_done(); return p + 1; }
            if (c_ok && lpos == cc.size()) { end_call_at_close(); return p + 1; }
            if (s_ok && lpos == sc.size()) { abandon_call_at_section_close(); return p + 1; }
            return p + 1;
        }

        case St::ArgName:
            p = scan(loose ? F.arg_name_loose : F.arg_name, p, e, &hit,
                     [this](const char* q, size_t n) {
                         name.append(q, n);
                         if (loose && std::memchr(q, '<', n)) name_lt = true;
                     });
            json_tag = hit == 1;
            if (name_lt) { end_loose_call_at_arg(hit >= 0); return p; }
            if (hit >= 0) { name += name_end(); begin_value(); }
            return p;

        case St::ValStart: {
            lhold.push_back(*p);
            std::string_view candidate(lhold);
            if (lead_newline()) {
                if (candidate == "\r") return p + 1;
                candidate = strip_leading_newline(candidate);
            }
            if (candidate.size() <= kCdOpen.size() &&
                kCdOpen.compare(0, candidate.size(), candidate) == 0) {
                if (candidate.size() == kCdOpen.size()) {
                    val.add(lhold.data(), lhold.size(), scratch);
                    lhold.clear();
                    st = St::ValCdata;
                }
            } else {
                st = St::ValText;
                refeed.append(lhold);
                lhold.clear();
            }
            return p + 1;
        }

        case St::ValCdata:
            p = scan(F.cdata_end, p, e, &hit, [this](const char* bytes, size_t count) {
                val.add(bytes, count, scratch);
                flush_scratch();
            });
            if (hit >= 0) {
                val.add(kCdClose.data(), kCdClose.size(), scratch);
                st = St::ValText;
            }
            return p;

        case St::ValText:
            p = scan(loose ? F.value_loose : F.value, p, e, &hit, [this](const char* q, size_t n) {
                val.add(q, n, scratch);
                flush_scratch();
            });
            if (hit >= 0) {
                if (F.look_close) { vtail.clear(); st = St::ValClose; }
                else text_value_done();
            }
            return p;

        case St::ValClose: {
            vtail.push_back(*p);
            const int v = vc_verdict();
            if (v) vc_done(v == 1);
            return p + 1;
        }

        case St::ValJson: {
            for (; p < e; ++p) {
                const unsigned char c = (unsigned char)*p;
                /* Skip at most one punctuation leading \n or \r\n before feeding JsonScan. */
                if (!val_lead_done) {
                    const int lead = consume_json_lead(c);
                    if (lead > 0) continue;
                    if (lead < 0) {
                        vheld.push_back((char)c);
                        start_text_value(val_mixed_types ? ValueOut::String : ValueOut::Raw);
                        read_again(vheld);
                        vheld.clear();
                        return p + 1;
                    }
                }
                const JsonScan::Res r = js.push(c);
                if (r == JsonScan::More) { vheld.push_back((char)c); continue; }
                if (r == JsonScan::Fail) {
                    /* Not JSON (or not an allowed non-string type in a mixed union): the argument
                     * is its text, read again from its first byte. */
                    vheld.push_back((char)c);
                    start_text_value(val_mixed_types ? ValueOut::String : ValueOut::Raw);
                    read_again(vheld);
                    vheld.clear();
                    return p + 1;
                }
                const std::string& vs = value_suffix();
                size_t lead = 0;
                while (lead < vs.size() &&
                       (vs[lead] == ' ' || vs[lead] == '\t' || vs[lead] == '\n' || vs[lead] == '\r'))
                    ++lead;
                vs_pos = (lead > 0 && vheld.size() >= lead &&
                          vheld.compare(vheld.size() - lead, lead, vs, 0, lead) == 0) ? lead : 0;
                if (!vs.empty() && vs_pos == vs.size()) {
                    json_value_done(std::string_view(vheld).substr(0, vheld.size() - vs.size()));
                    vheld.clear();
                    st = St::Body;
                    return p;
                }
                st = St::ValJsonEnd;
                return p;
            }
            return p;
        }

        case St::ValJsonEnd: {
            const std::string& vs = value_suffix();
            if (vs.empty()) {
                json_value_done(vheld);
                vheld.clear();
                st = St::Body;
                return p;
            }
            const char c = *p;
            vheld.push_back(c);
            if (vs_pos < vs.size() && c == vs[vs_pos]) {
                if (++vs_pos == vs.size()) {
                    json_value_done(std::string_view(vheld).substr(0, vheld.size() - vs.size()));
                    vheld.clear();
                    st = St::Body;
                }
                return p + 1;
            }
            /* JSON followed by something else: the grammar reads the argument as text, all of
             * it, from its first byte. */
            start_text_value(ValueOut::String);
            read_again(vheld);
            vheld.clear();
            return p + 1;
        }

        case St::EndTail:
            if (trail < F.end_trail.size() && *p == F.end_trail[trail]) {
                if (++trail == F.end_trail.size()) end_call();
                return p + 1;
            }
            /* The close's own whitespace is missing: still the close, read leniently. */
            lenient();
            end_call();
            return p;

        case St::Junk:
            p = scan(F.junk, p, e, &hit, [this](const char* q, size_t n) { text_out(q, n); });
            if (hit == 0) start_arg();
            else if (hit == 1) end_core_done();
            else if (hit >= 0 && (size_t)hit == F.body_section_close_hit)
                abandon_call_at_section_close();
            else if (hit == 2 && wrapped) end_call_at_close();
            else if (hit == 2) text_out(F.cc_core.data(), F.cc_core.size());
            return p;

        case St::AfterEnd:
            while (p < e && is_ws((unsigned char)*p)) ++p;
            if (p < e) {
                lpos = 0;
                lhold.clear();
                st = F.call_close_core.empty() ? St::AfterCall : St::AfterEndLit;
            }
            return p;

        case St::AfterEndLit: {
            const char c = *p;
            if (c == F.call_close_core[lpos]) {
                lhold.push_back(c);
                if (++lpos == F.call_close_core.size()) {
                    lhold.clear();
                    if (loose) after_loose_call();
                    else st = St::AfterCall;
                }
                return p + 1;
            }
            lenient();
            if (loose) after_loose_call();
            else st = St::AfterCall;
            read_again(lhold);
            lhold.clear();
            return p;
        }

        case St::AfterCall:
            while (p < e && is_ws((unsigned char)*p)) ++p;
            if (p < e) { post_call = true; ds = 0; hold.clear(); st = St::Text; }
            return p;

        case St::ObjStart:
            while (p < e && is_ws((unsigned char)*p)) ++p;
            if (p == e) return p;
            if (*p == '{') { ofirst = true; okey = true; st = St::ObjKey; return p + 1; }
            /* No object after the name: the call takes none, and what stands there instead is
             * read as what follows a call. */
            lenient();
            obj_done();
            return p;

        case St::ObjKey: {
            while (p < e && is_ws((unsigned char)*p)) ++p;
            if (p == e) return p;
            const char c = *p;
            okey = true;
            if (c == '}' || c == ']') { obj_close_bracket(c); return p + 1; }
            if (c == ',') { lenient(); return p + 1; }   /* an empty member */
            if (c == '"') {
                obj_sep();
                json_string_begin();
                return p + 1;
            }
            if (obj_lit_start((unsigned char)c)) { lhold.clear(); st = St::ObjLit; return p; }
            obj_bare_begin();
            return p;
        }

        case St::ObjKeyBare:
            p = scan(F.obj_key, p, e, &hit, [this](const char* q, size_t n) { key_text(q, n); });
            if (hit < 0) return p;
            if (hit <= 2) {
                std::string out = "\"";   /* a long key's text is out already */
                if (!key_long) {
                    const std::string_view k = trim_trailing_ws(name);
                    if (k.empty()) lenient();
                    obj_sep();
                    out = json_quote(k);
                }
                name.clear();
                if (hit == 0) {
                    obj_out(out + ":");
                    vpending = true;
                    okey = false;
                    st = St::ObjValue;
                    return p;
                }
                /* A key with no value: it is null. */
                lenient();
                obj_out(out + ":null");
                obj_struct(hit == 1 ? ',' : '}');
                return p;
            }
            /* The call's close or end inside a key: the key had no value, and goes, unless it
             * is out already. */
            if (key_long) obj_out("\":null");
            name.clear();
            lenient();
            ocomma = false;
            if (hit == F.key_cc) end_call_at_close();
            else end_core_done();
            return p;

        case St::ObjColon:
            while (p < e && is_ws((unsigned char)*p)) ++p;
            if (p == e) return p;
            vpending = true;
            okey = false;
            st = St::ObjValue;
            if (*p == ':') { obj_out(":"); return p + 1; }
            lenient();
            obj_out(":");
            return p;

        case St::ObjValue: {
            while (p < e && is_ws((unsigned char)*p)) ++p;
            if (p == e) return p;
            const char c = *p;
            const bool in_array = ostack.back() == '[';
            okey = false;
            if (c == '{' || c == '[') {
                obj_sep();
                vpending = false;
                obj_out(c == '{' ? "{" : "[");
                ostack.push_back(c);
                ofirst = true;
                okey = c == '{';
                st = c == '{' ? St::ObjKey : St::ObjValue;
                return p + 1;
            }
            if (c == ']' && in_array && ofirst) { obj_close_bracket(c); return p + 1; }
            if (c == '}' || c == ']' || c == ',') {
                /* No value where one was due: a member's is null, and an array's gap is no
                 * element. */
                lenient();
                if (!in_array) {
                    obj_out("null");
                    vpending = false;
                    st = St::ObjAfter;
                    return p;
                }
                if (c == ',') return p + 1;
                obj_close_bracket(c);
                return p + 1;
            }
            if ((c == '"' || c == '\'') && !F.f.object_string_open.empty()) {
                /* Gemma 4 follows such a quote (`"`, or `'` as Python and JavaScript write
                 * strings) with the text verbatim, or with only its quotes escaped, never with
                 * JSON's other escapes. */
                obj_sep();
                vpending = false;
                lenient();
                obj_out("\"");
                qc = c;
                qmode = 0;
                str_begin();
                st = St::ObjQStr;
                return p + 1;
            }
            if (c == '"') {
                obj_sep();
                vpending = false;
                json_string_begin();
                return p + 1;
            }
            if (obj_lit_start((unsigned char)c)) { lhold.clear(); st = St::ObjLit; return p; }
            obj_bare_begin();
            return p;
        }

        case St::ObjLit: {
            const char c = *p;
            lhold.push_back(c);
            bool part = false;
            for (size_t i = 0; i < F.obj_lits.size(); ++i) {
                const std::string& l = F.obj_lits[i];
                if (lhold.size() > l.size() || l.compare(0, lhold.size(), lhold) != 0) continue;
                if (lhold.size() < l.size()) { part = true; continue; }
                lhold.clear();
                obj_lit_done(F.obj_lit_kind[i]);
                return p + 1;
            }
            if (part) return p + 1;
            /* None of them: the bytes begin a bare key or value. */
            std::string again;
            again.swap(lhold);
            obj_bare_begin();
            read_again(again);
            return p + 1;
        }

        case St::ObjStr:
            p = scan(F.obj_str, p, e, &hit, [this](const char* q, size_t n) { str_text(q, n); });
            if (hit < 0) return p;
            if (hit == 0) { str_flush(); obj_string_done(); }
            else cut_begin();
            return p;

        case St::ObjQStr: {
            const Dfa& d = (qc == '"') ? F.obj_qstr : F.obj_sqstr;
            hit = -1;
            while (p < e) {
                if (ds == 0) {
                    const char* q = d.skip(p, e);
                    if (q > p) str_text(p, (size_t)(q - p));
                    p = q;
                    if (p == e) break;
                }
                const unsigned char c = (unsigned char)*p++;
                const uint16_t ns = d.step(ds, c);
                const size_t keep = d.depth(ns);
                const size_t win = hold.size() + 1;
                if (keep < win) {
                    const size_t rel = win - keep;
                    /* A dialect string close (e.g. `<|"|>`) can contain `qc` internally: if a
                     * partial match falls through after passing `qc`, treat that quote as a
                     * candidate closing quote before emitting it as text. */
                    const size_t qpos = hold.find(qc);
                    if (qpos != std::string::npos && qpos < rel) {
                        if (qpos > 0) str_text(hold.data(), qpos);
                        std::string tail = hold.substr(qpos + 1);
                        tail.push_back((char)c);
                        ds = 0;
                        hold.clear();
                        qtail.clear();
                        st = St::ObjQLook;
                        read_again(tail);
                        return p;
                    }
                    if (rel <= hold.size()) {
                        str_text(hold.data(), rel);
                        hold.erase(0, rel);
                        hold.push_back((char)c);
                    } else {
                        if (!hold.empty()) str_text(hold.data(), hold.size());
                        hold.clear();
                        const char cc = (char)c;
                        str_text(&cc, 1);
                    }
                } else {
                    hold.push_back((char)c);
                }
                ds = ns;
                if (d.word(ds) >= 0) {
                    hit = d.word(ds);
                    ds = 0;
                    hold.clear();
                    break;
                }
            }
            if (hit < 0) return p;
            if (hit == 0) { qtail.clear(); st = St::ObjQLook; }
            else if (hit == 1) {
                if (qmode == 0) qmode = 1;
                const char esc[2] = { '\\', qc };
                if (qmode == 1) str_text(&qc, 1);
                else str_text(esc, 2);
            } else if (hit == 2) { lenient(); str_flush(); obj_string_done(); }
            else cut_begin();
            return p;
        }

        case St::ObjQLook: {
            qtail.push_back(*p);
            const int v = q_verdict();
            if (v) q_done(v == 1);
            return p + 1;
        }

        case St::ObjJStr: {
            const char* run = p;
            while (p < e) {
                const unsigned char c = (unsigned char)*p;
                if (vheld.size() == 1) {                /* after the backslash */
                    if (c && std::strchr("\"\\/bfnrt", (int)c)) {
                        vheld.push_back((char)c);
                        jstr_escape_done(vheld);
                        vheld.clear();
                        run = ++p;
                        continue;
                    }
                    if (c == 'u') { vheld.push_back('u'); run = ++p; continue; }
                    /* No JSON escape: the backslash is text, and what follows it is read as
                     * the string's next byte. */
                    lenient();
                    vheld.clear();
                    jstr_char("\\", 1);
                    run = p;
                    continue;
                }
                if (!vheld.empty()) {                   /* a "u" escape's digits */
                    if (std::isxdigit(c)) {
                        vheld.push_back((char)c);
                        if (vheld.size() == 6) { jstr_escape_done(vheld); vheld.clear(); }
                        run = ++p;
                        continue;
                    }
                    lenient();
                    const std::string text = vheld;
                    vheld.clear();
                    jstr_char(text.data(), text.size());
                    run = p;
                    continue;
                }
                if (c != '"' && c != '\\') { ++p; continue; }
                jstr_char(run, (size_t)(p - run));
                ++p;
                if (c == '"') { obj_string_done(); return p; }
                vheld.assign(1, '\\');
                run = p;
            }
            jstr_char(run, (size_t)(p - run));
            return p;
        }

        case St::ObjBare:
            p = scan(F.obj_bare, p, e, &hit, [this](const char* q, size_t n) {
                if (bare_txt.size() < kBareKeep)
                    bare_txt.append(q, std::min(n, kBareKeep - bare_txt.size()));
                val.add(q, n, scratch);
                obj_flush();
            });
            if (hit < 0) return p;
            val.finish(false, scratch);
            obj_flush();
            bare_done();
            if (hit <= 2) { obj_struct(",}]"[hit]); return p; }
            lenient();
            if (hit == F.bare_cc) end_call_at_close();
            else end_core_done();
            return p;

        case St::ObjAfter: {
            while (p < e && is_ws((unsigned char)*p)) ++p;
            if (p == e) return p;
            const char c = *p;
            if (c == ',' || c == '}' || c == ']') { obj_struct(c); return p + 1; }
            /* A key or a value with no separator before it: one is supplied. */
            lenient();
            ocomma = true;
            ofirst = false;
            okey = ostack.back() == '{';
            st = okey ? St::ObjKey : St::ObjValue;
            return p;
        }

        case St::ObjEnd: {
            if (lpos == 0) {
                while (p < e && is_ws((unsigned char)*p)) ++p;
                if (p == e) return p;
            }
            const char c = *p;
            if (c == F.end_core[lpos]) {
                lhold.push_back(c);
                if (++lpos == F.end_core.size()) { lhold.clear(); lpos = 0; end_core_done(); }
                return p + 1;
            }
            /* The object is not followed by the call's end: the call ends with it all the same,
             * and what stands there is read as what follows a call. */
            lenient();
            std::string again;
            again.swap(lhold);
            lpos = 0;
            end_call();
            read_again(again);
            return p;
        }

        case St::RfWs:
            while (p < e && is_ws((unsigned char)*p)) ++p;
            if (p < e) {
                if (*p == '`') { lpos = 0; lhold.clear(); st = St::RfFence; }
                else { js.reset(); fenced = false; st = St::RfJson; }
            }
            return p;

        case St::RfFence: {
            const char c = *p;
            if (c == kFenceOpen[lpos]) {
                lhold.push_back(c);
                if (++lpos == kFenceOpen.size()) { lhold.clear(); st = St::RfFenceWs; }
                return p + 1;
            }
            lenient();
            st = St::RfRaw;
            read_again(lhold);
            lhold.clear();
            return p;
        }

        case St::RfFenceWs:
            while (p < e && is_ws((unsigned char)*p)) ++p;
            if (p < e) { js.reset(); fenced = true; st = St::RfJson; }
            return p;

        case St::RfJson: {
            const char* run = p;
            for (; p < e; ++p) {
                const JsonScan::Res r = js.push((unsigned char)*p);
                if (r == JsonScan::More) continue;
                text_out(run, (size_t)(p - run));
                if (r == JsonScan::Fail || !fenced) { lenient(); st = St::RfRaw; return p; }
                lpos = 0;
                lhold.clear();
                st = St::RfClose;
                return p;
            }
            text_out(run, (size_t)(p - run));
            return p;
        }

        case St::RfClose: {
            const char c = *p;
            if (c == kFenceClose[lpos]) {
                lhold.push_back(c);
                if (++lpos == kFenceClose.size()) { lhold.clear(); st = St::RfEnd; }
                return p + 1;
            }
            lenient();
            st = St::RfRaw;
            read_again(lhold);
            lhold.clear();
            return p;
        }

        case St::RfEnd:
            lenient();
            st = St::RfRaw;
            return p;

        case St::RfRaw:
            text_out(p, (size_t)(e - p));
            return e;
        }
        return e;
    }

    St after_lead() {
        if (F.f.has_reasoning() && P.opt.extract_reasoning)
            return F.open_core.empty() ? St::Think : St::ThinkOpen;
        return after_no_block();
    }
    /* The reply did not open a reasoning block: its content_open header, when the format has one,
     * is matched from the first byte (the bytes of a failed reasoning opener are read again). */
    St after_no_block() {
        if (F.f.content_open.empty()) return after_think();
        lpos = 0;
        return St::ContentOpen;
    }
    St after_think() const { return P.opt.response_format ? St::RfWs : St::Text; }

    /* An argument opener matched. The generic argument arm exists only for a tool that declares
     * parameters; a tool that declares none takes none. */
    void start_arg() {
        const Tool* t = cur_tool();
        if (t && !t->has_props) lenient();
        name.clear();
        name_lt = false;
        ds = 0;
        hold.clear();
        st = St::ArgName;
    }

    /* The reply ended inside an argument name. A name counts only once closed, except where the
     * format writes nothing between a name and its value prefix (arg_name_suffix empty): there
     * the grammar's opening tag for a declared argument is complete once the declared name is,
     * so `<param name="path` already carries the key. The key is the first declared name, in
     * grammar order, that the text spells followed by at most part of the value prefix. */
    void finish_arg_name() {
        const Tool* t = cur_tool();
        if (!t || !F.f.arg_name_suffix.empty()) return;
        for (const std::string& a : t->arms) {
            if (name.size() < a.size() || name.compare(0, a.size(), a) != 0) continue;
            const std::string_view rest = std::string_view(name).substr(a.size());
            if (rest.size() >= F.name_end.size() ||
                F.name_end.compare(0, rest.size(), rest) != 0)
                continue;
            std::string key = argc > 0 ? "," : "";
            key += json_quote(trim_arg_name(a));
            key += ':';
            args_out(key);
            ++argc;
            return;
        }
    }

    /* call_end matched: a tool with required parameters needed at least one argument first. */
    void finish_call_strictness() {
        const Tool* t = cur_tool();
        if (t && t->has_required && argc == 0) lenient();
    }


    /* ------------------------------------------------------------ the message frame
     *
     * Read ahead of everything else, for a format whose messages open with a header
     * (ChatFormat::message_open) or whose call object is an envelope (object_args_key). It
     * rewrites the reply into the shape the rest of the parser reads: a header before the
     * reasoning opener or the content header is dropped (the reasoning opener stays, the content
     * header goes with it), a header before anything else is passed on as the call's
     * name_prefix, and an envelope after a call's name is cut down to its arguments object. It
     * holds a header and the opener after it, or an envelope's head (`{"name":"f","args":`) or
     * tail (`}`), each bounded; everything else goes straight through, so the arguments still
     * stream. The bytes it drops are logged, so a call's position is still the reply's
     * (ReplyCall::at). */
    enum class Fr : uint8_t { Scan, Head, EnvHead, EnvValue, EnvTail };
    Fr          fr = Fr::Scan;
    std::string fh;                    /* the bytes held */
    std::string fpass;                 /* bytes passed on, not yet read by the parser */
    bool        fr_on = false, fr_env = false;
    bool        fr_lead[256] = {};     /* a byte that may begin the header or name_suffix */
    size_t      fr_out = 0, fr_dropped = 0;
    std::vector<std::pair<size_t, size_t>> fr_drops;   /* (offset passed on, dropped so far) */
    /* the envelope: whether its key came first, and how far its arguments have been read */
    bool        env_reversed = false;
    int         ev_depth = 0;
    bool        ev_started = false, ev_str = false, ev_esc = false, et_str = false, et_esc = false;
    size_t      ev_end = 0;            /* bytes of call_end's core matched outside a string */
    static constexpr size_t kMaxEnvHead = kMaxLooseName + 64;

    void frame_init() {
        const std::string& h = F.f.message_open;
        fr_env = P.calls && F.f.args_envelope();
        fr_on = !h.empty() || fr_env;
        if (!h.empty()) fr_lead[(unsigned char)h[0]] = true;
        if (fr_env) fr_lead[(unsigned char)F.f.name_suffix[0]] = true;
    }
    void fr_pass(std::string_view s) { fpass.append(s); }
    void fr_flush() {
        if (fpass.empty()) return;
        std::string s;
        s.swap(fpass);
        feed(s);
        fr_out += s.size();
    }
    void fr_drop(size_t n) {
        fr_flush();
        if (n == 0) return;
        fr_dropped += n;
        fr_drops.emplace_back(fr_out, fr_dropped);
    }
    /* A position in what was passed on (after the prompt's tail), as a position in the reply. */
    size_t fr_raw(size_t at) const {
        for (size_t i = fr_drops.size(); i-- > 0;)
            if (fr_drops[i].first <= at) return at + fr_drops[i].second;
        return at;
    }
    static bool starts(std::string_view lit, std::string_view s) {
        return !lit.empty() && s.size() <= lit.size() && lit.compare(0, s.size(), s) == 0;
    }
    void fr_name_check(const std::string& quoted) {
        std::string nm = quoted;
        try {
            const Json v = Json::parse(quoted);
            if (v.is_string()) nm = v.get<std::string>();
        } catch (...) {
        }
        if (msg.calls.empty() || msg.calls.back().name != nm) lenient();
    }
    void fr_again(const std::string& s) {
        for (char x : s) fr_byte(x);
    }

    void frame_feed(std::string_view in) {
        size_t i = 0;
        while (i < in.size()) {
            if (fr == Fr::Scan && fh.empty()) {
                size_t j = i;
                while (j < in.size() && !fr_lead[(unsigned char)in[j]]) ++j;
                fr_pass(in.substr(i, j - i));
                i = j;
                if (i == in.size()) break;
            }
            fr_byte(in[i++]);
        }
        fr_flush();
    }

    void frame_finish() {
        switch (fr) {
        case Fr::Scan: case Fr::Head: case Fr::EnvHead:
            /* an unfinished header or envelope head: as written */
            fr_pass(fh);
            break;
        case Fr::EnvTail:
            fr_drop(fh.size());
            lenient();
            break;
        case Fr::EnvValue:
            break;
        }
        fh.clear();
        fr = Fr::Scan;
        fr_flush();
    }

    /* The envelope's head as held: still undecided, or what it turned out to be. */
    enum class Eh : uint8_t { Need, Canonical, KeyFirst, NameOnly, NameThenOther, Plain };
    Eh env_head(std::string* nm, size_t* other_at) const {
        const std::string& s = fh;
        size_t i = 0;
        auto ws = [&] { while (i < s.size() && is_ws((unsigned char)s[i])) ++i; };
        /* a JSON string at s[i]: 1 read into *out, 0 not complete yet */
        auto str = [&](std::string* out) {
            bool esc = false;
            for (size_t j = i + 1; j < s.size(); ++j) {
                if (esc) esc = false;
                else if (s[j] == '\\') esc = true;
                else if (s[j] == '"') { *out = s.substr(i, j + 1 - i); i = j + 1; return 1; }
            }
            return 0;
        };
        const std::string qkey = "\"" + F.f.object_args_key + "\"";
        ws();
        if (i == s.size()) return Eh::Need;
        if (s[i] != '{') return Eh::Plain;
        ++i; ws();
        if (i == s.size()) return Eh::Need;
        if (s[i] != '"') return Eh::Plain;
        std::string k;
        if (!str(&k)) return Eh::Need;
        const bool is_name = k == "\"name\"", is_key = k == qkey;
        if (!is_name && !is_key) return Eh::Plain;
        ws();
        if (i == s.size()) return Eh::Need;
        if (s[i] != ':') return Eh::Plain;
        ++i;
        if (is_key) return Eh::KeyFirst;
        ws();
        if (i == s.size()) return Eh::Need;
        if (s[i] != '"') return Eh::Plain;
        if (!str(nm)) return Eh::Need;
        ws();
        if (i == s.size()) return Eh::Need;
        if (s[i] == '}') return Eh::NameOnly;
        if (s[i] != ',') return Eh::Plain;
        ++i; ws();
        if (i == s.size()) return Eh::Need;
        if (s[i] != '"') return Eh::Plain;
        *other_at = i;
        if (!str(&k)) return Eh::Need;
        if (k != qkey) return Eh::NameThenOther;
        ws();
        if (i == s.size()) return Eh::Need;
        return s[i] == ':' ? Eh::Canonical : Eh::NameThenOther;
    }

    void env_start(bool reversed) {
        fh.clear();
        env_reversed = reversed;
        ev_depth = 0;
        ev_started = ev_str = ev_esc = et_str = et_esc = false;
        ev_end = 0;
        fr = Fr::EnvValue;
    }

    void fr_byte(char ch) {
        const unsigned char c = (unsigned char)ch;
        const std::string& h = F.f.message_open;
        switch (fr) {
        case Fr::Scan: {
            fh.push_back(ch);
            if (!h.empty() && fh == h) { fr = Fr::Head; return; }
            if (fr_env && fh == F.f.name_suffix) {
                fr_pass(fh);
                fh.clear();
                fr_flush();
                /* a call's name ended: its envelope follows */
                if (st == St::ObjStart) fr = Fr::EnvHead;
                return;
            }
            if (starts(h, fh) || (fr_env && starts(F.f.name_suffix, fh))) return;
            const std::string again = fh.substr(1);
            fr_pass(std::string_view(fh).substr(0, 1));
            fh.clear();
            fr_again(again);
            return;
        }
        case Fr::Head: {
            fh.push_back(ch);
            const std::string_view rest = std::string_view(fh).substr(h.size());
            const std::string& ro = F.open_core;
            const std::string& co = F.f.content_open;
            if (!ro.empty() && rest == ro) {
                fr_drop(h.size());
                fr_pass(ro);
                fh.clear();
                fr = Fr::Scan;
                return;
            }
            if (!co.empty() && rest == co) {
                fr_drop(fh.size());
                answer_opened();
                fh.clear();
                fr = Fr::Scan;
                return;
            }
            if (starts(ro, rest) || starts(co, rest)) return;
            /* A header before anything else is read as written: a call's opener. */
            const std::string again(rest);
            fr_pass(h);
            fh.clear();
            fr = Fr::Scan;
            fr_again(again);
            return;
        }
        case Fr::EnvHead: {
            if (fh.empty() && is_ws(c)) { fr_pass(std::string_view(&ch, 1)); return; }
            fh.push_back(ch);
            std::string nm;
            size_t other = 0;
            switch (env_head(&nm, &other)) {
            case Eh::Need:
                if (fh.size() > kMaxEnvHead) {
                    lenient();
                    fr_pass(fh);
                    fh.clear();
                    fr = Fr::Scan;
                }
                return;
            case Eh::Canonical:
                fr_name_check(nm);
                fr_drop(fh.size());
                env_start(false);
                return;
            case Eh::KeyFirst:
                lenient();
                fr_drop(fh.size());
                env_start(true);
                return;
            case Eh::NameOnly:
                /* named, with no arguments */
                lenient();
                fr_name_check(nm);
                fr_drop(fh.size() - 2);
                fr_pass("{}");
                break;
            case Eh::NameThenOther: {
                /* named, then the arguments' own members: the object without its name */
                lenient();
                fr_name_check(nm);
                const std::string keep = "{" + fh.substr(other);
                fr_drop(fh.size() - keep.size());
                fr_pass(keep);
                break;
            }
            case Eh::Plain:
                /* no envelope: the object is the arguments */
                lenient();
                fr_pass(fh);
                break;
            }
            fh.clear();
            fr = Fr::Scan;
            return;
        }
        case Fr::EnvValue: {
            const std::string& ec = F.end_core;
            if (!ev_str && !ec.empty()) {
                ev_end = c == (unsigned char)ec[ev_end] ? ev_end + 1
                                                        : (c == (unsigned char)ec[0] ? 1 : 0);
                if (ev_end == ec.size()) {
                    /* The call ended inside its arguments: the envelope is left open, and the
                     * arguments' reader says what the object was. */
                    lenient();
                    fr_pass(std::string_view(&ch, 1));
                    fr = Fr::Scan;
                    return;
                }
            }
            if (!ev_started) {
                if (is_ws(c)) { fr_pass(std::string_view(&ch, 1)); return; }
                ev_started = true;
            }
            if (ev_str) {
                if (ev_esc) ev_esc = false;
                else if (c == '\\') ev_esc = true;
                else if (c == '"') ev_str = false;
                fr_pass(std::string_view(&ch, 1));
                return;
            }
            if ((c == '}' || c == ']' || c == ',') && ev_depth == 0) {
                /* a scalar, or nothing, ended by the envelope's own punctuation */
                fr = Fr::EnvTail;
                fr_byte(ch);
                return;
            }
            fr_pass(std::string_view(&ch, 1));
            if (c == '"') ev_str = true;
            else if (c == '{' || c == '[') ++ev_depth;
            else if ((c == '}' || c == ']') && --ev_depth == 0) fr = Fr::EnvTail;
            return;
        }
        case Fr::EnvTail: {
            fh.push_back(ch);
            if (et_str) {
                if (et_esc) et_esc = false;
                else if (c == '\\') et_esc = true;
                else if (c == '"') et_str = false;
                return;
            }
            if (c == '"') { et_str = true; return; }
            const std::string& ec = F.end_core;
            if (!ec.empty() && fh.size() >= ec.size() &&
                fh.compare(fh.size() - ec.size(), ec.size(), ec) == 0) {
                /* the call's end with the envelope unclosed */
                lenient();
                fr_drop(fh.size() - ec.size());
                fr_pass(ec);
                fh.clear();
                fr = Fr::Scan;
                return;
            }
            if (c == '}') {
                /* The envelope's close: what stood before it is the envelope's, not the
                 * arguments'. Only a close alone is the grammar's. */
                size_t k = 0;
                while (k < fh.size() && is_ws((unsigned char)fh[k])) ++k;
                if (env_reversed || k + 1 != fh.size()) lenient();
                fr_drop(fh.size());
                fh.clear();
                fr = Fr::Scan;
                return;
            }
            if (fh.size() > kMaxEnvHead) {
                lenient();
                fr_drop(fh.size());
                fh.clear();
            }
            return;
        }
        }
    }

    /* ------------------------------------------------------------ driving */

    /* Read `in`, whose first byte is at `at` in the stream. */
    void run(std::string_view in, size_t at) {
        stack.push_back({ in.data(), in.size(), at });
        while (!stack.empty()) {
            Seg s = stack.back();
            stack.pop_back();
            seg_p = s.p;
            seg_at = s.at;
            const char* p = s.p;
            const char* e = s.p + s.n;
            while (p < e) {
                p = step(p, e);
                if (!refeed.empty()) {
                    const size_t now = here(p);
                    if (p < e) stack.push_back({ p, (size_t)(e - p), now });
                    owned.push_back(std::move(refeed));
                    refeed.clear();
                    const size_t n = owned.back().size();
                    stack.push_back({ owned.back().data(), n, now >= n ? now - n : 0 });
                    break;
                }
            }
        }
        owned.clear();
    }

    void feed_tail() {
        if (fed_tail) return;
        fed_tail = true;
        if (!P.tail.empty()) run(P.tail, 0);
        fed = P.tail.size();
    }

    void feed(std::string_view bytes) {
        run(bytes, fed);
        fed += bytes.size();
    }

    /* Would the grammar still be waiting for more, rather than have failed, on what an opener
     * has held? Asked only at the end of the reply. */
    bool open_viable() const {
        switch (st) {
        case St::OpenWs:
        case St::OpenPrefix:
            return true;
        case St::OpenName: {
            if (!F.name_open) return declared_prefix(name);
            size_t len = 0;
            name_stop(&len);
            return declared_prefix(std::string_view(name).substr(0, len));
        }
        case St::OpenTail:
            return tool >= 0;
        default:
            return true;
        }
    }

    /* The reply ended inside a loose opener, so it was never a call: its bytes are content, read
     * again from the second byte (which may hold another opener, and so on). */
    bool in_loose_attempt() const {
        switch (st) {
        case St::OpenWs: case St::OpenPrefix: case St::OpenName: case St::OpenPeek:
        case St::OpenPeekArg:
            return loose || F.bare_json;
        default:
            return false;
        }
    }

    /* The most a call opener in an open reasoning block holds back, about 8K tokens: a call quoted
     * while thinking is far shorter, and past it the held text is read as the call it may be, as
     * before, so a long real call (a file's content) is not withheld from a stream to its end. */
    static constexpr size_t kHeldMax = 32 << 10;

    /* Whether the held opener last seen begins a call that is a JSON object: 1 yes, 0 not yet
     * known, 2 no. The tags in such a call's strings are text, as they are in a tagged argument. */
    int held_json_call(std::string_view win) const {
        if (!F.json_call) return 2;
        size_t i = std::min(held_open, win.size());
        while (i < win.size() && i - held_open <= kCloseWs && is_ws((unsigned char)win[i])) ++i;
        return lit_at(win.substr(i), F.f.name_prefix);
    }

    /* The first `what` in `s` from *at on that is not inside a JSON string; *in_string says whether
     * *at is. If there is none, both say where to go on once more has arrived. No JSON string holds
     * a raw newline, so one ends the string: a stray quote hides nothing past its line. */
    static size_t find_unquoted(std::string_view s, const std::string& what, size_t* at,
                                bool* in_string) {
        for (;;) {
            if (*in_string) {
                const size_t q = s.find_first_of("\"\\\n", *at);
                const bool esc = q != std::string_view::npos && s[q] == '\\';
                if (q == std::string_view::npos || (esc && q + 1 == s.size())) {
                    *at = std::min(q, s.size());
                    return std::string::npos;
                }
                *in_string = esc;
                *at = q + (esc ? 2 : 1);
                continue;
            }
            const size_t q = s.find('"', *at);
            const size_t w = s.substr(0, q).find(what, *at);
            if (w != std::string_view::npos) return w;
            if (q == std::string_view::npos) {
                if (s.size() >= what.size()) *at = std::max(*at, s.size() - what.size() + 1);
                return std::string::npos;
            }
            *in_string = true;
            *at = q + 1;
        }
    }

    /* The held bytes are a call after all: read them again from the opener, which now starts one. */
    void release_held() {
        /* A later opener with no close of its own (a bare tag mentioned after a quoted call) keeps
         * the scan inside a call, where the block's close does not count. Once one call was held
         * whole, a close after it is the block's: what was held up to there is reasoning, not
         * a call to replay. Searched within the same bound as the scan, so stream and buffer agree. */
        if (held_done > 0 && held_in_call) {
            const std::string_view win =
                std::string_view(held).substr(0, std::min(held.size(), kHeldMax + 1));
            const bool tagged_args = !F.object && !F.f.arg_prefix.empty() && !F.value_core.empty();
            size_t pos = std::max(held_done, held_open);
            size_t c = std::string::npos;
            if (held_json_call(win) == 1) {
                bool in_string = false;
                c = find_unquoted(win, F.close_core, &pos, &in_string);
                pos = win.size();
            }
            while (pos < win.size()) {
                const size_t fc = win.find(F.close_core, pos);
                if (fc == std::string::npos) break;
                if (tagged_args) {
                    const size_t ao = win.find(F.f.arg_prefix, pos);
                    if (ao != std::string::npos && ao < fc) {
                        const size_t ac = win.find(F.value_core, ao + F.f.arg_prefix.size());
                        if (ac == std::string::npos) break;
                        pos = ac + F.value_core.size();
                        continue;
                    }
                }
                c = fc;
                break;
            }
            if (c != std::string::npos) {
                think_out(held.data(), c);
                read_again(std::string_view(held).substr(c));
                held.clear();
                st = St::Think;
                return;
            }
        }
        read_again(held);
        held.clear();
        held_off = true;
        st = St::Think;
    }

    void finish_all() {
        /* Reads the bytes a decision queued to be read again. */
        auto rerun = [this] {
            std::string again = std::move(refeed);
            refeed.clear();
            run(again, fed >= again.size() ? fed - again.size() : 0);
        };
        /* The reply ended inside an open block with a call opener held: the close never came, so
         * it was a call. */
        if (st == St::ThinkHeld) {
            release_held();
            rerun();
        }
        /* A plain-quoted value ending inside a partial dialect closer that already passed `qc`:
         * resolve that quote through ObjQLook before closing at EOF. */
        while (st == St::ObjQStr && !hold.empty()) {
            const size_t qpos = hold.find(qc);
            if (qpos == std::string::npos) break;
            if (qpos > 0) str_text(hold.data(), qpos);
            std::string tail = hold.substr(qpos + 1);
            ds = 0;
            hold.clear();
            qtail.clear();
            st = St::ObjQLook;
            if (!tail.empty()) {
                read_again(tail);
                rerun();
            }
        }
        /* The reply ended while a close was being decided: it was one. */
        while (st == St::ObjQLook) {
            q_done(true);
            rerun();
        }
        while (st == St::ValClose) {
            vc_done(true);
            rerun();
        }
        if (st == St::ObjStr || st == St::ObjQStr) str_flush();
        /* The reply ended inside a header that never completed: its bytes are the reply. */
        while (!F.f.content_open.empty() && !lhold.empty() &&
               (st == St::ContentOpen || st == St::ThinkOpen)) {
            st = st == St::ThinkOpen ? after_no_block() : after_think();
            read_again(lhold);
            lhold.clear();
            rerun();
        }
        while (in_loose_attempt()) {
            fail_attempt();
            rerun();
        }
        switch (st) {
        case St::OpenWs: case St::OpenPrefix: case St::OpenName: case St::OpenTail:
            if (!open_viable()) lenient();
            break;
        case St::BodyLit: {
            const Tool* t = cur_tool();
            const bool args_ok = !t || t->has_props;
            const bool end_ok  = !t || !t->has_required || argc > 0;
            const bool a = args_ok && F.f.arg_prefix.compare(0, lhold.size(), lhold) == 0;
            const bool f = end_ok && F.end_core.compare(0, lhold.size(), lhold) == 0;
            if (t && !a && !f) lenient();
            break;
        }
        case St::ArgName:
            finish_arg_name();
            break;
        case St::ValStart:
            val.add(lhold.data(), lhold.size(), scratch);
            lhold.clear();
            val.finish(true, scratch);
            flush_scratch();
            break;
        case St::ValCdata:
            val.add(hold.data(), hold.size(), scratch);
            val.finish(true, scratch);
            flush_scratch();
            break;
        case St::ValText:
            /* A partly-matched suffix at the end means the value itself was complete. */
            val.finish(hold.empty(), scratch);
            flush_scratch();
            break;
        case St::ValJson:
            begin_value_out(ValueOut::Raw);
            val.add(vheld.data(), vheld.size(), scratch);
            val.finish(true, scratch);
            flush_scratch();
            break;
        case St::ValJsonEnd:
            json_value_done(std::string_view(vheld).substr(0, vheld.size() - vs_pos));
            break;
        case St::ObjBare:
            /* A bare value the reply was cut off inside: as it arrived. The call is open. */
            val.finish(true, scratch);
            obj_flush();
            break;
        default:
            break;
        }
        if (section_active) {
            lenient();
            section_active = false;
        }
        hold.clear();
        ds = 0;
        if (!think_text) think_pend.clear();
        content.finish(msg.content);
        /* The grammar opens a call only at name_prefix; an unconstrained DeepSeek reply can write
         * the typed tags without it. Recover that reply here, after content has been read, so a
         * finished message carries structured calls rather than markup. */
        if (F.f.typed_tags() && P.calls && msg.calls.empty() && parse_loose_dsml(msg, P.tools)) {
            lenient();
            if (sent_c > msg.content.size()) sent_c = msg.content.size();
            for (size_t i = 0; i < msg.calls.size(); ++i) {
                event(ReplyEvent::CallBegin, (uint32_t)i, msg.calls[i].name);
                if (!msg.calls[i].arguments.empty())
                    event(ReplyEvent::CallArgs, (uint32_t)i, msg.calls[i].arguments);
                event(ReplyEvent::CallEnd, (uint32_t)i, {});
            }
            sent_a = msg.calls.back().arguments.size();
        }
        publish_all();
    }

    /* ============================================================ Harmony (GPT-OSS) */
    enum class HSt : uint8_t { Header, Body };
    enum class HCh : uint8_t { Analysis, Commentary, Final, ToolCall, Drop };
    bool        harmony_on = false;
    HSt         hst = HSt::Header;
    HCh         hch = HCh::Final;
    uint16_t    hds = 0;
    std::string hhold;
    std::string hhdr;
    std::string hcall_ws;
    size_t      hcall_at = 0;

    void harmony_init() {
        harmony_on = F.f.harmony();
        if (!harmony_on) return;
        hst = HSt::Header;
        hch = HCh::Final;
        hds = 0;
        hhold.clear();
        hhdr.clear();
        hcall_ws.clear();
        /* Handle continuation prompts that already opened a channel in generation_prompt. */
        const std::string& gp = P.opt.generation_prompt;
        const size_t last_start = gp.rfind("<|start|>");
        const std::string_view tail = last_start == std::string::npos
                                          ? std::string_view(gp)
                                          : std::string_view(gp).substr(last_start);
        if (tail.find("<|message|>") != std::string_view::npos) {
            hst = HSt::Body;
            if (tail.rfind("<|channel|>analysis") != std::string_view::npos &&
                (tail.rfind("<|channel|>final") == std::string_view::npos ||
                 tail.rfind("<|channel|>analysis") > tail.rfind("<|channel|>final"))) {
                hch = HCh::Analysis;
            } else {
                hch = HCh::Final;
            }
        }
    }

    static bool harmony_header_prefix_ok(std::string_view s) {
        size_t i = 0;
        while (i < s.size() && is_ws((unsigned char)s[i])) ++i;
        if (i == s.size()) return true;
        const std::string_view rest = s.substr(i);
        if (rest[0] == '<') return true;
        static constexpr std::string_view kTo = "to=";
        const size_t n = std::min(rest.size(), kTo.size());
        return rest.substr(0, n) == kTo.substr(0, n);
    }

    void harmony_emit_body(const char* p, size_t n) {
        if (n == 0) return;
        switch (hch) {
        case HCh::Analysis:
            if (P.opt.extract_reasoning) {
                think_out(p, n);
            } else {
                touch(1);
                content.add(p, n, msg.content);
            }
            break;
        case HCh::Commentary:
        case HCh::Final:
            touch(1);
            content.add(p, n, msg.content);
            break;
        case HCh::ToolCall:
            if (!msg.calls.empty()) {
                ReplyCall& c = msg.calls.back();
                if (c.arguments.empty()) {
                    /* Hold leading whitespace until the first non-whitespace argument byte arrives
                     * so an empty/whitespace-only call can normalize to "{}" before anything is
                     * streamed (preventing corrupt " }" JSON and sent_a > arguments.size()). */
                    size_t i = 0;
                    while (i < n && is_ws((unsigned char)p[i])) ++i;
                    hcall_ws.append(p, i);
                    if (i == n) break;
                    touch(2);
                    c.arguments.append(hcall_ws);
                    hcall_ws.clear();
                    c.arguments.append(p + i, n - i);
                } else {
                    touch(2);
                    c.arguments.append(p, n);
                }
            }
            break;
        case HCh::Drop:
            break;
        }
    }

    void harmony_close_call(bool on_eof) {
        if (hch != HCh::ToolCall || msg.calls.empty() || msg.calls.back().closed) return;
        hcall_ws.clear();
        ReplyCall& c = msg.calls.back();
        size_t a = 0, b = c.arguments.size();
        while (a < b && is_ws((unsigned char)c.arguments[a])) ++a;
        while (b > a && is_ws((unsigned char)c.arguments[b - 1])) --b;
        const std::string trimmed = c.arguments.substr(a, b - a);
        bool valid_json = false;
        if (trimmed.empty()) {
            if (!on_eof) {
                c.arguments = "{}";
                valid_json = true;
            }
        } else {
            valid_json = ojson::accept(trimmed);
        }
        if (valid_json) {
            publish(2, true);
            c.closed = true;
            event(ReplyEvent::CallEnd, (uint32_t)msg.calls.size() - 1, {});
        } else if (!on_eof) {
            lenient();
            publish(2, true);
            cur = -1;
        }
    }

    void harmony_open_channel(std::string_view hdr, size_t start_pos) {
        hcall_ws.clear();
        /* Extract recipient (`to=NAME`) and the final `<|channel|>NAME` in the header.
         * Handles both:
         *   ` to=functions.foo<|channel|>commentary <|constrain|>json`
         *   `<|channel|>commentary to=functions.foo <|constrain|>json`
         * and stray `<|channel|>commentary [to=assistant]` before `<|channel|>analysis|final`. */
        std::string_view recip;
        size_t search = 0;
        while (search < hdr.size()) {
            const size_t pos = hdr.find("to=", search);
            if (pos == std::string_view::npos) break;
            if (pos == 0 || is_ws((unsigned char)hdr[pos - 1]) || hdr[pos - 1] == '>') {
                size_t end = pos + 3;
                while (end < hdr.size() && !is_ws((unsigned char)hdr[end]) && hdr[end] != '<')
                    ++end;
                const std::string_view cand = hdr.substr(pos + 3, end - (pos + 3));
                if (!cand.empty()) recip = cand;
                search = end;
            } else {
                search = pos + 3;
            }
        }
        std::string_view chan;
        const size_t ch_pos = hdr.rfind("<|channel|>");
        if (ch_pos != std::string_view::npos) {
            size_t s = ch_pos + 11;
            size_t e = s;
            while (e < hdr.size() && !is_ws((unsigned char)hdr[e]) && hdr[e] != '<') ++e;
            chan = hdr.substr(s, e - s);
        }

        static constexpr std::string_view kFnPrefix = "functions.";
        if (P.calls && recip.size() > kFnPrefix.size() &&
            recip.substr(0, kFnPrefix.size()) == kFnPrefix) {
            hch = HCh::ToolCall;
            ReplyCall c;
            c.name = std::string(recip.substr(kFnPrefix.size()));
            c.at = start_pos;
            c.content_at = msg.content.size();
            c.content_held = content.pending();
            const uint32_t idx = (uint32_t)msg.calls.size();
            if (cur >= 0) publish(cur, false);
            msg.calls.push_back(std::move(c));
            sent_a = 0;
            cur = 2;
            event(ReplyEvent::CallBegin, idx, msg.calls.back().name);
            return;
        }
        if (!recip.empty() && recip != "assistant") {
            /* Unsolicited builtin/tool recipient when tools are off or non-functions namespace. */
            hch = HCh::Drop;
            return;
        }
        if (chan == "analysis") {
            hch = HCh::Analysis;
        } else if (chan == "commentary") {
            hch = HCh::Commentary;
        } else if (chan == "final") {
            hch = HCh::Final;
        } else {
            lenient();
            hch = HCh::Final;
        }
    }

    void harmony_feed(std::string_view bytes) {
        static constexpr size_t kMaxHarmonyHeader = 512;
        const char* p = bytes.data();
        const char* const e = p + bytes.size();
        while (p < e) {
            if (hst == HSt::Header) {
                if (hhdr.empty() && hhold.empty()) hcall_at = fed + (size_t)(p - bytes.data());
                const unsigned char ch = (unsigned char)*p++;
                hds = F.harmony_hdr.step(hds, ch);
                hhold.push_back((char)ch);
                const int w = F.harmony_hdr.word(hds);
                if (w >= 0) {
                    const size_t plen = F.harmony_hdr.pattern(w).size();
                    if (hhold.size() > plen) hhdr.append(hhold, 0, hhold.size() - plen);
                    hhold.clear();
                    hds = 0;
                    if (w == 0) {
                        /* `<|message|>`: header complete, enter body. */
                        harmony_open_channel(hhdr, hcall_at);
                        hhdr.clear();
                        hst = HSt::Body;
                    } else {
                        /* `<|end|>`, `<|call|>`, `<|return|>` in header: reset for next message. */
                        hhdr.clear();
                    }
                    continue;
                }
                const size_t keep = F.harmony_hdr.depth(hds);
                if (hhold.size() > keep) {
                    hhdr.append(hhold, 0, hhold.size() - keep);
                    hhold.erase(0, hhold.size() - keep);
                }
                const size_t hlen = hhdr.size() + hhold.size();
                if ((!hhdr.empty() && !harmony_header_prefix_ok(hhdr)) ||
                    hlen > kMaxHarmonyHeader) {
                    /* Not a Harmony header (plain text reply): fall back to Final content. */
                    lenient();
                    const std::string fallback = hhdr + hhold;
                    hhdr.clear();
                    hhold.clear();
                    hds = 0;
                    hch = HCh::Final;
                    hst = HSt::Body;
                    harmony_emit_body(fallback.data(), fallback.size());
                }
            } else {
                /* HSt::Body: fast-skip bytes that cannot start a terminator when at root. */
                if (hds == 0) {
                    const char* q = F.harmony_body.skip(p, e);
                    if (q > p) {
                        harmony_emit_body(p, (size_t)(q - p));
                        p = q;
                        if (p == e) break;
                    }
                }
                const unsigned char ch = (unsigned char)*p++;
                hds = F.harmony_body.step(hds, ch);
                hhold.push_back((char)ch);
                const int w = F.harmony_body.word(hds);
                if (w >= 0) {
                    const size_t plen = F.harmony_body.pattern(w).size();
                    if (hhold.size() > plen) harmony_emit_body(hhold.data(), hhold.size() - plen);
                    hhold.clear();
                    hds = 0;
                    harmony_close_call(/*on_eof=*/false);
                    hhdr.clear();
                    hst = HSt::Header;
                    if (w == 3) {
                        /* `<|start|>` directly terminated the body without `<|end|>`. */
                        hhdr = "<|start|>";
                        hcall_at = fed + (size_t)(p - bytes.data()) - plen;
                    }
                    continue;
                }
                const size_t keep = F.harmony_body.depth(hds);
                if (hhold.size() > keep) {
                    harmony_emit_body(hhold.data(), hhold.size() - keep);
                    hhold.erase(0, hhold.size() - keep);
                }
            }
        }
        fed += bytes.size();
    }

    void harmony_finish() {
        if (hst == HSt::Body) {
            if (!hhold.empty()) {
                harmony_emit_body(hhold.data(), hhold.size());
                hhold.clear();
            }
            harmony_close_call(/*on_eof=*/true);
        } else if (!hhdr.empty() || !hhold.empty()) {
            const std::string rem = hhdr + hhold;
            hhdr.clear();
            hhold.clear();
            size_t a = 0, b = rem.size();
            while (a < b && is_ws((unsigned char)rem[a])) ++a;
            while (b > a && is_ws((unsigned char)rem[b - 1])) --b;
            const std::string_view sv(rem.data() + a, b - a);
            if (!sv.empty() && sv != "<|start|>assistant" && sv != "<|start|>" &&
                sv.find("<|channel|>") == std::string_view::npos) {
                lenient();
                touch(1);
                content.add(rem.data(), rem.size(), msg.content);
            }
        }
        hds = 0;
        if (!think_text) think_pend.clear();
        content.finish(msg.content);
        publish_all();
    }

    /* ------------------------------------------------------------ Muse Glimmer channels
     *
     * Muse Glimmer 1.0 and 1.5 are channel-framed after `<|start|>assistant`:
     *   [ws]to=self<|message|>...      -> reasoning (ATEM tags quoted here are plain text)
     *   [ws]to=user<|message|>...      -> user-visible content
     *   [ws]to=commentary<|message|>...-> user-visible commentary content
     *   [ws]to=<TOOL><|message|>...    -> ATEM `<atem:function_calls>...</atem:function_calls>`
     *                                     handed off to the inner call parser (section_active)
     * Subsequent channel transitions begin with `<|eom|>[<|start|>assistant][ws]to=<NAME><|message|>`
     * or `<|start|>assistant[ws]to=<NAME><|message|>` (the documented defect where `<|eom|>` is
     * omitted). Channel boundaries are ignored inside an active ATEM section so tool parameters
     * may quote channel headers verbatim. Text on a tool's channel outside a section is content,
     * and leaves the format, as does a tool's channel that ends without a section; its framing
     * tokens are never content. Replies that do not start with a channel header fall back to
     * plain content via the inner parser. */
    enum class MSt : uint8_t { Start, Body };
    enum class MCh : uint8_t { Self, Content, Tool, Plain };
    bool        muse_on = false;
    bool        muse_sec_ws = false;
    bool        muse_sec_seen = false;   /* MCh::Tool: the channel has opened a section */
    bool        muse_text = false;       /* MCh::Tool: in text; else before it, where whitespace,
                                          * a repeated header and a terminator are framing */
    MSt         mst = MSt::Start;
    MCh         mch = MCh::Plain;
    size_t      muse_pos = 0;
    std::string mhold;

    void muse_init() {
        muse_on = !P.pure && P.opt.extract_reasoning &&
                  F.f.reasoning_open == "to=self<|message|>" &&
                  F.f.content_open == "to=user<|message|>";
        if (!muse_on) return;
        st = P.opt.response_format ? after_think() : St::Text;
        muse_sec_ws = false;
        muse_sec_seen = false;
        muse_text = false;
        mst = MSt::Start;
        mch = MCh::Plain;
        muse_pos = 0;
        mhold.clear();
    }

    static bool muse_name_byte(unsigned char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
               c == '_' || c == '.' || c == '-' || c == ':' || c == '/';
    }

    static bool muse_recip_prefix_ok(std::string_view name, bool allow_any) {
        if (allow_any) return true;
        for (std::string_view k : { std::string_view("self"), std::string_view("user"),
                                    std::string_view("commentary") })
            if (name.size() <= k.size() && k.compare(0, name.size(), name) == 0) return true;
        return false;
    }

    static bool muse_recip_ok(std::string_view name, bool allow_any) {
        if (allow_any) return !name.empty();
        return name == "self" || name == "user" || name == "commentary";
    }

    /* Match a Muse channel header at `s[pos]`:
     *   with_prefix=true:  `<|eom|>[<|start|>assistant][ws]to=<NAME><|message|>`
     *                      or `<|start|>assistant[ws]to=<NAME><|message|>`
     *   with_prefix=false: `to=<NAME><|message|>`
     * Returns 1 on complete match (`*end` past `<|message|>`, `*recip` = `<NAME>`),
     * 0 on a valid partial prefix reaching `s.size()`, -1 on mismatch. */
    int match_muse_header(std::string_view s, size_t pos, bool with_prefix, bool allow_any,
                          size_t* end, std::string_view* recip) {
        static constexpr std::string_view kEom   = "<|eom|>";
        static constexpr std::string_view kStart = "<|start|>assistant";
        static constexpr std::string_view kTo    = "to=";
        static constexpr std::string_view kMsg   = "<|message|>";
        constexpr size_t kMaxRecip = 128;
        constexpr size_t kMaxHeaderWs = 8;

        auto lit = [&](size_t& k, std::string_view w) -> int {
            const size_t rem = s.size() - k;
            if (rem < w.size()) return s.compare(k, rem, w, 0, rem) == 0 ? 0 : -1;
            if (s.compare(k, w.size(), w) != 0) return -1;
            k += w.size();
            return 1;
        };

        size_t k = pos;
        if (with_prefix) {
            const int e = lit(k, kEom);
            if (e == 0) return 0;
            const bool had_eom = (e == 1);
            const int st_r = lit(k, kStart);
            if (st_r == 0) return 0;
            if (!had_eom && st_r < 0) return -1;
            size_t ws_n = 0;
            while (k < s.size() && is_ws((unsigned char)s[k])) {
                if (++ws_n > kMaxHeaderWs) return -1;
                ++k;
            }
            if (k == s.size()) return 0;
        }
        const int t = lit(k, kTo);
        if (t <= 0) return t;
        const size_t name_start = k;
        while (k < s.size() && muse_name_byte((unsigned char)s[k])) {
            if (k - name_start >= kMaxRecip) return -1;
            ++k;
        }
        const std::string_view name = s.substr(name_start, k - name_start);
        if (k == s.size()) return muse_recip_prefix_ok(name, allow_any) ? 0 : -1;
        if (!muse_recip_ok(name, allow_any)) return -1;
        int m = lit(k, kMsg);
        if (m < 0 && allow_any && name != "self" && name != "user" &&
            name != "commentary" && P.by_name.count(std::string(name)) &&
            !F.section_open_core.empty()) {
            /* Muse can spell a tool's message delimiter with a space and ASCII bars.
             * Require an ATEM section opener before treating it as framing. */
            m = lit(k, "< |message|>");
            if (m == 1) {
                size_t next = k;
                while (next < s.size() && is_ws((unsigned char)s[next])) {
                    if (++next - k > kMaxHeaderWs) return -1;
                }
                m = lit(next, F.section_open_core);
            }
        }
        if (m <= 0) return m;
        if (end) *end = k;
        if (recip) *recip = name;
        return 1;
    }

    /* A tool's channel that ends without a section made no call. */
    void muse_end_channel() {
        if (mch == MCh::Tool && !muse_sec_seen) lenient();
    }

    void muse_set_channel(std::string_view recip) {
        muse_end_channel();
        muse_sec_seen = muse_text = false;
        if (recip == "self") mch = MCh::Self;
        else if (recip == "user" || recip == "commentary") mch = MCh::Content;
        else mch = MCh::Tool;
    }

    void muse_emit_reasoning(const char* p, size_t n) {
        if (n == 0) return;
        touch(0);
        append_reasoning(p, n);
    }

    void muse_emit_content(const char* p, size_t n, size_t at) {
        if (n == 0) return;
        if (P.opt.response_format) {
            run(std::string_view(p, n), at);
            return;
        }
        touch(1);
        content.add(p, n, msg.content);
    }

    /* Feed `in` to the inner ATEM parser while `section_active` holds, stopping at the exact
     * byte `</atem:function_calls>` closes the section so subsequent channel headers return
     * to the Muse router untouched. Returns the bytes consumed directly from `in` (or `in.size()`
     * with `*extra` populated if a refeed closed the section with unconsumed refeed tail). */
    size_t muse_feed_atem(std::string_view in, size_t at, size_t* next_pos, std::string* extra) {
        const char* const root_end = in.data() + in.size();
        stack.push_back({ in.data(), in.size(), at });
        while (!stack.empty() && section_active) {
            Seg s = stack.back();
            stack.pop_back();
            seg_p = s.p;
            seg_at = s.at;
            const char* p = s.p;
            const char* e = s.p + s.n;
            while (p < e && section_active) {
                if (muse_sec_ws) {
                    if (is_ws((unsigned char)*p)) { ++p; continue; }
                    muse_sec_ws = false;
                }
                p = step(p, e);
                if (!refeed.empty()) {
                    const size_t now = here(p);
                    if (p < e) stack.push_back({ p, (size_t)(e - p), now });
                    owned.push_back(std::move(refeed));
                    refeed.clear();
                    const size_t n = owned.back().size();
                    stack.push_back({ owned.back().data(), n, now >= n ? now - n : 0 });
                    break;
                }
            }
            if (!section_active && p < e) stack.push_back({ p, (size_t)(e - p), here(p) });
        }
        extra->clear();
        size_t consumed = in.size();
        if (stack.empty()) {
            *next_pos = at + in.size();
        } else if (stack.size() == 1 && stack[0].p >= in.data() &&
                   stack[0].p + stack[0].n == root_end) {
            consumed = (size_t)(stack[0].p - in.data());
            *next_pos = stack[0].at;
        } else {
            *next_pos = stack.back().at;
            while (!stack.empty()) {
                const Seg s = stack.back();
                stack.pop_back();
                extra->append(s.p, s.n);
            }
        }
        stack.clear();
        owned.clear();
        return consumed;
    }

    /* Framing at the start of `sv`, on a tool's channel before any text: whitespace, a repeated
     * bare header (`to=NAME<|message|>`, whose channel is entered), or the turn's terminator with
     * nothing after it. Returns the bytes to skip, 0 when text or a section begins here; *wait
     * when `sv` may yet be one of these. */
    size_t muse_tool_lead(std::string_view sv, bool final_feed, bool* wait) {
        size_t k = 0;
        while (k < sv.size() && is_ws((unsigned char)sv[k])) ++k;
        if (k) return k;
        size_t end = 0;
        std::string_view recip;
        const int r = match_muse_header(sv, 0, /*with_prefix=*/false, P.calls, &end, &recip);
        if (r == 1) { muse_set_channel(recip); return end; }
        if (r == 0) *wait = !final_feed;
        for (const std::string& t : P.terminators) {
            const size_t n = std::min(t.size(), sv.size());
            if (sv.compare(0, n, t, 0, n) != 0) continue;
            if (n == t.size()) {
                size_t ws = 0;
                while (ws < sv.size() - n && is_ws((unsigned char)sv[n + ws])) ++ws;
                if (n + ws < sv.size()) continue;
                if (final_feed) return sv.size();
            }
            if (!final_feed) *wait = true;
        }
        return 0;
    }

    void muse_tool_text(const char* p, size_t n) {
        if (n == 0) return;
        lenient();
        muse_text = true;
        muse_emit_content(p, n, muse_pos);
    }

    size_t muse_section_open_partial(std::string_view s) const {
        const std::string& so = F.section_open_core;
        if (so.empty()) return s.size();
        const size_t max_k = std::min(s.size(), so.size() - 1);
        for (size_t k = max_k; k > 0; --k)
            if (s.compare(s.size() - k, k, so, 0, k) == 0) return s.size() - k;
        return s.size();
    }

    void muse_drain(bool final_feed) {
        size_t off = 0;
        size_t cached_so = 0;
        bool   have_so = false;
        auto finish_drain = [&] {
            if (off >= mhold.size()) mhold.clear();
            else if (off > 0) mhold.erase(0, off);
        };
        while (off < mhold.size()) {
            const std::string_view sv = std::string_view(mhold).substr(off);
            if (mst == MSt::Start) {
                size_t end = 0;
                std::string_view recip;
                const int r = match_muse_header(sv, 0, /*with_prefix=*/false, P.calls,
                                                &end, &recip);
                if (r == 1) {
                    muse_set_channel(recip);
                    muse_pos += end;
                    off += end;
                    mst = MSt::Body;
                    continue;
                }
                if (r == 0 && !final_feed) { finish_drain(); return; }
                mst = MSt::Body;
                mch = MCh::Plain;
                continue;
            }
            if (mch == MCh::Plain) {
                const std::string chunk(sv);
                mhold.clear();
                run(chunk, muse_pos);
                muse_pos += chunk.size();
                return;
            }
            if (mch == MCh::Self || mch == MCh::Content) {
                auto emit = [&](const char* p, size_t n) {
                    if (mch == MCh::Self) muse_emit_reasoning(p, n);
                    else muse_emit_content(p, n, muse_pos);
                };
                size_t scan_from = 0;
                bool switched = false;
                while (scan_from < sv.size()) {
                    const size_t q = sv.find('<', scan_from);
                    if (q == std::string::npos) break;
                    size_t end = 0;
                    std::string_view recip;
                    const int r = match_muse_header(sv, q, /*with_prefix=*/true, P.calls,
                                                    &end, &recip);
                    if (r == 1) {
                        emit(sv.data(), q);
                        muse_set_channel(recip);
                        muse_pos += end;
                        off += end;
                        switched = true;
                        break;
                    }
                    if (r == 0) {
                        if (!final_feed) {
                            emit(sv.data(), q);
                            muse_pos += q;
                            off += q;
                            finish_drain();
                            return;
                        }
                        break;
                    }
                    scan_from = q + 1;
                }
                if (switched) continue;
                emit(sv.data(), sv.size());
                muse_pos += sv.size();
                mhold.clear();
                return;
            }
            /* MCh::Tool */
            if (section_active) {
                size_t next_pos = muse_pos;
                std::string extra;
                const size_t consumed = muse_feed_atem(sv, muse_pos, &next_pos, &extra);
                muse_pos = next_pos;
                if (!extra.empty()) {
                    mhold = std::move(extra);
                    off = 0;
                    have_so = false;
                    continue;
                }
                off += consumed;
                if (off < mhold.size()) continue;
                mhold.clear();
                return;
            }
            if (!muse_text) {
                bool wait = false;
                const size_t skip = muse_tool_lead(sv, final_feed, &wait);
                if (wait) { finish_drain(); return; }
                if (skip) { muse_pos += skip; off += skip; continue; }
            }
            size_t so = std::string::npos;
            if (!F.section_open_core.empty()) {
                if (!have_so || (cached_so != std::string::npos && cached_so < off)) {
                    cached_so = mhold.find(F.section_open_core, off);
                    have_so = true;
                }
                if (cached_so != std::string::npos) so = cached_so - off;
            }
            size_t ch = std::string::npos, ch_end = 0;
            std::string_view ch_recip;
            size_t partial_ch = sv.size();
            size_t mark = std::string::npos, mark_n = 0;   /* framing that opens no header */
            for (size_t q = sv.find('<'); q != std::string::npos; q = sv.find('<', q + 1)) {
                if (so != std::string::npos && q >= so) break;
                size_t end = 0;
                std::string_view recip;
                const int r = match_muse_header(sv, q, /*with_prefix=*/true, P.calls,
                                                &end, &recip);
                if (r == 1) { ch = q; ch_end = end; ch_recip = recip; break; }
                if (r == 0 && !final_feed) { partial_ch = q; break; }
                for (std::string_view w : { std::string_view("<|eom|>"),
                                            std::string_view("<|start|>assistant") })
                    if (sv.compare(q, w.size(), w) == 0) mark_n = w.size();
                if (mark_n) {
                    mark = q;
                    /* cut off inside a header: what there is of it is framing too */
                    if (r == 0) mark_n = sv.size() - q;
                    break;
                }
            }
            if (mark != std::string::npos) {
                muse_tool_text(sv.data(), mark);
                muse_text = false;
                muse_pos += mark + mark_n;
                off += mark + mark_n;
                continue;
            }
            if (so != std::string::npos && (ch == std::string::npos || so < ch)) {
                muse_tool_text(sv.data(), so);
                muse_sec_seen = true;
                muse_text = false;
                const size_t skip = so + F.section_open_core.size();
                muse_pos += skip;
                off += skip;
                open_section();
                muse_sec_ws = true;
                st = St::Text;
                ds = 0;
                hold.clear();
                continue;
            }
            if (ch != std::string::npos) {
                muse_tool_text(sv.data(), ch);
                muse_set_channel(ch_recip);
                muse_pos += ch_end;
                off += ch_end;
                continue;
            }
            const size_t keep_from =
                final_feed ? sv.size() : std::min(partial_ch, muse_section_open_partial(sv));
            muse_tool_text(sv.data(), keep_from);
            muse_pos += keep_from;
            off += keep_from;
            finish_drain();
            return;
        }
        finish_drain();
    }

    void muse_feed(std::string_view bytes) {
        const char* p = bytes.data();
        const char* const e = p + bytes.size();
        if (mst == MSt::Start && mhold.empty()) {
            while (p < e && is_ws((unsigned char)*p)) { ++p; ++muse_pos; }
        }
        if (p < e) {
            if (mst == MSt::Body && mch == MCh::Plain) {
                const size_t n = (size_t)(e - p);
                run(std::string_view(p, n), muse_pos);
                muse_pos += n;
            } else {
                mhold.append(p, (size_t)(e - p));
                muse_drain(/*final_feed=*/false);
            }
        }
        fed += bytes.size();
    }

    void muse_feed_tail() {
        if (fed_tail) return;
        fed_tail = true;
        if (!P.tail.empty()) muse_feed(P.tail);
    }

    void muse_finish() {
        muse_feed_tail();
        muse_drain(/*final_feed=*/true);
        muse_end_channel();
        if (section_active || mch == MCh::Plain || P.opt.response_format) {
            finish_all();
            return;
        }
        if (!think_text) think_pend.clear();
        content.finish(msg.content);
        publish_all();
    }
};

ReplyStream::ReplyStream() = default;
ReplyStream::~ReplyStream() = default;

std::unique_ptr<ReplyStream> ReplyParser::open() const {
    std::unique_ptr<ReplyStream> s(new ReplyStream());
    s->impl_ = std::make_unique<ReplyStream::Impl>(*impl_);
    return s;
}

void ReplyStream::feed(std::string_view bytes, std::vector<ReplyEvent>* out) {
    Impl& m = *impl_;
    if (m.finished) return;
    m.out = out;
    if (m.harmony_on) {
        if (!bytes.empty()) m.harmony_feed(bytes);
    } else if (m.muse_on) {
        m.muse_feed_tail();
        if (!bytes.empty()) m.muse_feed(bytes);
    } else {
        m.feed_tail();
        if (!bytes.empty()) {
            if (m.fr_on) m.frame_feed(bytes);
            else m.feed(bytes);
        }
    }
    if (m.cur >= 0) m.publish(m.cur, false);
    m.out = nullptr;
}

void ReplyStream::finish(std::vector<ReplyEvent>* out) {
    Impl& m = *impl_;
    if (m.finished) return;
    m.out = out;
    if (m.harmony_on) {
        m.harmony_finish();
    } else if (m.muse_on) {
        m.muse_finish();
    } else {
        m.feed_tail();
        if (m.fr_on) m.frame_finish();
        m.finish_all();
    }
    m.finished = true;
    m.out = nullptr;
}

const ReplyMessage& ReplyStream::message() const { return impl_->msg; }

std::string ReplyStream::content_with_open_call(std::string_view reply) const {
    const Impl& m = *impl_;
    if (m.msg.calls.empty() || m.msg.calls.back().closed) return m.msg.content;
    const ReplyCall& c = m.msg.calls.back();
    std::string s(m.msg.content, 0, std::min(c.content_at, m.msg.content.size()));
    s += c.content_held;
    if (c.at < reply.size()) s.append(reply.substr(c.at));
    m.content.trim(s);
    return s;
}

bool ReplyStream::strict() const { return impl_->strict; }

size_t ReplyStream::reread() const { return impl_->reread; }

ReplyHeld ReplyStream::held() const {
    const Impl& m = *impl_;
    ReplyHeld h;
    /* A loose call's first argument name is read into lhold too, and is a tag name: its bytes
     * are in `att` already, counted as structure. */
    const size_t lhold = m.st == St::OpenPeekArg ? 0 : m.lhold.size();
    h.delimiter = m.hold.size() + lhold + m.val.held() + m.content.held_other() +
                  (m.msg.reasoning.size() > m.sent_r ? m.msg.reasoning.size() - m.sent_r : 0) +
                  (m.msg.content.size() > m.sent_c ? m.msg.content.size() - m.sent_c : 0) +
                  (m.msg.calls.empty() || m.msg.calls.back().arguments.size() <= m.sent_a
                       ? 0
                       : m.msg.calls.back().arguments.size() - m.sent_a) +
                  m.srun.size() + m.qtail.size() + m.hhold.size() + m.mhold.size() +
                  (m.st == St::ValClose ? m.value_suffix().size() + m.vtail.size() : 0) +
                  (m.fr == ReplyStream::Impl::Fr::Scan || m.fr == ReplyStream::Impl::Fr::Head
                       ? m.fh.size() : 0);
    h.space = m.content.held_space() + m.think_pend.size() + m.hcall_ws.size();
    h.structure = m.att.size() + m.name.size() + m.vheld.size() + m.val.held_container() +
                  m.jhi.size() + m.hhdr.size() +
                  (m.fr == ReplyStream::Impl::Fr::EnvHead || m.fr == ReplyStream::Impl::Fr::EnvTail
                       ? m.fh.size() : 0) +
                  m.held.size();
    return h;
}

ReplyMessage reply_parse(const ReplyParser& p, std::string_view text, bool* strict) {
    std::unique_ptr<ReplyStream> s = p.open();
    s->feed(text, nullptr);
    s->finish(nullptr);
    if (strict) *strict = s->strict();
    return s->message();
}

}  /* namespace rad */

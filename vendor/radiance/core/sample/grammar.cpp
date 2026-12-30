/* grammar.cpp -- the GBNF grammar backend and the JSON Schema entry point onto it.
 */
#include "grammar.h"
#include "gbnf.h"

#include <json-schema-to-grammar.h>
#include "util/json.h"

#include <algorithm>
#include <exception>
#include <list>
#include <mutex>
#include <new>
#include <unordered_map>
#include <unordered_set>

namespace rad {

int64_t grammar_mask_words(int64_t n_vocab) { return bitmask_words(n_vocab); }

/* Maximum schema nesting, in objects and arrays. The converter recurses once per level and names
 * each rule after its full path, so output grows with the square of the depth (a 72 KB schema
 * 3,000 levels deep gives 67 MB of grammar) and deeper ones exhaust the admitting thread's memory
 * or stack. At this depth a schema converts in tens of milliseconds to a couple of megabytes. */
static constexpr size_t kMaxSchemaDepth = 512;

/* Iterative, because the values it must catch are too deep to recurse over. */
static size_t json_depth(const Json& root) {
    std::vector<std::pair<const Json*, size_t>> todo{ { &root, 1 } };
    size_t deepest = 0;
    while (!todo.empty()) {
        const auto [j, d] = todo.back();
        todo.pop_back();
        if (!j->is_structured()) continue;
        deepest = std::max(deepest, d);
        for (const auto& c : *j) todo.push_back({ &c, d + 1 });
    }
    return deepest;
}

/* Iterative pre-flight validator for local `#/...` JSON Schema `$ref` targets. Rejects
 * unresolved local refs fail-fast (avoiding huge target dumps in vendor error messages) and
 * bounds total/distinct refs and cumulative referenced subtree nodes before deep copies run. */
static bool validate_schema_refs(const Json& schema, std::string* err) {
    constexpr size_t kMaxTotalRefs = 4096;
    constexpr size_t kMaxDistinctRefs = 512;
    constexpr size_t kMaxRefNodes = 262144;
    size_t total_refs = 0;
    size_t copied_nodes = 0;
    std::unordered_set<std::string> seen;

    auto count_nodes = [&](const Json& root) -> bool {
        std::vector<const Json*> q{ &root };
        while (!q.empty()) {
            const Json* cur = q.back();
            q.pop_back();
            if (++copied_nodes > kMaxRefNodes) return false;
            if (cur->is_object()) {
                for (auto it = cur->begin(); it != cur->end(); ++it) q.push_back(&it.value());
            } else if (cur->is_array()) {
                for (const auto& c : *cur) q.push_back(&c);
            }
        }
        return true;
    };

    std::vector<std::pair<const Json*, size_t>> st{ { &schema, 1 } };
    while (!st.empty()) {
        const auto [n, d] = st.back();
        st.pop_back();
        if (d > kMaxSchemaDepth) {
            if (err) *err = "the schema nests more than " + std::to_string(kMaxSchemaDepth) +
                            " levels deep";
            return false;
        }
        if (n->is_object()) {
            auto rit = n->find("$ref");
            if (rit != n->end() && rit->is_string()) {
                if (++total_refs > kMaxTotalRefs) {
                    if (err) *err = "the schema contains too many $ref entries";
                    return false;
                }
                const std::string& ref = rit->get_ref<const std::string&>();
                if (ref.size() >= 2 && ref[0] == '#' && ref[1] == '/') {
                    if (seen.insert(ref).second) {
                        if (seen.size() > kMaxDistinctRefs) {
                            if (err) *err = "the schema contains too many distinct $ref targets";
                            return false;
                        }
                        const Json* target = &schema;
                        size_t pos = 2;
                        for (;;) {
                            const size_t slash = ref.find('/', pos);
                            const std::string sel =
                                slash == std::string::npos ? ref.substr(pos)
                                                           : ref.substr(pos, slash - pos);
                            if (target->is_object()) {
                                auto tit = target->find(sel);
                                if (tit == target->end()) {
                                    if (err) *err = "unresolved schema $ref: " + ref;
                                    return false;
                                }
                                target = &tit.value();
                            } else if (target->is_array()) {
                                if (sel.empty()) {
                                    if (err) *err = "unresolved schema $ref: " + ref;
                                    return false;
                                }
                                size_t idx = 0;
                                bool ok = true;
                                for (char ch : sel) {
                                    if (ch < '0' || ch > '9') { ok = false; break; }
                                    const size_t digit = (size_t)(ch - '0');
                                    if (idx > (~size_t(0) - digit) / 10) { ok = false; break; }
                                    idx = idx * 10 + digit;
                                    if (idx >= target->size()) { ok = false; break; }
                                }
                                if (!ok || idx >= target->size()) {
                                    if (err) *err = "unresolved schema $ref: " + ref;
                                    return false;
                                }
                                target = &(*target)[idx];
                            } else {
                                if (err) *err = "unresolved schema $ref: " + ref;
                                return false;
                            }
                            if (slash == std::string::npos) break;
                            pos = slash + 1;
                        }
                        if (!count_nodes(*target)) {
                            if (err) *err = "schema $ref expansion exceeds node limit";
                            return false;
                        }
                    }
                }
            } else {
                for (auto it = n->begin(); it != n->end(); ++it) st.push_back({ &it.value(), d + 1 });
            }
        } else if (n->is_array()) {
            for (const auto& c : *n) st.push_back({ &c, d + 1 });
        }
    }
    return true;
}

namespace {

/* Converted grammars by schema text. A client resends its schema on every request, and
 * conversion is the expensive half of what the compiled-program cache downstream cannot
 * save (it keys on grammar text). Bounded O(1) LRU because keys come from clients; only
 * successful conversions are kept, and conversion runs outside the lock. */
struct SchemaCache {
    using LruList = std::list<const std::string*>;

    struct Entry {
        std::string       gbnf;
        size_t            bytes = 0;
        LruList::iterator lru_it;
    };

    using Map = std::unordered_map<std::string, Entry>;

    std::mutex mu;
    Map        by_schema;
    LruList    lru;
    size_t     total_bytes = 0;
    static constexpr size_t kMaxEntries = 256;
    static constexpr size_t kMaxBytes   = 64ull << 20;  /* schema text plus grammar text */

    bool find(const std::string& schema, std::string* out) {
        std::lock_guard<std::mutex> lk(mu);
        const auto it = by_schema.find(schema);
        if (it == by_schema.end()) return false;
        lru.splice(lru.begin(), lru, it->second.lru_it);
        *out = it->second.gbnf;
        return true;
    }
    void put(const std::string& schema, const std::string& gbnf) {
        const size_t entry_bytes = schema.size() + gbnf.size();
        if (entry_bytes > kMaxBytes) return;
        std::lock_guard<std::mutex> lk(mu);
        auto it = by_schema.find(schema);
        if (it != by_schema.end()) {
            std::string copy = gbnf;  /* allocate before mutating */
            total_bytes -= it->second.bytes;
            it->second.gbnf  = std::move(copy);
            it->second.bytes = entry_bytes;
            total_bytes += entry_bytes;
            lru.splice(lru.begin(), lru, it->second.lru_it);
        } else {
            LruList node(1, nullptr);  /* pre-allocate LRU node for strong exception safety */
            auto ins = by_schema.emplace(schema, Entry{ gbnf, entry_bytes, {} });
            *node.begin() = &ins.first->first;
            lru.splice(lru.begin(), node);
            ins.first->second.lru_it = lru.begin();
            total_bytes += entry_bytes;
        }
        while (lru.size() > 1 && (lru.size() > kMaxEntries || total_bytes > kMaxBytes)) {
            const std::string* victim_key = lru.back();
            lru.pop_back();
            auto vit = by_schema.find(*victim_key);
            if (vit == by_schema.end()) continue;
            total_bytes -= vit->second.bytes;
            by_schema.erase(vit);
        }
    }
};

SchemaCache& schema_cache() {
    static SchemaCache c;
    return c;
}

}  /* namespace */

/* Uses the vendored converter, the only JSON Schema compiler in the tree; its hardening for
 * client data is in vendor/patches 0003 and 0004. Client schemas reach it from /v1/completions
 * (`json_schema`, `response_format`) through the server's grammar bridge; on
 * /v1/chat/completions the chat template compiles them instead. The converter throws; errors
 * are returned as statuses. */
int grammar_from_json_schema(const std::string& schema_json, const std::string& root,
                             std::string* out_gbnf, std::string* err) {
    if (!out_gbnf) return RAD_E_INVAL;
    /* The converter always names its top rule "root"; any other name is refused rather than
     * silently ignored. */
    if (!root.empty() && root != "root") {
        if (err) *err = "this converter always names the top rule 'root'";
        return RAD_E_UNSUPPORTED;
    }
    if (schema_cache().find(schema_json, out_gbnf)) return RAD_OK;
    try {
        /* A bounded read: this entry point takes any text, whether or not its caller parsed
         * it under bounds before. The depth bound fires during the read, before a nested tree
         * exists to be dumped or destroyed, either of which recurses once per level. */
        bool over = false, deep = false;
        const auto schema = Json::parse_bounded(schema_json, 1 << 20, (int)kMaxSchemaDepth,
                                                &over, &deep);
        if (deep) {
            if (err) *err = "the schema nests more than " + std::to_string(kMaxSchemaDepth) +
                            " levels deep";
            return RAD_E_INVAL;
        }
        if (over) {
            if (err) *err = "the schema carries more than 2^20 values";
            return RAD_E_INVAL;
        }
        if (schema.is_discarded()) {
            if (err) *err = "the schema is not valid JSON";
            return RAD_E_INVAL;
        }
        if (json_depth(schema) > kMaxSchemaDepth) {
            if (err) *err = "the schema nests more than " + std::to_string(kMaxSchemaDepth) +
                            " levels deep";
            return RAD_E_INVAL;
        }
        if (!validate_schema_refs(schema, err)) return RAD_E_INVAL;
        *out_gbnf = json_schema_to_grammar(schema);
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return RAD_E_INVAL;
    }
    if (out_gbnf->empty()) {
        if (err) *err = "the schema compiled to an empty grammar";
        return RAD_E_INVAL;
    }
    schema_cache().put(schema_json, *out_gbnf);
    return RAD_OK;
}

/* ================================================================== the GBNF backend */

namespace {

class GbnfBackend : public GrammarBackend {
public:
    explicit GbnfBackend(std::unique_ptr<GbnfGrammar> g) : g_(std::move(g)) {}

    int  accept_token(int32_t token) override { return g_->accept_token(token); }
    int  fill_mask(uint32_t* m, int64_t n) const override { return g_->fill_mask(m, n); }
    bool complete() const override { return g_->complete(); }
    bool constrains() const override { return !g_->awaiting_trigger(); }
    uint64_t masks_walked() const override { return g_->masks_walked(); }

    /* The state is a stack set and a carried UTF-8 partial, both copyable, so a rewind is a copy
     * whose cost does not depend on how far the window went. */
    bool can_speculate() const override { return true; }
    int  push_state() override { return g_->push_state(); }
    int  rollback() override   { return g_->rollback(); }

private:
    std::unique_ptr<GbnfGrammar> g_;
};

int gbnf_ctor(const GrammarSpec& spec, const VocabView& vocab,
              std::unique_ptr<GrammarBackend>* out, std::string* err) {
    const std::string root = spec.root.empty() ? "root" : spec.root;
    std::unique_ptr<GbnfGrammar> g;
    int st = RAD_OK;

    if (spec.program && spec.text.empty()) {
        st = GbnfGrammar::create_from_program(spec.program, &vocab, spec.lazy,
                                              spec.trigger_words, spec.trigger_tokens, &g, err);
    } else {
        std::string text = spec.text;
        /* A JSON Schema is compiled to GBNF and run on the same machine, not a second backend. */
        if (spec.kind == GrammarKind::JsonSchema) {
            std::string gbnf;
            const int cs = grammar_from_json_schema(spec.text, spec.root, &gbnf, err);
            if (cs < 0) return cs;
            text = std::move(gbnf);
        }
        if (spec.program && gbnf_program_matches(*spec.program, &vocab, root, text)) {
            st = GbnfGrammar::create_from_program(spec.program, &vocab, spec.lazy,
                                                  spec.trigger_words, spec.trigger_tokens, &g, err);
        } else {
            st = GbnfGrammar::create(text, root, &vocab,
                                     spec.lazy, spec.trigger_words, spec.trigger_tokens, &g, err);
        }
    }
    if (st < 0) return st;

    if (!spec.prefix.empty()) {
        const int ps = g->accept_str(spec.prefix);
        if (ps < 0) {
            /* The grammar rejects the generation prompt; masking from here would use a state
             * that does not describe this request, so refuse. */
            if (err) *err = "the grammar does not admit this template's generation prompt, so it "
                            "cannot be positioned at the start of the reply";
            return ps;
        }
    }

    *out = std::make_unique<GbnfBackend>(std::move(g));
    return RAD_OK;
}

}  /* namespace */

int grammar_create(const GrammarSpec& spec, const VocabView& vocab,
                   std::unique_ptr<GrammarBackend>* out, std::string* err) {
    if (!out) return RAD_E_INVAL;
    if (spec.text.empty() && !spec.program) {
        if (err) *err = "empty grammar";
        return RAD_E_INVAL;
    }

    /* The compiler returns its own failures as statuses; only bad_alloc can escape. This runs on
     * the admission and scheduler threads, where an escaping exception would end every request. */
    try {
        return gbnf_ctor(spec, vocab, out, err);
    } catch (const std::bad_alloc&) {
        if (err) *err = "out of memory building the grammar";
        return RAD_E_NOMEM;
    }
}

}  /* namespace rad */

#pragma once

#include "util/json.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

enum common_schema_type : uint8_t {
    COMMON_SCHEMA_TYPE_NONE    = 0,
    COMMON_SCHEMA_TYPE_STRING  = 1 << 0,
    COMMON_SCHEMA_TYPE_INTEGER = 1 << 1,
    COMMON_SCHEMA_TYPE_NUMBER  = 1 << 2,
    COMMON_SCHEMA_TYPE_BOOLEAN = 1 << 3,
    COMMON_SCHEMA_TYPE_NULL    = 1 << 4,
    COMMON_SCHEMA_TYPE_ARRAY   = 1 << 5,
    COMMON_SCHEMA_TYPE_OBJECT  = 1 << 6,
    COMMON_SCHEMA_TYPE_ALL     = 0x7F,
};

std::string json_schema_to_grammar(const rad::Json & schema,
                                   bool force_gbnf = false);

class common_schema_converter;

// Probes a JSON schema to extract information about its structure and type constraints.
class common_schema_info {
    std::unique_ptr<common_schema_converter> impl_;

  public:
    common_schema_info();
    ~common_schema_info();

    common_schema_info(const common_schema_info &) = delete;
    common_schema_info & operator=(const common_schema_info &) = delete;
    common_schema_info(common_schema_info &&) noexcept;
    common_schema_info & operator=(common_schema_info &&) noexcept;

    void resolve_refs(rad::Json & schema);
    // RADIANCE: bitmask of common_schema_type values the schema permits, so tagged tool-call
    // formats can tell pure strings, pure non-strings, and mixed unions apart.
    uint8_t allowed_types(const rad::Json & schema) const;
    // RADIANCE: unused, kept for upstream ports -- use allowed_types() instead.
    bool resolves_to_string(const rad::Json & schema);
    // RADIANCE: whether no value satisfies the schema -- `false`, or a `not` of a schema every
    // value satisfies (`{}`, or types naming all six JSON types).
    bool unsatisfiable(const rad::Json & schema) const;
};

struct common_grammar_builder {
    std::function<std::string(const std::string &, const std::string &)> add_rule;
    std::function<std::string(const std::string &, const rad::Json &)> add_schema;
    std::function<void(rad::Json &)> resolve_refs;
};

struct common_grammar_options {
    bool dotall = false;
};

std::string gbnf_format_literal(const std::string & literal);

std::string build_grammar(const std::function<void(const common_grammar_builder &)> & cb, const common_grammar_options & options = {});

#pragma once
#include "vision_tag.h"
#include "server/http.h"
#include "server/oai.h"
#include "util/json.h"
#include <optional>
#ifdef RAD_HAVE_VISION_DIGEST
#include <openssl/sha.h>
#endif
#include <string>

namespace rad::ds41vision {
// A tool conversation normally echoes the server's random call ID in
// both the assistant call and the following tool result. Keep the first
// completed exchange stable as more turns are appended. Never use a short
// sequential id (such as call_0), prompt similarity or an IP alone.
inline std::string conversation(const Json& body) {
    auto messages = body.find("messages");
    if (messages == body.end() || !messages->is_array()) return {};
    auto str = [](const Json& obj, const char* field) -> std::string {
        if (!obj.is_object()) return {};
        auto i = obj.find(field);
        if (i == obj.end() || !i->is_string()) return {};
        return i->get<std::string>();
    };
    std::string id, call;
    auto inspect = [&](const Json& j) {
        auto v = str(j, "id");
        auto prefix = v.starts_with("call_") ? 5u : v.starts_with("toolu_") ? 6u : 0u;
        if (!prefix || v.size() < prefix + 24 || v.size() > 160) return;
        if (v.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-", prefix)
            != std::string::npos) return;
        id = std::move(v);
        call = j.dump();
    };
    for (const auto& msg : *messages) {
        if (!msg.is_object()) continue;
        const auto role = str(msg, "role");
        if (!id.empty() && role == "tool" && str(msg, "tool_call_id") == id) return call;
        auto calls = msg.find("tool_calls");
        if (role == "assistant" && calls != msg.end() && calls->is_array())
            for (const auto& j : *calls) if (id.empty()) inspect(j);
        auto blocks = msg.find("content");
        if (blocks == msg.end() || !blocks->is_array()) continue;
        for (const auto& j : *blocks) {
            if (id.empty() && role == "assistant" && str(j, "type") == "tool_use") inspect(j);
            if (!id.empty() && role == "user" && str(j, "type") == "tool_result" &&
                str(j, "tool_use_id") == id) return call;
        }
    }
    return {};
}

inline std::optional<Scope> identity_from_body(const server::HttpRequest& req,
                                               const Json& body) noexcept {
    if (req.raw_peer.empty() || req.peer.empty() || !body.is_object()) return {};
    try {
        // Use original, untruncated identity fields. Log labels are sanitized and can collide.
        std::string input;
        auto put = [&](const std::string& value) {
            const uint64_t n = value.size();
            input.append(reinterpret_cast<const char*>(&n), sizeof(n));
            input += value;
        };
        auto field = [&](const Json& obj, const char* key) -> bool {
            auto it = obj.find(key);
            put(it == obj.end() ? "" : it->dump());
            return it != obj.end() && it->is_string() && !it->get<std::string>().empty();
        };
        put(req.raw_peer.substr(0, req.raw_peer.rfind(':')));
        put(req.peer.substr(0, req.peer.rfind(':')));
        put(req.path);
        for (const char* key : {"Host", "Origin", "Authorization", "X-Api-Key", "Cookie",
                                "X-Forwarded-For", "X-Real-IP", "X-Forwarded-User", "X-User-Id",
                                "X-Auth-Request-User", "OpenAI-Organization", "OpenAI-Project",
                                "X-Tenant-Id", "User-Agent"}) {
            const auto it = req.headers.find(key);
            put(it == req.headers.end() ? "" : it->second);
        }
        field(body, "model");
        field(body, "user");
        field(body, "safety_identifier");
        const bool session = field(body, "session_id");
        auto meta = body.find("metadata");
        bool user_session = false;
        if (meta != body.end() && meta->is_object()) user_session = field(*meta, "user_id");
        else put("");
        bool labeled = session || user_session;
        if (meta != body.end() && meta->is_object()) labeled |= field(*meta, "session_id");
        else put("");
        for (const char* name : {"X-Session-Id", "X-Conversation-Id", "X-Claude-Code-Session-Id"}) {
            const auto h = req.headers.find(name);
            put(h == req.headers.end() ? "" : h->second);
            labeled |= h != req.headers.end() && !h->second.empty();
        }
        if (labeled) {
            put("session");
        } else if (auto call = conversation(body); !call.empty()) {
            put("tool-history");
            put(call);
        } else {
            if (!socket_id) return {};
            put("connection");
            put(std::to_string(socket_id));
        }
#ifdef RAD_HAVE_VISION_DIGEST
        Scope digest{};
        if (!SHA256(reinterpret_cast<const unsigned char*>(input.data()), input.size(),
                    digest.data())) return {};
        return digest;
#else
        return {};
#endif
    } catch (...) { return {}; }
}

inline std::optional<Scope> identity(const server::HttpRequest& req) noexcept {
    if (req.raw_peer.empty() || req.peer.empty() || req.body.empty()) return {};
    try {
        bool over = false, deep = false;
        const Json body = server::parse_json_bounded(req.body, 0, &over, &deep);
        if (over || deep || !body.is_object()) return {};
        return identity_from_body(req, body);
    } catch (...) { return {}; }
}

// Tag only media submitted by the HTTP handler. No request reference or raw
// authorization field travels to the engine. When `parsed_body` is provided,
// reuse it instead of re-parsing the full request JSON.
inline void mark(mm::PromptMedia& media, const server::HttpRequest& req,
                 const Json* parsed_body = nullptr) noexcept {
    if (!budget() || media.items.empty()) return;
    bool cacheable = false;
    for (const auto& p : media.items) {
        if (p.item && p.item->kind == mm::Kind::Image && p.item->n_seg == 1 &&
            p.item->grid_t == 1) {
            cacheable = true;
            break;
        }
    }
    if (!cacheable) return;
    if (auto s = (parsed_body ? identity_from_body(req, *parsed_body) : identity(req))) {
        try {
            for (auto& p : media.items) attach(p.item, *s);
        } catch (...) { /* Optional reuse never blocks ordinary admission. */ }
    }
}
}

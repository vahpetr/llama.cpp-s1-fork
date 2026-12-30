/* fleet/caps_cache.h -- what each model did when it last opened (Server::capabilities_json),
 * kept in one file across restarts so a cold model's card can describe it before it loads again
 * (server.capabilities-cache). An entry is trusted only while the engine, its configuration and
 * its file are unchanged: the key is the engine's version, the model's flag list (args), its cards,
 * and the model file's size and modification time. */
#pragma once
#include <map>
#include <mutex>
#include <string>

namespace rad {
namespace fleet {

struct ModelEntry;

class CapsCache {
public:
    /* Reads `path`; an empty path keeps nothing. A missing or unreadable file starts empty. */
    explicit CapsCache(std::string path);

    /* Records the entry's identity and returns what it did when it last opened with that identity,
     * or empty. */
    std::string recall(const ModelEntry& e);
    /* A model opened and reported `caps`: kept, and the file rewritten, when they changed. */
    void remember(const std::string& name, const std::string& caps);

    /* What recall() compares; empty when the model file cannot be read. */
    static std::string identity(const ModelEntry& e);

private:
    struct Row { std::string identity, caps; };
    void write_locked() const;

    std::string                        path_;
    std::mutex                         mu_;
    std::map<std::string, std::string> current_;  /* name -> identity of the configured entry */
    std::map<std::string, Row>         rows_;     /* name -> what the file holds */
};

}  /* namespace fleet */
}  /* namespace rad */

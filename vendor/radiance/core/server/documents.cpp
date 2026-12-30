#include "documents.h"
#include "oai_priv.h"
#include "rad_internal.h"
#include "mm/media.h"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <functional>
#include <string_view>

namespace rad {
namespace server {

namespace {

/* rad-pdf beside the running executable, or "" when there is none. */
std::string reader_beside_exe() {
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n <= 0) return "";
    buf[n] = 0;
    std::string dir(buf);
    const size_t slash = dir.rfind('/');
    if (slash == std::string::npos) return "";
    const std::string p = dir.substr(0, slash) + "/rad-pdf";
    return access(p.c_str(), X_OK) == 0 ? p : "";
}

uint32_t get_u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* Closes what it holds; the reader's pipes are closed on every path out of run(). */
struct Fd {
    int fd = -1;
    ~Fd() { if (fd >= 0) close(fd); }
    void reset() { if (fd >= 0) close(fd); fd = -1; }
};

/* The reader's output, taken a page at a time as it arrives, so a long document is never held
 * as raw pixels: each page's RGB becomes a PNG as soon as it is complete. */
struct PageStream {
    int64_t page_pixels = 0;
    int64_t max_pages = 0;
    std::vector<uint8_t> buf;
    size_t off = 0;
    bool head = false;
    uint32_t n = 0;
    DocPages* out = nullptr;
    std::string why;   /* a protocol fault: the reader is ours, so this is a bug, not input */

    /* Consumes every complete record in `buf`. False on a protocol fault. */
    bool take() {
        for (;;) {
            const size_t have = buf.size() - off;
            const uint8_t* p = buf.data() + off;
            if (!head) {
                if (have < 12) break;
                if (std::memcmp(p, "RADPDF1\n", 8) != 0) { why = "bad header"; return false; }
                n = get_u32(p + 8);
                if (max_pages >= 0 && (int64_t)n > max_pages) {
                    why = "page count " + std::to_string(n) + " exceeds limit " +
                          std::to_string(max_pages);
                    return false;
                }
                off += 12;
                head = true;
                continue;
            }
            if (out->size() >= n) {
                if (have > 0) { why = "bytes after the last page"; return false; }
                break;
            }
            if (have < 4) break;
            const uint32_t tlen = get_u32(p);
            if (tlen > (64u << 20)) { why = "a page's text is over 64 MiB"; return false; }
            if (total_text + tlen > (64u << 20)) {
                why = "cumulative extracted document text is over 64 MiB";
                return false;
            }
            if (have < 4 + (size_t)tlen + 8) break;
            const uint32_t w = get_u32(p + 4 + tlen), h = get_u32(p + 8 + tlen);
            if ((w == 0) != (h == 0) || (page_pixels == 0 && w != 0) ||
                (uint64_t)w * h > (uint64_t)std::max<int64_t>(page_pixels, 0) * 4 + 4096) {
                why = "a page picture of " + std::to_string(w) + "x" + std::to_string(h);
                return false;
            }
            const size_t px = (size_t)w * h * 3;
            if (have < 4 + (size_t)tlen + 8 + px) break;
            DocPage pg;
            pg.text.assign((const char*)p + 4, tlen);
            total_text += tlen;
            pg.w = (int32_t)w;
            pg.h = (int32_t)h;
            if (w > 0) {
                std::string ew;
                if (mm::encode_image(p + 12 + tlen, (int32_t)w, (int32_t)h, 3, "png", 0, &pg.png,
                                     &ew) != RAD_OK) {
                    why = "page " + std::to_string(out->size() + 1) + ": " + ew;
                    return false;
                }
            }
            out->push_back(std::move(pg));
            off += 12 + tlen + px;
        }
        if (off > (1u << 20) && off * 2 > buf.size()) {
            buf.erase(buf.begin(), buf.begin() + (ptrdiff_t)off);
            off = 0;
        }
        return true;
    }
    size_t total_text = 0;
};

bool valid_utf8_text(const std::vector<uint8_t>& b) {
    size_t i = 0;
    while (i < b.size()) {
        const uint8_t c = b[i];
        if (c == 0) return false;
        if (c < 0x80) { ++i; continue; }
        int len = 0;
        if (c >= 0xC2 && c <= 0xDF) len = 2;
        else if (c >= 0xE0 && c <= 0xEF) len = 3;
        else if (c >= 0xF0 && c <= 0xF4) len = 4;
        else return false;
        if (i + (size_t)len > b.size()) return false;
        const uint8_t c1 = b[i + 1];
        if ((c1 & 0xc0) != 0x80) return false;
        if (c == 0xE0 && c1 < 0xA0) return false;       /* overlong 3-byte */
        if (c == 0xED && c1 > 0x9F) return false;       /* UTF-16 surrogate */
        if (c == 0xF0 && c1 < 0x90) return false;       /* overlong 4-byte */
        if (c == 0xF4 && c1 > 0x8F) return false;       /* > U+10FFFF */
        for (int k = 2; k < len; ++k)
            if ((b[i + (size_t)k] & 0xc0) != 0x80) return false;
        i += (size_t)len;
    }
    return true;
}

/* A PDF's header may follow up to 1 KB of junk, as readers allow. */
bool looks_like_pdf(const std::vector<uint8_t>& b) {
    const size_t lim = std::min<size_t>(b.size(), 1024 + 5);
    for (size_t i = 0; i + 5 <= lim; ++i)
        if (std::memcmp(b.data() + i, "%PDF-", 5) == 0) return true;
    return false;
}

/* The file is text when its declared type or its name says so; then it must also be UTF-8. */
bool text_type(const std::string& mime, const std::string& name) {
    const std::string m = ascii_lower(mime);
    if (m.rfind("text/", 0) == 0) return true;
    static const char* const kMimes[] = { "application/json", "application/xml", "application/x-yaml",
                                          "application/yaml", "application/x-sh",
                                          "application/javascript", "application/sql",
                                          "application/toml", "application/x-tex" };
    for (const char* k : kMimes)
        if (m == k) return true;
    const size_t dot = name.rfind('.');
    if (dot == std::string::npos) return false;
    const std::string ext = ascii_lower(name.substr(dot + 1));
    static const char* const kExts[] = { "txt", "md", "markdown", "rst", "csv", "tsv", "json",
                                         "jsonl", "xml", "yaml", "yml", "toml", "ini", "cfg",
                                         "conf", "log", "html", "htm", "css", "tex", "sql",
                                         "sh", "py", "c", "h", "cc", "cpp", "hpp", "cu", "hip",
                                         "rs", "go", "java", "kt", "js", "ts", "tsx", "jsx",
                                         "rb", "php", "pl", "lua", "swift", "m", "cs", "r" };
    for (const char* k : kExts)
        if (ext == k) return true;
    return false;
}

/* The media type a data: URL declares, "" for none or bare base64. */
std::string data_url_type(const std::string& s) {
    if (s.rfind("data:", 0) != 0) return "";
    const size_t end = s.find_first_of(";,", 5);
    return end == std::string::npos ? "" : s.substr(5, end - 5);
}

/* Text from a file can't be allowed to spell the server's media marker: in a request with media
 * the marker stands for a picture (tokenize_with_media), and a request carrying it as text is
 * refused. A document's own text never means it. */
std::string without_marker(std::string s) {
    const std::string_view m = RAD_MEDIA_MARKER;
    if (s.find(m) == std::string::npos) return s;
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        out.push_back(c);
        if (out.size() >= m.size() &&
            std::memcmp(out.data() + out.size() - m.size(), m.data(), m.size()) == 0)
            out.resize(out.size() - m.size());
    }
    return out;
}

json text_part(std::string t) { return json{ { "type", "text" }, { "text", std::move(t) } }; }

}  // namespace

DocReader::DocReader(DocOptions o) : o_(std::move(o)) {
    if (!o_.reader.empty())
        path_ = access(o_.reader.c_str(), X_OK) == 0 ? o_.reader : "";
    else
        path_ = reader_beside_exe();
}

int64_t DocReader::runs() const { std::lock_guard<std::mutex> l(mu_); return runs_; }
int64_t DocReader::hits() const { std::lock_guard<std::mutex> l(mu_); return hits_; }

int DocReader::read(const std::vector<uint8_t>& pdf, int64_t page_pixels, int64_t max_pages,
                    std::shared_ptr<const DocPages>* out, DocError* e, int64_t* n_pages,
                    std::string* why) {
    *e = DocError::None;
    const size_t h = std::hash<std::string_view>{}(
        std::string_view((const char*)pdf.data(), pdf.size()));
    {
        std::lock_guard<std::mutex> l(mu_);
        for (auto it = lru_.begin(); it != lru_.end(); ++it) {
            if (it->hash != h || it->page_pixels != page_pixels || it->pdf != pdf) continue;
            lru_.splice(lru_.begin(), lru_, it);
            ++hits_;
            if ((int64_t)it->pages->size() > max_pages) {
                *e = DocError::TooManyPages;
                *n_pages = (int64_t)it->pages->size();
                return RAD_E_INVAL;
            }
            *out = it->pages;
            return RAD_OK;
        }
        ++runs_;
    }
    auto pages = std::make_shared<DocPages>();
    const int rc = run(pdf, page_pixels, max_pages, pages.get(), e, n_pages, why);
    if (rc != RAD_OK) return rc;
    *out = pages;

    size_t bytes = pdf.size() + sizeof(Entry);
    for (const DocPage& p : *pages) bytes += p.text.size() + p.png.size() + sizeof(DocPage);
    if (o_.cache_bytes <= 0 || bytes > (size_t)o_.cache_bytes / 2) return RAD_OK;
    std::lock_guard<std::mutex> l(mu_);
    for (auto it = lru_.begin(); it != lru_.end(); ++it) {
        if (it->hash != h || it->page_pixels != page_pixels || it->pdf != pdf) continue;
        lru_.splice(lru_.begin(), lru_, it);
        return RAD_OK;
    }
    lru_.push_front(Entry{ h, page_pixels, pdf, pages, bytes });
    cached_ += bytes;
    while (cached_ > (size_t)o_.cache_bytes && !lru_.empty()) {
        cached_ -= lru_.back().bytes;
        lru_.pop_back();
    }
    return RAD_OK;
}

int DocReader::run(const std::vector<uint8_t>& pdf, int64_t page_pixels, int64_t max_pages,
                   DocPages* out, DocError* e, int64_t* n_pages, std::string* why) {
    if (path_.empty()) {
        *e = DocError::NoReader;
        *why = "this build has no PDF reader (rad-pdf; build with -DRAD_PDFIUM_DIR)";
        return RAD_E_UNSUPPORTED;
    }
    int pin[2], pout[2], perr[2];
    if (pipe2(pin, O_CLOEXEC) != 0) { *e = DocError::Internal; *why = "pipe failed"; return RAD_E_IO; }
    Fd in_r{ pin[0] }, in_w{ pin[1] };
    if (pipe2(pout, O_CLOEXEC) != 0) { *e = DocError::Internal; *why = "pipe failed"; return RAD_E_IO; }
    Fd out_r{ pout[0] }, out_w{ pout[1] };
    if (pipe2(perr, O_CLOEXEC) != 0) { *e = DocError::Internal; *why = "pipe failed"; return RAD_E_IO; }
    Fd err_r{ perr[0] }, err_w{ perr[1] };

    std::vector<std::string> args = { path_, "--max-pages", std::to_string(max_pages),
                                      "--max-mem-mib", std::to_string(o_.reader_mem_mib),
                                      "--max-cpu-s", std::to_string(std::max(1, o_.timeout_s)) };
    if (page_pixels > 0) {
        for (const std::string& s : { std::string("--page-pixels"), std::to_string(page_pixels),
                                      std::string("--step"), std::to_string(o_.step),
                                      std::string("--min-pixels"), std::to_string(o_.min_pixels),
                                      std::string("--max-pixels"), std::to_string(o_.max_pixels) })
            args.push_back(s);
    }
    if (o_.text_order == DocOptions::TextOrder::Layout) {
        args.push_back("--text-order");
        args.push_back("layout");
    }
    std::vector<char*> argv;
    for (std::string& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    /* No environment: the reader needs none, and the server's (an API key variable among it)
     * has no business in a process that parses strangers' files. */
    char* envp[] = { nullptr };

    /* Move child pipe endpoints above stdio (0..2) so adddup2 onto 0, 1, 2 cannot clobber a
     * later source FD when the parent had closed stdin/stdout/stderr. */
    auto above_stdio = [](Fd& f) -> bool {
        if (f.fd >= 3) return true;
        const int nfd = fcntl(f.fd, F_DUPFD_CLOEXEC, 3);
        if (nfd < 0) return false;
        f.reset();
        f.fd = nfd;
        return true;
    };
    if (!above_stdio(in_r) || !above_stdio(out_w) || !above_stdio(err_w)) {
        *e = DocError::Internal;
        *why = "fcntl(F_DUPFD_CLOEXEC) failed";
        return RAD_E_IO;
    }

    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, in_r.fd, 0);
    posix_spawn_file_actions_adddup2(&fa, out_w.fd, 1);
    posix_spawn_file_actions_adddup2(&fa, err_w.fd, 2);
    pid_t pid = -1;
    const int sp = posix_spawn(&pid, path_.c_str(), &fa, nullptr, argv.data(), envp);
    posix_spawn_file_actions_destroy(&fa);
    if (sp != 0) {
        *e = DocError::Internal;
        *why = "could not start " + path_ + ": " + std::strerror(sp);
        return RAD_E_IO;
    }
    in_r.reset();
    out_w.reset();
    err_w.reset();
    for (int fd : { in_w.fd, out_r.fd, err_r.fd }) fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK);

    /* A write to a reader that died raises SIGPIPE, which would end the server: held back on this
     * thread for the exchange and swallowed if it came. */
    sigset_t pipe_set, old_set;
    sigemptyset(&pipe_set);
    sigaddset(&pipe_set, SIGPIPE);
    pthread_sigmask(SIG_BLOCK, &pipe_set, &old_set);

    PageStream ps;
    ps.page_pixels = page_pixels;
    ps.max_pages = max_pages;
    ps.out = out;
    std::string err_text;
    size_t sent = 0;
    bool timed_out = false, fault = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(o_.timeout_s);
    uint8_t chunk[1 << 16];
    while (out_r.fd >= 0 || err_r.fd >= 0) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (left <= 0) { timed_out = true; break; }
        struct pollfd fds[3];
        int nf = 0, iw = -1, io = -1, ie = -1;
        if (in_w.fd >= 0) { iw = nf; fds[nf++] = { in_w.fd, POLLOUT, 0 }; }
        if (out_r.fd >= 0) { io = nf; fds[nf++] = { out_r.fd, POLLIN, 0 }; }
        if (err_r.fd >= 0) { ie = nf; fds[nf++] = { err_r.fd, POLLIN, 0 }; }
        const int pr = poll(fds, nf, (int)std::min<int64_t>(left, 1000));
        if (pr < 0 && errno != EINTR) { fault = true; ps.why = "poll failed"; break; }
        if (pr <= 0) continue;
        if (iw >= 0 && fds[iw].revents) {
            const ssize_t w = write(in_w.fd, pdf.data() + sent, pdf.size() - sent);
            if (w > 0) sent += (size_t)w;
            if ((w < 0 && errno != EAGAIN && errno != EINTR) || sent == pdf.size()) in_w.reset();
        }
        if (io >= 0 && fds[io].revents) {
            const ssize_t r = ::read(out_r.fd, chunk, sizeof chunk);
            if (r > 0) {
                ps.buf.insert(ps.buf.end(), chunk, chunk + r);
                if (!ps.take()) { fault = true; break; }
            } else if (r == 0 || (errno != EAGAIN && errno != EINTR)) {
                out_r.reset();
            }
        }
        if (ie >= 0 && fds[ie].revents) {
            const ssize_t r = ::read(err_r.fd, chunk, sizeof chunk);
            if (r > 0 && err_text.size() < 4096) err_text.append((const char*)chunk, (size_t)r);
            else if (r == 0 || (r < 0 && errno != EAGAIN && errno != EINTR)) err_r.reset();
        }
    }
    if (timed_out || fault) kill(pid, SIGKILL);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}

    const struct timespec zero = { 0, 0 };
    while (sigtimedwait(&pipe_set, nullptr, &zero) > 0) {}
    pthread_sigmask(SIG_SETMASK, &old_set, nullptr);

    while (!err_text.empty() && (err_text.back() == '\n' || err_text.back() == '\r'))
        err_text.pop_back();
    if (timed_out) {
        *e = DocError::Timeout;
        *why = "the PDF could not be read in " + std::to_string(o_.timeout_s) + " s";
        return RAD_E_INVAL;
    }
    if (fault) {
        *e = DocError::Internal;
        *why = "the PDF reader's output: " + ps.why;
        return RAD_E_IO;
    }
    if (WIFSIGNALED(st)) {
        const int sig = WTERMSIG(st);
        *e = sig == SIGXCPU ? DocError::Timeout : DocError::Crashed;
        *why = sig == SIGXCPU ? "the PDF took more than " + std::to_string(o_.timeout_s) +
                                    " s of CPU to read"
                              : "the PDF reader stopped on this file (signal " +
                                    std::to_string(sig) + ")";
        return RAD_E_INVAL;
    }
    const int code = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    switch (code) {
    case 0:
        if (!ps.head || out->size() != ps.n) {
            *e = DocError::Internal;
            *why = "the PDF reader ended after " + std::to_string(out->size()) + " pages of " +
                   std::to_string(ps.n);
            return RAD_E_IO;
        }
        return RAD_OK;
    case 2: *e = DocError::Password; *why = "the PDF is password-protected"; return RAD_E_INVAL;
    case 3:
        *e = DocError::Security;
        *why = "the PDF is encrypted with a scheme this server does not read";
        return RAD_E_INVAL;
    case 4:
        *e = DocError::Format;
        *why = "the file could not be read as a PDF: " +
               (err_text.rfind("format ", 0) == 0 ? err_text.substr(7) : err_text);
        return RAD_E_INVAL;
    case 5:
        *e = DocError::TooManyPages;
        *n_pages = std::atoll(err_text.rfind("pages ", 0) == 0 ? err_text.c_str() + 6 : "0");
        *why = err_text;
        return RAD_E_INVAL;
    case 6:
        *e = DocError::Page;
        *why = "the PDF's " + (err_text.rfind("page ", 0) == 0 ? err_text : "page: " + err_text);
        return RAD_E_INVAL;
    default:
        *e = code == 1 && err_text.find("no memory") != std::string::npos ? DocError::Crashed
                                                                          : DocError::Internal;
        *why = "the PDF reader failed (exit " + std::to_string(code) + "): " + err_text;
        return *e == DocError::Crashed ? RAD_E_INVAL : RAD_E_IO;
    }
}

bool is_document_part(const std::string& type) { return type == "file" || type == "input_file"; }

int expand_document(const json& part, const std::string& type, const std::string& field,
                    DocReader* r, bool pictures, int64_t* pages_left, int* n_docs, json* parts,
                    std::vector<std::pair<MediaKind, std::vector<uint8_t>>>* media,
                    ApiError* err) {
    if (!r || !r->options().enabled) {
        *err = err_unsupported(field + ".type", "a content part of type \"" + type +
                                                    "\" is not served; this server reads files "
                                                    "only with --documents");
        return RAD_E_UNSUPPORTED;
    }
    const DocOptions& o = r->options();
    /* OpenAI's chat part nests its fields under "file"; the Responses part has them at its top. */
    const bool nested = type == "file";
    const std::string at = nested ? field + ".file" : field;
    const json* f = &part;
    if (nested) {
        auto it = part.find("file");
        if (it == part.end() || !it->is_object()) {
            *err = err_bad(at, "expected {\"file_data\": ..., \"filename\": ...}");
            return RAD_E_INVAL;
        }
        f = &*it;
    }
    std::string name, data, inline_text, detail;
    if (!member_str(*f, "filename", (at + ".filename").c_str(), &name, err) ||
        !member_str(*f, "file_data", (at + ".file_data").c_str(), &data, err) ||
        !member_str(*f, "text", (at + ".text").c_str(), &inline_text, err) ||
        !member_str(part, "detail", (field + ".detail").c_str(), &detail, err))
        return RAD_E_INVAL;
    if (f->contains("file_id") && !f->at("file_id").is_null()) {
        *err = err_unsupported(at + ".file_id", "this server has no Files API; send the file inline "
                                                "as file_data");
        return RAD_E_UNSUPPORTED;
    }
    if (f->contains("file_url") && !f->at("file_url").is_null()) {
        *err = err_unsupported(at + ".file_url", "the server does not fetch URLs on a request's "
                                                 "behalf; send the file inline as file_data");
        return RAD_E_UNSUPPORTED;
    }
    ++*n_docs;
    if (name.empty()) name = "document " + std::to_string(*n_docs);
    name = without_marker(name);

    /* An inline text document (Anthropic's text source) needs no decoding. */
    if (f->contains("text") && !f->at("text").is_null()) {
        if ((int64_t)inline_text.size() > o.max_bytes) {
            *err = err_bad(at + ".text", "the file is over " + std::to_string(o.max_bytes >> 20) +
                                             " MiB, the most this server reads (--document-max-mib)");
            return RAD_E_INVAL;
        }
        parts->push_back(text_part("--- " + name + " ---\n" + without_marker(inline_text)));
        return RAD_OK;
    }
    if (data.empty()) {
        *err = err_bad(at + ".file_data", "required: the file as base64 or a base64 data: URL");
        return RAD_E_INVAL;
    }
    size_t b64_len = data.size();
    if (data.rfind("data:", 0) == 0) {
        const size_t comma = data.find(',');
        if (comma != std::string::npos) b64_len = data.size() - comma - 1;
    }
    /* Rough upper-bound pre-check allowing ~6% whitespace/line-wrapping slack before exact check. */
    if ((int64_t)b64_len > (o.max_bytes / 3 + 4) * 4 + (o.max_bytes >> 4) + 64) {
        *err = err_bad(at + ".file_data", "the file is over " + std::to_string(o.max_bytes >> 20) +
                                              " MiB, the most this server reads (--document-max-mib)");
        return RAD_E_INVAL;
    }
    std::vector<uint8_t> bytes;
    RAD_TRY(decode_base64_or_data_url(data, at + ".file_data", &bytes, err, false));
    if ((int64_t)bytes.size() > o.max_bytes) {
        *err = err_bad(at + ".file_data", "the file is over " + std::to_string(o.max_bytes >> 20) +
                                              " MiB, the most this server reads (--document-max-mib)");
        return RAD_E_INVAL;
    }
    const std::string mime = data_url_type(data);
    const bool explicit_text = text_type(mime, name) && ascii_lower(mime) != "application/pdf";

    if (explicit_text || !looks_like_pdf(bytes)) {
        if ((explicit_text || mime.empty()) && valid_utf8_text(bytes)) {
            parts->push_back(text_part("--- " + name + " ---\n" +
                                       without_marker(std::string(bytes.begin(), bytes.end()))));
            return RAD_OK;
        }
        const size_t dot = name.rfind('.');
        const std::string what = !mime.empty() ? mime
                                 : dot != std::string::npos ? "." + name.substr(dot + 1)
                                                            : std::string("unknown");
        *err = err_unsupported(at + ".file_data", "a file of type \"" + what + "\" is not served; "
                                                  "send a PDF or a text file");
        return RAD_E_UNSUPPORTED;
    }
    if (*pages_left <= 0) {
        *err = err_bad(at + ".file_data",
                       "the request's earlier files already took all " +
                           std::to_string(o.max_pages) +
                           " pages this server reads a request (--document-max-pages)");
        return RAD_E_INVAL;
    }

    int64_t tokens = o.page_tokens;
    if (detail == "low") tokens = std::min<int64_t>(512, o.page_tokens);
    else if (detail == "high") tokens = 2 * (int64_t)o.page_tokens;
    else if (!detail.empty() && detail != "auto") {
        *err = err_bad(field + ".detail", "must be \"low\", \"high\" or \"auto\"");
        return RAD_E_INVAL;
    }
    const bool show = pictures && o.layers != DocOptions::Layers::Text;
    const bool words = o.layers != DocOptions::Layers::Image || !show;
    const int64_t page_pixels = show ? tokens * o.token_pixels : 0;

    std::shared_ptr<const DocPages> pages;
    DocError de = DocError::None;
    int64_t n_in_doc = 0;
    std::string why;
    const int rc = r->read(bytes, page_pixels, *pages_left, &pages, &de, &n_in_doc, &why);
    if (rc != RAD_OK) {
        switch (de) {
        case DocError::NoReader: *err = err_not_implemented(why); break;
        case DocError::TooManyPages: {
            std::string m = "the PDF has " + std::to_string(n_in_doc) + " pages; this server reads " +
                            std::to_string(o.max_pages) + " a request (--document-max-pages)";
            if (*pages_left < o.max_pages)
                m += ", and the request's earlier files took " +
                     std::to_string(o.max_pages - *pages_left);
            *err = err_bad(at + ".file_data", m);
            break;
        }
        case DocError::Internal: *err = err_internal(why); break;
        default: *err = err_bad(at + ".file_data", why); break;
        }
        return rc;
    }
    *pages_left -= (int64_t)pages->size();

    const std::string of = " of " + std::to_string(pages->size()) + " ---\n";
    for (size_t i = 0; i < pages->size(); ++i) {
        const DocPage& pg = (*pages)[i];
        const std::string head = "--- " + name + ", page " + std::to_string(i + 1) + of;
        std::string body = without_marker(pg.text);
        if (body.empty())
            body = show ? "(no text on this page)"
                        : "(no text on this page, and no picture of it was sent)";
        if (show && !pg.png.empty()) {
            parts->push_back(text_part(head));
            parts->push_back(json{ { "type", "media_marker" }, { "text", RAD_MEDIA_MARKER } });
            media->emplace_back(MediaKind::Image, pg.png);
            if (words) parts->push_back(text_part(body));
        } else {
            parts->push_back(text_part(head + body));
        }
    }
    return RAD_OK;
}

}  // namespace server
}  // namespace rad

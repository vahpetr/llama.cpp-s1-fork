/* ws_pump.h -- shared WebSocket session pump (admission guard, worker join guard, and bounded
 * inbox reader loop) shared by realtime.cpp and speech_stream.cpp. */
#pragma once

#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

namespace rad {
namespace server {

inline constexpr size_t kWsMaxQueuedMessages = 4096;
inline constexpr size_t kWsMaxQueuedBytes    = 16u << 20;

/* Run a WebSocket session's worker thread and pump incoming frames into `s.inbox` until EOF,
 * overflow, or disconnect. Caller must have already called `srv.admit(1, peer)` and succeeded. */
template <class SessionT, class WsConnT, class ReleaseFn, class RunFn>
void ws_pump_session(SessionT& s, WsConnT& ws, ReleaseFn&& release_fn, RunFn&& run_fn) {
    struct Place {
        ReleaseFn& fn;
        ~Place() { fn(); }
    } place{ release_fn };

    std::thread worker;
    try {
        worker = std::thread([&] { run_fn(s, ws); });
    } catch (const std::system_error&) {
        ws.close(1013, "worker thread unavailable");
        return;
    }
    /* The session's thread ends once the peer is gone, however this one leaves. */
    struct Join {
        SessionT& s;
        std::thread& t;
        ~Join() {
            {
                std::lock_guard<std::mutex> lk(s.m);
                s.peer_gone = true;
            }
            s.cv.notify_one();
            if (t.joinable()) t.join();
        }
    } join{ s, worker };

    for (;;) {
        std::string msg;
        bool binary = false;
        if (!ws.read(&msg, &binary)) break;
        std::lock_guard<std::mutex> lk(s.m);
        if (s.inbox.size() >= kWsMaxQueuedMessages ||
            s.inbox_bytes + msg.size() > kWsMaxQueuedBytes) {
            s.overflow = true;
            s.cv.notify_one();
            break;
        }
        s.inbox_bytes += msg.size();
        s.inbox.emplace_back(std::move(msg), binary);
        s.cv.notify_one();
    }
}

}  /* namespace server */
}  /* namespace rad */

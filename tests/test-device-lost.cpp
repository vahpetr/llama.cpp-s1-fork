// [TAG_DEVICE_LOST] Only this test executable installs a synthetic backend.
// The optional network test runs the actual standalone entry point on CPU.
#include "server-queue.h"
#include "ggml-backend-impl.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/wait.h>
#include <unistd.h>
#undef NDEBUG
#include <cassert>

#if __has_include(<vulkan/vulkan_core.h>)
#include "ggml-vulkan/device-lost.hpp"
#endif

int llama_server_standalone(int argc, char ** argv);

static void fault(ggml_backend_device_lost_callback_t handler) {
#if __has_include(<vulkan/vulkan_core.h>)
    ggml_vk_device_loss loss;
    loss.callback.store(handler);
    loss.check(VK_ERROR_OUT_OF_DEVICE_MEMORY);
    loss.check(VK_ERROR_OUT_OF_HOST_MEMORY);
    loss.check(VK_TIMEOUT);
    loss.check(VK_SUCCESS);
    assert(!loss.terminal.load());
    loss.check(VK_ERROR_DEVICE_LOST);
    assert(!handler && !loss.terminal.load());
#else
    if (handler) { handler(); }
#endif
}

static void install(ggml_backend_device_lost_callback_t handler) {
    std::thread([handler] {
        if (std::getchar() == 'X') {
            std::thread([handler] { fault(handler); }).detach();
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            fault(handler);
        }
    }).detach();
}

static ggml_backend_reg fake = {GGML_BACKEND_API_VERSION, {
    [](ggml_backend_reg_t) { return "test-loss"; },
    [](ggml_backend_reg_t) -> size_t { return 0; },
    [](ggml_backend_reg_t, size_t) -> ggml_backend_dev_t { return nullptr; },
    [](ggml_backend_reg_t, const char * name) -> void * {
        return std::strcmp(name, "ggml_backend_set_device_lost_callback") == 0
            ? reinterpret_cast<void *>(&install) : nullptr;
    },
}, nullptr};

int main(int argc, char ** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--test-server") == 0) {
        // Registering the test backend first suppresses lazy CPU discovery.
        ggml_backend_load_all();
        ggml_backend_register(&fake);
        return llama_server_standalone(argc - 1, argv + 1);
    }

    fault(nullptr); // library consumer with no process policy
    assert(!server_device_lost());
    int channel[2];
    assert(pipe(channel) == 0);
    const pid_t child = fork();
    assert(child >= 0);
    if (child == 0) {
        close(channel[0]);
        std::atexit([] { std::_Exit(99); });
        server_queue tasks;
        server_response results;
        server_response_reader reader(tasks, results, 60);
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.id = 42;
        reader.post_task(std::move(task));
        std::thread([] {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            fault(server_report_device_lost);
        }).detach();
        const auto err = reader.next([] { return false; });
        assert(err && err->is_error() && err->id == 42 && !reader.has_next());
        const auto body = err->to_json();
        assert(body.at("code") == 503 && body.at("type") == "unavailable_error");
        assert(body.at("reason") == "device_lost" && body.at("retryable") == false);
        assert(server_device_lost());
        auto stale = std::make_unique<server_task_result_cmpl_final>();
        stale->id = 43;
        results.add_waiting_task_id(43);
        results.send(std::move(stale));
        assert(results.recv_with_timeout({43}, 60)->is_error());
        assert(write(channel[1], "Y", 1) == 1);
        fault(server_report_device_lost); // repeated notification cannot re-enter teardown
        std::_Exit(98);
    }
    close(channel[1]);
    int status;
    assert(waitpid(child, &status, 0) == child);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 70);
    char ch;
    assert(read(channel[0], &ch, 1) == 1 && ch == 'Y');
    close(channel[0]);
    return 0;
}

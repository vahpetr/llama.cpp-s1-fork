/* machine_key.cpp -- the machine half of the tuning cache key. Separate from tunecache.cpp, which
 * is pure file I/O and must link without a device layer. A cache from another machine gives wrong
 * answers, so the key names everything that changes the answer and nothing else.
 */
#include "tunecache.h"

#include <cstring>

namespace rad {

std::string rad_machine_key_for(int device, int n_devices) {
    const int total = rad_dev_count();
    if (total <= 0) return rad_machine_key_of(0, nullptr);
    if (device < 0 || device >= total) device = 0;
    RadDeviceProps p{};
    if (rad_dev_props(device, &p) < 0) return rad_machine_key_of(total, nullptr);
    int n = n_devices;
    if (n <= 0) {
        n = 0;
        for (int i = 0; i < total; ++i) {
            RadDeviceProps q{};
            if (rad_dev_props(i, &q) >= 0 &&
                std::strcmp(p.arch, q.arch) == 0 &&
                std::strcmp(p.name, q.name) == 0)
                ++n;
        }
        if (n <= 0) n = 1;
    }
    return rad_machine_key_of(n, &p);
}

std::string rad_machine_key() {
    return rad_machine_key_for(0, 0);
}

std::string rad_machine_key_of(int n, const RadDeviceProps* dev) {
    /* No device to name at all. */
    if (n <= 0 || !dev) {
#if defined(__x86_64__)
        return "host-x86_64";
#elif defined(__aarch64__)
        return "host-aarch64";
#else
        return "host-unknown";
#endif
    }

    /* Device count, because a collective's variant depends on the peer count; card name, because
     * boards of one arch differ in clocks and memory width. The host backend's device name is the
     * CPU model, which host kernels' tuning depends on (an AVX2 part's answer is not an AVX-512
     * part's), so its key is `host-x<N>-<cpu model>`. */
    const RadDeviceProps& p = *dev;
    std::string name = p.name;
    for (char& c : name)
        if (!((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')))
            c = '_';
    while (name.size() > 1 && name.back() == '_') name.pop_back();
    if (name.empty()) name = "unknown";

    const char* arch = p.arch[0] ? p.arch : "host";
    return fmt("%s-x%d-%s", arch, n, name.c_str());
}

}  /* namespace rad */

#pragma once
#include "transport_scope.h"
#include "mm/processor.h"
#include <array>
#include <memory>
namespace rad::ds41vision {
using Scope = std::array<unsigned char, 32>;

// Preserve the shared ownership of the original item. This metadata travels
// only with requests from the HTTP handler. It never changes the plugin ABI.
struct Tag {
    std::shared_ptr<mm::Item> owner;
    Scope scope;
    void operator()(mm::Item*) noexcept { owner.reset(); }
};
inline void attach(std::shared_ptr<mm::Item>& image, const Scope& token) {
    if (image && image->kind == mm::Kind::Image && !std::get_deleter<Tag>(image))
        image = std::shared_ptr<mm::Item>(image.get(), Tag{image, token});
}
}

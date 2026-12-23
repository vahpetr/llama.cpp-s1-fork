#include "testing.h"

#include "mtmd-image.h"
#include "mtmd-internal.h"
#include "mtmd-helper.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// this test file contains:
// 1. test cases for mtmd helpers
// 2. test cases for internal mtmd components
// internal headers can be included here

struct test_registry {
    using fn_t = void (*)(testing &);

    struct entry {
        std::string name;
        fn_t fn;
    };

    static std::vector<entry> & all() {
        static std::vector<entry> entries;
        return entries;
    }

    test_registry(const char * name, fn_t fn) {
        all().push_back({ name, fn });
    }
};

#define MAKE_TEST(name)                                               \
    static void name(testing & t);                                    \
    static const test_registry test_registry_ ## name(#name, &name);  \
    static void name(testing & t)


//
// mtmd_image
//

MAKE_TEST(test_image_preprocessor_lfm2) {
    clip_hparams hparams;
    hparams.patch_size = 16;
    hparams.n_merge = 2;
    hparams.set_limit_image_tokens(64, 256);

    // { image size, expected tiling }
    const std::vector<std::pair<clip_image_size, bool>> cases = {
        { {  704, 704 }, false },
        // 720 / (patch_size * n_merge) is exactly 22.5, so this only matches HF
        // if round_by_factor rounds half to even (22) instead of away from zero (23)
        { {  720, 720 }, false },
        { {  736, 736 }, true  },
        { { 1024, 977 }, true  },
        { { 1056, 384 }, false },
    };

    for (const auto & [size, expected] : cases) {
        const bool actual = mtmd_image_preprocessor_lfm2::should_tile(hparams, size);

        t.assert_equal(
            "tiling for " + std::to_string(size.width) + "x" + std::to_string(size.height),
            std::string(expected ? "tiled" : "single"),
            std::string(actual   ? "tiled" : "single"));
    }
}

//
// mtmd temporal merge
//

MAKE_TEST(test_video_frame_indices_muse_glimmer) {
    // source frames, fps, sample count, sample position and index from torch.linspace(...).long()
    const std::vector<std::tuple<int32_t, float, int32_t, int32_t, int32_t>> cases = {
        {     1, 30.0f,   1,   0,     0 },
        {   360, 60.0f,  12,   2,    65 },
        {   456, 24.0f,  38,  18,   221 },
        {  2000, 25.0f, 160,  80,  1005 },
        {   706, 24.0f,  58,  19,   234 },
        {   344, 30.0f,  22,  15,   245 },
        { 25339, 30.0f, 600, 396, 16750 },
    };
    for (const auto & [n_frames, fps, n, pos, expected] : cases) {
        const auto indices = mtmd_helper::muse_frame_indices(n_frames, fps);
        const std::string name = std::to_string(n_frames) + " frames";
        if (t.assert_equal(name + " sample count", (size_t) n, indices.size())) {
            t.assert_equal(name + " first", 0, indices.front());
            t.assert_equal(name + " last", n_frames - 1, indices.back());
            t.assert_equal(name + " sample " + std::to_string(pos), expected, indices[pos]);
        }
    }
}

MAKE_TEST(test_invalid_input_parts) {
    // Invalid descriptors must be rejected before accessing the context or decoding any media.
    mtmd_input_text null_text = {nullptr, 0, false, false};
    mtmd_input_text text = {"hello", 5, false, false};
    mtmd::bitmap_ptr image(mtmd_bitmap_init(1, 1, nullptr));
    const mtmd_input_part invalid[] = {{nullptr, nullptr}, {&null_text, nullptr}, {&text, image.get()}};
    for (const auto & p : invalid) {
        const mtmd_input_part * parts[] = {&p};
        t.assert_equal("invalid input", 1, mtmd_tokenize_from_parts(nullptr, nullptr, parts, 1, true));
    }
    const mtmd_input_part * null_part = nullptr;
    t.assert_equal("null part", 1, mtmd_tokenize_from_parts(nullptr, nullptr, &null_part, 1, true));
}

MAKE_TEST(test_temporal_merge_grouping) {
    std::vector<mtmd::bitmap_ptr> pool; // keeps the bitmaps alive until the end of the test

    // spec chars:
    //   v = video frame, w = video frame of another size, a = audio, i = plain image, t = text
    auto make_parts = [&pool](const std::string & spec) {
        std::vector<mtmd_tokenizer_part> parts;
        for (char c : spec) {
            if (c == 't') {
                parts.push_back({ "hello", nullptr });
                continue;
            }
            mtmd_bitmap * bm = nullptr;
            switch (c) {
                case 'v': bm = mtmd_bitmap_init(100, 100, nullptr);   break;
                case 'w': bm = mtmd_bitmap_init(200, 200, nullptr);   break;
                case 'a': bm = mtmd_bitmap_init_from_audio(100, nullptr); break;
                case 'i': bm = mtmd_bitmap_init(100, 100, nullptr);   break;
                default: throw std::runtime_error(std::string("unknown spec char: ") + c);
            }
            mtmd_bitmap_set_mergeable(bm, c != 'i');
            pool.emplace_back(bm);
            parts.push_back({ "", bm });
        }
        return parts;
    };

    // { parts, n_merge, expected size of each group }
    const std::vector<std::tuple<std::string, int, std::string>> cases = {
        { "vv",   2, "2"    },
        { "vvv",  2, "21"   },
        { "vvvv", 2, "22"   },
        { "vvi",  2, "21"   },
        { "tvvt", 2, "2"    },
        { "vtv",  2, "11"   }, // text in between breaks the merge
        { "vw",   2, "11"   }, // different sizes cannot be merged
        { "aa",   2, "11"   }, // audio is never merged
        { "ii",   2, "11"   }, // two unrelated images must stay separated
        { "iv",   2, "11"   },
        { "vi",   2, "11"   },
        { "vv",   1, "11"   }, // model without temporal merge
    };

    for (const auto & [spec, n_merge, expected] : cases) {
        auto parts  = make_parts(spec);
        auto groups = mtmd_group_mergeable_bitmaps(parts, n_merge);

        std::string actual;
        for (const auto & group : groups) {
            actual += std::to_string(group.size());
        }

        const std::string name = "\"" + spec + "\" with n_merge=" + std::to_string(n_merge);
        t.assert_equal("groups for " + name, expected, actual);

        size_t n_bitmap_parts = 0;
        for (const auto & p : parts) {
            n_bitmap_parts += p.bitmap != nullptr ? 1 : 0;
        }
        t.assert_equal("remaining bitmap parts for " + name, groups.size(), n_bitmap_parts);
    }
}

//
// main
//

int main(int argc, char ** argv) {
    testing t(std::cout);
    t.verbose = true;

    // usage: test-mtmd-impl [filter_regex]
    for (int i = 1; i < argc; i++) {
        t.set_filter(argv[i]);
    }

    for (const auto & e : test_registry::all()) {
        t.test(e.name, e.fn);
    }

    return t.summary();
}

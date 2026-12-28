#include "llama-dsv41-cpu.h"
#include <cstdio>
#include <limits>

using namespace dsv41_cpu;
int main() {
    float x[640] = {};
    uint8_t tmp[356] = {};
    if (encode(x, 32, tmp) || decode(tmp, 128, x) || decode(tmp, 512, x)) return 1;
    for (float v : {NAN, INFINITY, -INFINITY, std::numeric_limits<float>::max()}) {
        x[0] = v;
        if (encode(x, 0, tmp) || encode(x, 512, tmp)) return 2;
    }
    x[0] = 0;
    for (int w : {0, 64, 512}) {
        if (!encode(x, w, tmp)) return 3;
        tmp[0] = w ? 127 : 255;
        if (decode(tmp, w, x)) return 4;
        tmp[0] = 0;
        if (decode(tmp, w, x)) return 5;
    }
    int w;
    while (fread(&w, 4, 1, stdin)) {
        if (w != 0 && w != 64 && w != 512) return 6;
        size_t n = 128+w;
        if (fread(x, 4, n, stdin) != n || !encode(x, w, tmp) || !decode(tmp, w, x)) return 7;
        if (fwrite(tmp, 1, bytes(w), stdout) != bytes(w) || fwrite(x, 4, n, stdout) != n) return 8;
    }
    return ferror(stdin) ? 9 : 0;
}

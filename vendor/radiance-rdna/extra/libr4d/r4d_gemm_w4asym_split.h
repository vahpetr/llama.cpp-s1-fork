/* r4d_gemm_w4asym_split.h -- the block shape of the asymmetric 4-bit skinny GEMM at two row tiles.
 *
 * At 17 to 32 rows a block of one N tile covers both row tiles (mb 2, npw 1), so the weight is read
 * once. In that form the compiled K loop does not keep its loads ahead of the WMMAs that hide them: it
 * waits for memory many times per 128 of K, where the loop of one row tile waits once. Two other
 * shapes of the same kernel avoid that:
 *
 *   narrow  mb 1, npw 1: the loop of up to 16 rows, in two rows of blocks. Reads the weight twice.
 *   wide    mb 2, npw 4: four N tiles share the waits. A quarter as many blocks, so it needs enough
 *           N tiles to fill the card, and LDS for four N tiles at the shape's k split.
 *
 * Neither moves the k split, and only the k split changes the order of a sum, so every output byte
 * is that of the mb 2, npw 1 form. Host-only: no kernel reads this file. The numbers are from an
 * R9700 (64 compute units), 18 shapes at 17, 20, 24, 28 and 32 rows. */
#ifndef R4D_GEMM_W4ASYM_SPLIT_H
#define R4D_GEMM_W4ASYM_SPLIT_H

struct R4dW4AsymSplit { int mb, npw; };

/* A weight this small is read a second time for less than the waits cost, at any row count. */
constexpr long long kR4dW4AsymNarrowBytes = 1536 * 1024;
/* Where the wide form does not fit LDS, reading the weight twice pays from this many rows on. */
constexpr long long kR4dW4AsymNarrowRows = 28;
/* Blocks of four N tiles the wide form needs. The bf16 form tests its operand's type at every load
 * and waits longest: one block a compute unit is enough. The f16 form gains less, and least at a
 * few rows past 16, where the second row tile repeats its last row and its loads hit. */
constexpr long long kR4dW4AsymWideBf16 = 64, kR4dW4AsymWideF16 = 80, kR4dW4AsymWideF16Few = 128;
constexpr long long kR4dW4AsymFewRows = 24;

/* The block of `rows` (17 to 32) over `n_tiles` 16-row N tiles and `K` columns at the k split `sk`, one
 * wave column a block. { 2, 1 } is the block of both row tiles and one N tile. */
static inline R4dW4AsymSplit r4d_w4asym_split(long long rows, long long n_tiles, long long K, int sk, bool bf16) {
    if (n_tiles * 16 * K / 2 <= kR4dW4AsymNarrowBytes) return { 1, 1 };
    /* four N tiles x 256 partial sums x 4 bytes a k split, in 64 KiB */
    if (4 * sk * 256 * 4 > 64 * 1024) return { rows >= kR4dW4AsymNarrowRows ? 1 : 2, 1 };
    const long long need = bf16 ? kR4dW4AsymWideBf16
                         : rows >= kR4dW4AsymFewRows ? kR4dW4AsymWideF16 : kR4dW4AsymWideF16Few;
    return { 2, (n_tiles + 3) / 4 >= need ? 4 : 1 };
}

#endif  // R4D_GEMM_W4ASYM_SPLIT_H

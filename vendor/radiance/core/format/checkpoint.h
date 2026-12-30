/* checkpoint.h -- a safetensors or GGUF checkpoint as a source of logical weights.
 *
 * Read by rad-convert (to write a container) and by the loader (to serve a checkpoint with
 * trivial encodings directly, spec §4.3). Both need:
 *
 *   - the tensors, as one row-major namespace across shards and drafters;
 *   - the metadata, from config.json and its siblings or the GGUF header;
 *   - the logical weight for a declared name: the tensors the plugin's name map resolves it to
 *     (concatenations, alternatives, expert slices), with their encoding when trivial, and its rows
 *     on demand.
 *
 * Trivial (spec §4.3): plain f32, f16 and bf16 (GGUF's too); FP8 with a block or per-row scale
 * plane (`X.weight_scale_inv`, or `X.weight_scale`); and MXFP4 as AMD Quark ships it (`X.weight`
 * U8 codes, `X.weight_scale` U8 exponents), byte for byte `fp4_e2m1*e8m0[1x32]`. Anything else
 * needs a recipe ahead of time, or for a published release in a form listed under
 * Checkpoint::Import an import: the shipped codes and scales re-laid, or decoded for a recipe, at
 * convert time.
 *
 * An imported quantisation's descriptor (`auto-round`, `gptq`, `quark`, `compressed-tensors`,
 * `paroquant`, `modelopt`) names the tool, not a served form, so no plugin claims it;
 * Checkpoint::imports() describes how the plugin is chosen.
 */
#pragma once
#include "../rad_internal.h"
#include "../rad_core.h"
#include "safetensors.h"
#include "onnx_file.h"
#include "torch_zip.h"
#include "../text/gguf.h"

#include <deque>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rad {

class Program;

/* ================================================================== tensors */
/* Shapes are row-major, shape[0] slowest. GGUF stores ne[] fastest-first, so Checkpoint::open
 * reverses it, once; getting it wrong transposes every matrix. */
struct LoraPatch {
    const StTensor* a = nullptr;     /* [r, K] */
    const StTensor* b = nullptr;     /* [N_total, r] */
    int64_t         b_row_off = 0;   /* starting row in b (from --lora-map / slice / rows) */
    int64_t         K = 0;           /* A.shape[1] */
    float           scale = 1.0f;    /* strength * (alpha / r, or 1 without alpha) */
    /* A PEFT adapter on a stacked expert parameter (`target_parameters`, the [E, N, K] tensor of
     * a fused MoE layer): A is [E r, K] with expert e's rank-j row at e r + j, B is [N, E r] with
     * its column at j E + e, and expert e's delta is the sum over j of B[:, j E + e] A[e r + j, :].
     * n_expert > 0 marks it: `r` the rank an expert, `expert` the expert a slice holds (set by
     * Checkpoint::slice), and `expert_rows` N while the patch is on the whole stacked tensor (row
     * g of it is expert g / N's row g % N), 0 on a slice. */
    int64_t         n_expert = 0;
    int64_t         r = 0;
    int64_t         expert = 0;
    int64_t         expert_rows = 0;
};

struct SrcTensor {
    std::string          name;
    uint32_t             ggml = 0;
    uint32_t             rad_dtype = RAD_DT_INVALID;   /* INVALID: a GGUF block type */
    std::vector<int64_t> shape;                        /* row-major */
    const void*          data = nullptr;
    int64_t              bytes = 0;
    /* Owned payload for a derived tensor: a checkpoint's layout rebuilt at load time (the Ling
     * GGUF's head-last k_b/v_b fused into the plugin's interleaved kv_b, its expert-last stacks
     * regrouped per expert). When non-empty `data` points here and `rad_dtype` is RAD_F32. */
    std::vector<float>   owned;
    /* The int64 form of an owned tensor: metadata arrays the GGUF carries without a tensor (the
     * PLE hash constants). `data` points here and `rad_dtype` is RAD_I64 when non-empty. */
    std::vector<int64_t> owned_i64;
    /* A source tensor's own bytes rearranged at load time, its type unchanged (the qwen4exp
     * GGUF's value heads regrouped, whole blocks moved). `data` points here when non-empty. */
    std::vector<uint8_t> owned_raw;
    /* GPTQ-packed (auto_gptq's layout, shared by AutoRound's `auto_round:auto_gptq` export):
     * `data` is the qweight's int32 words [K * bits / 32, N], each packing 32 / bits codes along K
     * from the low bits up, unsigned with zero point 2^(bits-1). The tensor described is the
     * logical [N, K] code matrix, `rad_dtype` RAD_I4 or RAD_I8; `gptq_group` is the K columns one
     * scale row covers. 0 for other tensors. */
    int32_t              gptq_bits = 0;
    int64_t              gptq_group = 0;
    /* CT-INT4 (compressed-tensors' pack-quantized int4): `data` is X.weight_packed's int32 words
     * [N, K / 8], eight codes per word along K from the low bits up, each the signed code plus 8.
     * The tensor described is the logical [N, K] code matrix, `rad_dtype` RAD_I4 (symmetric) or
     * RAD_U4 (asymmetric, the stored nibbles); `ct_group` is the K columns one scale of
     * X.weight_scale [N, K / group] covers. 0 for other tensors. */
    int64_t              ct_group = 0;
    /* An asymmetric CT-INT4 weight's X.weight_zero_point: int32 [ceil(N / 8), G], eight zero
     * points per word along N from the low bits up, each the signed zero point plus 8
     * (compressed-tensors packs it along dim 0). Null for a symmetric weight. */
    const SrcTensor*     ct_zero = nullptr;
    /* ParoQuant's int5-bitplane (Import::ParoI5): `data` is the AWQ-packed low nibbles qweight
     * [K, N/8] and the tensor described is the logical [N, K] u5 code matrix; `aux` are the fifth-bit
     * plane qweight_hi [K, N/32], and the zero points qzeros [G, N/8] and qzeros_hi [G, N/32].
     * z-lab's int4 (Import::ParoI4) is the same without the fifth-bit planes (aux[0], aux[2] null). */
    int                  pbits = 0;            /* 5 for int5-bitplane, 4 for z-lab's plain AWQ-packed int4; 0 otherwise */
    const SrcTensor*     aux[3] = { nullptr, nullptr, nullptr };
    /* ComfyUI ConvRot (comfy_quant int8_tensorwise with convrot=true): power-of-4 group size of
     * the orthogonal regular Hadamard rotation applied along K (e.g. 64, 256). 0 when unrotated. */
    int32_t              convrot_group = 0;
    std::vector<LoraPatch> loras;    /* deferred PEFT/ComfyUI LoRA patches applied on read */

    int64_t numel() const {
        if (shape.empty()) return data != nullptr ? 1 : 0;
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

/* ================================================================== metadata */
/* The model's metadata as RadModelMeta, with the strings it points at owned here. */
struct MetaOwn {
    std::string arch, name, quant;
    std::vector<std::string> keys, vals;
    std::vector<const char*> kp, vp;
    RadModelMeta m{};

    void kv(const std::string& k, const std::string& v) { keys.push_back(k); vals.push_back(v); }
    /* Set a key that must win over an existing one: lookups take the first row with a key, so
     * kv() would leave the old value in effect. */
    void set(const std::string& k, const std::string& v);
    bool has(const std::string& k) const;
    const char* get(const std::string& k) const;     /* null when absent */
    /* Republish RadModelMeta's pointers. kv()/set() may move the strings, so call this after the
     * last of them and before reading `m`. */
    void finish();
};

/* Qwen3 embeddings pool over the token appended by the Hugging Face post-processor. */
inline bool uses_qwen3_embedding_tokenizer(const RadModelMeta& meta) {
    return meta.arch_id && std::string_view(meta.arch_id) == "qwen3" &&
           std::string_view(rad_meta_gets(&meta, "retrieval.type", "")) == "embedding";
}

/* A ModernBERT tokenizer names [CLS] and [SEP] and no BOS or EOS: the ids its inputs begin and end
 * on are its post-processor template's alone, which is where transformers reads them. */
inline bool uses_modernbert_tokenizer(const RadModelMeta& meta) {
    return meta.arch_id && std::string_view(meta.arch_id) == "modernbert";
}

int meta_from_config_json(const std::string& dir, MetaOwn* out);
/* Mistral's native params.json (no config.json): its keys flattened as config.json's are, the typed
 * fields from Mistral's names, the arch recognised from the family's blocks ("mistrallarge5"), else
 * "mistral". RAD_E_NOTFOUND, silently, when `dir` has no params.json. */
int meta_from_params_json(const std::string& dir, MetaOwn* out);
/* quantization_config's quant_method and fmt as the plugin descriptor ("fp8_e4m3"), "" without. */
std::string quant_descriptor(const MetaOwn& m);
int meta_merge_config_json(const std::string& dir, const std::string& prefix, MetaOwn* out);
/* `parts`: a GGUF split's other parts, searched too for the tensors some keys are read from. */
int meta_from_gguf(GgufFile& g, MetaOwn* out, const std::vector<const GgufFile*>& parts = {});

/* ================================================================== the checkpoint */
class Checkpoint {
public:
    Checkpoint() = default;
    Checkpoint(const Checkpoint&) = delete;
    Checkpoint& operator=(const Checkpoint&) = delete;

    /* A .gguf, a .safetensors, a model.safetensors.index.json, or the directory holding one,
     * plus the metadata beside it. Of a GGUF split, the first part: the others are read beside
     * it (open_gguf_parts). */
    int open(const std::string& path);
    /* Merge a second checkpoint under `prefix`: a drafter shipped as its own repository (DFlash2)
     * borrows the target's embedding and head, so it goes into the target's container with its
     * tensors and config.json keys under `draft.`. The target is a safetensors checkpoint or a
     * GGUF; the drafter is safetensors either way. */
    int add_draft(const std::string& dir, const std::string& prefix);
    /* Merge one more safetensors or torch.save file (.pt, .pth), its tensor names kept: a release
     * that ships its networks as separate single files (ComfyUI's split_files: a diffusion model,
     * a text encoder and a VAE). A name already present is refused. */
    int add_file(const std::string& path);
    /* Every tensor whose name starts with `from` renamed to start with `to` instead: a release
     * saved from the bare model (transformers' Qwen3_5Model writes `language_model.*`) read under
     * the names its full model's checkpoint has (`model.language_model.*`). A name it would land on
     * that is already present is refused. Returns how many were renamed. */
    int rename_prefix(const std::string& from, const std::string& to);
    /* Before open(): read config.json, generation_config.json and the tokenizer from `dir` rather
     * than from beside the checkpoint, for a single-file checkpoint that ships none of them (the
     * text encoder's repository describes such a release). */
    void set_meta_dir(const std::string& dir) { meta_dir_ = dir; }
    /* Before open(): skip shards listed in a safetensors index that are absent from disk (used by
     * rad-convert --reuse so untouched weights can be copied from an existing container without
     * staging every shard). */
    void set_allow_missing_shards(bool allow) { allow_missing_shards_ = allow; }
    const std::vector<std::string>& missing_shards() const { return missing_shards_; }

    /* Merge PEFT/ComfyUI adapters lazily into the tensors they name: `path` is a .safetensors file
     * or a directory of them, of `<module>.lora_A.weight` [r, K] and `<module>.lora_B.weight`
     * [N, r] pairs (also `.lora_A.default.weight` / `.lora_B.default.weight`, or ComfyUI/Kohya's
     * `.lora_down.weight` / `.lora_up.weight`) and an optional `<module>.alpha` / `.lora_alpha`.
     * The target is `<module>.weight`, that with a wrapper prefix ("model.diffusion_model.",
     * "base_model.model.", "diffusion_model.", "transformer.", "unet.") stripped, with a
     * checkpoint component prefix ("transformer.", "model.diffusion_model.", "diffusion_model.",
     * "unet.") prepended, or Kohya `lora_unet_` underscored match; a module the checkpoint does not
     * have is refused by name.
     *
     * The scale: when an adapter_config.json beside the adapter states `lora_alpha`, its rules as
     * the runtime loader reads them (lora::read_adapter_scaling): alpha / r, alpha / sqrt(r) with
     * `use_rslora`, per module by `rank_pattern` / `alpha_pattern`. A module whose rank differs
     * from the config's, whose `.alpha` / __metadata__ alpha disagrees with it, or whose scale is no
     * finite f32 is refused. The config is the one in the directory, or in a single file's own
     * directory, related or not.
     * Without one: `.alpha` / r, else the safetensors __metadata__ `alpha` / r, else 1.
     *
     * Patches are stored as `LoraPatch` entries evaluated on-the-fly by `ckpt_rows_f32` /
     * `ckpt_plane_rows` (`W += strength * scale * B A` in f32 rounded to the target's plain
     * bf16/f16/f32 dtype after each patch). Call right after open(): `t.data` stays
     * pointed at the base mapping and `owned_` stays empty, avoiding full-model RAM copies.
     * `merged` receives the targets' names.
     *
     * `map_json` names a file of rules for adapters trained on other module names (a fused qkv,
     * renamed blocks): `{"strip": ["prefix."], "modules": {"<pattern>": ["<target>", ...]}}`,
     * a `*` in a pattern matching one run (the block index) that fills each target's `*`. With
     * several targets the module is their concatenation, B's rows split along them in order. A
     * rule's target the checkpoint lacks is refused.
     *
     * A module that names no `<module>.weight` but is the parent of exactly one parameter that the
     * adapter's adapter_config.json lists in `target_parameters` (PEFT's LoRA on a fused MoE
     * layer's stacked [E, N, K] expert tensor) merges into that tensor, one rank-r delta an expert
     * (LoraPatch's n_expert form). */
    int add_lora(const std::string& path, double strength, std::vector<std::string>* merged,
                 const std::string* map_json = nullptr);

    const SrcTensor* find(const std::string& n) const;
    const std::vector<SrcTensor>& tensors() const { return tensors_; }
    size_t             owned_bytes() const { return owned_bytes_; }
    bool               is_gguf() const { return kind_ == Gguf; }
    GgufFile&          gguf() { return gguf_; }
    const std::string& path() const { return path_; }
    const std::string& dir() const { return dir_; }   /* where config.json and tokenizer.json sit */
    /* Where tokenizer.json, tokenizer_config.json and the chat template sit: dir() for a model
     * repository, the `processor/` (or `tokenizer/`) folder of a diffusers pipeline. */
    const std::string& tok_dir() const { return tok_dir_.empty() ? dir_ : tok_dir_; }
    MetaOwn&           meta() { return meta_; }
    const MetaOwn&     meta() const { return meta_; }

    /* Sub-tensor `index` along dim 0 of a stacked (rank >= 2) tensor, as a view owned here and
     * valid for the checkpoint's life. Null, with the reason logged, if there is no such slice. */
    const SrcTensor* slice(const SrcTensor& st, int index, const char* declared);
    /* Rows [r0, r0 + n) along dim 0 of a plainly stored tensor, as a view owned here (a
     * RAD_MAP_ROWS piece). Null, with the reason logged, when the rows are not there. */
    const SrcTensor* rows(const SrcTensor& st, int64_t r0, int64_t n, const char* declared);
    /* A view of `st` tagged with ComfyUI's ConvRot group size along K, owned here. */
    const SrcTensor* with_convrot(const SrcTensor& st, int32_t group);

    /* FP8's block, from quantization_config.weight_block_size; 128x128 when it says nothing. */
    int64_t fp8_block_rows() const { return fp8_br_; }
    int64_t fp8_block_cols() const { return fp8_bc_; }

    /* The checkpoint's quantisation imported weight by weight, or None; read from
     * quantization_config at open. Gptq: AutoRound's `auto_round:auto_gptq` export and GPTQ v1
     * (zero point stored less one). QuarkMx: Quark's MXFP4 (fp4 weights, per_group 32, e8m0
     * scales, no per-layer overrides). ParoMx: ParoQuant's `paroquant_mxfp4` (Quark's codes and
     * exponents in a rotated basis, rotations beside them). ParoM2: ParoQuant's
     * `paroquant_m2xfp4` (the same plus the m2xfp4 metadata byte a group). CtInt4, Nvfp4, CtFp8:
     * compressed-tensors' pack-quantized int4 (symmetric, or asymmetric with a zero point), a
     * release with an nvfp4-pack-quantized group, and one whose groups are all float-quantized FP8
     * (detect_import). ModelOpt: NVIDIA ModelOpt's NVFP4, FP8, or both per layer
     * (MIXED_PRECISION). ErnieMx: ERNIE-5.5 mixed precision (I8 MXFP4 routed experts with E8M0
     * `_scale_inv` per 32 of K; 128x128 block F8_E4M3 trunk/MTP weights with F32 `_scale_inv`
     * converted losslessly to BF16). In an Nvfp4, CtFp8, ModelOpt or ErnieMx release every weight
     * without the quantised planes reads stock, so FP8 and bf16/f32 linears beside them read by
     * their own form.
     * Gguf: a GGUF holding llama.cpp block types (K-, I- and legacy quants): every such tensor is
     * imported block for block as the affine planes libquant's `ggml` quantiser writes for the
     * same blocks (libquant/lq_ggml_planes.h); its float tensors read as they are.
     * Fp8Mx: DeepSeek-V4's release form (quant_method fp8, scale_fmt ue8m0, expert_dtype fp4):
     * block-FP8 linears with an e8m0 scale per weight_block_size block, read stock beside their
     * `X.scale` (DeepSeek's spelling of the scale plane), and routed experts as `X.weight` I8
     * [N, K/2] (two e2m1 codes a byte, element 2j in the low nibble) with `X.scale` e8m0
     * [N, K/32]: `fp4_e2m1*e8m0[1x32]` byte for byte, as Quark's MXFP4.
     * The same enum also reads the plain MX form (quant_method mxfp8, weight_block_size [1, 32],
     * Raon-1 mini release): `X.weight` E4M3 [N, K] beside `X.weight_scale_inv` U8 [N, K/32],
     * an e8m0 exponent byte per 1x32 group along K -- the pair `fp8_e4m3*e8m0[1x32]`. It is read
     * (the pairs stay as shipped for rad-convert) but no kernel serves it, so import_refusal()
     * carries that and the engine refuses the checkpoint at startup.
     * An unreadable form of these stays None, with the reason in import_refusal(). The
     * quantization_config keys are then renamed `imported_quantization_config.*`, since they
     * describe the tool, not a served format. */
    /* PerTensor: hf_quant_config.json's per-tensor parameter groups (Inkling 2's release), which
     * decide each tensor's form and take precedence over config.json's quantization_config. */
    /* MistralMx: Mistral's native release with `converted.PackMxfp4RoutedExperts` (params.json,
     * NemoChonk): routed experts as `X.weight` U8 [N, K/2] (two e2m1 codes a byte, along K)
     * beside `X.weight_scale` U8 [N, K/32] e8m0 -- `fp4_e2m1*e8m0[1x32]` byte for byte when the
     * even element is in the low nibble (kMistralMxfp4EvenLowNibble, checkpoint.cpp) -- and every
     * other weight stock: the BF16 trunk reads as stored, its F32 `X.qscale_weight` MX block
     * scales stay plain tensors a plugin may declare (a later MXFP8 trunk option). */
    enum class Import { None, Gptq, QuarkMx, ErnieMx, CtInt4, ParoMx, ParoM2, ParoI5, ParoI4,
                        Nvfp4, CtFp8, ModelOpt, PerTensor, Gguf, Fp8Mx, MistralMx };
    Import imports() const { return import_; }
    /* The form `name` is read in: a drafter merged by add_draft ships its own quantisation (a
     * ModelOpt NVFP4 drafter beside a bf16 target), so names under its prefix take that one. */
    Import imports_at(const std::string& name) const {
        return draft_import_ != Import::None && name.starts_with(draft_prefix_) ? draft_import_
                                                                                  : import_;
    }
    const std::string& import_refusal() const { return import_why_; }

    /* The pieces an imported `name` (a `.weight`) is read from, as views owned here: GPTQ-packed
     * codes and their scales, Quark's codes and exponents as RAD dtypes, or NVFP4's codes as fp4
     * beside an f32 scale plane derived from the e4m3 scales and the second level (a divisor in
     * compressed-tensors, a multiplier in ModelOpt). RAD_E_NOTFOUND when `name` is an ordinary
     * tensor or absent; another error, with `why`, for an unreadable imported form. */
    int import_piece(const std::string& name, const SrcTensor** codes, const SrcTensor** scale,
                     std::string* why);

    /* The metadata plane an imported `name` carries, when its form has one (ParoM2): [N, K/32] u8,
     * one byte a group, as `weight_meta` ships it. Null for every other form. */
    const SrcTensor* import_meta(const std::string& name) const;

    /* One expert of a PerTensor stacked tensor `name` ([E, N, K] experts, as the checkpoint ships
     * them): its codes, its scales and, for NVFP4, its level (amax / denominator, one f32),
     * unchanged from the file so that a recipe can keep them as stored. `level` is null for MXFP8,
     * whose scales are the exponents a block of 32 carries. RAD_E_NOTFOUND when `name` is not a
     * PerTensor expert stack; another error, with `why`, when the expert cannot be read (a missing
     * companion, a scale shape that does not divide, a NaN scale or level). */
    int import_expert(const std::string& name, int index, const SrcTensor** codes,
                      const SrcTensor** scale, const SrcTensor** level, std::string* why);

private:
    /* `owner` is the index's weight_map, if any: a tensor it places in another shard is skipped
     * here. */
    int add_shard(const std::string& p, const std::string& prefix = "",
                  const std::unordered_map<std::string, std::string>* owner = nullptr);
    int open_safetensors(const std::string& path);
    int open_diffusers();
    int finish_kandinsky_sr();
    int finish_kandinsky6_sr();
    int finish_ideogram46();
    int finish_minimaxh3();
    int open_flashvsr();
    int open_sgm();
    int open_hy3d(const std::string& weights);
    int load_single_file(bool torch);
    int open_esrgan(bool torch);
    int open_realplksr(bool torch);
    int open_dat(bool torch);
    int open_u2net(bool torch);
    int open_ben2();
    int open_seedvr2();
    int add_companions();
    int add_torch_files();
    int add_torch(std::unique_ptr<TorchZipFile> tz, const std::string& prefix);
    int add_onnx_files();
    int open_gguf(const std::string& path);
    /* A GGUF split's other parts, opened beside its first and read with it as one checkpoint. */
    int open_gguf_parts(const std::string& path);
    /* `g`'s tensors into the namespace, row-major, pointing into its mapping. */
    int add_gguf_tensors(const GgufFile& g);
    void detect_import();
    /* Inkling 2 stores each expert's gate and up rows interleaved (row 2i gate, 2i+1 up); the
     * engine reads [gate; up]. Permutes w13 and its scale rows, owned, before anything reads them. */
    int regroup_inkling_w13();
    int regroup_inkling_static_w();
    /* The Ling GGUF's layouts the plugin's names expect, rebuilt at load so the container's
     * recipe never sees the source layout: the KDA layers' ssm_a (the exporter's exp(A_log))
     * logged back to ssm_a_raw, the MLA layers' head-last k_b and v_b fused into one
     * interleaved kv_b, the quantised q_b split into the plugin's nope and rope blocks, and
     * the shared experts re-spelled under the block's mlp.shared_experts prefix. The routed
     * stacks stay where the reader's fastest-first flip leaves them. */
    int bailingmoe3_layouts();
    /* The Qwen4-Exp GGUF's PLE hash constants live in metadata arrays, not tensors: the hash
     * multipliers, the per-head vocabulary sizes and their prefix-sum offsets. The plugin reads
     * them as int64 weights, so this adds the three small tensors under the names it declares. */
    int qwen4exp_layouts();
    /* The Nemotron-H MoE GGUF (llama.cpp's nemotron_h_moe) spelled as the release's checkpoint,
     * which arch/nemotronh reads: each tensor under its config.json-era name, the routed stacks
     * as one view an expert, ssm_a (llama.cpp's -exp(A_log)) logged back to A_log, the Mamba
     * vectors and the norm's groups in the release's shapes, and the q and k rows llama.cpp
     * permutes for its rotary put back. Every GGUF tensor is spelled or refused by name. */
    int nemotronh_layouts();
    /* What a Gated DeltaNet GGUF of llama.cpp's stores otherwise than the release, for `arch`'s
     * keys: the value heads regrouped, weights fused by input cut apart, A_log recovered. */
    int delta_net_layouts(const std::string& arch);
    /* A dense Qwen3.5 GGUF under the release's names and with its norms, for arch/qwen35_fp8. */
    int qwen35_layouts();
    /* prism-ml's Hadamard-folded qwen35 files: the metadata checked, the signs made tensors. */
    int qwen35_hadamard();
    /* Muse Glimmer's GGUF as the plugin reads the release: llama.cpp's converter un-permutes the
     * q and k rows to ggml's interleaved rope, stores the four layer norms as w + 1 and writes
     * qk_scale_factor as a synthesized q norm (the k norm ones). The rows go back to the
     * release's rotate_half order (whole rows, so byte moves in any ggml type), the norms to w,
     * and the q norm's value to the qk_scale_factor key; both synthesized norms are checked and
     * left out of the checkpoint. */
    int museglimmer_layouts();
    /* A llama GGUF in llama.cpp's names under LlamaForCausalLM's, which the stock arch/llama_fp8
     * reads: q's and k's rows put back in the release's rotary order (the converter's
     * LlamaModel.permute undone, whole rows moved), every other tensor re-spelled as it is. A
     * gemma3 GGUF goes to llama_cpp_gemma3_layouts. */
    int llama_cpp_layouts();
    /* The same for a gemma3 GGUF under Gemma3ForConditionalGeneration's names, which the stock
     * arch/gemma3 reads: the 1 llama.cpp's converter adds to every norm taken off again. */
    int llama_cpp_gemma3_layouts();
    /* The Raon-1 MXFP8 release ships the mHC selectors unfused (phi_pre, phi_post, res.phi_z,
     * the alphas, the b's, eta -- ten tensors a site), while the plugin and the GGUF export
     * agree on the fused triple fn/scale/base. Row-stack the phis, pack the scalars and the
     * b's, and spell the results under the plugin's ckpt names; a source that already spells
     * them (the GGUF export) is left alone. */
    int raon_mhc_fuse();
    /* Ming-3.0-tts's fixed tables, which its reference computes at run time from model buffers
     * (`ming.rope`, `ming.drope`, `ming.dt`, `ming.temb`, `ming.tok_zero`, `ming.tok_spk`, and
     * CAM++ batch-norm/filterbank tables when campplus.onnx is present). */
    int ming3tts_tables();
    /* VoxCPM2's fixed tables, computed at convert from config.json and model buffers
     * (`voxcpm2.rope`, `voxcpm2.dit_rope`, `voxcpm2.dt`, `voxcpm2.temb`, and the 48 kHz
     * SampleRateConditionLayer scale/bias slices when audiovae.pth is present). */
    int voxcpm2_tables();

    enum Kind { None, Gguf, SafeT } kind_ = None;
    std::string path_, dir_, tok_dir_, meta_dir_;
    bool        allow_missing_shards_ = false;
    std::vector<std::string> missing_shards_;
    GgufFile    gguf_;
    std::vector<std::unique_ptr<GgufFile>> gguf_parts_;   /* a split's parts after the first */
    MetaOwn     meta_;
    std::vector<std::unique_ptr<SafeTensorsFile>> shards_;
    std::vector<std::unique_ptr<SafeTensorsFile>> lora_files_;
    std::vector<std::unique_ptr<TorchZipFile>>    torch_;
    std::vector<std::unique_ptr<OnnxFile>>        onnx_;
    std::vector<SrcTensor> tensors_;
    std::unordered_map<std::string, size_t> index_;
    std::unordered_map<std::string, size_t> index_shard_;   /* name -> shards_ position */
    std::deque<SrcTensor> sliced_;            /* views; a deque never moves what it holds */
    /* Bytes a view's data points at when they are derived, not mapped (NVFP4's f32 scale
     * plane); they live as long as the views. */
    std::vector<std::unique_ptr<uint8_t[]>> owned_;
    size_t owned_bytes_ = 0;
    int64_t fp8_br_ = 128, fp8_bc_ = 128;
    Import      import_ = Import::None;
    std::string import_why_;
    /* add_draft's drafter, when it ships a quantisation of its own: the form and the prefix. */
    Import      draft_import_ = Import::None;
    /* ModelOpt MIXED_PRECISION: a layer's base name -> the GGUF type of its `.weight` blocks
     * (IQ2_XXS 16, Q8_0 8), from quantized_layers; retag_modelopt_blocks reads them as GGUF block
     * tensors. */
    std::unordered_map<std::string, uint32_t> mo_blocks_;
    void retag_modelopt_blocks();
    std::string draft_prefix_;
    int64_t     ct_group_ = 0;   /* CtInt4: the group every weight's config states */
    bool        ct_asym_  = false;   /* CtInt4: the config states asymmetric weights */
    /* import_piece's answers by name, so a weight resolved twice reuses its views. */
    std::unordered_map<std::string, std::pair<const SrcTensor*, const SrcTensor*>> imported_;
    /* The metadata plane of an imported form that has one (ParoM2), by name. */
    std::unordered_map<std::string, const SrcTensor*> imported_meta_;
    /* PerTensor: each stacked expert tensor's form by name ("nvfp4" or "mxfp8"), from the file's
     * parameter groups. */
    std::unordered_map<std::string, std::string> per_tensor_form_;
    /* The per-tensor form's refusal, when the file's groups name a form this reader does not take
     * for an expert stack (its message goes to import_why_). */
    bool detect_per_tensor();
};

/* ================================================================== logical weights */
/* Another spelling of the numbers a weight ships, asked for by a recipe's `import` rule
 * (ckpt_import_form). Each field left at its default keeps that part as the import writes it.
 *
 *   codes   an unsigned dtype of the shipped codes' width: a symmetric grid's signed codes c are
 *           written c + 2^(bits-1) under a zero point of 2^(bits-1), so (u - z) * s == c * s;
 *   zero    the zero plane's dtype (a shipped or re-expressed zero point), which must hold it;
 *   scale   the scale plane's dtype, each shipped scale rounded to nearest (counted when that
 *           changes it);
 *   block   a scale shipped once per row or per tensor (FP8) repeated over this block grid,
 *           which every block's rows must share. */
struct ImportForm {
    uint32_t codes = RAD_DT_INVALID, zero = RAD_DT_INVALID, scale = RAD_DT_INVALID;
    int64_t  block[2] = { 0, 0 };
};

/* A declared weight's source, as the name map resolves it: pieces joined along `concat_dim`, and
 * for block-scaled FP8 each piece's scale plane beside it. */
struct CkptWeight {
    std::string name;                         /* the logical (declared) name */
    std::vector<const SrcTensor*> pieces;     /* the codes, in concatenation order */
    std::vector<const SrcTensor*> scales;     /* FP8 only: one a piece */
    /* PerTensor NVFP4 only: each piece's f32 level (one element), written as the `scale.1` plane;
     * empty for every other weight. */
    std::vector<const SrcTensor*> levels;
    int      concat_dim = 0;
    uint32_t rank = 0;
    int64_t  shape[RAD_MAX_RANK] = {0};       /* the logical shape */
    int64_t  rows = 0, cols = 0;              /* its [rows, cols] view (rad_enc_view) */
    /* `enc` is the pieces' encoding when trivial; otherwise `why` says what is not. */
    bool        trivial = false;
    /* Imported pieces, read into `enc` by ckpt_plane_rows and ckpt_rows_f32. GPTQ-packed: `i4` or
     * `i8` codes transposed and offset to signed, f16 scales rounded to bf16 per 128 of K.
     * NVFP4: fp4 codes beside the f32 scale e4m3 / global per 16 of K. Not trivial (the scales
     * are changed or derived), so the loader refuses it; rad-convert writes it as `enc` or
     * quantises it by a recipe rule. A non-trivial FP8 weight may also state `enc` when it
     * still reads piece by piece (a row join ending inside a scale block); one that cannot be
     * read leaves `enc` unstated, and ckpt_rows_f32 refuses it with `why`. */
    bool        imported = false;
    /* ParoQuant MXFP4 (Import::ParoMx), also `imported`: written plane by plane through
     * ckpt_plane_rows. Planes 0 and 1 are Quark's codes and exponents byte for byte; the rest are
     * the "givens" transform's tables, built from `pq_pairs`/`pq_theta`/`pq_scale`, one set per
     * piece (a row part: gate and up, or q, k and v, each rotated separately). Import::ParoM2 is
     * the same with a third plane before the tables, the m2xfp4 scheme's metadata byte a group,
     * from `pq_meta`. */
    bool        paro = false;
    std::vector<const SrcTensor*> pq_pairs, pq_theta, pq_scale, pq_meta;
    /* GGUF Q8_0, Q4_K or Q6_K blocks (also `imported`): ckpt_plane_rows splits each row's blocks
     * into the planes of `enc` (lq_ggml_planes.h), and ckpt_rows_f32 dequantises them. Q2_0 blocks
     * become the two-bit table form the int8 GEMMs read: u2 codes over i8{1x4} {-1, 0, 1, 2} with a
     * bf16 scale per 128 of K. The file's scales are halves per 64, so ckpt_plane_rows rounds
     * them, and refuses a pair that differs. */
    bool        ggml_blocks = false;
    /* A weight-normalised tensor (RAD_MAP_WNORM): `pieces` is its direction v alone, and every
     * element of v with first index i reads times wnorm_scale[i] = g_i / ||v_i||. Not trivial
     * (the values change), so a recipe rule stores it. */
    bool        wnorm = false;
    bool        padded = false;   /* RAD_MAP_PAD: zero-padded along concat_dim to shape[concat_dim] */
    std::vector<float> wnorm_scale;
    /* A weight computed from its sources at resolve (RAD_MAP_TRANSPOSE, EMA, TAP, COLS): its f32
     * values in the logical shape, which ckpt_rows_f32 serves. Not trivial, so a recipe rule
     * stores it. */
    std::vector<float> derived;
    /* An `import` rule's form, applied by ckpt_plane_rows (the weight is then `imported`).
     * `rounded` counts the shipped scales `form.scale` does not hold exactly and `max_rel` is their
     * largest relative change, both found by ckpt_import_form. */
    /* A weight narrowed to some of its rows (`keep_dim` 0) or columns (1) by ckpt_narrow: `full` is
     * the whole weight and `keep` the index each takes there, -1 for one of zeros, set before the
     * first read. Read by ckpt_rows_f32 alone, so a recipe rule stores it. */
    std::shared_ptr<const CkptWeight> full;
    std::shared_ptr<const std::vector<int32_t>> keep;
    int         keep_dim = 0;
    ImportForm  form{};
    int64_t     rounded = 0;
    double      max_rel = 0;
    RadEncoding enc{};
    std::string why;
};

/* Resolve `name` through `prog`'s name map. RAD_OK; RAD_E_NOTFOUND when the name map has no entry
 * for it yet (declare may add one later) or, for an optional weight, none of its tensors is
 * there; anything else with the reason in `why`. */
int ckpt_resolve(Checkpoint& ck, const Program& prog, const std::string& name, bool optional,
                 CkptWeight* out, std::string* why);

/* Narrow a resolved matrix `w` to `n` of its rows (`dim` 0) or columns (1). Which ones is
 * CkptWeight::keep, which the caller sets before reading. RAD_E_SHAPE, with `why`, when `w` is not
 * a matrix, holds fewer, or is narrowed already. */
int ckpt_narrow(CkptWeight* w, int dim, int64_t n, std::string* why);

/* The quantiser name of a recipe rule rad-convert handles itself through ckpt_import_form. */
constexpr const char* kImportRule = "import";

/* An import rule's options (codes=DTYPE, zero=DTYPE, scale=DTYPE, block=RxC) as an ImportForm.
 * RAD_E_INVAL, with the option named in `why`, for an option it does not take or a value it
 * cannot read. */
int ckpt_import_form_parse(const std::vector<std::pair<std::string, std::string>>& options,
                           ImportForm* f, std::string* why);

/* Re-express a resolved `w` as `f` asks (a recipe's `import` rule): RAD_OK with `w->enc` the new
 * encoding and the form recorded for ckpt_plane_rows. RAD_E_UNSUPPORTED, with `why`, when `w` is
 * a plain float weight with nothing shipped to re-express (the rule declines it); any other error,
 * with `why`, when its shipped form cannot take `f`: a form other than an integer grid (GPTQ,
 * CT-INT4) or an FP8 weight with one scale per row or per tensor, a code or zero dtype that does
 * not hold the shipped values, or a block whose rows carry different scales. Rounding a scale to
 * `f.scale` is allowed and counted in `w->rounded`. */
int ckpt_import_form(CkptWeight* w, const ImportForm& f, std::string* why);

/* The checkpoint tensor a piece or scale reads: its name without the "[index]" a slice of a
 * stacked tensor carries, so an expert reads the stack it was cut from. */
std::string ckpt_tensor_of(const SrcTensor& t);

/* Whether `w` reads any tensor named in `names` (checkpoint names, as ckpt_tensor_of gives them),
 * through a piece or a scale. Each name it reads is added to `hit` when that is given. */
bool ckpt_reads_any(const CkptWeight& w, const std::unordered_set<std::string>& names,
                    std::unordered_set<std::string>* hit = nullptr);

/* One (part, group) of a ParoQuant rotation as a dense matrix: `S` stages of 64 pairs, each with
 * group-local columns `ia`/`ib` and angle `th`, stage-major; out[j * 128 + i] (f16) is output j for
 * unit vector e_i. This is the "givens" encoding's "t.dense" table. */
void paro_compose_dense(int64_t S, const int32_t* ia, const int32_t* ib, const float* th, uint16_t* out);

/* Logical rows [r0, r0 + nr) of `w` as f32 [nr, cols], whatever the pieces are stored as: a
 * plain float widened, FP8 times its block scale, a GGUF block type dequantised. */
int ckpt_rows_f32(const CkptWeight& w, int64_t r0, int64_t nr, float* out, std::string* why);

/* Rows [r0, r0 + nr) of plane `k` of a trivial or imported `w`, in the plane's own elements, dense
 * into `dst`: the bytes a container entry holds. */
int ckpt_plane_rows(const CkptWeight& w, int k, int64_t r0, int64_t nr, void* dst,
                    std::string* why);

}  /* namespace rad */

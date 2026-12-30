/* ref_ops.h -- the entry points ref_registry.cpp puts in the kernel table, and the layout
 * conventions they share.
 *
 * ============================== Shapes are read off the operands ==============================
 *
 * Every extent this plugin loops over comes from a RadTensor's shape, never from the parameters:
 *
 *   * A ranged parameter is collapsed to a band when the instance is resolved (spec §2.2), and
 *     `rad_issue` carries the actual value separately. A loop bounded by `M` would run to the
 *     band's upper bound (8192 rows for a one-row decode) and read past the arena. Ref takes M
 *     from the tensor.
 *   * Other parameters are either derivable from a shape (head_dim, N, K, n) or not shapes at all
 *     (causal, window, block_size, eps, group, top_k). Ref uses the latter directly and
 *     cross-checks the former against the shape, refusing with RAD_E_SHAPE where a disagreement
 *     would read out of bounds.
 *
 * ============================== The paged KV layout ==============================
 *
 * libr4d's layout, which every kernel must match:
 *
 *     kv_cache[num_blocks, kv_heads, block_size, 2 * head_dim]
 *
 * K then V within a slot: key element d at [..., d], value element d at [..., head_dim + d]. A
 * flat slot index s is block = s / block_size, offset = s % block_size; `slot_mapping` carries such
 * indices and `block_table` maps to blocks.
 *
 * ============================== The speculative rollback contract ==============================
 *
 * The linear-attention pair (gdn_conv_update, gdn_recurrent_update) supports rejection without
 * recompute (spec §10); the contract is part of the schema:
 *
 *   conv state   [n_slots, conv_dim, state_len], state_len >= conv_width - 2 + q_len.
 *                A step reads its window at offset num_accepted[s] - 1 (the slot the last
 *                accepted token left) and rewrites the buffer shifted down by one: slots
 *                0 .. conv_width-3 take the tail of the old history, and this step's token t lands
 *                at slot t + conv_width - 2. Invariant: a step's last accepted token always sits at
 *                the slot its index implies, so only the next step's read offset changes.
 *   linear state [n_slots, n_head_v, head_v, head_k], addressed through state_idx[s, 0..q_len).
 *                The initial state is read from state_idx[s, num_accepted[s] - 1], and every
 *                candidate token t writes its own state to state_idx[s, t], since which survives
 *                verification is unknown until after this layer.
 *
 * num_accepted counts the previous step's accepted tokens, 1-based: 1 means no draft survived, only
 * the committed token. It is a required operand on both ops; a non-speculative decode passes all
 * ones. Ref still reads a null as 1, for direct callers with no declare to enforce the schema.
 *
 * Both ops also require `cu`: the number of sequences is cu's length minus one and nothing else
 * carries it. The fast kernels read `cu[n]` before any null test, so omitting it would fault.
 */
#ifndef RAD_REF_OPS_H
#define RAD_REF_OPS_H

#include "rad_abi.h"

extern "C" {

#define REF_SHAPE_FN(fn)                                                                          \
    int fn##_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
#define REF_OP_DECL(fn)                                                                           \
    int fn(const RadArgs*, RadStream);                                                            \
    REF_SHAPE_FN(fn)

/* ---- elementwise and norms */
REF_OP_DECL(ref_rmsnorm);
REF_OP_DECL(ref_rmsnorm_p);
REF_OP_DECL(ref_rmsnorm_add);
REF_OP_DECL(ref_hc_enter);
REF_OP_DECL(ref_mhc_pre);
REF_OP_DECL(ref_mhc_pre_partial);
REF_OP_DECL(ref_mhc_pre_finish);
REF_OP_DECL(ref_mhc_post);
REF_OP_DECL(ref_mhc_contract);
REF_OP_DECL(ref_mhc_mix);
REF_OP_DECL(ref_mhc_collapse);
REF_OP_DECL(ref_kda_update);
REF_OP_DECL(ref_rda_v_scale);
REF_OP_DECL(ref_ssd_update);
REF_OP_DECL(ref_gdp_update);
REF_OP_DECL(ref_gdp_chunk);
REF_OP_DECL(ref_hc_read);
REF_OP_DECL(ref_hc_write);
REF_OP_DECL(ref_hc_write_read);
REF_OP_DECL(ref_hc_project);
REF_OP_DECL(ref_hc_cast_route);
REF_OP_DECL(ref_hc_cast_add);
REF_OP_DECL(ref_hc_token_gate_eval);
REF_OP_DECL(ref_hc_token_gate_pid);
REF_OP_DECL(ref_hc_token_gate_add);
REF_OP_DECL(ref_hc_cast_tgate_add);
REF_OP_DECL(ref_mtp_enter);
REF_OP_DECL(ref_layernorm);
REF_OP_DECL(ref_grid_embed);
REF_OP_DECL(ref_grid_embed_pad);
REF_OP_DECL(ref_grid_embed_aa);
REF_OP_DECL(ref_grid_embed_cpe);
REF_OP_DECL(ref_grid_embed_hw);
REF_OP_DECL(ref_posemb_resample);
REF_OP_DECL(ref_window_order);
REF_OP_DECL(ref_attn_res_mix);
REF_OP_DECL(ref_situ_mul);
REF_OP_DECL(ref_raon_mhc_route);
REF_OP_DECL(ref_raon_mhc_agg);
REF_OP_DECL(ref_raon_mhc_mix);
REF_OP_DECL(ref_lili_cand);
REF_OP_DECL(ref_lili_attn);
REF_OP_DECL(ref_lili_factor);
REF_OP_DECL(ref_lili_walk);
REF_OP_DECL(ref_add);
REF_OP_DECL(ref_mul);
REF_OP_DECL(ref_silu_mul);
REF_OP_DECL(ref_swiglu_clamped);
REF_OP_DECL(ref_router_sigmoid_topk);
REF_OP_DECL(ref_router_scored_topk);
REF_OP_DECL(ref_router_scored_topk_vl);
/* DeepSeek-V4.1's vision tower: its own 2-D rotary (both axes one ladder) and the aligner's
 * 3x3 zero-padded pack, plus the gate's per-row bias swap. */
REF_OP_DECL(ref_ds41_vit_rope2d);
REF_OP_DECL(ref_ds41_pack3x3);
REF_OP_DECL(ref_ds41_span_rows);
REF_OP_DECL(ref_router_sigmoid_group_topk);
REF_OP_DECL(ref_swiglu_step);
REF_OP_DECL(ref_swiglu_oss);
REF_OP_DECL(ref_moe_bias_add);
REF_OP_DECL(ref_dsa_pool);
REF_OP_DECL(ref_dsa_query);
REF_OP_DECL(ref_gemm_nt_f32);
REF_OP_DECL(ref_mla_project);
REF_OP_DECL(ref_dsa_score);
REF_OP_DECL(ref_mla_attn);
REF_OP_DECL(ref_mla_attn_paged);
REF_OP_DECL(ref_gelu_mul);
REF_OP_DECL(ref_act_mul);
REF_OP_DECL(ref_mul_weight);
REF_OP_DECL(ref_seg_mean_bf16_sum);
REF_OP_DECL(ref_seg_mean);
REF_OP_DECL(ref_seg_softmax_pool);
REF_OP_DECL(ref_pool_rows);
REF_OP_DECL(ref_pool_cols);
REF_OP_DECL(ref_point_fourier);
REF_OP_DECL(ref_relu);
REF_OP_DECL(ref_relu2_clamped);
REF_OP_DECL(ref_relu2_clamped_had_quant_i8g);
REF_OP_DECL(ref_relu2_clamped_quant_fp8);
REF_OP_DECL(ref_wres_read_had_quant_i8g);
REF_OP_DECL(ref_gdp_gate_norm_had_quant_i8g);
REF_OP_DECL(ref_clamp);
REF_OP_DECL(ref_conv2d);
REF_OP_DECL(ref_conv2d_unfold);
REF_OP_DECL(ref_conv1d_dw);
REF_OP_DECL(ref_subframe_expand);
REF_OP_DECL(ref_rel_sinusoid);
REF_OP_DECL(ref_seg_sinusoid);
REF_OP_DECL(ref_attn_local_rel);
REF_OP_DECL(ref_gelu);
REF_OP_DECL(ref_silu);
REF_OP_DECL(ref_sigmoid);
REF_OP_DECL(ref_logit_softcap);
REF_OP_DECL(ref_scale);
REF_OP_DECL(ref_fill);
REF_OP_DECL(ref_gather_rows);
REF_OP_DECL(ref_scatter_rows);
REF_OP_DECL(ref_ngram_ids);
REF_OP_DECL(ref_ple_gate);
REF_OP_DECL(ref_ple_conv);
REF_OP_DECL(ref_ple_conv_bias);
REF_OP_DECL(ref_causal_conv1d);
REF_OP_DECL(ref_sconv_res);
REF_OP_DECL(ref_cast);
REF_OP_DECL(ref_softmax);

/* ---- quantisation and rotation */
REF_OP_DECL(ref_quant_act_i8);
REF_OP_DECL(ref_quant_act_i8g);
REF_OP_DECL(ref_had_quant_act_i8);
REF_OP_DECL(ref_had_rotate);
REF_OP_DECL(ref_quant_act_fp8);
REF_OP_DECL(ref_quant_cols_fp8);
REF_OP_DECL(ref_had_quant_act_i8g);
REF_OP_DECL(ref_rmsnorm_quant_fp8);
REF_OP_DECL(ref_gated_quant_fp8);
REF_OP_DECL(ref_gemm_nt_q_gated);
REF_OP_DECL(ref_gemm_nt_q_quant_fp8);
REF_OP_DECL(ref_gemm_nt_q_relu2_had_i8g);
REF_OP_DECL(ref_dflash_select);
REF_OP_DECL(ref_dflash_markov_greedy);
REF_OP_DECL(ref_dflash_markov_greedy_f32);
REF_OP_DECL(ref_dflash_tree);
REF_OP_DECL(ref_gram_accum);
REF_OP_DECL(ref_rmsnorm_had_quant_i8);
REF_OP_DECL(ref_gated_had_quant_i8);
REF_OP_DECL(ref_dequant);
REF_OP_DECL(ref_dequant_w4);

/* ---- gemm and the vocabulary edges */
REF_OP_DECL(ref_gemm_nt);
REF_OP_DECL(ref_gemm_nt_multi);
REF_OP_DECL(ref_gemm_nt_bias);
REF_OP_DECL(ref_gemm_nt_q);
REF_OP_DECL(ref_gemm_nt_q_bias);
/* Runtime LoRA's two halves, per-row adapter slot (ref_lora.cpp). */
REF_OP_DECL(ref_lora_shrink);
REF_OP_DECL(ref_lora_expand);
REF_OP_DECL(ref_lora_expand_mm);
REF_OP_DECL(ref_embed_lookup);
REF_OP_DECL(ref_embed_lookup_q);
REF_OP_DECL(ref_logits_gemm);

/* ---- attention */
REF_OP_DECL(ref_attn_paged);
REF_OP_DECL(ref_attn_paged_anchor_window);
REF_OP_DECL(ref_attn_paged_tree);
REF_OP_DECL(ref_attn_paged_sink);
REF_OP_DECL(ref_attn_paged_rel);
REF_OP_DECL(ref_attn_dense);
REF_OP_DECL(ref_attn_dense_rope);
REF_OP_DECL(ref_attn_cross);
REF_OP_DECL(ref_table_add);
REF_OP_DECL(ref_mix_rows);
REF_OP_DECL(ref_chan_stats);
/* Unlimited-OCR's SAM tower: windowed attention with decomposed relative position
 * (ref_sam_attn.cpp). */
REF_OP_DECL(ref_sam_attn);
REF_OP_DECL(ref_kv_store);
REF_OP_DECL(ref_rmsnorm_kv_store);
/* the store of a streamed group: the host mirror always, the ring slot when the block is
 * resident */
REF_OP_DECL(ref_kv_store_streamed);
REF_OP_DECL(ref_rope);
REF_OP_DECL(ref_position_scale);
REF_OP_DECL(ref_embed_attn);
REF_OP_DECL(ref_ministral_rope);
REF_OP_DECL(ref_pixtral_rope);
REF_OP_DECL(ref_pixtral_merge);
REF_OP_DECL(ref_rope_table);
REF_OP_DECL(ref_rope_rows);
REF_OP_DECL(ref_quant_roundtrip);
REF_OP_DECL(ref_softmax_pool);
REF_OP_DECL(ref_attn_sparse_sink);
REF_OP_DECL(ref_index_score);
REF_OP_DECL(ref_index_candidates);
REF_OP_DECL(ref_index_topk);
/* index_candidates' keep: one bit a block of `block` positions over `width`, 32 to an i32 word. */
static inline int64_t ref_keep_words(int64_t width, int64_t block) {
    return block < 1 || width < 1 ? 0 : ((width + block - 1) / block + 31) / 32;
}
REF_OP_DECL(ref_entry_store);
#ifdef REF_HAVE_GGML
REF_OP_DECL(ref_gemm_nt_ggml);
REF_OP_DECL(ref_moe_gemm_ggml);
REF_OP_DECL(ref_logits_gemm_ggml);
REF_OP_DECL(ref_embed_lookup_ggml);
#endif
REF_OP_DECL(ref_token_map);
REF_OP_DECL(ref_embed_lookup_planes);
REF_OP_DECL(ref_stream_gate_add);
REF_OP_DECL(ref_qk_norm_rope);
/* image generation (ref_gen.cpp) */
REF_OP_DECL(ref_ln_mod);
REF_OP_DECL(ref_gate_add);
REF_OP_DECL(ref_timestep_embed);
REF_OP_DECL(ref_gather_rows2);
REF_OP_DECL(ref_lane_gather);
REF_OP_DECL(ref_lane_store);
REF_OP_DECL(ref_randn_lanes);
REF_OP_DECL(ref_flow_euler);
REF_OP_DECL(ref_flow_sampler);
REF_OP_DECL(ref_kd_input);
REF_OP_DECL(ref_kd_step);
REF_OP_DECL(ref_rms_mod);
REF_OP_DECL(ref_rms_mod_had_quant_i8g);
REF_OP_DECL(ref_flow_x0_step);
REF_OP_DECL(ref_flow_res_multistep);
/* ref_video.cpp */
REF_OP_DECL(ref_patch_unfold);
REF_OP_DECL(ref_vtile_gather);
REF_OP_DECL(ref_vtile_stitch);
REF_OP_DECL(ref_grid_pos3);
REF_OP_DECL(ref_sol_gather);
REF_OP_DECL(ref_sol_pos3);
REF_OP_DECL(ref_sol_cu);
REF_OP_DECL(ref_sol_stitch);
REF_OP_DECL(ref_sol_perm);
REF_OP_DECL(ref_sol_unperm);
REF_OP_DECL(ref_sol_wcu);
REF_OP_DECL(ref_sol_qkv_perm);
REF_OP_DECL(ref_patch_fold);
REF_OP_DECL(ref_conv3d_ndhwc);
REF_OP_DECL(ref_group_norm);
REF_OP_DECL(ref_seg_groupnorm);
REF_OP_DECL(ref_tconv_dw);
REF_OP_DECL(ref_resize_bilinear);
REF_OP_DECL(ref_flow_renoise);
REF_OP_DECL(ref_cond_aug);
REF_OP_DECL(ref_vtile_plan);
REF_OP_DECL(ref_vtile_crop);
REF_OP_DECL(ref_vtile_join);
/* ref_ltx.cpp */
REF_OP_DECL(ref_rope_split);
REF_OP_DECL(ref_head_gate);
REF_OP_DECL(ref_ltx_guide);
REF_OP_DECL(ref_pixel_norm);
REF_OP_DECL(ref_d2s3d);
REF_OP_DECL(ref_s2d3d);
REF_OP_DECL(ref_pix_patch);
REF_OP_DECL(ref_vol_index);
REF_OP_DECL(ref_attn_na3d);
REF_OP_DECL(ref_attn_block_select);
REF_OP_DECL(ref_attn_block_sparse);
REF_OP_DECL(ref_tile_grid);
REF_OP_DECL(ref_tile_crop);
REF_OP_DECL(ref_tile_stitch);
REF_OP_DECL(ref_stft_logmel);
REF_OP_DECL(ref_bwe_up);
/* ltx_guide's scratch, in f32 values: the deviations' partial sums of a device implementation. */
enum { kLtxGuideStats = 8200 };
/* ref_vsa.cpp */
REF_OP_DECL(ref_vsa_select);
REF_OP_DECL(ref_attn_vsa);
/* ref_audio.cpp */
REF_OP_DECL(ref_conv1d);
REF_OP_DECL(ref_elu);
REF_OP_DECL(ref_vq_euclidean);
REF_OP_DECL(ref_conv_t1d);
REF_OP_DECL(ref_snake);
REF_OP_DECL(ref_snake_aa);
REF_OP_DECL(ref_cfg_topk_sample);
REF_OP_DECL(ref_rvq_embed);
REF_OP_DECL(ref_vq_encode);
REF_OP_DECL(ref_frame_mix_store);
REF_OP_DECL(ref_end_status);
REF_OP_DECL(ref_stop_status);
REF_OP_DECL(ref_spec_polar);
REF_OP_DECL(ref_irfft);
REF_OP_DECL(ref_istft_ola);
REF_OP_DECL(ref_kaldi_fbank);
REF_OP_DECL(ref_gauss_sample);
REF_OP_DECL(ref_stats_pool);
REF_OP_DECL(ref_ras_pick);
REF_OP_DECL(ref_frame_store);
REF_OP_DECL(ref_resample_nearest);
REF_OP_DECL(ref_fourier_embed);
REF_OP_DECL(ref_win_input);
REF_OP_DECL(ref_win_prep);
REF_OP_DECL(ref_win_finish);
REF_OP_DECL(ref_chan_split);
REF_OP_DECL(ref_interleave2);
REF_OP_DECL(ref_iota);
REF_OP_DECL(ref_cu_repeat);
REF_OP_DECL(ref_int_affine);
REF_OP_DECL(ref_sub_i32);
REF_OP_DECL(ref_chan_affine);
REF_OP_DECL(ref_conv2d_nhwc);
REF_OP_DECL(ref_im2col_nhwc);
REF_OP_DECL(ref_max_pool_nhwc);
REF_OP_DECL(ref_l2norm_chan);
REF_OP_DECL(ref_d2s_add);
REF_OP_DECL(ref_s2d_avg_add);
REF_OP_DECL(ref_to_rgba8);
REF_OP_DECL(ref_gelu_tanh);
REF_OP_DECL(ref_gelu_quick);
REF_OP_DECL(ref_add_scaled);
REF_OP_DECL(ref_pixel_unshuffle);
REF_OP_DECL(ref_wavelet_blur);
REF_OP_DECL(ref_pixel_shuffle);
REF_OP_DECL(ref_conv2d_dw);
REF_OP_DECL(ref_attn_swin);
REF_OP_DECL(ref_attn_xca_map);
REF_OP_DECL(ref_attn_xca_apply);
REF_OP_DECL(ref_gate_mix);
REF_OP_DECL(ref_scatter_add_rows);
REF_OP_DECL(ref_attn_prefix_self);
REF_OP_DECL(ref_qsa_block_key);
/* the QSA indexer and DFlash2's convolution (ref_qsa.cpp) */
REF_OP_DECL(ref_qsa_score);
REF_OP_DECL(ref_qsa_select);
REF_OP_DECL(ref_qsa_tail_store);
REF_OP_DECL(ref_qsa_work);
/* the residency map between a streamed group's block ids and its ring slots (ref_kvstream.cpp) */
REF_OP_DECL(ref_kv_resolve);
REF_OP_DECL(ref_dflash_conv);

/* ---- mixture of experts */
REF_OP_DECL(ref_router_topk);
REF_OP_DECL(ref_moe_scatter);
REF_OP_DECL(ref_router_topk_scatter);
REF_OP_DECL(ref_router_gemm_topk_scatter);
REF_OP_DECL(ref_router_sigmoid_gemm_topk_scatter);
REF_OP_DECL(ref_moe_gemm);
REF_OP_DECL(ref_moe_gemm_q);
REF_OP_DECL(ref_moe_gemm_q_mod4);
REF_OP_DECL(ref_moe_gemm_q_relu2_fp8);
REF_OP_DECL(ref_moe_gemm_q_sparse6);
REF_OP_DECL(ref_moe_gemm_w4a8);
REF_OP_DECL(ref_moe_gemm_w4a4);
REF_OP_DECL(ref_scale_rows);
REF_OP_DECL(ref_l2_clip);
REF_OP_DECL(ref_moe_gather);
REF_OP_DECL(ref_row_topk);
REF_OP_DECL(ref_row_topk_merge);
REF_OP_DECL(ref_pair_argmax);
REF_OP_DECL(ref_logit_rerank);

/* ---- gated delta net */
REF_OP_DECL(ref_gdn_conv_prep);
REF_OP_DECL(ref_gdn_conv_update);
REF_OP_DECL(ref_gdn_kkt_solve);
REF_OP_DECL(ref_gdn_chunk_scan);
REF_OP_DECL(ref_gdn_recurrent_update);
REF_OP_DECL(ref_gdn_conv_recurrent_update);
/* The decode trio over a tree verify (rad_drafter_tree): `spec_parent` appended. */
REF_OP_DECL(ref_gdn_conv_update_tree);
REF_OP_DECL(ref_gdn_recurrent_update_tree);
REF_OP_DECL(ref_gdn_conv_recurrent_update_tree);
REF_OP_DECL(ref_gdn_gated_rmsnorm);

/* ---- collectives */
REF_OP_DECL(ref_all_reduce);
REF_OP_DECL(ref_all_gather);
int64_t ref_all_reduce_scratch(const RadArgs*);
int     ref_collective_init(const RadParam*, int, int, int, void**);
void    ref_collective_fini(void*);

/* ---- sampling */
REF_OP_DECL(ref_sample_penalties);
REF_OP_DECL(ref_sample_dry);
REF_OP_DECL(ref_sample_ngram_ban);
REF_OP_DECL(ref_sample_temp);
REF_OP_DECL(ref_sample_topk);
REF_OP_DECL(ref_sample_topp);
REF_OP_DECL(ref_sample_minp);
REF_OP_DECL(ref_sample_typical);
REF_OP_DECL(ref_sample_xtc);
REF_OP_DECL(ref_sample_merge_topk);
REF_OP_DECL(ref_sample_mask);
REF_OP_DECL(ref_sample_logit_bias);
REF_OP_DECL(ref_sample_pick);
REF_OP_DECL(ref_sample_argmax);
REF_OP_DECL(ref_sample_logprobs);

/* ============================== Operand description ==============================
 *
 * `RadKernelInfo::opd_shape` (rad_abi.h): the size of operand i at this geometry and what it may
 * legally hold. libref/ref_shapes.cpp implements one per entry point above. The naming is
 * load-bearing: the hook does not receive the op name, so ref_registry.cpp's ROW() macro pastes
 * `fn ## _shape` from the launch function, and an op added without a description fails to link.
 *
 * `p`/`n_p` is the resolved parameter list as `launch` receives it, `operand` the positional index
 * into the op's schema, and the result goes to `out`. Returns RAD_OK, or RAD_E_UNSUPPORTED when the
 * geometry lacks what the description needs; callers skip and count those rather than guess, since
 * an invented extent tests bounds handling, not correctness. */

REF_OP_DECL(ref_attn_umt5);
REF_OP_DECL(ref_gelu_umt5);
REF_OP_DECL(ref_wan_rope_table);
REF_OP_DECL(ref_wan_rope);
REF_OP_DECL(ref_wan_mod_norm);
REF_OP_DECL(ref_wan_gated_add);
REF_OP_DECL(ref_wan_unpatch);
REF_OP_DECL(ref_wan_vae_frame_cu);
REF_OP_DECL(ref_wan_vae_history);
REF_OP_DECL(ref_wan_vae_expand);
REF_OP_DECL(ref_timestep_embed_f64);
REF_OP_DECL(ref_flow_unipc_step);

REF_OP_DECL(ref_attn_dense_ref);

/* ERNIE-5.5 ops */
REF_OP_DECL(ref_mhc_head);
REF_OP_DECL(ref_multimax);
REF_OP_DECL(ref_router_ernie_topk);
REF_OP_DECL(ref_vha_postmix);
REF_OP_DECL(ref_vha_postmix_partial);
REF_OP_DECL(ref_vha_postmix_finish);
REF_OP_DECL(ref_hca_compress);
REF_OP_DECL(ref_hca_attn);
REF_OP_DECL(ref_dsa_index_store);
REF_OP_DECL(ref_dsa_token_score);
REF_OP_DECL(ref_dsa_token_select);
REF_OP_DECL(ref_mla_attn_sparse);

/* NemoChonk sparse attention (ref_sdsa.cpp) */
REF_OP_DECL(ref_dsa_quant);
REF_OP_DECL(ref_kv_store_fp8ds);
REF_OP_DECL(ref_mqa_attn_sparse);

/* Hy4Flash ops */
REF_OP_DECL(ref_attn_kv_sink);
REF_OP_DECL(ref_dfly_sel);
REF_OP_DECL(ref_dsa_query_i8);
REF_OP_DECL(ref_engram_gate);
REF_OP_DECL(ref_engram_gate_ihc_attn);
REF_OP_DECL(ref_engram_ids);
REF_OP_DECL(ref_engram_ids_multi);
REF_OP_DECL(ref_engram_norm);
REF_OP_DECL(ref_gate_mul);
REF_OP_DECL(ref_grid_embed_sf);
REF_OP_DECL(ref_idx_pool_gated);
REF_OP_DECL(ref_idx_pool_gated_fp8);
REF_OP_DECL(ref_idx_pool_gated_i8);
REF_OP_DECL(ref_idx_score);
REF_OP_DECL(ref_ihc_post);
REF_OP_DECL(ref_ihc_pre);
REF_OP_DECL(ref_mla_attn_paged_sink);
REF_OP_DECL(ref_mla_attn_sel_sink);
REF_OP_DECL(ref_mla_expand_gate);
REF_OP_DECL(ref_mla_expand_gate_had_quant_i8g);
REF_OP_DECL(ref_mla_kv_split);
REF_OP_DECL(ref_mla_project_kv);
REF_OP_DECL(ref_rmsnorm_ihc_junction);
REF_OP_DECL(ref_swiglu_clamped_had_quant_i8g);
REF_OP_DECL(ref_fsq_tanh_round);
REF_OP_DECL(ref_cfg_zero_euler);

/* NemoChonk's wide residual (ref_wres.cpp) */
REF_OP_DECL(ref_wres_read);
REF_OP_DECL(ref_wres_write);

#undef REF_OP_DECL

}  /* extern "C" */
#endif /* RAD_REF_OPS_H */

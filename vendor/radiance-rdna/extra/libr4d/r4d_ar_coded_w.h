#pragma once
// The coded form under a shard table (uneven or empty shards, r4d_ar_shards.h). _coded_w_bytes is
// the slot a message of at most n_elem needs, _coded_w_ok whether one message and slot fit.
long r4d_ar_twoshot_4rank_coded_w_bytes(long n_elem, const int* shard_weights);
int r4d_ar_twoshot_4rank_coded_w_ok(long n_elem, long dtype, long slot_stride16,
                                    const int* shard_weights);
void r4d_ar_twoshot_4rank_exact_coded_w(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                        long peer_flags0, long peer_flags1, long peer_flags2,
                                        long my_scratch, long my_flags, long seq_ctrs,
                                        long slot_stride16, long inp, long out, long n_elem,
                                        long rank, long stream, long nblocks, long nthreads,
                                        long drain, long acq, long pub, long gate, long gate_ctr,
                                        long chain, const int* shard_weights);

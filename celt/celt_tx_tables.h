/* Copyright (c) 2026 Lynne */
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
   OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

/*
 * Pre-baked lookup tables for the AArch64 NEON inverse MDCT in
 * celt_tx_neon.S / celt_mdct_tx.c, for the CELT inverse MDCT sizes
 * N/2 = {120, 240, 480, 960, 1920} (the 48 kHz mode's four shifts plus the
 * 96 kHz/qext mode's larger transform; both modes share the middle sizes)
 * and the power-of-two sizes N/2 = {64, 128, 256, 512, 1024} used by Opus
 * custom modes (sub-FFT = fft32/fft_sr directly, no PFA, so those have no
 * pfa/p2 tables and need no scratch buffer).
 *
 * The tables are a bit-exact dump of what FFmpeg's libavutil/tx generates at
 * runtime for  av_tx_init(AV_TX_FLOAT_MDCT, inv=1, len=N/2, scale=-1.0f)  on
 * AArch64 (FFmpeg commit d229b4c1242870a8b80942f149a4b81bd25b7c5e):
 *
 *   celt_tx_mdct_map_<L>  L ints     first L/2: input gather map for the
 *                                    pre-rotation, composed with the PFA/
 *                                    fft15 input permutation and pre-doubled;
 *                                    second L/2: its inverse, used by the
 *                                    stride==4 contiguous path to scatter
 *   celt_tx_mdct_exp_<L>  L/2 cx     pre/post-rotation twiddles in natural
 *                                    index order, sqrt(|scale|) folded in;
 *                                    interleaved re/im floats. FFmpeg keeps a
 *                                    second copy pre-permuted by the gather
 *                                    map; the values are identical, so the
 *                                    asm indexes the one table via the map
 *   celt_tx_pfa_map_<L/2> L/2 ints   PFA compound out map (Ruritanian/CRT);
 *                                    the in map FFmpeg generates alongside
 *                                    it is unread by the preshuffled 15xM
 *                                    kernel (it equals the gather map >> 1)
 *   celt_tx_p2_map_<M>    M ints     split-radix parity scatter map of the
 *                                    M-point sub-FFT, read by the PFA kernel
 *
 * The N/2 = 1920 tables (96 kHz/qext mode) are gated behind ENABLE_QEXT,
 * and the power-of-two tables behind CUSTOM_MODES; neither size family is
 * reachable in builds without the matching option.
 *
 * scale=-1.0f makes the FFmpeg transform numerically identical to libopus's
 * clt_mdct_backward_c() (verified to ~2e-7 max relative error across all
 * sizes, strides 1/2/4/8 and overlaps); FFmpeg's own CELT decoder uses
 * -1.0f/32768 only because its internal signal scale is 1/32768 of ours.
 */

/* This file is grid-generated. Do not edit. */
#ifndef CELT_TX_TABLES_H
#define CELT_TX_TABLES_H

#include <stddef.h>
#include "opus_types.h"
#include "arch.h"

/* Define OPUS_ARM_TX_MDCT helper if we are building for ARM Neon float */
#ifndef OPUS_ARM_TX_MDCT
#if !defined(FIXED_POINT) && defined(__aarch64__) && \
    (defined(OPUS_ARM_MAY_HAVE_NEON_INTR) || defined(OPUS_ARM_PRESUME_NEON_INTR))
#define OPUS_ARM_TX_MDCT (1)
#endif
#endif

/* Tables are needed if either C PFA is enabled or ARM Neon TX MDCT is enabled */
#if defined(ENABLE_PFA) || defined(OPUS_ARM_TX_MDCT)
#define NEED_CELT_TX_TABLES (1)
#endif


/* AArch64 with 32-bit pointers (Apple arm64_32, the ILP32 ABI). The assembly
   reads every pointer in the context with a 64-bit load and uses the stride
   as a 64-bit register, so each pointer gets a zero-extended 8-byte slot and
   the stride is passed as a 64-bit integer. Pointer arguments need nothing:
   the ABI zero-extends them in registers. */
#if defined(__aarch64__) && !defined(__LP64__)
#define OPUS_TX_ILP32 (1)
typedef opus_int64 opus_tx_stride;
#define OPUS_TX_FIELD(type, name) union { type name; opus_uint64 name##_slot; }
#define OPUS_TX_WIDEN(ctx, name) ((ctx).name##_slot = (opus_uint32)(size_t)(ctx).name)
#else
typedef ptrdiff_t opus_tx_stride;
#define OPUS_TX_FIELD(type, name) type name
#define OPUS_TX_WIDEN(ctx, name) ((void)0)
#endif
/* Call after copying or changing a context that the assembly will read. */
#define OPUS_TX_WIDEN_ALL(ctx) (OPUS_TX_WIDEN(ctx, map), OPUS_TX_WIDEN(ctx, exp), \
   OPUS_TX_WIDEN(ctx, tmp), OPUS_TX_WIDEN(ctx, sub), OPUS_TX_WIDEN(ctx, fn))

typedef struct OpusTXContext OpusTXContext;
typedef void (*opus_tx_fn)(const OpusTXContext *s, void *out, void *in,
                           opus_tx_stride stride ARG_FIXED(int downshift));

/* Mirror of the part of FFmpeg's AVTXContext the assembly reads. The field
   offsets are part of the asm ABI: len@0, inv@4, map@8, exp@16, tmp@24,
   sub@32, fn@40 (LP64). */
struct OpusTXContext {
   opus_int32 len;             /* Length of the transform */
   opus_int32 inv;             /* If transform is inverse */
   OPUS_TX_FIELD(const opus_int16 *, map);    /* Lookup table(s); int16 (max index 1920 < 2^15) */
   OPUS_TX_FIELD(const void *, exp);          /* Pre-baked multiplication factors */
   OPUS_TX_FIELD(void *, tmp);                /* Temporary buffer, if needed */
   OPUS_TX_FIELD(const OpusTXContext *, sub); /* Subtransform context */
   OPUS_TX_FIELD(opus_tx_fn, fn);             /* Function for the subtransform (fn[0]) */
};


#if defined(NEED_CELT_TX_TABLES)

#include "opus_types.h"
#include "kiss_fft.h"

extern const opus_int16 celt_tx_mdct_map_120[120];
extern const opus_int16 celt_tx_pfa_map_60[60];
extern const opus_int16 celt_tx_p2_map_4[4];
extern const opus_int16 celt_tx_mdct_map_240[240];
extern const opus_int16 celt_tx_pfa_map_120[120];
extern const opus_int16 celt_tx_p2_map_8[8];
extern const opus_int16 celt_tx_mdct_map_480[480];
extern const opus_int16 celt_tx_pfa_map_240[240];
extern const opus_int16 celt_tx_p2_map_16[16];
extern const opus_int16 celt_tx_mdct_map_960[960];
extern const opus_int16 celt_tx_pfa_map_480[480];
extern const opus_int16 celt_tx_p2_map_32[32];
#ifdef ENABLE_QEXT
extern const opus_int16 celt_tx_mdct_map_1920[1920];
extern const opus_int16 celt_tx_pfa_map_960[960];
extern const opus_int16 celt_tx_p2_map_64[64];
#endif
#if defined(CUSTOM_MODES)
extern const opus_int16 celt_tx_mdct_map_64[64];
extern const opus_int16 celt_tx_mdct_map_128[128];
extern const opus_int16 celt_tx_mdct_map_256[256];
extern const opus_int16 celt_tx_mdct_map_512[512];
extern const opus_int16 celt_tx_mdct_map_1024[1024];
#endif


extern const kiss_twiddle_scalar celt_tx_tab_53[12];
extern const kiss_twiddle_scalar celt_tx_tab_32[9];
extern const kiss_twiddle_scalar celt_tx_tab_64[17];
#if defined(CUSTOM_MODES)
extern const kiss_twiddle_scalar celt_tx_tab_128[33];
extern const kiss_twiddle_scalar celt_tx_tab_256[65];
extern const kiss_twiddle_scalar celt_tx_tab_512[129];
#endif
#endif /* NEED_CELT_TX_TABLES */

#endif /* CELT_TX_TABLES_H */

/* Copyright (c) 2026 Xiph.Org Foundation */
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

/* Checks the kernels for 4-bit weights against a scalar version written from the description
   of the format, and against the 8-bit kernels given the same weights. Also checks that
   linear_init() tells the two formats apart. */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <stdio.h>
#include <math.h>
#include "nnet.h"
#include "cpu_support.h"

#define MAX_ROWS 128
#define MAX_COLS 2048

/* What the weights and the input are filled with. */
#define FILL_RANDOM 0
#define FILL_MAX    1
#define FILL_MIN    2
#define FILL_MIXED  3
/* Random input that goes past [-1, 1], where the 8-bit kernels disagree between architectures. */
#define FILL_BEYOND 4
/* Input that is all below -1. It saturates to -128, which with the largest weights is as far
   as the sums that the kernels keep in 16 bits can go. */
#define FILL_BELOW  5

static opus_uint32 rand_state = 0x2545F491;

static int rand_range(int lo, int hi)
{
   rand_state = rand_state*1664525 + 1013904223;
   return lo + (int)((rand_state>>8)%(opus_uint32)(hi-lo+1));
}

static opus_int8 w[MAX_ROWS*MAX_COLS];
static opus_int8 w8[MAX_ROWS*MAX_COLS];
static opus_uint8 w4[MAX_ROWS*MAX_COLS/2];
static float x[MAX_COLS];
static int xq[MAX_COLS];
static float ones[MAX_ROWS];
static float scale[MAX_ROWS];
static float bias[MAX_ROWS];
static float subias[MAX_ROWS];
static float out[MAX_ROWS];
static float tmp[MAX_ROWS];
static int ref[MAX_ROWS];

/* Enough to see what is going on without printing every case that a broken kernel fails. */
static int reports_left = 8;

static int check_exact(const float *y, int rows, int cols, int fill, const char *what, int arch)
{
   int i;
   for (i=0;i<rows;i++) {
      if (y[i] != (float)ref[i]) {
         if (reports_left-- > 0) fprintf(stderr, "%s, arch %d, %dx%d, fill %d: row %d is %f instead of %d\n",
               what, arch, rows, cols, fill, i, y[i], ref[i]);
         return 1;
      }
   }
   return 0;
}

static int test_kernel(int rows, int cols, int wfill, int xfill, int max_arch)
{
   int i, j, k;
   int arch;
   int ret = 0;
   opus_int8 *p8;
   opus_uint8 *p4;
   LinearLayer l4, l8, l4s;
   WeightArray arrays[8];

   for (i=0;i<rows*cols;i++) {
      if (wfill == FILL_MAX) w[i] = 7;
      else if (wfill == FILL_MIN) w[i] = -8;
      else if (wfill == FILL_MIXED) w[i] = (i&1) ? 7 : -8;
      else w[i] = rand_range(-8, 7);
   }
   for (j=0;j<cols;j++) {
      if (xfill == FILL_MAX) xq[j] = 127;
      else if (xfill == FILL_MIN) xq[j] = -127;
      else if (xfill == FILL_MIXED) xq[j] = (j&2) ? 127 : -127;
      else if (xfill == FILL_BEYOND) xq[j] = rand_range(-200, 200);
      else if (xfill == FILL_BELOW) xq[j] = -200;
      else xq[j] = rand_range(-127, 127);
      /* 127 times this rounds back to the integer no matter how the kernel rounds. */
      x[j] = xq[j]/127.f;
      /* The 4-bit kernels saturate. */
      if (xq[j] > 127) xq[j] = 127;
      if (xq[j] < -128) xq[j] = -128;
   }
   /* Both layouts go through the matrix in blocks of 8 rows by 4 columns. */
   p8 = w8;
   p4 = w4;
   for (i=0;i<rows;i+=8) {
      for (j=0;j<cols;j+=4) {
         for (k=0;k<32;k++) *p8++ = w[(i+k/4)*cols + j+k%4];
         for (k=0;k<16;k++) *p4++ = (w[(i+k/4)*cols + j+k%4]+8) | ((w[(i+4+k/4)*cols + j+k%4]&0xF)<<4);
      }
   }
   for (i=0;i<rows;i++) {
      int wsum = 0;
      ref[i] = 0;
      for (j=0;j<cols;j++) {
         ref[i] += w[i*cols+j]*xq[j];
         wsum += w[i*cols+j];
      }
      ones[i] = 1;
      /* With a scale of 1 this makes the 8-bit kernels that use unsigned inputs exact too. */
      subias[i] = -127.f*wsum;
      scale[i] = rand_range(1, 1000)*1e-4f;
      bias[i] = rand_range(-1000, 1000)*1e-3f;
   }

   arrays[0].name = "weights4"; arrays[0].type = WEIGHT_TYPE_int4; arrays[0].size = rows*cols/2; arrays[0].data = w4;
   arrays[1].name = "weights8"; arrays[1].type = WEIGHT_TYPE_int8; arrays[1].size = rows*cols; arrays[1].data = w8;
   arrays[2].name = "ones"; arrays[2].type = WEIGHT_TYPE_float; arrays[2].size = rows*sizeof(float); arrays[2].data = ones;
   arrays[3].name = "scale"; arrays[3].type = WEIGHT_TYPE_float; arrays[3].size = rows*sizeof(float); arrays[3].data = scale;
   arrays[4].name = "bias"; arrays[4].type = WEIGHT_TYPE_float; arrays[4].size = rows*sizeof(float); arrays[4].data = bias;
   arrays[5].name = "subias"; arrays[5].type = WEIGHT_TYPE_float; arrays[5].size = rows*sizeof(float); arrays[5].data = subias;
   arrays[6].name = NULL; arrays[6].type = 0; arrays[6].size = 0; arrays[6].data = NULL;

   if (linear_init(&l4, arrays, NULL, NULL, "weights4", NULL, NULL, NULL, "ones", cols, rows)
    || linear_init(&l8, arrays, NULL, "subias", "weights8", NULL, NULL, NULL, "ones", cols, rows)
    || linear_init(&l4s, arrays, "bias", NULL, "weights4", NULL, NULL, NULL, "scale", cols, rows)) {
      fprintf(stderr, "linear_init() failed for %dx%d\n", rows, cols);
      return 1;
   }
   if (l4.weights != NULL || l4.weights_int4 != w4 || l8.weights != w8 || l8.weights_int4 != NULL) {
      fprintf(stderr, "linear_init() mixed up the weight formats\n");
      return 1;
   }

   /* One more than the best arch is the plain C entry point. */
   for (arch=0;arch<=max_arch+1;arch++) {
      if (arch <= max_arch) compute_linear(&l4, out, x, arch);
      else compute_linear_c(&l4, out, x);
      ret |= check_exact(out, rows, cols, wfill*10+xfill, "4-bit kernel", arch);

      if (xfill < FILL_BEYOND) {
         if (arch <= max_arch) compute_linear(&l8, out, x, arch);
         else compute_linear_c(&l8, out, x);
         ret |= check_exact(out, rows, cols, wfill*10+xfill, "8-bit kernel", arch);
      }

      /* The scale and the bias have to be applied the way the 8-bit path does it. */
      if (arch <= max_arch) compute_linear(&l4s, tmp, x, arch);
      else compute_linear_c(&l4s, tmp, x);
      for (i=0;i<rows;i++) {
         float expected = scale[i]*(float)ref[i] + bias[i];
         if (fabs(tmp[i]-expected) > 1e-5f*(1+fabs(expected))) {
            if (reports_left-- > 0) fprintf(stderr, "4-bit kernel with scale and bias, arch %d, %dx%d: row %d is %f instead of %f\n",
                  arch, rows, cols, i, tmp[i], expected);
            ret = 1;
            break;
         }
      }
   }
   return ret;
}

static int test_init(void)
{
   int ret = 0;
   LinearLayer layer;
   WeightArray arrays[7];
   static const int idx[2] = {1, 0};
   static float f[8];
   static opus_int8 data[64];

   arrays[0].name = "int4_16"; arrays[0].type = WEIGHT_TYPE_int4; arrays[0].size = 16; arrays[0].data = data;
   arrays[1].name = "int4_32"; arrays[1].type = WEIGHT_TYPE_int4; arrays[1].size = 32; arrays[1].data = data;
   arrays[2].name = "int8_32"; arrays[2].type = WEIGHT_TYPE_int8; arrays[2].size = 32; arrays[2].data = data;
   arrays[3].name = "scale"; arrays[3].type = WEIGHT_TYPE_float; arrays[3].size = 8*sizeof(float); arrays[3].data = f;
   arrays[4].name = "idx"; arrays[4].type = WEIGHT_TYPE_int; arrays[4].size = sizeof(idx); arrays[4].data = idx;
   arrays[5].name = "int4_24"; arrays[5].type = WEIGHT_TYPE_int4; arrays[5].size = 24; arrays[5].data = data;
   arrays[6].name = NULL; arrays[6].type = 0; arrays[6].size = 0; arrays[6].data = NULL;

#define EXPECT(call, expected, what) \
   if ((call) != (expected)) { fprintf(stderr, "linear_init(): %s\n", what); ret = 1; }

   EXPECT(linear_init(&layer, arrays, NULL, NULL, "int4_16", NULL, NULL, NULL, "scale", 4, 8), 0,
         "rejected 4-bit weights of the right size");
   EXPECT(layer.weights == NULL && layer.weights_int4 != NULL, 1, "4-bit weights ended up in the wrong field");
   EXPECT(linear_init(&layer, arrays, NULL, NULL, "int8_32", NULL, NULL, NULL, "scale", 4, 8), 0,
         "rejected 8-bit weights of the right size");
   EXPECT(layer.weights != NULL && layer.weights_int4 == NULL, 1, "8-bit weights ended up in the wrong field");
   EXPECT(linear_init(&layer, arrays, NULL, NULL, "int4_32", NULL, NULL, NULL, "scale", 4, 8), 1,
         "accepted 4-bit weights with the size of 8-bit ones");
   EXPECT(linear_init(&layer, arrays, NULL, NULL, "int4_16", NULL, NULL, NULL, "scale", 8, 8), 1,
         "accepted 4-bit weights that are too short");
   EXPECT(linear_init(&layer, arrays, NULL, NULL, "int4_24", NULL, NULL, NULL, "scale", 6, 8), 1,
         "accepted 4-bit weights for a width that is not a multiple of 4");
   /* Only layers with 8-bit weights need the SU bias. */
   EXPECT(linear_init(&layer, arrays, NULL, "missing", "int4_16", NULL, NULL, NULL, "scale", 4, 8), 0,
         "asked for the SU bias of a 4-bit layer");
   EXPECT(linear_init(&layer, arrays, NULL, "missing", "int8_32", NULL, NULL, NULL, "scale", 4, 8), 1,
         "did not ask for the SU bias of an 8-bit layer");
   /* Sparse layers only exist with 8-bit weights. */
   EXPECT(linear_init(&layer, arrays, NULL, NULL, "int8_32", NULL, "idx", NULL, "scale", 4, 8), 0,
         "rejected a sparse 8-bit layer");
   EXPECT(linear_init(&layer, arrays, NULL, NULL, "int4_16", NULL, "idx", NULL, "scale", 4, 8), 1,
         "accepted a sparse 4-bit layer");
   EXPECT(linear_init(&layer, arrays, NULL, NULL, "int4_32", NULL, "idx", NULL, "scale", 4, 8), 1,
         "accepted a sparse 4-bit layer with the size of an 8-bit one");
   return ret;
}

int main(void)
{
   static const int sizes[][2] = {
      {8, 4}, {8, 8}, {8, 12}, {16, 28}, {16, 32}, {24, 36}, {40, 60}, {8, 64}, {16, 68}, {40, 128},
      {8, 132}, {128, 256}, {16, 260}, {128, 688}, {8, 1020}, {8, 2044}, {16, 2048}
   };
   int i, wfill, xfill;
   int ret;
   int max_arch = opus_select_arch();

   ret = test_init();
   for (i=0;i<(int)(sizeof(sizes)/sizeof(sizes[0]));i++) {
      for (wfill=FILL_RANDOM;wfill<=FILL_MIXED;wfill++) {
         for (xfill=FILL_RANDOM;xfill<=FILL_BELOW;xfill++) {
            ret |= test_kernel(sizes[i][0], sizes[i][1], wfill, xfill, max_arch);
         }
      }
   }
   if (ret) {
      fprintf(stderr, "4-bit weight tests FAILED\n");
      return 1;
   }
   printf("4-bit weight tests passed (arch 0 to %d and C)\n", max_arch);
   return 0;
}

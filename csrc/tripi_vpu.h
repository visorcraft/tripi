#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(default)
#endif

/* VPU codec FourCC selectors for Linlon amvx (/dev/video0) */
#define TRIPI_VPU_CODEC_H264 0x34363248u  /* 'H264' */
#define TRIPI_VPU_CODEC_HEVC 0x43564548u  /* 'HEVC' */
#define TRIPI_VPU_CODEC_VP8  0x30385056u  /* 'VP80' */
#define TRIPI_VPU_CODEC_VP9  0x30395056u  /* 'VP90' */
#define TRIPI_VPU_CODEC_AV1  0x31305641u  /* 'AV01' */

/* Output pixel format FourCCs supported natively by Linlon amvx capture queue */
#define TRIPI_VPU_FMT_RGBM   0x4D424752u  /* 'RGBM' (24-bit RGB 8-8-8 3-planar CHW) */
#define TRIPI_VPU_FMT_RGB3   0x33424752u  /* 'RGB3' (24-bit RGB 8-8-8 packed HWC) */
#define TRIPI_VPU_FMT_NM12   0x32314D4Eu  /* 'NM12' (YUV420 NV12 2-planar non-contiguous) */
#define TRIPI_VPU_FMT_NV12   0x3231564Eu  /* 'NV12' (YUV420 NV12 1-planar) */

/* Explicit DMA-BUF capture slot lifetime state machine:
 *   QUEUED -> DECODER_OWNED -> DEQUEUED -> CONSUMER_OWNED -> RELEASED -> QUEUED
 */
typedef enum {
    TRIPI_VPU_BUF_FREE           = 0,
    TRIPI_VPU_BUF_QUEUED         = 1,
    TRIPI_VPU_BUF_DECODER_OWNED  = 2,
    TRIPI_VPU_BUF_DEQUEUED       = 3,
    TRIPI_VPU_BUF_CONSUMER_OWNED = 4,
    TRIPI_VPU_BUF_RELEASED       = 5,
} TriPiVpuBufState;

typedef enum {
    TRIPI_VPU_CS_BT709 = 0,
    TRIPI_VPU_CS_BT601 = 1,
} TriPiVpuColorSpace;

typedef struct TriPiVpuDecoder TriPiVpuDecoder;

typedef struct {
    int      buf_index;
    uint32_t pixfmt;
    uint32_t width;
    uint32_t height;
    uint32_t num_planes;
    int      dmabuf_fd[3];     /* Exported Linux DMA-BUF fds (VIDIOC_EXPBUF); -1 if unused */
    uint32_t stride[3];        /* Bytes per line per plane */
    uint32_t bytesused[3];     /* Valid byte length per plane */
    uint32_t data_offset[3];   /* Byte offset within plane buffer */
    void    *plane_va[3];      /* Mapped host VA for CPU/NEON access (synced via DMA_BUF_IOCTL_SYNC) */
    uint64_t timestamp_us;     /* Presentation timestamp carried through V4L2 buffer timestamp */
    uint32_t crop_x;           /* Active compose crop rectangle (from VIDIOC_G_SELECTION) */
    uint32_t crop_y;
    uint32_t crop_w;
    uint32_t crop_h;
    uint32_t colorspace;       /* TriPiVpuColorSpace (BT709 or BT601) */
    uint32_t full_range;       /* 0 = limited range (16..235), 1 = full range (0..255) */
    uint32_t generation;       /* Capture queue generation (increments on resolution change) */
    uint32_t is_keyframe;      /* 1 if V4L2_BUF_FLAG_KEYFRAME */
    uint32_t is_last;          /* 1 if V4L2_BUF_FLAG_LAST */
    uint32_t res_changed;      /* 1 if a dynamic resolution change preceded this frame */
} TriPiVpuFrame;

typedef struct {
    uint64_t frames_submitted;
    uint64_t frames_dequeued;
    uint64_t frames_released;
    uint64_t res_changes;
    uint64_t eos_events;
    uint32_t cap_generation;
    uint32_t width;
    uint32_t height;
    uint32_t cap_pixfmt;
    uint32_t n_cap_bufs;
    uint32_t in_use_cap_bufs;
} TriPiVpuStats;

/* DSO ABI version handshake (checked by tripi_bind_vpu_ops). */
uint32_t tripi_vpu_abi_version(void);

/* Open and configure a Linlon VPU V4L2 M2M hardware decoder (default dev_path="/dev/video0").
 * preferred_out_fmt: TRIPI_VPU_FMT_RGBM (recommended), RGB3, or NM12.
 */
TriPiVpuDecoder *tripi_vpu_open(
    const char *dev_path,
    uint32_t codec_fourcc,
    uint32_t preferred_out_fmt,
    uint32_t init_width,
    uint32_t init_height
);

void tripi_vpu_close(TriPiVpuDecoder *dec);

/* Submit one compressed bitstream access unit with explicit presentation timestamp pts_us
 * (or es_data=NULL / es_len=0 to send V4L2_DEC_CMD_STOP and drain delayed frames).
 * Returns: 1 = frame decoded into *out_frame (slot transitions to DEQUEUED),
 *          0 = need more input or EOS drained,
 *         <0 = negative errno.
 */
int tripi_vpu_decode_ex(
    TriPiVpuDecoder *dec,
    const uint8_t *es_data,
    size_t es_len,
    uint64_t pts_us,
    int timeout_ms,
    TriPiVpuFrame *out_frame
);

/* Convenience wrapper calling tripi_vpu_decode_ex with monotonic sequence timestamp. */
int tripi_vpu_decode(
    TriPiVpuDecoder *dec,
    const uint8_t *es_data,
    size_t es_len,
    int timeout_ms,
    TriPiVpuFrame *out_frame
);

/* Acquire a consumer reference on a dequeued capture buffer (DEQUEUED -> CONSUMER_OWNED).
 * Multiple consumers (CPU / GPU) may acquire before the buffer is returned to V4L2.
 */
int tripi_vpu_acquire_frame(TriPiVpuDecoder *dec, int buf_index, uint32_t generation);

/* Release a consumer reference (CONSUMER_OWNED/DEQUEUED -> RELEASED -> QUEUED).
 * Only requeues to V4L2 (or completes deferred resolution-change realloc) when the last
 * consumer completes. Stale generation releases after a resolution change return 0 safely.
 */
int tripi_vpu_release_frame_gen(TriPiVpuDecoder *dec, int buf_index, uint32_t generation);
int tripi_vpu_release_frame(TriPiVpuDecoder *dec, int buf_index);

/* Query current state-machine state of a capture buffer slot or overall decoder stats. */
TriPiVpuBufState tripi_vpu_buf_state(const TriPiVpuDecoder *dec, int buf_index);
void             tripi_vpu_stats(const TriPiVpuDecoder *dec, TriPiVpuStats *out);

/* Synchronize DMA-BUF CPU cache coherency (start=1 before CPU access, start=0 after CPU access).
 * Distinct from GPU completion fences; propagates kernel ioctl errors directly.
 */
int tripi_vpu_dmabuf_sync(int dmabuf_fd, int start, int write);

/* Fused single-pass crop + bilinear resize + color conversion + mean/std normalize directly
 * from a decoded VPU frame (RGBM / RGB3 / NM12 / NV12) into contiguous CHW FP32 [3, out_h, out_w]:
 *   out[c] = (pixel/255.0f - mean[c]) / std[c].
 * Honors crop_{x,y,w,h}, data_offset, stride, colorspace, and full_range.
 * Pairs DMA_BUF_IOCTL_SYNC START/END on all paths and propagates sync errors.
 */
int tripi_vpu_frame_to_chw_f32(
    const TriPiVpuFrame *frame,
    float *out_chw,
    int out_w,
    int out_h,
    const float mean[3],
    const float std[3]
);

/* Raw packed RGB888 HWC [src_h, src_w, 3] -> resized normalized CHW FP32 [3, out_h, out_w]
 * (shared path for still images decoded on CPU/A520).
 */
void tripi_rgb8_to_chw_f32(
    const uint8_t *rgb,
    int src_w,
    int src_h,
    int src_stride,
    float *out_chw,
    int out_w,
    int out_h,
    const float mean[3],
    const float std[3]
);

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif

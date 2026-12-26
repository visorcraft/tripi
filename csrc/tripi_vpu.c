/*
 * Silicon-native Linlon VPU (amvx / /dev/video0) V4L2 M2M -> DMA-BUF Zero-Copy Decoder
 * for TriPi CIX P1 Engine (Orange Pi 6 Plus, Linux 6.19).
 *
 * Implements an explicit DMA-BUF buffer lifetime state machine:
 *   QUEUED -> DECODER_OWNED -> DEQUEUED -> CONSUMER_OWNED -> RELEASED -> QUEUED
 * with ref-counted consumer release, deferred resolution-change drain+realloc,
 * delayed EOS drain, paired DMA_BUF_IOCTL_SYNC error propagation, compose crop,
 * BT.601/BT.709 limited/full-range color handling, and fused single-pass CHW prep.
 */

#define _GNU_SOURCE
#include "tripi_vpu.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/videodev2.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define VPU_MAX_OUT_BUFS 4
#define VPU_MAX_CAP_BUFS 8
#define VPU_MAX_PLANES   3

typedef struct {
    void             *va[VPU_MAX_PLANES];
    size_t            len[VPU_MAX_PLANES];
    int               dmabuf_fd[VPU_MAX_PLANES];
    TriPiVpuBufState  state;
    int               consumer_refs;
    uint32_t          generation;
} VpuBufSlot;

struct TriPiVpuDecoder {
    pthread_mutex_t mu;
    int             fd;
    uint32_t        codec_fourcc;
    uint32_t        preferred_fmt;
    uint32_t        cap_pixfmt;
    uint32_t        width;
    uint32_t        height;
    uint32_t        crop_x;
    uint32_t        crop_y;
    uint32_t        crop_w;
    uint32_t        crop_h;
    uint32_t        colorspace;
    uint32_t        full_range;
    uint32_t        cap_nplanes;
    uint32_t        cap_stride[VPU_MAX_PLANES];
    uint32_t        cap_sizeimage[VPU_MAX_PLANES];
    uint32_t        out_sizeimage;

    uint32_t        n_out_bufs;
    uint32_t        n_cap_bufs;
    VpuBufSlot      out_bufs[VPU_MAX_OUT_BUFS];
    VpuBufSlot      cap_bufs[VPU_MAX_CAP_BUFS];

    int             out_streaming;
    int             cap_streaming;
    int             eos_sent;
    int             eos_seen;
    int             pending_res_change;
    int             res_changed_flag;
    uint32_t        cap_generation;
    uint64_t        frame_seq;

    uint64_t        frames_submitted;
    uint64_t        frames_dequeued;
    uint64_t        frames_released;
    uint64_t        res_changes;
    uint64_t        eos_events;
};

static int xioctl(int fd, unsigned long req, void *arg) {
    int r;
    do {
        r = ioctl(fd, req, arg);
    } while (r == -1 && errno == EINTR);
    return (r == -1) ? -errno : 0;
}

int tripi_vpu_dmabuf_sync(int dmabuf_fd, int start, int write) {
    if (dmabuf_fd < 0) return 0;
    struct dma_buf_sync sync;
    memset(&sync, 0, sizeof(sync));
    sync.flags = (start ? DMA_BUF_SYNC_START : DMA_BUF_SYNC_END) |
                 (write ? DMA_BUF_SYNC_WRITE : DMA_BUF_SYNC_READ);
    return xioctl(dmabuf_fd, DMA_BUF_IOCTL_SYNC, &sync);
}

static void unmap_buf_pool(VpuBufSlot *pool, uint32_t nbufs, uint32_t nplanes) {
    for (uint32_t i = 0; i < nbufs; i++) {
        for (uint32_t p = 0; p < nplanes && p < VPU_MAX_PLANES; p++) {
            if (pool[i].va[p] && pool[i].va[p] != MAP_FAILED && pool[i].len[p] > 0) {
                munmap(pool[i].va[p], pool[i].len[p]);
            }
            if (pool[i].dmabuf_fd[p] >= 0) {
                close(pool[i].dmabuf_fd[p]);
            }
            pool[i].va[p]        = NULL;
            pool[i].len[p]       = 0;
            pool[i].dmabuf_fd[p] = -1;
        }
        pool[i].state         = TRIPI_VPU_BUF_FREE;
        pool[i].consumer_refs = 0;
    }
}

static uint32_t count_in_use_cap_locked(const TriPiVpuDecoder *dec) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < dec->n_cap_bufs; i++) {
        TriPiVpuBufState st = dec->cap_bufs[i].state;
        if (st == TRIPI_VPU_BUF_DEQUEUED || st == TRIPI_VPU_BUF_CONSUMER_OWNED ||
            dec->cap_bufs[i].consumer_refs > 0) {
            n++;
        }
    }
    return n;
}

static void release_capture_buffers_locked(TriPiVpuDecoder *dec) {
    if (dec->cap_streaming) {
        enum v4l2_buf_type t = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        xioctl(dec->fd, VIDIOC_STREAMOFF, &t);
        dec->cap_streaming = 0;
    }
    unmap_buf_pool(dec->cap_bufs, dec->n_cap_bufs, VPU_MAX_PLANES);
    dec->n_cap_bufs = 0;
    struct v4l2_requestbuffers req;
    memset(&req, 0, sizeof(req));
    req.count  = 0;
    req.type   = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    req.memory = V4L2_MEMORY_MMAP;
    xioctl(dec->fd, VIDIOC_REQBUFS, &req);
}

static void query_capture_selection_locked(TriPiVpuDecoder *dec) {
    dec->crop_x = 0;
    dec->crop_y = 0;
    dec->crop_w = dec->width;
    dec->crop_h = dec->height;

    struct v4l2_selection sel;
    memset(&sel, 0, sizeof(sel));
    sel.type   = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    sel.target = V4L2_SEL_TGT_COMPOSE;
    if (xioctl(dec->fd, VIDIOC_G_SELECTION, &sel) != 0) {
        memset(&sel, 0, sizeof(sel));
        sel.type   = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        sel.target = V4L2_SEL_TGT_COMPOSE;
        if (xioctl(dec->fd, VIDIOC_G_SELECTION, &sel) != 0) return;
    }
    if (sel.r.width > 0 && sel.r.height > 0 &&
        sel.r.left >= 0 && sel.r.top >= 0 &&
        (uint32_t)sel.r.left + sel.r.width  <= dec->width &&
        (uint32_t)sel.r.top  + sel.r.height <= dec->height) {
        dec->crop_x = (uint32_t)sel.r.left;
        dec->crop_y = (uint32_t)sel.r.top;
        dec->crop_w = sel.r.width;
        dec->crop_h = sel.r.height;
    }
}

static int setup_capture_queue_locked(TriPiVpuDecoder *dec, int renegotiate) {
    if (renegotiate) {
        release_capture_buffers_locked(dec);
    }

    struct v4l2_format fmt;
    memset(&fmt, 0, sizeof(fmt));
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    int rc = xioctl(dec->fd, VIDIOC_G_FMT, &fmt);
    if (rc < 0) return rc;

    uint32_t try_fmts[4] = {
        dec->preferred_fmt,
        TRIPI_VPU_FMT_RGBM,
        TRIPI_VPU_FMT_RGB3,
        TRIPI_VPU_FMT_NM12,
    };
    int set_ok = 0;
    for (int f = 0; f < 4; f++) {
        uint32_t pf = try_fmts[f];
        if (!pf) continue;
        struct v4l2_format cand = fmt;
        cand.fmt.pix_mp.pixelformat = pf;
        if (!renegotiate) {
            cand.fmt.pix_mp.width  = dec->width;
            cand.fmt.pix_mp.height = dec->height;
        }
        cand.fmt.pix_mp.num_planes = (pf == TRIPI_VPU_FMT_RGBM) ? 3 :
                                     (pf == TRIPI_VPU_FMT_NM12) ? 2 : 1;
        memset(cand.fmt.pix_mp.plane_fmt, 0, sizeof(cand.fmt.pix_mp.plane_fmt));
        if (xioctl(dec->fd, VIDIOC_S_FMT, &cand) == 0 && cand.fmt.pix_mp.pixelformat == pf) {
            fmt = cand;
            set_ok = 1;
            break;
        }
    }
    if (!set_ok) {
        rc = xioctl(dec->fd, VIDIOC_G_FMT, &fmt);
        if (rc < 0) return rc;
    }

    dec->cap_pixfmt  = fmt.fmt.pix_mp.pixelformat;
    dec->width       = fmt.fmt.pix_mp.width;
    dec->height      = fmt.fmt.pix_mp.height;
    dec->cap_nplanes = fmt.fmt.pix_mp.num_planes;
    if (dec->cap_nplanes < 1) dec->cap_nplanes = 1;
    if (dec->cap_nplanes > VPU_MAX_PLANES) dec->cap_nplanes = VPU_MAX_PLANES;
    for (uint32_t p = 0; p < dec->cap_nplanes; p++) {
        dec->cap_stride[p]    = fmt.fmt.pix_mp.plane_fmt[p].bytesperline;
        dec->cap_sizeimage[p] = fmt.fmt.pix_mp.plane_fmt[p].sizeimage;
    }

    /* Extract colorimetry & quantization range from negotiated V4L2 format */
    uint32_t cs = fmt.fmt.pix_mp.colorspace;
    dec->colorspace = (cs == V4L2_COLORSPACE_SMPTE170M || cs == V4L2_COLORSPACE_470_SYSTEM_M ||
                       cs == V4L2_COLORSPACE_470_SYSTEM_BG || cs == V4L2_COLORSPACE_JPEG)
                      ? TRIPI_VPU_CS_BT601 : TRIPI_VPU_CS_BT709;
    dec->full_range = (fmt.fmt.pix_mp.quantization == V4L2_QUANTIZATION_FULL_RANGE ||
                       cs == V4L2_COLORSPACE_JPEG) ? 1u : 0u;
    query_capture_selection_locked(dec);

    /* Respect driver's V4L2_CID_MIN_BUFFERS_FOR_CAPTURE when available */
    uint32_t req_cnt = 4;
    struct v4l2_control ctrl;
    memset(&ctrl, 0, sizeof(ctrl));
    ctrl.id = V4L2_CID_MIN_BUFFERS_FOR_CAPTURE;
    if (xioctl(dec->fd, VIDIOC_G_CTRL, &ctrl) == 0 && ctrl.value > 0) {
        req_cnt = (uint32_t)ctrl.value + 2u;
        if (req_cnt > VPU_MAX_CAP_BUFS) req_cnt = VPU_MAX_CAP_BUFS;
    }

    struct v4l2_requestbuffers req;
    memset(&req, 0, sizeof(req));
    req.count  = req_cnt;
    req.type   = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    req.memory = V4L2_MEMORY_MMAP;
    rc = xioctl(dec->fd, VIDIOC_REQBUFS, &req);
    if (rc < 0) return rc;
    if (req.count == 0) return -ENOMEM;
    dec->n_cap_bufs = (req.count > VPU_MAX_CAP_BUFS) ? VPU_MAX_CAP_BUFS : req.count;
    dec->cap_generation++;

    for (uint32_t i = 0; i < dec->n_cap_bufs; i++) {
        for (int p = 0; p < VPU_MAX_PLANES; p++) dec->cap_bufs[i].dmabuf_fd[p] = -1;
        dec->cap_bufs[i].state         = TRIPI_VPU_BUF_FREE;
        dec->cap_bufs[i].consumer_refs = 0;
        dec->cap_bufs[i].generation    = dec->cap_generation;

        struct v4l2_buffer buf;
        struct v4l2_plane planes[VPU_MAX_PLANES];
        memset(&buf, 0, sizeof(buf));
        memset(planes, 0, sizeof(planes));
        buf.type     = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        buf.memory   = V4L2_MEMORY_MMAP;
        buf.index    = i;
        buf.length   = dec->cap_nplanes;
        buf.m.planes = planes;
        rc = xioctl(dec->fd, VIDIOC_QUERYBUF, &buf);
        if (rc < 0) { release_capture_buffers_locked(dec); return rc; }

        for (uint32_t p = 0; p < dec->cap_nplanes; p++) {
            void *va = mmap(NULL, planes[p].length, PROT_READ | PROT_WRITE, MAP_SHARED,
                            dec->fd, planes[p].m.mem_offset);
            if (va == MAP_FAILED) {
                int err = -errno;
                release_capture_buffers_locked(dec);
                return err;
            }
            dec->cap_bufs[i].va[p]  = va;
            dec->cap_bufs[i].len[p] = planes[p].length;

            /* Export zero-copy Linux DMA-BUF fd for direct NPU / GPU / CPU import */
            struct v4l2_exportbuffer exp;
            memset(&exp, 0, sizeof(exp));
            exp.type  = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
            exp.index = i;
            exp.plane = p;
            exp.flags = O_CLOEXEC | O_RDWR;
            if (xioctl(dec->fd, VIDIOC_EXPBUF, &exp) == 0) {
                dec->cap_bufs[i].dmabuf_fd[p] = exp.fd;
            }
        }

        /* Queue capture buffer immediately: FREE -> QUEUED */
        memset(&buf, 0, sizeof(buf));
        memset(planes, 0, sizeof(planes));
        buf.type     = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        buf.memory   = V4L2_MEMORY_MMAP;
        buf.index    = i;
        buf.length   = dec->cap_nplanes;
        buf.m.planes = planes;
        rc = xioctl(dec->fd, VIDIOC_QBUF, &buf);
        if (rc < 0) { release_capture_buffers_locked(dec); return rc; }
        dec->cap_bufs[i].state = TRIPI_VPU_BUF_QUEUED;
    }

    enum v4l2_buf_type t = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    rc = xioctl(dec->fd, VIDIOC_STREAMON, &t);
    if (rc < 0) { release_capture_buffers_locked(dec); return rc; }
    dec->cap_streaming      = 1;
    dec->pending_res_change = 0;
    for (uint32_t i = 0; i < dec->n_cap_bufs; i++) {
        if (dec->cap_bufs[i].state == TRIPI_VPU_BUF_QUEUED) {
            dec->cap_bufs[i].state = TRIPI_VPU_BUF_DECODER_OWNED;
        }
    }
    if (renegotiate) {
        dec->res_changes++;
        dec->res_changed_flag = 1;
    }
    return 0;
}

TriPiVpuDecoder *tripi_vpu_open(
    const char *dev_path,
    uint32_t codec_fourcc,
    uint32_t preferred_out_fmt,
    uint32_t init_width,
    uint32_t init_height
) {
    if (!dev_path || !dev_path[0]) dev_path = "/dev/video0";
    int fd = open(dev_path, O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return NULL;

    TriPiVpuDecoder *dec = (TriPiVpuDecoder *)calloc(1, sizeof(TriPiVpuDecoder));
    if (!dec) { close(fd); return NULL; }
    pthread_mutex_init(&dec->mu, NULL);
    dec->fd            = fd;
    dec->codec_fourcc  = codec_fourcc ? codec_fourcc : TRIPI_VPU_CODEC_H264;
    dec->preferred_fmt = preferred_out_fmt ? preferred_out_fmt : TRIPI_VPU_FMT_RGBM;
    dec->width         = (init_width  >= 144u) ? init_width  : 640u;
    dec->height        = (init_height >= 144u) ? init_height : 480u;
    for (int i = 0; i < VPU_MAX_OUT_BUFS; i++)
        for (int p = 0; p < VPU_MAX_PLANES; p++) dec->out_bufs[i].dmabuf_fd[p] = -1;
    for (int i = 0; i < VPU_MAX_CAP_BUFS; i++)
        for (int p = 0; p < VPU_MAX_PLANES; p++) dec->cap_bufs[i].dmabuf_fd[p] = -1;

    /* Subscribe to dynamic source-resolution change + EOS events */
    struct v4l2_event_subscription sub;
    memset(&sub, 0, sizeof(sub));
    sub.type = V4L2_EVENT_SOURCE_CHANGE;
    xioctl(fd, VIDIOC_SUBSCRIBE_EVENT, &sub);
    memset(&sub, 0, sizeof(sub));
    sub.type = V4L2_EVENT_EOS;
    xioctl(fd, VIDIOC_SUBSCRIBE_EVENT, &sub);

    /* Configure compressed OUTPUT_MPLANE bitstream queue */
    struct v4l2_format ofmt;
    memset(&ofmt, 0, sizeof(ofmt));
    ofmt.type                       = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
    ofmt.fmt.pix_mp.width           = dec->width;
    ofmt.fmt.pix_mp.height          = dec->height;
    ofmt.fmt.pix_mp.pixelformat     = dec->codec_fourcc;
    ofmt.fmt.pix_mp.num_planes      = 1;
    ofmt.fmt.pix_mp.plane_fmt[0].sizeimage = 2u << 20; /* 2 MiB max AU */
    if (xioctl(fd, VIDIOC_S_FMT, &ofmt) < 0) {
        tripi_vpu_close(dec);
        return NULL;
    }
    dec->out_sizeimage = ofmt.fmt.pix_mp.plane_fmt[0].sizeimage;
    if (dec->out_sizeimage < (256u << 10)) dec->out_sizeimage = (1u << 20);

    struct v4l2_requestbuffers oreq;
    memset(&oreq, 0, sizeof(oreq));
    oreq.count  = VPU_MAX_OUT_BUFS;
    oreq.type   = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
    oreq.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd, VIDIOC_REQBUFS, &oreq) < 0 || oreq.count == 0) {
        tripi_vpu_close(dec);
        return NULL;
    }
    dec->n_out_bufs = (oreq.count > VPU_MAX_OUT_BUFS) ? VPU_MAX_OUT_BUFS : oreq.count;

    for (uint32_t i = 0; i < dec->n_out_bufs; i++) {
        struct v4l2_buffer buf;
        struct v4l2_plane plane;
        memset(&buf, 0, sizeof(buf));
        memset(&plane, 0, sizeof(plane));
        buf.type     = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
        buf.memory   = V4L2_MEMORY_MMAP;
        buf.index    = i;
        buf.length   = 1;
        buf.m.planes = &plane;
        if (xioctl(fd, VIDIOC_QUERYBUF, &buf) < 0) {
            tripi_vpu_close(dec);
            return NULL;
        }
        void *va = mmap(NULL, plane.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, plane.m.mem_offset);
        if (va == MAP_FAILED) {
            tripi_vpu_close(dec);
            return NULL;
        }
        dec->out_bufs[i].va[0]  = va;
        dec->out_bufs[i].len[0] = plane.length;
        dec->out_bufs[i].state  = TRIPI_VPU_BUF_FREE;
    }

    if (setup_capture_queue_locked(dec, 0) < 0) {
        tripi_vpu_close(dec);
        return NULL;
    }

    enum v4l2_buf_type ot = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
    if (xioctl(fd, VIDIOC_STREAMON, &ot) < 0) {
        tripi_vpu_close(dec);
        return NULL;
    }
    dec->out_streaming = 1;
    return dec;
}

void tripi_vpu_close(TriPiVpuDecoder *dec) {
    if (!dec) return;
    pthread_mutex_lock(&dec->mu);
    if (dec->fd >= 0) {
        if (dec->out_streaming) {
            enum v4l2_buf_type ot = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
            xioctl(dec->fd, VIDIOC_STREAMOFF, &ot);
            dec->out_streaming = 0;
        }
        release_capture_buffers_locked(dec);
        unmap_buf_pool(dec->out_bufs, dec->n_out_bufs, 1);
        close(dec->fd);
        dec->fd = -1;
    }
    pthread_mutex_unlock(&dec->mu);
    pthread_mutex_destroy(&dec->mu);
    free(dec);
}

static void reclaim_done_output_bufs_locked(TriPiVpuDecoder *dec) {
    for (;;) {
        struct v4l2_buffer buf;
        struct v4l2_plane plane;
        memset(&buf, 0, sizeof(buf));
        memset(&plane, 0, sizeof(plane));
        buf.type     = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
        buf.memory   = V4L2_MEMORY_MMAP;
        buf.length   = 1;
        buf.m.planes = &plane;
        if (xioctl(dec->fd, VIDIOC_DQBUF, &buf) < 0) break;
        if (buf.index < dec->n_out_bufs) dec->out_bufs[buf.index].state = TRIPI_VPU_BUF_FREE;
    }
}

static int requeue_cap_slot_locked(TriPiVpuDecoder *dec, int buf_index) {
    VpuBufSlot *s = &dec->cap_bufs[buf_index];
    s->state = TRIPI_VPU_BUF_RELEASED;
    if (dec->pending_res_change) {
        if (count_in_use_cap_locked(dec) == 0) {
            return setup_capture_queue_locked(dec, 1);
        }
        return 0;
    }
    struct v4l2_buffer buf;
    struct v4l2_plane planes[VPU_MAX_PLANES];
    memset(&buf, 0, sizeof(buf));
    memset(planes, 0, sizeof(planes));
    buf.type     = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    buf.memory   = V4L2_MEMORY_MMAP;
    buf.index    = (uint32_t)buf_index;
    buf.length   = dec->cap_nplanes;
    buf.m.planes = planes;
    int rc = xioctl(dec->fd, VIDIOC_QBUF, &buf);
    if (rc == 0) {
        s->state = dec->cap_streaming ? TRIPI_VPU_BUF_DECODER_OWNED : TRIPI_VPU_BUF_QUEUED;
    }
    return rc;
}

int tripi_vpu_acquire_frame(TriPiVpuDecoder *dec, int buf_index, uint32_t generation) {
    if (!dec) return -EINVAL;
    pthread_mutex_lock(&dec->mu);
    if (buf_index < 0 || (uint32_t)buf_index >= dec->n_cap_bufs) {
        pthread_mutex_unlock(&dec->mu);
        return -EINVAL;
    }
    VpuBufSlot *s = &dec->cap_bufs[buf_index];
    if (generation != 0 && s->generation != generation) {
        pthread_mutex_unlock(&dec->mu);
        return -ESTALE;
    }
    if (s->state != TRIPI_VPU_BUF_DEQUEUED && s->state != TRIPI_VPU_BUF_CONSUMER_OWNED) {
        pthread_mutex_unlock(&dec->mu);
        return -EBUSY;
    }
    s->consumer_refs++;
    s->state = TRIPI_VPU_BUF_CONSUMER_OWNED;
    pthread_mutex_unlock(&dec->mu);
    return 0;
}

int tripi_vpu_release_frame_gen(TriPiVpuDecoder *dec, int buf_index, uint32_t generation) {
    if (!dec) return -EINVAL;
    pthread_mutex_lock(&dec->mu);
    if (buf_index < 0 || (uint32_t)buf_index >= dec->n_cap_bufs) {
        pthread_mutex_unlock(&dec->mu);
        return -EINVAL;
    }
    VpuBufSlot *s = &dec->cap_bufs[buf_index];
    if (generation != 0 && s->generation != generation) {
        pthread_mutex_unlock(&dec->mu);
        return 0; /* Stale release from pre-renegotiation generation is a safe no-op */
    }
    if (s->state == TRIPI_VPU_BUF_QUEUED || s->state == TRIPI_VPU_BUF_DECODER_OWNED ||
        s->state == TRIPI_VPU_BUF_FREE) {
        pthread_mutex_unlock(&dec->mu);
        return 0;
    }
    if (s->consumer_refs > 0) {
        s->consumer_refs--;
        if (s->consumer_refs > 0) {
            pthread_mutex_unlock(&dec->mu);
            return 0;
        }
    }
    dec->frames_released++;
    int rc = requeue_cap_slot_locked(dec, buf_index);
    pthread_mutex_unlock(&dec->mu);
    return rc;
}

int tripi_vpu_release_frame(TriPiVpuDecoder *dec, int buf_index) {
    return tripi_vpu_release_frame_gen(dec, buf_index, 0);
}

TriPiVpuBufState tripi_vpu_buf_state(const TriPiVpuDecoder *dec, int buf_index) {
    if (!dec) return TRIPI_VPU_BUF_FREE;
    TriPiVpuDecoder *m = (TriPiVpuDecoder *)dec;
    pthread_mutex_lock(&m->mu);
    TriPiVpuBufState st = TRIPI_VPU_BUF_FREE;
    if (buf_index >= 0 && (uint32_t)buf_index < m->n_cap_bufs) {
        st = m->cap_bufs[buf_index].state;
    }
    pthread_mutex_unlock(&m->mu);
    return st;
}

void tripi_vpu_stats(const TriPiVpuDecoder *dec, TriPiVpuStats *out) {
    if (!dec || !out) return;
    memset(out, 0, sizeof(*out));
    TriPiVpuDecoder *m = (TriPiVpuDecoder *)dec;
    pthread_mutex_lock(&m->mu);
    out->frames_submitted = m->frames_submitted;
    out->frames_dequeued  = m->frames_dequeued;
    out->frames_released  = m->frames_released;
    out->res_changes      = m->res_changes;
    out->eos_events       = m->eos_events;
    out->cap_generation   = m->cap_generation;
    out->width            = m->width;
    out->height           = m->height;
    out->cap_pixfmt       = m->cap_pixfmt;
    out->n_cap_bufs       = m->n_cap_bufs;
    out->in_use_cap_bufs  = count_in_use_cap_locked(m);
    pthread_mutex_unlock(&m->mu);
}

int tripi_vpu_decode_ex(
    TriPiVpuDecoder *dec,
    const uint8_t *es_data,
    size_t es_len,
    uint64_t pts_us,
    int timeout_ms,
    TriPiVpuFrame *out_frame
) {
    if (!dec || !out_frame) return -EINVAL;
    memset(out_frame, 0, sizeof(*out_frame));
    for (int p = 0; p < 3; p++) out_frame->dmabuf_fd[p] = -1;

    pthread_mutex_lock(&dec->mu);

    /* Finish any deferred resolution-change reallocation if all consumers released */
    if (dec->pending_res_change && count_in_use_cap_locked(dec) == 0) {
        int rc = setup_capture_queue_locked(dec, 1);
        if (rc < 0) { pthread_mutex_unlock(&dec->mu); return rc; }
    }

    reclaim_done_output_bufs_locked(dec);

    if (es_data && es_len > 0) {
        int slot = -1;
        for (uint32_t i = 0; i < dec->n_out_bufs; i++) {
            if (dec->out_bufs[i].state == TRIPI_VPU_BUF_FREE) { slot = (int)i; break; }
        }
        if (slot < 0) {
            struct pollfd pfd = { .fd = dec->fd, .events = POLLOUT };
            pthread_mutex_unlock(&dec->mu);
            int pr = poll(&pfd, 1, timeout_ms > 0 ? timeout_ms : 50);
            pthread_mutex_lock(&dec->mu);
            if (pr > 0) {
                reclaim_done_output_bufs_locked(dec);
                for (uint32_t i = 0; i < dec->n_out_bufs; i++) {
                    if (dec->out_bufs[i].state == TRIPI_VPU_BUF_FREE) { slot = (int)i; break; }
                }
            }
        }
        if (slot < 0) { pthread_mutex_unlock(&dec->mu); return -EAGAIN; }
        if (es_len > dec->out_bufs[slot].len[0]) { pthread_mutex_unlock(&dec->mu); return -EMSGSIZE; }

        memcpy(dec->out_bufs[slot].va[0], es_data, es_len);
        struct v4l2_buffer buf;
        struct v4l2_plane plane;
        memset(&buf, 0, sizeof(buf));
        memset(&plane, 0, sizeof(plane));
        buf.type              = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
        buf.memory            = V4L2_MEMORY_MMAP;
        buf.index             = (uint32_t)slot;
        buf.length            = 1;
        buf.m.planes          = &plane;
        plane.bytesused       = (uint32_t)es_len;
        buf.timestamp.tv_sec  = (time_t)(pts_us / 1000000ULL);
        buf.timestamp.tv_usec = (suseconds_t)(pts_us % 1000000ULL);
        dec->frame_seq++;
        int rc = xioctl(dec->fd, VIDIOC_QBUF, &buf);
        if (rc < 0) { pthread_mutex_unlock(&dec->mu); return rc; }
        dec->out_bufs[slot].state = TRIPI_VPU_BUF_DECODER_OWNED;
        dec->frames_submitted++;
    } else if (!dec->eos_sent) {
        struct v4l2_decoder_cmd cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.cmd = V4L2_DEC_CMD_STOP;
        xioctl(dec->fd, VIDIOC_DECODER_CMD, &cmd);
        dec->eos_sent = 1;
    }

    int budget_ms = (timeout_ms >= 0) ? timeout_ms : 1000;
    struct timespec ts_now;
    clock_gettime(CLOCK_MONOTONIC, &ts_now);
    int64_t deadline_ms = (int64_t)ts_now.tv_sec * 1000LL + (int64_t)(ts_now.tv_nsec / 1000000LL) + (int64_t)budget_ms;

    for (;;) {
        clock_gettime(CLOCK_MONOTONIC, &ts_now);
        int64_t now_ms = (int64_t)ts_now.tv_sec * 1000LL + (int64_t)(ts_now.tv_nsec / 1000000LL);
        int64_t rem = deadline_ms - now_ms;
        if (rem <= 0) { pthread_mutex_unlock(&dec->mu); return 0; }
        int wait_ms = (rem > 20) ? 20 : (int)rem;
        int fd_local = dec->fd;
        pthread_mutex_unlock(&dec->mu);
        struct pollfd pfd = { .fd = fd_local, .events = POLLIN | POLLPRI };
        int pr = poll(&pfd, 1, wait_ms);
        pthread_mutex_lock(&dec->mu);
        if (pr < 0) {
            if (errno == EINTR) continue;
            int e = -errno;
            pthread_mutex_unlock(&dec->mu);
            return e;
        }
        if (pr == 0) {
            if (dec->eos_seen) { pthread_mutex_unlock(&dec->mu); return 0; }
            continue;
        }

        if (pfd.revents & POLLPRI) {
            struct v4l2_event ev;
            while (xioctl(dec->fd, VIDIOC_DQEVENT, &ev) == 0) {
                if (ev.type == V4L2_EVENT_SOURCE_CHANGE &&
                    (ev.u.src_change.changes & V4L2_EVENT_SRC_CH_RESOLUTION)) {
                    /* Drain any already-decoded frames before reallocating; if consumers hold slots, defer! */
                    if (count_in_use_cap_locked(dec) == 0) {
                        int rc = setup_capture_queue_locked(dec, 1);
                        if (rc < 0) { pthread_mutex_unlock(&dec->mu); return rc; }
                    } else {
                        dec->pending_res_change = 1;
                    }
                } else if (ev.type == V4L2_EVENT_EOS) {
                    dec->eos_seen = 1;
                    dec->eos_events++;
                }
            }
        }

        if (pfd.revents & POLLIN) {
            struct v4l2_buffer buf;
            struct v4l2_plane planes[VPU_MAX_PLANES];
            memset(&buf, 0, sizeof(buf));
            memset(planes, 0, sizeof(planes));
            buf.type     = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
            buf.memory   = V4L2_MEMORY_MMAP;
            buf.length   = dec->cap_nplanes;
            buf.m.planes = planes;
            int rc = xioctl(dec->fd, VIDIOC_DQBUF, &buf);
            if (rc == -EAGAIN) {
                if (dec->eos_seen) { pthread_mutex_unlock(&dec->mu); return 0; }
                continue;
            }
            if (rc == -EPIPE) {
                /* V4L2 M2M signals end-of-stream drain complete via EPIPE */
                dec->eos_seen = 1;
                pthread_mutex_unlock(&dec->mu);
                return 0;
            }
            if (rc < 0) { pthread_mutex_unlock(&dec->mu); return rc; }
            if (buf.index >= dec->n_cap_bufs) { pthread_mutex_unlock(&dec->mu); return -EIO; }

            VpuBufSlot *s = &dec->cap_bufs[buf.index];
            s->state         = TRIPI_VPU_BUF_DEQUEUED;
            s->consumer_refs = 0;

            uint32_t total_bytes = 0;
            for (uint32_t p = 0; p < dec->cap_nplanes; p++) total_bytes += planes[p].bytesused;
            if (total_bytes == 0 || (buf.flags & V4L2_BUF_FLAG_ERROR)) {
                int is_last = (buf.flags & V4L2_BUF_FLAG_LAST) != 0;
                requeue_cap_slot_locked(dec, (int)buf.index);
                if (is_last) {
                    dec->eos_seen = 1;
                    pthread_mutex_unlock(&dec->mu);
                    return 0;
                }
                continue;
            }

            out_frame->buf_index    = (int)buf.index;
            out_frame->pixfmt       = dec->cap_pixfmt;
            out_frame->width        = dec->width;
            out_frame->height       = dec->height;
            out_frame->num_planes   = dec->cap_nplanes;
            out_frame->timestamp_us = (uint64_t)buf.timestamp.tv_sec * 1000000ULL +
                                      (uint64_t)buf.timestamp.tv_usec;
            out_frame->crop_x       = dec->crop_x;
            out_frame->crop_y       = dec->crop_y;
            out_frame->crop_w       = dec->crop_w ? dec->crop_w : dec->width;
            out_frame->crop_h       = dec->crop_h ? dec->crop_h : dec->height;
            out_frame->colorspace   = dec->colorspace;
            out_frame->full_range   = dec->full_range;
            out_frame->generation   = s->generation;
            out_frame->is_keyframe  = (buf.flags & V4L2_BUF_FLAG_KEYFRAME) ? 1u : 0u;
            out_frame->is_last      = (buf.flags & V4L2_BUF_FLAG_LAST) ? 1u : 0u;
            out_frame->res_changed  = (uint32_t)dec->res_changed_flag;
            dec->res_changed_flag   = 0;

            for (uint32_t p = 0; p < dec->cap_nplanes; p++) {
                out_frame->dmabuf_fd[p]   = s->dmabuf_fd[p];
                out_frame->stride[p]      = dec->cap_stride[p];
                out_frame->bytesused[p]   = planes[p].bytesused;
                out_frame->data_offset[p] = planes[p].data_offset;
                out_frame->plane_va[p]    = s->va[p];
            }
            dec->frames_dequeued++;
            if (out_frame->is_last) dec->eos_seen = 1;
            pthread_mutex_unlock(&dec->mu);
            return 1;
        }

        if (pfd.revents & (POLLERR | POLLNVAL)) {
            pthread_mutex_unlock(&dec->mu);
            return -EIO;
        }
    }
}

int tripi_vpu_decode(
    TriPiVpuDecoder *dec,
    const uint8_t *es_data,
    size_t es_len,
    int timeout_ms,
    TriPiVpuFrame *out_frame
) {
    if (!dec) return -EINVAL;
    pthread_mutex_lock(&dec->mu);
    uint64_t pts = dec->frame_seq;
    pthread_mutex_unlock(&dec->mu);
    return tripi_vpu_decode_ex(dec, es_data, es_len, pts, timeout_ms, out_frame);
}

static inline float clamp01(float v) {
    return (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
}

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
) {
    if (!rgb || !out_chw || src_w <= 0 || src_h <= 0 || out_w <= 0 || out_h <= 0) return;
    if (src_stride <= 0) src_stride = src_w * 3;
    const float inv_s0 = 1.0f / (255.0f * std[0]);
    const float inv_s1 = 1.0f / (255.0f * std[1]);
    const float inv_s2 = 1.0f / (255.0f * std[2]);
    const float b0 = -mean[0] / std[0];
    const float b1 = -mean[1] / std[1];
    const float b2 = -mean[2] / std[2];

    const size_t plane = (size_t)out_w * (size_t)out_h;
    float *out_r = out_chw;
    float *out_g = out_chw + plane;
    float *out_b = out_chw + 2 * plane;

    const float sy_scale = (float)src_h / (float)out_h;
    const float sx_scale = (float)src_w / (float)out_w;

    for (int y = 0; y < out_h; y++) {
        float fy = ((float)y + 0.5f) * sy_scale - 0.5f;
        if (fy < 0.0f) fy = 0.0f;
        if (fy > (float)(src_h - 1)) fy = (float)(src_h - 1);
        int y0 = (int)fy;
        int y1 = (y0 + 1 < src_h) ? (y0 + 1) : y0;
        float wy = fy - (float)y0;
        const uint8_t *row0 = rgb + (size_t)y0 * (size_t)src_stride;
        const uint8_t *row1 = rgb + (size_t)y1 * (size_t)src_stride;
        size_t roff = (size_t)y * (size_t)out_w;

        for (int x = 0; x < out_w; x++) {
            float fx = ((float)x + 0.5f) * sx_scale - 0.5f;
            if (fx < 0.0f) fx = 0.0f;
            if (fx > (float)(src_w - 1)) fx = (float)(src_w - 1);
            int x0 = (int)fx;
            int x1 = (x0 + 1 < src_w) ? (x0 + 1) : x0;
            float wx = fx - (float)x0;
            float w00 = (1.0f - wx) * (1.0f - wy);
            float w01 = wx * (1.0f - wy);
            float w10 = (1.0f - wx) * wy;
            float w11 = wx * wy;
            const uint8_t *p00 = row0 + x0 * 3, *p01 = row0 + x1 * 3;
            const uint8_t *p10 = row1 + x0 * 3, *p11 = row1 + x1 * 3;
            float r = w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0];
            float g = w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1];
            float b = w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2];
            out_r[roff + x] = r * inv_s0 + b0;
            out_g[roff + x] = g * inv_s1 + b1;
            out_b[roff + x] = b * inv_s2 + b2;
        }
    }
}

int tripi_vpu_frame_to_chw_f32(
    const TriPiVpuFrame *frame,
    float *out_chw,
    int out_w,
    int out_h,
    const float mean[3],
    const float std[3]
) {
    if (!frame || !out_chw || !mean || !std ||
        out_w <= 0 || out_h <= 0 || frame->width == 0 || frame->height == 0 ||
        std[0] == 0.0f || std[1] == 0.0f || std[2] == 0.0f) {
        return -EINVAL;
    }

    uint32_t np = frame->num_planes;
    if (np == 0) np = 1;
    if (np > 3)  np = 3;

    /* Start CPU DMA-BUF read sync on every exported plane; unwind and propagate errors cleanly */
    int synced[3] = { 0, 0, 0 };
    for (uint32_t p = 0; p < np; p++) {
        if (frame->dmabuf_fd[p] >= 0) {
            int src = tripi_vpu_dmabuf_sync(frame->dmabuf_fd[p], 1, 0);
            if (src < 0) {
                for (uint32_t q = 0; q < p; q++) {
                    if (synced[q]) (void)tripi_vpu_dmabuf_sync(frame->dmabuf_fd[q], 0, 0);
                }
                return src;
            }
            synced[p] = 1;
        }
    }

    /* Validate compose crop rectangle against coded frame dimensions */
    int cx = (int)frame->crop_x;
    int cy = (int)frame->crop_y;
    int cw = (frame->crop_w > 0) ? (int)frame->crop_w : (int)frame->width;
    int ch = (frame->crop_h > 0) ? (int)frame->crop_h : (int)frame->height;
    if (cx < 0 || cy < 0 || cw <= 0 || ch <= 0 ||
        (uint32_t)(cx + cw) > frame->width || (uint32_t)(cy + ch) > frame->height) {
        cx = 0; cy = 0; cw = (int)frame->width; ch = (int)frame->height;
    }

    int rc = 0;
    if (frame->pixfmt == TRIPI_VPU_FMT_RGB3 && frame->plane_va[0]) {
        const size_t st = frame->stride[0] ? (size_t)frame->stride[0] : (size_t)frame->width * 3u;
        const uint8_t *base = (const uint8_t *)frame->plane_va[0] + frame->data_offset[0] +
                              (size_t)cy * st + (size_t)cx * 3u;
        tripi_rgb8_to_chw_f32(base, cw, ch, (int)st, out_chw, out_w, out_h, mean, std);
    } else if (frame->pixfmt == TRIPI_VPU_FMT_RGBM &&
               frame->plane_va[0] && frame->plane_va[1] && frame->plane_va[2]) {
        const size_t plane_sz = (size_t)out_w * (size_t)out_h;
        const float sy_scale = (float)ch / (float)out_h;
        const float sx_scale = (float)cw / (float)out_w;
        for (int c = 0; c < 3; c++) {
            const size_t st = frame->stride[c] ? (size_t)frame->stride[c] : (size_t)frame->width;
            const uint8_t *src = (const uint8_t *)frame->plane_va[c] + frame->data_offset[c] +
                                 (size_t)cy * st + (size_t)cx;
            float *dst = out_chw + (size_t)c * plane_sz;
            const float inv_s = 1.0f / (255.0f * std[c]);
            const float bias  = -mean[c] / std[c];
            for (int y = 0; y < out_h; y++) {
                float fy = ((float)y + 0.5f) * sy_scale - 0.5f;
                if (fy < 0.0f) fy = 0.0f;
                if (fy > (float)(ch - 1)) fy = (float)(ch - 1);
                int y0 = (int)fy, y1 = (y0 + 1 < ch) ? (y0 + 1) : y0;
                float wy = fy - (float)y0;
                const uint8_t *r0 = src + (size_t)y0 * st;
                const uint8_t *r1 = src + (size_t)y1 * st;
                for (int x = 0; x < out_w; x++) {
                    float fx = ((float)x + 0.5f) * sx_scale - 0.5f;
                    if (fx < 0.0f) fx = 0.0f;
                    if (fx > (float)(cw - 1)) fx = (float)(cw - 1);
                    int x0 = (int)fx, x1 = (x0 + 1 < cw) ? (x0 + 1) : x0;
                    float wx = fx - (float)x0;
                    float v = (1.0f - wx) * (1.0f - wy) * r0[x0] + wx * (1.0f - wy) * r0[x1] +
                              (1.0f - wx) * wy * r1[x0] + wx * wy * r1[x1];
                    dst[(size_t)y * (size_t)out_w + (size_t)x] = v * inv_s + bias;
                }
            }
        }
    } else if ((frame->pixfmt == TRIPI_VPU_FMT_NM12 || frame->pixfmt == TRIPI_VPU_FMT_NV12) &&
               frame->plane_va[0]) {
        const size_t y_stride  = frame->stride[0] ? (size_t)frame->stride[0] : (size_t)frame->width;
        const uint8_t *y_base  = (const uint8_t *)frame->plane_va[0] + frame->data_offset[0];
        const uint8_t *uv_base = (frame->num_planes >= 2 && frame->plane_va[1])
                                     ? ((const uint8_t *)frame->plane_va[1] + frame->data_offset[1])
                                     : (y_base + y_stride * (size_t)frame->height);
        const size_t uv_stride = (frame->num_planes >= 2 && frame->stride[1]) ? (size_t)frame->stride[1] : y_stride;

        const size_t plane_sz = (size_t)out_w * (size_t)out_h;
        float *out_r = out_chw, *out_g = out_chw + plane_sz, *out_b = out_chw + 2 * plane_sz;
        const float sy_scale = (float)ch / (float)out_h;
        const float sx_scale = (float)cw / (float)out_w;
        const float inv_s0 = 1.0f / std[0], inv_s1 = 1.0f / std[1], inv_s2 = 1.0f / std[2];
        const float b0 = -mean[0] / std[0], b1 = -mean[1] / std[1], b2 = -mean[2] / std[2];

        /* Honor colorspace (BT.709 vs BT.601) and quantization range (limited vs full) */
        const int is_bt601 = (frame->colorspace == TRIPI_VPU_CS_BT601);
        const int is_full  = (frame->full_range != 0);
        const float y_off  = is_full ? 0.0f : 16.0f;
        const float y_sc   = is_full ? (1.0f / 255.0f) : (1.16438356f / 255.0f);
        const float uv_sc  = is_full ? (1.0f / 255.0f) : (1.13839286f / 255.0f);
        const float k_rv   = is_bt601 ? 1.402000f : 1.574800f;
        const float k_gu   = is_bt601 ? 0.344136f : 0.187324f;
        const float k_gv   = is_bt601 ? 0.714136f : 0.468124f;
        const float k_bu   = is_bt601 ? 1.772000f : 1.855600f;

        for (int y = 0; y < out_h; y++) {
            int sy = cy + (int)(((float)y + 0.5f) * sy_scale);
            if (sy >= cy + ch) sy = cy + ch - 1;
            const uint8_t *yr  = y_base  + (size_t)sy * y_stride;
            const uint8_t *uvr = uv_base + (size_t)(sy >> 1) * uv_stride;
            size_t roff = (size_t)y * (size_t)out_w;
            for (int x = 0; x < out_w; x++) {
                int sx = cx + (int)(((float)x + 0.5f) * sx_scale);
                if (sx >= cx + cw) sx = cx + cw - 1;
                float Y = ((float)yr[sx] - y_off) * y_sc;
                float U = ((float)uvr[(sx & ~1) + 0] - 128.0f) * uv_sc;
                float V = ((float)uvr[(sx & ~1) + 1] - 128.0f) * uv_sc;
                float r = clamp01(Y + k_rv * V);
                float g = clamp01(Y - k_gu * U - k_gv * V);
                float b = clamp01(Y + k_bu * U);
                out_r[roff + x] = r * inv_s0 + b0;
                out_g[roff + x] = g * inv_s1 + b1;
                out_b[roff + x] = b * inv_s2 + b2;
            }
        }
    } else {
        rc = -ENOTSUP;
    }

    /* Always pair DMA_BUF_SYNC_END for every plane that started sync; propagate any end-sync error */
    int end_err = 0;
    for (uint32_t p = 0; p < np; p++) {
        if (synced[p]) {
            int erc = tripi_vpu_dmabuf_sync(frame->dmabuf_fd[p], 0, 0);
            if (erc < 0 && end_err == 0) end_err = erc;
        }
    }
    return (rc != 0) ? rc : end_err;
}

uint32_t tripi_vpu_abi_version(void) {
    return 0x00010000u;
}

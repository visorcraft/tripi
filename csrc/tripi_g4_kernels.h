/*
 * tripi_g4_kernels.h - Pure-C Zhouyi V3 OpenCL C Kernel Generators for Gemma-4 E2B (TNPU0003).
 */
#ifndef TRIPI_G4_KERNELS_H
#define TRIPI_G4_KERNELS_H

#include "tripi_v3_asm.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int hg;
    int bt;
    int p;
    int mr;
    int blk_floats;
    int part_floats;
} TriPiG4AttnCfg;

/* Shared Zhouyi V3 OpenCL C source fragments (used by tripi_build_tnpu.c and tripi_g4_kernels.c) */
void tripi_v3_cl_append_prelude(TriPiV3Sb *sb, bool with_g4_ext);
void tripi_v3_cl_append_exp2_d4(TriPiV3Sb *sb);
void tripi_v3_cl_append_rms_a32f_compact_raw_body(TriPiV3Sb *sb, int nsl, int x0,
                                                  int xs, int o0, int ob, int iqr);
void tripi_v3_cl_append_gated_act_a32d_compact_body(TriPiV3Sb *sb, const char *act_fn,
                                                    int nch, int up_j, int npr, int gb,
                                                    int out0, int ob, int iqr);

int tripi_g4_attn_cfg(int nh, int nkv, int hd, int m, TriPiG4AttnCfg *out);

int tripi_g4_emit_rms_rec_cl(int c, int real, float eps,
                             TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                             char *err, size_t err_cap);

int tripi_g4_emit_rms_a32f_cl(int c, int real, bool norm,
                              TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                              char *err, size_t err_cap);

int tripi_g4_emit_rms_a32f_ex_cl(int c, int real, int nrb, int ks, bool norm, bool fold_req,
                                 TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                                 char *err, size_t err_cap);

int tripi_g4_emit_pnres_cl(int c, int nrb, int real, float eps,
                           TriPiV3Image *out_pnss, TriPiV3Image *out_pnap,
                           uint8_t **out_desc, size_t *out_desc_len,
                           char *err, size_t err_cap);

int tripi_g4_emit_geglu_cl(int m_dim, int nrb, int real,
                           TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                           char *err, size_t err_cap);

int tripi_g4_emit_geglu_ex_cl(int m_dim, int nrb, int real, int ks, bool fold_req,
                              TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                              char *err, size_t err_cap);

int tripi_g4_emit_gmul_cl(int m_dim, int nrb, int real,
                          TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                          char *err, size_t err_cap);

int tripi_g4_emit_gmul_ex_cl(int m_dim, int nrb, int real, int ks, bool fold_req,
                             TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                             char *err, size_t err_cap);

int tripi_g4_emit_cpu_ack_cl(TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                             char *err, size_t err_cap);

int tripi_g4_emit_ple_mix_cl(int nl, int p_dim, int h_dim, int nrb, float eps, int real, int prow, int nl_out,
                             TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                             char *err, size_t err_cap);

int tripi_g4_emit_rows32d_cl(int c, int nrb, int real, int goff,
                             TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                             char *err, size_t err_cap);

int tripi_g4_emit_gattn_kvd_f16_cl(int nkv, int hd, float eps, int m, int kr,
                                   bool vsame, int ring, int sink,
                                   TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                                   char *err, size_t err_cap);

int tripi_g4_emit_gattn_part_f16_cl(int nh, int nkv, int hd, float eps, int m, int qr,
                                    int win, int ring, int sink,
                                    TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                                    char *err, size_t err_cap);

int tripi_g4_emit_gattn_comb_f16_cl(int nh, int nkv, int hd, int m,
                                    TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                                    char *err, size_t err_cap);

int tripi_g4_emit_head_top_cl(int nc, int nrb, int m,
                              TriPiV3Image *out_img, char *err, size_t err_cap);

int tripi_g4_emit_copy_f32_cl(int n_floats,
                              TriPiV3Image *out_img, char *err, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_G4_KERNELS_H */

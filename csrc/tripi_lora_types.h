/*
 * tripi_lora_types.h - Model-Agnostic Runtime LoRA Descriptor Types (Pure C11).
 *
 * Zero-dependency public header shared across TriPi's LoRA loader, libtripi_v4
 * (Dense GQA, MoE/GDN/ShortConv, Qwen4, gpt-oss), FLUNG-8B, and future backends.
 */
#ifndef TRIPI_LORA_TYPES_H
#define TRIPI_LORA_TYPES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_MAX_LORAS 8

/*
 * Universal linear projection slot taxonomy spanning standard Transformer GQA,
 * fused QKV/GateUp, Gated DeltaNet (GDN), ShortConv, and MoE Shared Experts.
 */
typedef enum {
    TRIPI_LORA_Q           = 0,  /* self_attn.q_proj / attention.wq / linear_attn.in_proj_qkv / conv.in_proj / blk.l.attn_q / blk.l.ssm_in */
    TRIPI_LORA_K           = 1,  /* self_attn.k_proj / attention.wk / linear_attn.in_proj_z / blk.l.attn_k */
    TRIPI_LORA_V           = 2,  /* self_attn.v_proj / attention.wv / blk.l.attn_v */
    TRIPI_LORA_O           = 3,  /* self_attn.o_proj / attention.wo / linear_attn.out_proj / conv.out_proj / blk.l.attn_output / blk.l.ssm_out */
    TRIPI_LORA_QKV         = 4,  /* fused self_attn.qkv_proj / attn.qkv_proj / self_attn.Wqkv / blk.l.attn_qkv */
    TRIPI_LORA_ATTN_GATE   = 5,  /* separate attn gate (self_attn.g_proj / blk.l.attn_gate) */
    TRIPI_LORA_ALPHA       = 6,  /* linear_attn.in_proj_a / blk.l.ssm_alpha */
    TRIPI_LORA_BETA        = 7,  /* linear_attn.in_proj_b / blk.l.ssm_beta */
    TRIPI_LORA_FFN_GATE    = 8,  /* mlp.gate_proj / feed_forward.w1 / ffn.gate_proj / blk.l.ffn_gate */
    TRIPI_LORA_FFN_UP      = 9,  /* mlp.up_proj / feed_forward.w3 / ffn.up_proj / blk.l.ffn_up */
    TRIPI_LORA_FFN_GATE_UP = 10, /* fused mlp.gate_up_proj / ffn.gate_up_proj / blk.l.ffn_gate_up */
    TRIPI_LORA_FFN_DOWN    = 11, /* mlp.down_proj / feed_forward.w2 / ffn.down_proj / blk.l.ffn_down */
    TRIPI_LORA_SHEXP_GATE  = 12, /* mlp.shared_expert(s).gate_proj / blk.l.ffn_gate_shexp */
    TRIPI_LORA_SHEXP_UP    = 13, /* mlp.shared_expert(s).up_proj / blk.l.ffn_up_shexp */
    TRIPI_LORA_SHEXP_DOWN  = 14, /* mlp.shared_expert(s).down_proj / blk.l.ffn_down_shexp */
    TRIPI_LORA_SLOT_COUNT  = 15
} TriPiLoraSlot;

typedef struct {
    int32_t        rank;    /* r (>0 = active, 0 = unused) */
    int32_t        in_dim;  /* K */
    int32_t        out_dim; /* N */
    int32_t        fmt;     /* 0 = F32, 30 = BF16 */
    const uint8_t *a;       /* [rank, K] row-major */
    const uint8_t *b;       /* [N, rank] row-major (pre-scaled by (alpha/denom)*user_scale) */
} TriPiLoraMatrix;

typedef struct {
    TriPiLoraMatrix slot[TRIPI_LORA_SLOT_COUNT];
} TriPiLoraLayer;

typedef struct {
    int32_t               nl;
    uint32_t              active_slot_mask; /* bitmask of populated TriPiLoraSlot indices */
    int32_t               has_ffn_lora;     /* 1 if any FFN or SHEXP slot is populated */
    int32_t               source_is_peft;   /* 1 = HF PEFT SafeTensors (grouped GDN V-heads), 0 = GGUF (tiled) */
    const TriPiLoraLayer *layers;           /* [nl] */
} TriPiLoraSpec;

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_LORA_TYPES_H */

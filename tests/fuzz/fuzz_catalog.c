/*
 * fuzz_catalog.c - libFuzzer + standalone replay target for S3 owned model catalog parser
 *                  (tripi_model_catalog_parse_json / move / clone / lookup / free).
 *
 * Explicit sources:
 *   tests/fuzz/fuzz_catalog.c csrc/tripi_model_manager.c csrc/tripi_strict_cfg.c csrc/tripi_json.c -lm
 */
#define _GNU_SOURCE

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_model_manager.h"

#define FUZZ_CATALOG_MAX_BYTES (256u * 1024u)

static void exercise_catalog(const TriPiModelCatalog *cat) {
    if (!cat || !cat->models) return;
    for (size_t i = 0; i < cat->n_models; i++) {
        const TriPiCatalogModelSpec *sp = &cat->models[i];
        if (sp->id) {
            (void)tripi_model_catalog_find_by_id(cat, sp->id);
        }
        for (size_t a = 0; a < sp->n_aliases; a++) {
            if (sp->aliases && sp->aliases[a]) {
                (void)tripi_model_catalog_find_by_id(cat, sp->aliases[a]);
            }
        }
        /* Touch every owned runtime path so ASan/UBSan verify ownership invariants */
        if (sp->model_path)     (void)strlen(sp->model_path);
        if (sp->drafter_path)   (void)strlen(sp->drafter_path);
        if (sp->lora_path)      (void)strlen(sp->lora_path);
        if (sp->stream_path)    (void)strlen(sp->stream_path);
        if (sp->checkpoint_dir) (void)strlen(sp->checkpoint_dir);
        if (sp->mmproj_path)    (void)strlen(sp->mmproj_path);
        if (sp->tnpu_path)      (void)strlen(sp->tnpu_path);
        if (sp->npu_cache_dir)  (void)strlen(sp->npu_cache_dir);
        if (sp->spv_dir)        (void)strlen(sp->spv_dir);
        if (sp->template_name)  (void)strlen(sp->template_name);
        (void)tripi_model_role_name(sp->role);
        (void)tripi_device_policy_name(sp->device_policy);
    }
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!data || size > FUZZ_CATALOG_MAX_BYTES) return 0;

    /* Copy into an exact-sized heap buffer so freeing it catches any borrowed pointer */
    char *copy = (char *)malloc(size ? size : 1u);
    if (!copy) return 0;
    if (size > 0) memcpy(copy, data, size);

    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[128] = {0};

    int rc = tripi_model_catalog_parse_json(copy, size, &cat, err, sizeof(err));
    free(copy);

    if (rc == 0) {
        exercise_catalog(&cat);

        /* Exercise move + clone ownership transfer under ASan+LSan */
        TriPiModelCatalog moved;
        tripi_model_catalog_init(&moved);
        tripi_model_catalog_move(&moved, &cat);
        exercise_catalog(&moved);

        TriPiModelCatalog cloned;
        tripi_model_catalog_init(&cloned);
        if (tripi_model_catalog_clone(&cloned, &moved, err, sizeof(err)) == 0) {
            exercise_catalog(&cloned);
            tripi_model_catalog_free(&cloned);
        }
        tripi_model_catalog_free(&moved);
    }

    tripi_model_catalog_free(&cat);
    return 0;
}

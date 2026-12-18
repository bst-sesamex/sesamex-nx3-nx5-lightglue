#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "lg_feature.h"

#define LG_FEAT_MAGIC "LGF1"

int lg_feat_load(const char* path, lg_feat_t** out)
{
    FILE* fp;
    char magic[4];
    int header[3]; /* Point count, descriptor dimension and reserved field. */
    int n, dim, i;
    lg_feat_t* f;

    *out = NULL;
    fp = fopen(path, "rb");
    if (fp == NULL) {
        printf("[feat] cannot open %s\n", path);
        return -1;
    }
    if (fread(magic, 1, 4, fp) != 4 || memcmp(magic, LG_FEAT_MAGIC, 4) != 0 ||
        fread(header, 4, 3, fp) != 3) {
        printf("[feat] bad header in %s\n", path);
        fclose(fp);
        return -1;
    }
    n = header[0];
    dim = header[1];
    if (n <= 0 || n > LG_MAX_KPTS || dim != LG_DESC_DIM) {
        printf("[feat] unsupported n=%d dim=%d in %s (expect n<=512 dim=256)\n",
               n, dim, path);
        fclose(fp);
        return -1;
    }

    f = (lg_feat_t*)malloc(sizeof(lg_feat_t));
    if (f == NULL) {
        fclose(fp);
        return -1;
    }
    memset(f, 0, sizeof(lg_feat_t));
    f->n = n;

    if (fread(f->kpts, 4, n * 2, fp) != (size_t)(n * 2) ||
        fread(f->desc, 4, n * dim, fp) != (size_t)(n * dim)) {
        printf("[feat] truncated data in %s\n", path);
        free(f);
        fclose(fp);
        return -1;
    }
    fclose(fp);

    /* LGF1 stores little-endian float values. */
    for (i = 0; i < n; i++) {
        if (!(f->kpts[i * 2] > -1e6f && f->kpts[i * 2] < 1e6f)) {
            printf("[feat] bad keypoint value in %s\n", path);
            free(f);
            return -1;
        }
    }
    *out = f;
    return 0;
}

void lg_feat_free(lg_feat_t* f)
{
    if (f) free(f);
}

/* Apply floor quantization and integer range saturation. */
static int16_t quant_i16(float v, float scale)
{
    float q = floorf(v / scale);
    if (q > 32767.0f) q = 32767.0f;
    if (q < -32768.0f) q = -32768.0f;
    return (int16_t)q;
}

static int8_t quant_i8(float v, float scale)
{
    float q = floorf(v / scale);
    if (q > 127.0f) q = 127.0f;
    if (q < -128.0f) q = -128.0f;
    return (int8_t)q;
}

static uint8_t quant_u8(float v, float scale)
{
    float q = floorf(v / scale);
    if (q > 255.0f) q = 255.0f;
    if (q < 0.0f) q = 0.0f;
    return (uint8_t)q;
}

/* Fill the four input tensors for one image. */
static int fill_one_image(lg_npu_t* npu, int img_id,
                          const lg_feat_t* f, int w, int h)
{
    char name[16];
    BSNN_MEM mem;
    const bsnn_tensor_attr* attr;
    float kpts_scale, desc_scale, size_scale;
    uint8_t* size_p;
    int i, c, n;

    n = f ? f->n : 0;
    snprintf(name, sizeof(name), "kpts%d", img_id);
    mem = lg_npu_input_mem(npu, name);
    attr = lg_npu_find_input(npu, name);
    if (mem == NULL || attr == NULL) {
        printf("[feat] input tensor %s not found\n", name);
        return -1;
    }
    kpts_scale = lg_attr_scale(attr, LG_KPTS_SCALE);
    memset(mem->va, 0, attr->size);
    if (f) {
        int16_t* p = (int16_t*)mem->va;
        for (i = 0; i < n; i++) {
            p[i * attr->pitches[0] + 0] = quant_i16(f->kpts[i * 2 + 0], kpts_scale);
            p[i * attr->pitches[0] + 1] = quant_i16(f->kpts[i * 2 + 1], kpts_scale);
        }
    }

    snprintf(name, sizeof(name), "desc%d", img_id);
    mem = lg_npu_input_mem(npu, name);
    attr = lg_npu_find_input(npu, name);
    if (mem == NULL || attr == NULL) {
        printf("[feat] input tensor %s not found\n", name);
        return -1;
    }
    desc_scale = lg_attr_scale(attr, LG_DESC_SCALE);
    memset(mem->va, 0, attr->size);
    if (f) {
        int8_t* p = (int8_t*)mem->va;
        for (i = 0; i < n; i++) {
            for (c = 0; c < LG_DESC_DIM; c++)
                p[i * attr->pitches[0] + c] =
                    quant_i8(f->desc[i * LG_DESC_DIM + c], desc_scale);
        }
    }

    snprintf(name, sizeof(name), "mask%d", img_id);
    mem = lg_npu_input_mem(npu, name);
    attr = lg_npu_find_input(npu, name);
    if (mem == NULL || attr == NULL) {
        printf("[feat] input tensor %s not found\n", name);
        return -1;
    }
    memset(mem->va, 0, attr->size);
    if (f) {
        int8_t* p = (int8_t*)mem->va;
        for (i = 0; i < n; i++) p[i * attr->pitches[0]] = 1;
    }

    snprintf(name, sizeof(name), "size%d", img_id);
    mem = lg_npu_input_mem(npu, name);
    attr = lg_npu_find_input(npu, name);
    if (mem == NULL || attr == NULL) {
        printf("[feat] input tensor %s not found\n", name);
        return -1;
    }
    size_scale = lg_attr_scale(attr, LG_SIZE_SCALE);
    memset(mem->va, 0, attr->size);
    size_p = (uint8_t*)mem->va;
    size_p[0] = quant_u8((float)w, size_scale);
    size_p[1] = quant_u8((float)h, size_scale);
    return 0;
}

int lg_fill_inputs(lg_npu_t* npu,
                   const lg_feat_t* f0, int w0, int h0,
                   const lg_feat_t* f1, int w1, int h1)
{
    if (fill_one_image(npu, 0, f0, w0, h0) != 0)
        return -1;
    if (fill_one_image(npu, 1, f1, w1, h1) != 0)
        return -1;
    return 0;
}

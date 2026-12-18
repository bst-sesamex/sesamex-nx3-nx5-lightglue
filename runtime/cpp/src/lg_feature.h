#ifndef LG_FEATURE_H
#define LG_FEATURE_H

#include "lg_types.h"
#include "lg_npu.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Load the LGF1 feature format produced by dump_features.py. */
int  lg_feat_load(const char* path, lg_feat_t** out);
void lg_feat_free(lg_feat_t* f);

/* Quantize both feature sets and fill the eight model input buffers. */
int lg_fill_inputs(lg_npu_t* npu,
                   const lg_feat_t* f0, int w0, int h0,
                   const lg_feat_t* f1, int w1, int h1);

#ifdef __cplusplus
}
#endif

#endif /* LG_FEATURE_H */

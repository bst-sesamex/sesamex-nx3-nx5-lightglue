#ifndef LG_PROCESS_H
#define LG_PROCESS_H

#include "lg_feature.h"
#include "lg_match.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Quantize, fill and synchronize all model inputs. */
int lg_preprocess(lg_npu_t* npu,
                  const lg_feat_t* feat0, int w0, int h0,
                  const lg_feat_t* feat1, int w1, int h1);

/* Match copied score data and fill matched keypoint coordinates. */
int lg_postprocess(const int8_t* scores, float score_scale,
                   const lg_feat_t* feat0, const lg_feat_t* feat1,
                   float threshold, lg_matches_t* matches);

#ifdef __cplusplus
}
#endif

#endif /* LG_PROCESS_H */

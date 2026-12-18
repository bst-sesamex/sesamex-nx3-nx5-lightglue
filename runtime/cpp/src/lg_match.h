#ifndef LG_MATCH_H
#define LG_MATCH_H

#include "lg_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Match valid keypoints from the quantized score matrix. */
int lg_match_post(const int8_t* scores, float scale_score,
                  int n_valid0, int n_valid1,
                  float thresh, lg_matches_t* out);

#ifdef __cplusplus
}
#endif

#endif /* LG_MATCH_H */

#ifndef LG_TYPES_H
#define LG_TYPES_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LG_MAX_KPTS     512
#define LG_DESC_DIM     256
#define LG_MAX_TENSORS  16

/* Default tensor quantization parameters. */
#define LG_KPTS_SCALE    0.0625f           /* kpts0/1 int16 */
#define LG_DESC_SCALE    0.00390625f       /* desc0/1 int8 */
#define LG_SIZE_SCALE    8.0f              /* size0/1 uint8 */
#define LG_SCORE_SCALE   0.5f              /* scores int8 */
#define LG_SCORE01_SCALE 0.0001220703125f  /* scores0/1 int16 */

/* Feature set loaded from an LGF1 file. */
typedef struct {
    int   n;                                   /* Number of valid keypoints. */
    float kpts[LG_MAX_KPTS * 2];               /* Interleaved x,y coordinates. */
    float desc[LG_MAX_KPTS * LG_DESC_DIM];     /* L2-normalized descriptors. */
} lg_feat_t;

/* Matched keypoint pairs and confidence scores. */
typedef struct {
    int   count;
    int   idx0[LG_MAX_KPTS];                   /* Keypoint indices in image 0. */
    int   idx1[LG_MAX_KPTS];                   /* Keypoint indices in image 1. */
    float score[LG_MAX_KPTS];                  /* Match confidence. */
    float pts0[LG_MAX_KPTS * 2];               /* Matched coordinates in image 0. */
    float pts1[LG_MAX_KPTS * 2];               /* Matched coordinates in image 1. */
} lg_matches_t;

#ifdef __cplusplus
}
#endif

#endif /* LG_TYPES_H */

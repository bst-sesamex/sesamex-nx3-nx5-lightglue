#include "lg_process.h"

int lg_preprocess(lg_npu_t* npu,
                  const lg_feat_t* feat0, int w0, int h0,
                  const lg_feat_t* feat1, int w1, int h1)
{
    if (lg_fill_inputs(npu, feat0, w0, h0, feat1, w1, h1) != 0)
        return -1;
    return lg_npu_sync_inputs(npu);
}

int lg_postprocess(const int8_t* scores, float score_scale,
                   const lg_feat_t* feat0, const lg_feat_t* feat1,
                   float threshold, lg_matches_t* matches)
{
    int i;
    int count = lg_match_post(scores, score_scale, feat0->n, feat1->n,
                              threshold, matches);
    if (count < 0) return -1;

    for (i = 0; i < matches->count; i++) {
        int idx0 = matches->idx0[i];
        int idx1 = matches->idx1[i];
        matches->pts0[i * 2 + 0] = feat0->kpts[idx0 * 2 + 0];
        matches->pts0[i * 2 + 1] = feat0->kpts[idx0 * 2 + 1];
        matches->pts1[i * 2 + 0] = feat1->kpts[idx1 * 2 + 0];
        matches->pts1[i * 2 + 1] = feat1->kpts[idx1 * 2 + 1];
    }
    return count;
}

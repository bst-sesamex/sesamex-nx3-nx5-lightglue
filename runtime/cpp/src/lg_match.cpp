#include <math.h>
#include <stdio.h>
#include <string.h>
#include "lg_match.h"

/* Compute row-wise and column-wise argmax indices. */
static void argmax_rows(const int8_t* m, int* out)
{
    int i, j;
    for (i = 0; i < LG_MAX_KPTS; i++) {
        const int8_t* row = m + i * LG_MAX_KPTS;
        int best = 0;
        for (j = 1; j < LG_MAX_KPTS; j++)
            if (row[j] > row[best]) best = j;
        out[i] = best;
    }
}

static void argmax_cols(const int8_t* m, int* out)
{
    int i, j;
    for (j = 0; j < LG_MAX_KPTS; j++) {
        int best = 0;
        for (i = 1; i < LG_MAX_KPTS; i++)
            if (m[i * LG_MAX_KPTS + j] > m[best * LG_MAX_KPTS + j]) best = i;
        out[j] = best;
    }
}

int lg_match_post(const int8_t* scores, float scale_score,
                  int n_valid0, int n_valid1,
                  float thresh, lg_matches_t* out)
{
    int max0[LG_MAX_KPTS];   /* Best image-1 index for each image-0 point. */
    int max1[LG_MAX_KPTS];   /* Best image-0 index for each image-1 point. */
    int i, j;

    if (scores == NULL || out == NULL)
        return -1;
    if (n_valid0 > LG_MAX_KPTS) n_valid0 = LG_MAX_KPTS;
    if (n_valid1 > LG_MAX_KPTS) n_valid1 = LG_MAX_KPTS;

    memset(out, 0, sizeof(lg_matches_t));
    argmax_rows(scores, max0);
    argmax_cols(scores, max1);

    for (i = 0; i < n_valid0; i++) {
        float conf;
        j = max0[i];
        if (j < 0 || j >= n_valid1)
            continue;
        if (max1[j] != i)
            continue;
        conf = expf((float)scores[i * LG_MAX_KPTS + j] * scale_score);
        if (conf <= thresh)
            continue;
        out->idx0[out->count] = i;
        out->idx1[out->count] = j;
        out->score[out->count] = conf;
        out->count++;
    }
    return out->count;
}

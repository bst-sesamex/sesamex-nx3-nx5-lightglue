#ifndef LG_DRAW_H
#define LG_DRAW_H

#include "lg_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    void* impl;
    int w0;
    int h0;
    int w1;
    int h1;
} lg_images_t;

/* Load the prepared image pair into a shared read-only cache. */
int  lg_images_load(const char* img0_path, const char* img1_path, lg_images_t* images);
void lg_images_free(lg_images_t* images);

/* Draw matches without modifying model input coordinates. */
int lg_draw_matches(const lg_images_t* images,
                    int n_kpts0, int n_kpts1,
                    const lg_matches_t* m, int max_draw,
                    const char* out_path);

#ifdef __cplusplus
}
#endif

#endif /* LG_DRAW_H */

#include <stdio.h>
#include <string.h>

#include <opencv2/opencv.hpp>

#include "lg_draw.h"

typedef struct {
    cv::Mat img0;
    cv::Mat img1;
} lg_images_impl_t;

/* Select matches for drawing while preserving input order when unbounded. */
static void pick_top(const lg_matches_t* m, int max_draw, int* order, int* n_out)
{
    int i, j, n = m->count;
    char used[LG_MAX_KPTS];

    if (max_draw < 0 || max_draw >= n) {
        for (i = 0; i < n; i++) order[i] = i;
        *n_out = n;
        return;
    }

    memset(used, 0, sizeof(used));
    for (i = 0; i < max_draw; i++) {
        int best = -1;
        for (j = 0; j < n; j++) {
            if (used[j]) continue;
            if (best < 0 || m->score[j] > m->score[best]) best = j;
        }
        if (best < 0) break;
        used[best] = 1;
        order[i] = best;
    }
    *n_out = i;
}

int lg_images_load(const char* img0_path, const char* img1_path, lg_images_t* images)
{
    lg_images_impl_t* impl;

    if (images == NULL) return -1;
    memset(images, 0, sizeof(*images));
    impl = new lg_images_impl_t;
    impl->img0 = cv::imread(img0_path, cv::IMREAD_COLOR);
    impl->img1 = cv::imread(img1_path, cv::IMREAD_COLOR);
    if (impl->img0.empty() || impl->img1.empty()) {
        printf("[draw] cannot read %s or %s\n", img0_path, img1_path);
        delete impl;
        return -1;
    }
    images->impl = impl;
    images->w0 = impl->img0.cols;
    images->h0 = impl->img0.rows;
    images->w1 = impl->img1.cols;
    images->h1 = impl->img1.rows;
    return 0;
}

void lg_images_free(lg_images_t* images)
{
    if (images == NULL) return;
    delete (lg_images_impl_t*)images->impl;
    memset(images, 0, sizeof(*images));
}

int lg_draw_matches(const lg_images_t* images,
                    int n_kpts0, int n_kpts1,
                    const lg_matches_t* m, int max_draw,
                    const char* out_path)
{
    if (images == NULL || images->impl == NULL || m == NULL) return -1;
    const lg_images_impl_t* impl = (const lg_images_impl_t*)images->impl;
    const cv::Mat& img0 = impl->img0;
    const cv::Mat& img1 = impl->img1;

    /* Use a fixed-height side-by-side layout. */
    const int canvas_h = 450;
    const int title_h = 24;
    const int image_h = canvas_h - title_h;
    const int panel_gap = 24;
    const float scale0 = (float)image_h / (float)img0.rows;
    const float scale1 = (float)image_h / (float)img1.rows;
    const int draw_w0 = cvRound((float)img0.cols * scale0);
    const int draw_w1 = cvRound((float)img1.cols * scale1);
    const int image_y = title_h;
    const int image_x1 = draw_w0 + panel_gap;
    const int interpolation0 = scale0 < 1.0f ? cv::INTER_AREA : cv::INTER_LINEAR;
    const int interpolation1 = scale1 < 1.0f ? cv::INTER_AREA : cv::INTER_LINEAR;
    cv::Mat draw0;
    cv::Mat draw1;
    cv::Mat canvas(canvas_h, draw_w0 + panel_gap + draw_w1, CV_8UC3,
                   cv::Scalar(255, 255, 255));

    cv::resize(img0, draw0, cv::Size(draw_w0, image_h), 0.0, 0.0, interpolation0);
    cv::resize(img1, draw1, cv::Size(draw_w1, image_h), 0.0, 0.0, interpolation1);
    draw0.copyTo(canvas(cv::Rect(0, image_y, draw_w0, image_h)));
    draw1.copyTo(canvas(cv::Rect(image_x1, image_y, draw_w1, image_h)));

    const cv::Scalar lime(0, 255, 0);
    const cv::Scalar black(0, 0, 0);
    const cv::Scalar white(255, 255, 255);
    const double line_alpha = 0.35;
    const int point_radius = 2;
    int order[LG_MAX_KPTS];
    int n_draw = 0;
    cv::Mat line_overlay = canvas.clone();

    pick_top(m, max_draw, order, &n_draw);

    for (int i = 0; i < n_draw; i++) {
        int k = order[i];
        cv::Point2f p0(m->pts0[k * 2 + 0] * scale0,
                       image_y + m->pts0[k * 2 + 1] * scale0);
        cv::Point2f p1(image_x1 + m->pts1[k * 2 + 0] * scale1,
                       image_y + m->pts1[k * 2 + 1] * scale1);
        cv::line(line_overlay, p0, p1, lime, 1, cv::LINE_AA);
    }
    cv::addWeighted(line_overlay, line_alpha, canvas, 1.0 - line_alpha, 0.0, canvas);

    for (int i = 0; i < n_draw; i++) {
        int k = order[i];
        cv::Point2f p0(m->pts0[k * 2 + 0] * scale0,
                       image_y + m->pts0[k * 2 + 1] * scale0);
        cv::Point2f p1(image_x1 + m->pts1[k * 2 + 0] * scale1,
                       image_y + m->pts1[k * 2 + 1] * scale1);
        cv::circle(canvas, p0, point_radius, lime, cv::FILLED, cv::LINE_AA);
        cv::circle(canvas, p1, point_radius, lime, cv::FILLED, cv::LINE_AA);
    }

    char text[128];
    snprintf(text, sizeof(text), "image0 (%d keypoints)", n_kpts0);
    cv::putText(canvas, text, cv::Point(8, 17), cv::FONT_HERSHEY_SIMPLEX,
                0.5, black, 1, cv::LINE_AA);
    snprintf(text, sizeof(text), "image1 (%d keypoints)", n_kpts1);
    cv::putText(canvas, text, cv::Point(image_x1 + 8, 17), cv::FONT_HERSHEY_SIMPLEX,
                0.5, black, 1, cv::LINE_AA);
    snprintf(text, sizeof(text), "%d matches", m->count);
    cv::putText(canvas, text, cv::Point(8, image_y + 28), cv::FONT_HERSHEY_SIMPLEX,
                0.7, black, 3, cv::LINE_AA);
    cv::putText(canvas, text, cv::Point(8, image_y + 28), cv::FONT_HERSHEY_SIMPLEX,
                0.7, white, 1, cv::LINE_AA);

    if (!cv::imwrite(out_path, canvas)) {
        printf("[draw] imwrite failed: %s\n", out_path);
        return -1;
    }
    return 0;
}

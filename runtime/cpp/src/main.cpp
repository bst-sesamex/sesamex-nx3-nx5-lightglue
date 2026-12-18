#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

#include <pthread.h>

#include <sys/stat.h>
#include <errno.h>
#include <signal.h>

#include "lg_types.h"
#include "lg_npu.h"
#include "lg_feature.h"
#include "lg_process.h"
#include "lg_draw.h"

#define LG_RESULT_DIR "result"
#define LG_REPORT_INTERVAL_MS 15000.0

/* Set by the SIGINT/SIGTERM handler to stop the loop after the current round. */
static volatile sig_atomic_t stop_requested;

static void stop_handler(int sig)
{
    (void)sig;
    if (stop_requested) {
        /* Second signal: restore the default action for a hard stop. */
        signal(sig, SIG_DFL);
        raise(sig);
        return;
    }
    stop_requested = 1;
}

typedef struct {
    const char* model;
    const char* result_dir;
    const char* img0;
    const char* img1;
    const char* feat0;
    const char* feat1;
    const char* output;
    float threshold;
    int max_draw;
    int core_mask;
    int die_sel;
    int save;
    int loop;
    int queue_depth;
    int log_rounds;
    int output_given;
} lg_args_t;

typedef struct {
    int index;
    int n0;
    int n1;
    float score_scale;
    double preprocess_ms;
    double inference_ms;
    std::vector<int8_t> scores;
} loop_task_t;

/* Task data required by the file and image save stage. */
typedef struct {
    int index;
    int n0;
    int n1;
    lg_matches_t matches;
} save_task_t;

/* Running loop statistics shared between the post thread and main. */
typedef struct {
    int done;
    int failed;
    int last_matches;
    double preprocess_sum;
    double inference_sum;
    double post_sum;
} loop_stats_t;

/* FIFO queue of task pointers. */
typedef struct task_node {
    void* task;
    struct task_node* next;
} task_node_t;

typedef struct {
    task_node_t* head;
    task_node_t* tail;
    size_t count;
    size_t capacity;
    int closed;
    pthread_mutex_t mutex;
    pthread_cond_t not_empty;
    pthread_cond_t not_full;
} task_queue_t;

static int task_queue_init(task_queue_t* queue, size_t capacity)
{
    int ret;

    memset(queue, 0, sizeof(*queue));
    queue->capacity = capacity;
    ret = pthread_mutex_init(&queue->mutex, NULL);
    if (ret != 0) {
        printf("[queue] mutex init failed: %s\n", strerror(ret));
        return -1;
    }
    ret = pthread_cond_init(&queue->not_empty, NULL);
    if (ret != 0) {
        printf("[queue] not_empty init failed: %s\n", strerror(ret));
        pthread_mutex_destroy(&queue->mutex);
        return -1;
    }
    ret = pthread_cond_init(&queue->not_full, NULL);
    if (ret != 0) {
        printf("[queue] not_full init failed: %s\n", strerror(ret));
        pthread_cond_destroy(&queue->not_empty);
        pthread_mutex_destroy(&queue->mutex);
        return -1;
    }
    return 0;
}

static void task_queue_close(task_queue_t* queue)
{
    pthread_mutex_lock(&queue->mutex);
    queue->closed = 1;
    pthread_cond_broadcast(&queue->not_empty);
    pthread_cond_broadcast(&queue->not_full);
    pthread_mutex_unlock(&queue->mutex);
}

static int failure_load(volatile int* failed)
{
    return __atomic_load_n(failed, __ATOMIC_ACQUIRE);
}

static void failure_store(volatile int* failed, int value)
{
    __atomic_store_n(failed, value, __ATOMIC_RELEASE);
}

static int task_queue_push(task_queue_t* queue, void* task, volatile int* failed)
{
    task_node_t* node = (task_node_t*)malloc(sizeof(*node));

    if (node == NULL) {
        printf("[queue] task node allocation failed\n");
        return -1;
    }
    node->task = task;
    node->next = NULL;
    pthread_mutex_lock(&queue->mutex);
    while (!queue->closed && (failed == NULL || !failure_load(failed)) &&
           queue->capacity > 0 && queue->count >= queue->capacity) {
        pthread_cond_wait(&queue->not_full, &queue->mutex);
    }
    if (queue->closed || (failed != NULL && failure_load(failed))) {
        pthread_mutex_unlock(&queue->mutex);
        free(node);
        return -1;
    }
    if (queue->tail != NULL)
        queue->tail->next = node;
    else
        queue->head = node;
    queue->tail = node;
    queue->count++;
    pthread_cond_signal(&queue->not_empty);
    pthread_mutex_unlock(&queue->mutex);
    return 0;
}

static void* task_queue_pop(task_queue_t* queue)
{
    task_node_t* node;
    void* task;

    pthread_mutex_lock(&queue->mutex);
    while (!queue->closed && queue->head == NULL)
        pthread_cond_wait(&queue->not_empty, &queue->mutex);
    if (queue->head == NULL) {
        pthread_mutex_unlock(&queue->mutex);
        return NULL;
    }
    node = queue->head;
    queue->head = node->next;
    if (queue->head == NULL) queue->tail = NULL;
    queue->count--;
    pthread_cond_signal(&queue->not_full);
    pthread_mutex_unlock(&queue->mutex);
    task = node->task;
    free(node);
    return task;
}

static void task_queue_destroy(task_queue_t* queue, void (*free_task)(void*))
{
    task_node_t* node;

    task_queue_close(queue);
    pthread_mutex_lock(&queue->mutex);
    node = queue->head;
    queue->head = NULL;
    queue->tail = NULL;
    queue->count = 0;
    pthread_mutex_unlock(&queue->mutex);
    while (node != NULL) {
        task_node_t* next = node->next;
        if (free_task != NULL) free_task(node->task);
        free(node);
        node = next;
    }
    pthread_cond_destroy(&queue->not_full);
    pthread_cond_destroy(&queue->not_empty);
    pthread_mutex_destroy(&queue->mutex);
}

static double elapsed_ms(const std::chrono::steady_clock::time_point& begin,
                         const std::chrono::steady_clock::time_point& end)
{
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

static int parse_positive(const char* value, const char* name)
{
    char* end = NULL;
    long parsed = strtol(value, &end, 10);
    if (end == value || *end != '\0' || parsed <= 0 || parsed > 1000000000L) {
        printf("[args] %s must be a positive integer: %s\n", name, value);
        exit(1);
    }
    return (int)parsed;
}

static void usage(const char* prog)
{
    printf("Usage: %s\n"
           "  --model        <path>  LightGlue meta 路径\n"
           "  --feat0        <path>  图0 特征文件\n"
           "  --feat1        <path>  图1 特征文件\n"
           "  --img0         <path>  图0 prepared 图片\n"
           "  --img1         <path>  图1 prepared 图片\n"
           "  --threshold    <float> 匹配置信度阈值 (默认 0.1)\n"
           "  --max-draw     <int>   最多画的匹配线数 (默认 512)\n"
           "  --loop         <N>     固定输入重复推理次数 (默认 1)\n"
           "  --queue-depth  <N>     后处理队列深度 (默认 2)\n"
           "  --log-rounds           输出每轮耗时；默认只输出 summary\n"
           "  --save [0|1]           保存匹配图；默认 0，省略值等价于 1\n"
           "  --output       <path>  --save 的图片路径 (默认 result.jpg)\n"
           "  --result-dir   <path>  图片保存目录 (默认 result)\n"
           "  --core-mask    <int>   bsnn_init core_mask (默认 0)\n"
           "  --die-sel      <0|1>   双 die 板子选 die, -1 不指定 (默认 -1)\n",
           prog);
}

static void parse_args(int argc, char* argv[], lg_args_t* a)
{
    int i;
    static char model_buf[512];
    snprintf(model_buf, sizeof(model_buf),
             "lightglue-c1200/lightglue_scores_opt_kpts_512_0_3_c1200.meta");

    memset(a, 0, sizeof(*a));
    a->model = model_buf;
    a->result_dir = LG_RESULT_DIR;
    a->feat0 = "features/feat0.bin";
    a->feat1 = "features/feat1.bin";
    a->img0 = "features/image0_prepared.png";
    a->img1 = "features/image1_prepared.png";
    a->output = "result.jpg";
    a->threshold = 0.1f;
    a->max_draw = LG_MAX_KPTS;
    a->die_sel = -1;
    a->loop = 1;
    a->queue_depth = 2;

    for (i = 1; i < argc; i++) {
        const char* k = argv[i];
        const char* v = (i + 1 < argc) ? argv[i + 1] : NULL;
        int consumed = 0;
        if      (strcmp(k, "--model") == 0 && v) { a->model = v; consumed = 1; }
        else if (strcmp(k, "--feat0") == 0 && v) { a->feat0 = v; consumed = 1; }
        else if (strcmp(k, "--feat1") == 0 && v) { a->feat1 = v; consumed = 1; }
        else if (strcmp(k, "--img0") == 0 && v) { a->img0 = v; consumed = 1; }
        else if (strcmp(k, "--img1") == 0 && v) { a->img1 = v; consumed = 1; }
        else if (strcmp(k, "--output") == 0 && v) { a->output = v; a->output_given = 1; consumed = 1; }
        else if (strcmp(k, "--result-dir") == 0 && v) { a->result_dir = v; consumed = 1; }
        else if (strcmp(k, "--threshold") == 0 && v) { a->threshold = (float)atof(v); consumed = 1; }
        else if (strcmp(k, "--max-draw") == 0 && v) { a->max_draw = atoi(v); consumed = 1; }
        else if (strcmp(k, "--loop") == 0 && v) { a->loop = parse_positive(v, "--loop"); consumed = 1; }
        else if (strcmp(k, "--queue-depth") == 0 && v) { a->queue_depth = parse_positive(v, "--queue-depth"); consumed = 1; }
        else if (strcmp(k, "--log-rounds") == 0) a->log_rounds = 1;
        else if (strcmp(k, "--core-mask") == 0 && v) { a->core_mask = (int)strtol(v, NULL, 0); consumed = 1; }
        else if (strcmp(k, "--die-sel") == 0 && v) { a->die_sel = atoi(v); consumed = 1; }
        else if (strcmp(k, "--save") == 0) {
            a->save = 1;
            if (v != NULL && (strcmp(v, "0") == 0 || strcmp(v, "1") == 0)) {
                a->save = atoi(v);
                consumed = 1;
            }
        }
        else { usage(argv[0]); exit(1); }
        if (consumed) i++;
    }
    if (a->output_given && !a->save) {
        printf("[args] --output requires --save\n");
        exit(1);
    }
}

/* Place a bare image name inside the result directory. */
static std::string result_path(const char* dir, const char* name)
{
    std::string value(name);
    if (value.find('/') != std::string::npos)
        return value;
    return std::string(dir) + "/" + value;
}

/* Image path in the result directory; loop runs append the frame count. */
static std::string image_path(const char* dir, const char* output,
                              int index, int loop_count)
{
    std::string value = result_path(dir, output);
    if (loop_count == 1) return value;

    char suffix[16];
    snprintf(suffix, sizeof(suffix), "%d", index + 1);
    size_t dot = value.find_last_of('.');
    if (dot == std::string::npos) return value + suffix;
    return value.substr(0, dot) + suffix + value.substr(dot);
}

static bool validate_artifact_paths(const lg_args_t& args)
{
    std::vector<std::string> paths;
    for (int i = 0; i < args.loop; i++) {
        if (args.save) paths.push_back(image_path(args.result_dir, args.output,
                                                  i, args.loop));
    }
    std::sort(paths.begin(), paths.end());
    for (size_t i = 1; i < paths.size(); i++) {
        if (paths[i] == paths[i - 1]) {
            printf("[args] artifact path conflict: %s\n", paths[i].c_str());
            return false;
        }
    }
    return true;
}

static bool copy_scores_output(const lg_npu_t* npu, const char* name,
                               std::vector<int8_t>* destination)
{
    const bsnn_tensor_attr* attr = lg_npu_find_output(npu, name);
    BSNN_MEM mem = lg_npu_output_mem(npu, name);
    if (attr == NULL || mem == NULL || mem->va == NULL) {
        printf("[npu] output %s not found\n", name);
        return false;
    }

    const int8_t* src = (const int8_t*)mem->va;
    destination->resize((size_t)LG_MAX_KPTS * LG_MAX_KPTS);
    int8_t* dst = destination->data();

    if (attr->dorder == BSNN_TENSOR_NHWC &&
        attr->dims[0] == 1 &&
        attr->dims[1] >= LG_MAX_KPTS &&
        attr->dims[2] >= LG_MAX_KPTS) {
        size_t elem_stride = attr->pitches[0] > 0 ? (size_t)attr->pitches[0] : 1u;
        size_t row_elems = attr->pitches[1] >= LG_MAX_KPTS ? (size_t)attr->pitches[1]
                                                           : (size_t)LG_MAX_KPTS;
        size_t row_stride = row_elems * elem_stride;
        size_t required = ((size_t)(LG_MAX_KPTS - 1)) * row_stride +
                          ((size_t)(LG_MAX_KPTS - 1)) * elem_stride + 1u;
        if (attr->size < required) {
            printf("[npu] output %s size=%zu < required=%zu\n", name, attr->size, required);
            return false;
        }
        for (int i = 0; i < LG_MAX_KPTS; i++) {
            const int8_t* row_src = src + (size_t)i * row_stride;
            int8_t* row_dst = dst + (size_t)i * LG_MAX_KPTS;
            for (int j = 0; j < LG_MAX_KPTS; j++) {
                row_dst[j] = row_src[(size_t)j * elem_stride];
            }
        }
        return true;
    }

    size_t row_stride = attr->pitches[0] >= LG_MAX_KPTS ? (size_t)attr->pitches[0]
                                                        : (size_t)LG_MAX_KPTS;
    size_t required = (size_t)(LG_MAX_KPTS - 1) * row_stride + (size_t)LG_MAX_KPTS;
    if (attr->size < required) {
        printf("[npu] output %s size=%zu < required=%zu\n", name, attr->size, required);
        return false;
    }
    for (int i = 0; i < LG_MAX_KPTS; i++) {
        memcpy(dst + (size_t)i * LG_MAX_KPTS, src + (size_t)i * row_stride, LG_MAX_KPTS);
    }
    return true;
}

typedef struct {
    task_queue_t* post_queue;
    task_queue_t* save_queue;
    const lg_args_t* args;
    const lg_feat_t* feat0;
    const lg_feat_t* feat1;
    loop_stats_t* stats;
    pthread_mutex_t* stats_mutex;
    volatile int* failed;
} post_thread_ctx_t;

typedef struct {
    task_queue_t* save_queue;
    const lg_args_t* args;
    const lg_images_t* images;
    volatile int* failed;
} save_thread_ctx_t;

static void free_loop_task(void* task)
{
    delete (loop_task_t*)task;
}

static void free_save_task(void* task)
{
    delete (save_task_t*)task;
}

static void* post_thread_main(void* opaque)
{
    post_thread_ctx_t* ctx = (post_thread_ctx_t*)opaque;
    loop_task_t* task;

    while ((task = (loop_task_t*)task_queue_pop(ctx->post_queue)) != NULL) {
        lg_matches_t matches;
        std::chrono::steady_clock::time_point post_begin;
        int match_count;
        double post_ms;
        int ok;

        post_begin = std::chrono::steady_clock::now();
        match_count = lg_postprocess(task->scores.data(), task->score_scale,
                                     ctx->feat0, ctx->feat1,
                                     ctx->args->threshold, &matches);
        post_ms = elapsed_ms(post_begin, std::chrono::steady_clock::now());
        ok = match_count >= 0;
        if (!ok) {
            failure_store(ctx->failed, 1);
            task_queue_close(ctx->post_queue);
            if (ctx->save_queue != NULL) task_queue_close(ctx->save_queue);
        } else if (ctx->save_queue != NULL) {
            save_task_t* save_task = new save_task_t;
            save_task->index = task->index;
            save_task->n0 = task->n0;
            save_task->n1 = task->n1;
            save_task->matches = matches;
            if (task_queue_push(ctx->save_queue, save_task, NULL) != 0) {
                delete save_task;
                ok = 0;
                failure_store(ctx->failed, 1);
                task_queue_close(ctx->post_queue);
            }
        }
        if (ctx->args->log_rounds && ok) {
            printf("[loop %06d] preprocess=%.3fms inference=%.3fms post=%.3fms\n",
                   task->index + 1, task->preprocess_ms, task->inference_ms, post_ms);
        }
        pthread_mutex_lock(ctx->stats_mutex);
        if (ok) {
            ctx->stats->done++;
            ctx->stats->last_matches = match_count;
            ctx->stats->preprocess_sum += task->preprocess_ms;
            ctx->stats->inference_sum += task->inference_ms;
            ctx->stats->post_sum += post_ms;
        } else {
            ctx->stats->failed++;
        }
        pthread_mutex_unlock(ctx->stats_mutex);
        delete task;
    }
    return NULL;
}

static void* save_thread_main(void* opaque)
{
    save_thread_ctx_t* ctx = (save_thread_ctx_t*)opaque;
    save_task_t* task;

    while ((task = (save_task_t*)task_queue_pop(ctx->save_queue)) != NULL) {
        bool ok = true;
        if (ctx->args->save) {
            std::string path = image_path(ctx->args->result_dir, ctx->args->output,
                                          task->index, ctx->args->loop);
            ok = lg_draw_matches(ctx->images, task->n0, task->n1, &task->matches,
                                 ctx->args->max_draw, path.c_str()) == 0;
        }
        if (!ok) {
            failure_store(ctx->failed, 1);
            task_queue_close(ctx->save_queue);
        }
        delete task;
    }
    return NULL;
}

static void print_summary(const loop_stats_t* stats, double wall_ms)
{
    if (stats->failed > 0)
        printf("[summary] post_failed=%d\n", stats->failed);
    if (stats->done == 0) return;
    printf("[summary] frames=%d matches=%d wall=%.3fms wall_fps=%.3f\n",
           stats->done, stats->last_matches, wall_ms,
           wall_ms > 0.0 ? stats->done * 1000.0 / wall_ms : 0.0);
    printf("[summary] preprocess=%.3fms inference=%.3fms post=%.3fms\n",
           stats->preprocess_sum / stats->done,
           stats->inference_sum / stats->done,
           stats->post_sum / stats->done);
    printf("-> bsnn model inference time : %.3f ms\n",
           stats->inference_sum / stats->done);
}

int main(int argc, char* argv[])
{
    lg_args_t args;
    lg_feat_t* feat0 = NULL;
    lg_feat_t* feat1 = NULL;
    lg_images_t images;
    lg_npu_t npu;
    const bsnn_tensor_attr* score_attr;
    int core_mask;
    int status = 1;
    int w0, h0, w1, h1;
    int n0, n1;
    int failed = 0;
    int stats_mutex_ready = 0;
    int post_queue_ready = 0;
    int save_queue_ready = 0;
    pthread_mutex_t stats_mutex;
    task_queue_t post_queue;
    task_queue_t save_queue;
    post_thread_ctx_t post_worker_ctx;
    save_thread_ctx_t save_worker_ctx;
    std::chrono::steady_clock::time_point wall_begin;
    double wall_ms = 0.0;
    pthread_t post_thread;
    pthread_t save_thread;
    int post_thread_ready = 0;
    int save_thread_ready = 0;
    int ret = 0;
    struct sigaction sa;
    loop_stats_t stats;
    std::chrono::steady_clock::time_point report_begin;
    std::chrono::steady_clock::time_point report_now;
    int report_done;
    double report_pre_sum, report_inf_sum, report_post_sum, report_elapsed;

    memset(&npu, 0, sizeof(npu));
    memset(&images, 0, sizeof(images));
    memset(&post_queue, 0, sizeof(post_queue));
    memset(&save_queue, 0, sizeof(save_queue));
    parse_args(argc, argv, &args);
    if (args.save) {
        if (mkdir(args.result_dir, 0755) != 0 && errno != EEXIST) {
            printf("[save] cannot create %s: %s\n", args.result_dir, strerror(errno));
            return 1;
        }
    }
    if (!validate_artifact_paths(args)) return 1;
    printf("[args] loop=%d queue_depth=%d save=%d\n",
           args.loop, args.queue_depth, args.save);

    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = stop_handler;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    core_mask = args.core_mask;
    if (args.die_sel == 0)
        core_mask = (core_mask & ~(BSNN_CORE_MASK_DIE_0 | BSNN_CORE_MASK_DIE_1))
                    | BSNN_CORE_MASK_DIE_0;
    else if (args.die_sel == 1)
        core_mask = (core_mask & ~(BSNN_CORE_MASK_DIE_0 | BSNN_CORE_MASK_DIE_1))
                    | BSNN_CORE_MASK_DIE_1;

    if (lg_feat_load(args.feat0, &feat0) != 0 ||
        lg_feat_load(args.feat1, &feat1) != 0 ||
        lg_images_load(args.img0, args.img1, &images) != 0) goto cleanup;
    if (lg_npu_init(&npu, args.model, core_mask) != 0) goto cleanup;

    w0 = images.w0;
    h0 = images.h0;
    w1 = images.w1;
    h1 = images.h1;
    n0 = feat0->n;
    n1 = feat1->n;
    score_attr = lg_npu_find_output(&npu, "scores");
    if (score_attr == NULL || lg_npu_output_mem(&npu, "scores") == NULL ||
        score_attr->size < (size_t)(LG_MAX_KPTS * LG_MAX_KPTS)) {
        printf("[npu] invalid scores output\n");
        goto cleanup;
    }

    memset(&stats, 0, sizeof(stats));
    if (pthread_mutex_init(&stats_mutex, NULL) != 0) {
        printf("[thread] stats mutex init failed\n");
        goto cleanup;
    }
    stats_mutex_ready = 1;
    if (task_queue_init(&post_queue, (size_t)args.queue_depth) != 0) goto cleanup;
    post_queue_ready = 1;
    if (args.save) {
        if (task_queue_init(&save_queue, 0) != 0) goto cleanup;
        save_queue_ready = 1;
    }
    memset(&post_worker_ctx, 0, sizeof(post_worker_ctx));
    post_worker_ctx.post_queue = &post_queue;
    post_worker_ctx.save_queue = save_queue_ready ? &save_queue : NULL;
    post_worker_ctx.args = &args;
    post_worker_ctx.feat0 = feat0;
    post_worker_ctx.feat1 = feat1;
    post_worker_ctx.stats = &stats;
    post_worker_ctx.stats_mutex = &stats_mutex;
    post_worker_ctx.failed = &failed;
    memset(&save_worker_ctx, 0, sizeof(save_worker_ctx));
    save_worker_ctx.save_queue = &save_queue;
    save_worker_ctx.args = &args;
    save_worker_ctx.images = &images;
    save_worker_ctx.failed = &failed;

    ret = pthread_create(&post_thread, NULL, post_thread_main, &post_worker_ctx);
    if (ret != 0) {
        printf("[thread] create post thread failed: %s\n", strerror(ret));
        failure_store(&failed, 1);
        goto cleanup;
    }
    post_thread_ready = 1;
    if (save_queue_ready) {
        ret = pthread_create(&save_thread, NULL, save_thread_main, &save_worker_ctx);
        if (ret != 0) {
            printf("[thread] create save thread failed: %s\n", strerror(ret));
            failure_store(&failed, 1);
            goto cleanup;
        }
        save_thread_ready = 1;
    }

    wall_begin = std::chrono::steady_clock::now();
    report_begin = wall_begin;
    for (int i = 0; i < args.loop && !failure_load(&failed) && !stop_requested; i++) {
        loop_task_t* task = new loop_task_t;
        std::chrono::steady_clock::time_point preprocess_begin;
        std::chrono::steady_clock::time_point inference_begin;

        task->index = i;
        task->n0 = n0;
        task->n1 = n1;
        task->score_scale = lg_attr_scale(score_attr, LG_SCORE_SCALE);
        preprocess_begin = std::chrono::steady_clock::now();
        if (lg_preprocess(&npu, feat0, w0, h0, feat1, w1, h1) != 0) {
            delete task;
            failure_store(&failed, 1);
            break;
        }
        task->preprocess_ms = elapsed_ms(preprocess_begin, std::chrono::steady_clock::now());

        inference_begin = std::chrono::steady_clock::now();
        if (lg_npu_run(&npu) != 0) {
            delete task;
            failure_store(&failed, 1);
            break;
        }
        task->inference_ms = elapsed_ms(inference_begin, std::chrono::steady_clock::now());
        if (!copy_scores_output(&npu, "scores", &task->scores)) {
            delete task;
            failure_store(&failed, 1);
            break;
        }
        if (task_queue_push(&post_queue, task, &failed) != 0) {
            delete task;
            failure_store(&failed, 1);
            break;
        }

        report_now = std::chrono::steady_clock::now();
        if (elapsed_ms(report_begin, report_now) >= LG_REPORT_INTERVAL_MS) {
            pthread_mutex_lock(&stats_mutex);
            report_done = stats.done;
            report_pre_sum = stats.preprocess_sum;
            report_inf_sum = stats.inference_sum;
            report_post_sum = stats.post_sum;
            pthread_mutex_unlock(&stats_mutex);
            report_elapsed = elapsed_ms(wall_begin, report_now);
            if (report_done > 0) {
                printf("[progress] frames=%d fps=%.2f preprocess=%.3fms inference=%.3fms post=%.3fms\n",
                       report_done, report_done * 1000.0 / report_elapsed,
                       report_pre_sum / report_done,
                       report_inf_sum / report_done,
                       report_post_sum / report_done);
            }
            report_begin = report_now;
        }
    }
    task_queue_close(&post_queue);
    if (post_thread_ready) {
        pthread_join(post_thread, NULL);
        post_thread_ready = 0;
    }
    wall_ms = elapsed_ms(wall_begin, std::chrono::steady_clock::now());
    if (stop_requested)
        printf("[loop] interrupted by signal, summary of completed rounds:\n");
    print_summary(&stats, wall_ms);

    if (save_queue_ready) task_queue_close(&save_queue);
    if (save_thread_ready) {
        pthread_join(save_thread, NULL);
        save_thread_ready = 0;
    }
    if (!failure_load(&failed)) status = 0;

cleanup:
    if (post_queue_ready) task_queue_close(&post_queue);
    if (save_queue_ready) task_queue_close(&save_queue);
    if (post_thread_ready) pthread_join(post_thread, NULL);
    if (save_thread_ready) pthread_join(save_thread, NULL);
    if (post_queue_ready) task_queue_destroy(&post_queue, free_loop_task);
    if (save_queue_ready) task_queue_destroy(&save_queue, free_save_task);
    if (stats_mutex_ready) pthread_mutex_destroy(&stats_mutex);
    lg_npu_deinit(&npu);
    lg_images_free(&images);
    lg_feat_free(feat0);
    lg_feat_free(feat1);
    return status;
}

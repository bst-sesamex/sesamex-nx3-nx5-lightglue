#ifndef LG_NPU_H
#define LG_NPU_H

#include "bsnn.h"
#include "lg_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* BSNN runtime wrapper for caller-owned input and output memory. */
typedef struct {
    BSNN_CTX         ctx;
    BSNN_DATAUNIT    dtu;
    int              inp_num;
    int              out_num;
    int              task_num;                 /* BSNN_QUERY_TASK_COUNT */
    bsnn_tensor_attr inp[LG_MAX_TENSORS];
    bsnn_tensor_attr out[LG_MAX_TENSORS];
    BSNN_MEM         in_mem[LG_MAX_TENSORS];   /* Caller-owned input memory. */
    BSNN_MEM         out_mem[LG_MAX_TENSORS];  /* Caller-owned output memory. */
} lg_npu_t;

int  lg_npu_init(lg_npu_t* npu, const char* meta_path, int core_mask);
int  lg_npu_sync_inputs(lg_npu_t* npu);        /* Synchronize all inputs to the device. */
int  lg_npu_run(lg_npu_t* npu);                /* Run all tasks and synchronize outputs. */
void lg_npu_deinit(lg_npu_t* npu);

/* Find a tensor by logical or runtime name. */
const bsnn_tensor_attr* lg_npu_find_input (const lg_npu_t* npu, const char* name);
const bsnn_tensor_attr* lg_npu_find_output(const lg_npu_t* npu, const char* name);
BSNN_MEM lg_npu_input_mem (const lg_npu_t* npu, const char* name);
BSNN_MEM lg_npu_output_mem(const lg_npu_t* npu, const char* name);

/* Return the tensor quantization scale or the default value. */
float lg_attr_scale(const bsnn_tensor_attr* attr, float def_scale);

#ifdef __cplusplus
}
#endif

#endif /* LG_NPU_H */

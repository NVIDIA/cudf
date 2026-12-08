/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "jni_utils.hpp"
#include "nvtx_common.hpp"

#include <nvtx3/nvToolsExtCounters.h>
#include <nvtx3/nvToolsExtPayload.h>
#include <nvtx3/nvtx3.hpp>

extern "C" {

JNIEXPORT jlong JNICALL Java_ai_rapids_cudf_NvtxCounter_register(
  JNIEnv* env, jclass clazz, jstring name, jlong scope_id, jboolean is_float)
{
  JNI_TRY
  {
    cudf::jni::native_jstring counter_name(env, name);
    nvtxCounterAttr_t attr{};
    attr.structSize = sizeof(nvtxCounterAttr_t);
    // For a scalar counter the schemaId is a predefined NVTX payload number type;
    // it must match the sample-by-value call used below.
    attr.schemaId   = is_float ? static_cast<uint64_t>(NVTX_PAYLOAD_ENTRY_TYPE_DOUBLE)
                               : static_cast<uint64_t>(NVTX_PAYLOAD_ENTRY_TYPE_INT64);
    attr.name       = counter_name.get();
    attr.scopeId    = static_cast<uint64_t>(scope_id);
    attr.counterId  = NVTX_COUNTER_ID_NONE;  // let the tool assign a dynamic counter id
    auto counter_id = nvtxCounterRegister(nvtx3::domain::get<cudf::jni::java_domain>(), &attr);
    return static_cast<jlong>(counter_id);
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT void JNICALL Java_ai_rapids_cudf_NvtxCounter_sampleInt64(JNIEnv* env,
                                                                   jclass clazz,
                                                                   jlong counter_id,
                                                                   jlong value)
{
  JNI_TRY
  {
    nvtxCounterSampleInt64(nvtx3::domain::get<cudf::jni::java_domain>(),
                           static_cast<uint64_t>(counter_id),
                           static_cast<int64_t>(value));
  }
  JNI_CATCH(env, );
}

JNIEXPORT void JNICALL Java_ai_rapids_cudf_NvtxCounter_sampleFloat64(JNIEnv* env,
                                                                     jclass clazz,
                                                                     jlong counter_id,
                                                                     jdouble value)
{
  JNI_TRY
  {
    nvtxCounterSampleFloat64(nvtx3::domain::get<cudf::jni::java_domain>(),
                             static_cast<uint64_t>(counter_id),
                             static_cast<double>(value));
  }
  JNI_CATCH(env, );
}

}  // extern "C"

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "jni_utils.hpp"
#include "nvtx_common.hpp"

#include <nvtx3/nvToolsExtPayload.h>
#include <nvtx3/nvtx3.hpp>

extern "C" {

JNIEXPORT jlong JNICALL Java_ai_rapids_cudf_NvtxScope_register(JNIEnv* env,
                                                               jclass clazz,
                                                               jstring path,
                                                               jlong parent_scope_id)
{
  JNI_TRY
  {
    cudf::jni::native_jstring scope_path(env, path);
    nvtxScopeAttr_t attr{};
    attr.structSize = sizeof(nvtxScopeAttr_t);
    attr.path       = scope_path.get();
    // A parent of 0 from Java means "top-level": anchor it at the NVTX root.
    attr.parentScope = (parent_scope_id == 0) ? static_cast<uint64_t>(NVTX_SCOPE_ROOT)
                                              : static_cast<uint64_t>(parent_scope_id);
    attr.scopeId     = NVTX_SCOPE_NONE;  // let the tool assign a dynamic scope id
    auto scope_id    = nvtxScopeRegister(nvtx3::domain::get<cudf::jni::java_domain>(), &attr);
    return static_cast<jlong>(scope_id);
  }
  JNI_CATCH(env, 0);
}

}  // extern "C"

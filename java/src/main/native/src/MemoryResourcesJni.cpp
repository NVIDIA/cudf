/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "error.hpp"
#include "jni_cccl_any_resource.hpp"
#include "jni_memory_resources.hpp"
#include "jni_utils.hpp"

#include <cudf/utilities/memory_resource.hpp>

#include <cuda/memory_resource>

#include <jni.h>

namespace cudf::jni {

namespace {

static jclass Memory_resources_jclass{nullptr};
static jfieldID Memory_resources_output{nullptr};
static jfieldID Memory_resources_temporary{nullptr};
static jclass Rmm_device_memory_resource_jclass{nullptr};
static jmethodID Rmm_device_memory_resource_get_handle{nullptr};

constexpr char const* MEMORY_RESOURCES_CLASS           = "ai/rapids/cudf/MemoryResources";
constexpr char const* RMM_DEVICE_MEMORY_RESOURCE_CLASS = "ai/rapids/cudf/RmmDeviceMemoryResource";
constexpr char const* RMM_DEVICE_MEMORY_RESOURCE_SIG   = "Lai/rapids/cudf/RmmDeviceMemoryResource;";
constexpr char const* ILLEGAL_STATE_EXCEPTION_CLASS    = "java/lang/IllegalStateException";

struct local_ref_guard {
  JNIEnv* env;
  jobject ref;
  ~local_ref_guard()
  {
    if (ref != nullptr) { env->DeleteLocalRef(ref); }
  }
};

cuda::mr::device_resource_ref resolve_resource(JNIEnv* env, jobject resource)
{
  if (resource == nullptr) { return cudf::get_current_device_resource_ref(); }
  jlong const handle = env->CallLongMethod(resource, Rmm_device_memory_resource_get_handle);
  check_java_exception(env);
  if (handle == 0) {
    throw_java_exception(env, ILLEGAL_STATE_EXCEPTION_CLASS, "memory resource is closed");
  }
  return get_resource(handle);
}

}  // anonymous namespace

bool cache_memory_resources_jni(JNIEnv* env)
{
  jclass mr_cls = env->FindClass(MEMORY_RESOURCES_CLASS);
  if (mr_cls == nullptr) { return false; }

  Memory_resources_output = env->GetFieldID(mr_cls, "output", RMM_DEVICE_MEMORY_RESOURCE_SIG);
  if (Memory_resources_output == nullptr) { return false; }

  Memory_resources_temporary = env->GetFieldID(mr_cls, "temporary", RMM_DEVICE_MEMORY_RESOURCE_SIG);
  if (Memory_resources_temporary == nullptr) { return false; }

  jclass res_cls = env->FindClass(RMM_DEVICE_MEMORY_RESOURCE_CLASS);
  if (res_cls == nullptr) { return false; }

  Rmm_device_memory_resource_get_handle = env->GetMethodID(res_cls, "getHandle", "()J");
  if (Rmm_device_memory_resource_get_handle == nullptr) { return false; }

  Memory_resources_jclass = static_cast<jclass>(env->NewGlobalRef(mr_cls));
  if (Memory_resources_jclass == nullptr) { return false; }

  Rmm_device_memory_resource_jclass = static_cast<jclass>(env->NewGlobalRef(res_cls));
  if (Rmm_device_memory_resource_jclass == nullptr) {
    Memory_resources_jclass = del_global_ref(env, Memory_resources_jclass);
    return false;
  }
  return true;
}

void release_memory_resources_jni(JNIEnv* env)
{
  Memory_resources_jclass           = del_global_ref(env, Memory_resources_jclass);
  Rmm_device_memory_resource_jclass = del_global_ref(env, Rmm_device_memory_resource_jclass);
}

cudf::memory_resources get_memory_resources(JNIEnv* env, jobject j_mr)
{
  if (j_mr == nullptr) {
    throw_java_exception(env, NPE_EXCEPTION_CLASS, "memory resources is null");
  }

  local_ref_guard out_ref{env, env->GetObjectField(j_mr, Memory_resources_output)};
  local_ref_guard temp_ref{env, env->GetObjectField(j_mr, Memory_resources_temporary)};

  auto const out_mr = resolve_resource(env, out_ref.ref);
  if (out_ref.ref != nullptr && env->IsSameObject(out_ref.ref, temp_ref.ref)) {
    return cudf::memory_resources{out_mr, out_mr};
  }
  auto const temp_mr = resolve_resource(env, temp_ref.ref);
  return cudf::memory_resources{out_mr, temp_mr};
}

cudf::memory_resources get_temporary_memory_resources(JNIEnv* env, jobject j_mr)
{
  if (j_mr == nullptr) {
    throw_java_exception(env, NPE_EXCEPTION_CLASS, "memory resources is null");
  }

  local_ref_guard temp_ref{env, env->GetObjectField(j_mr, Memory_resources_temporary)};
  auto const temp_mr = resolve_resource(env, temp_ref.ref);
  return cudf::memory_resources{temp_mr, temp_mr};
}

}  // namespace cudf::jni

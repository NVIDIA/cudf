Authoring JIT Kernels
=====================

This guide is for libcudf contributors writing CUDA C++ kernels and device functions.

The kernel author chooses two specialization boundaries:

- **Kernel configuration:** template parameters describe the input/output types and execution policies. Host-side reflection maps runtime metadata to a particular instantiation.
- **UDF behavior:** the kernel declares an external device function with an agreed signature. Separately compiled fragments supply its implementation and any dependencies.

The library-owned kernel TU declares the device-function entry point it calls. User-owned UDF TUs define the computation and any helper functions. The library specializes its kernel independently, then connects the fragments through the UDF ABI:

.. mermaid::

   flowchart TD
       subgraph Library["Kernel Author"]
           KS["Kernel TU"] --> KernelIR
           Types["Input and Output Types"] --> KernelIR
           KernelIR["Kernel LTO IR compiled ahead of time or at runtime"]
           KernelIR --> Link["Link Kernel"]
           Link --> Launch["Launch Kernel"]
       end
       subgraph User["User Path"]
           US["User UDF TUs"] --> UC["Compile ahead of time or at runtime"]
           UC --> UserIR["User UDF fragments containing LTO IR"]
       end
       UserIR --> Link

The following example supports three non-nullable, fixed-width arithmetic inputs and one output.
The example UDF uses three ``FLOAT64`` inputs and a ``FLOAT64`` output. It follows the :doc:`device UDF ABI <udf_abi>`.

.. _jit-authoring-kernel:

1. Write the Kernel and UDF Translation Units
---------------------------------------------

Place the kernel in ``cpp/src/sample_ternary_op_kernel/jit/ternary_op_kernel.cu``:

.. literalinclude:: ../../../../../../cpp/tests/docs/fragments/ternary_op_kernel.cu
   :language: cpp
   :start-at: #include <cudf/column/column_device_view_base.cuh>

:ref:`cudf_kernel_entry <jit-authoring-kernel>` is the entry-point name required by `cudf::get_lto_linked_kernel <https://github.com/NVIDIA/cudf/blob/06447e1ee9c67d71c354248e67588c1d2f54449a/cpp/src/jit/cache.hpp#L150>`__. C linkage keeps the exported name independent of the kernel's C++ namespace and template parameters. Its pointer arguments let the host launch it without knowing the element types at compile time.

``#pragma nv_hdrstop`` marks the end of the source prefix used to create a **precompiled header (PCH)**. With PCH enabled, NVRTC can reuse the compiler state produced by processing that prefix. The generated ``kernel_instance.cuh`` follows the pragma so each compilation processes its own ``CUDF_KERNEL_INSTANCE``, ``CUDF_TRANSFORM_UDF_TYPE``, and ``CUDF_TRANSFORM_UDF_INDEXED`` definitions.

The user writes a UDF in a separate translation unit. For this example, it can evaluate asymmetric squared loss, weighting rows where ``actual < target`` by ``penalty``:

.. code-block:: sql

   CASE
     WHEN actual >= target THEN POWER(actual - target, 2)
     ELSE penalty * POWER(actual - target, 2)
   END

.. literalinclude:: ../../../../../../cpp/tests/docs/fragments/asymmetric_squared_loss_udf.cu
   :language: cpp
   :start-at: #include <cudf/errc.hpp>

The kernel declares its fixed dispatch symbol, ``cudf_transform_udf``, while this UDF exports the user-chosen name ``asymmetric_squared_loss``.
A forwarding adapter from `cudf::get_udf_adapter <https://github.com/NVIDIA/cudf/blob/06447e1ee9c67d71c354248e67588c1d2f54449a/cpp/src/jit/cache.hpp#L136>`__ connects the two names at link time. The UDF assigns its output and returns ``cudf::errc::SUCCESS``; another implementation can return an evaluation error.

2. Embed the Kernel Source and Prepare UDF Fragments
----------------------------------------------------

Register the kernel source on the existing ``cudf_cuda_embed`` target using `rtcx_embed_includes <https://github.com/rapidsai/librtcx/blob/d3e85e2801f72893de8f789674aa3eacf1f55878/cmake/modules/embed/embed_includes.cmake#L45>`__ before its `rtcx_embed <https://github.com/rapidsai/librtcx/blob/d3e85e2801f72893de8f789674aa3eacf1f55878/cmake/modules/embed/embed.cmake#L65>`__ finalization:

.. code-block:: cmake

   rtcx_embed_includes(
     cudf_cuda_embed
     SOURCE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/src/sample_ternary_op_kernel/jit"
     DEST_DIRECTORY cudf/cpp/src/sample_ternary_op_kernel/jit
     INCLUDE_DIRECTORIES cudf/cpp/src
   )

``DEST_DIRECTORY`` is the virtual directory within the embedded source bundle. The host compiler helper uses the full source identifier ``cudf/cpp/src/sample_ternary_op_kernel/jit/ternary_op_kernel.cu``.

For this example, compile and embed the UDF fragment on the existing ``cudf_fragments`` target before its finalization:

.. code-block:: cmake

   add_fragment(
     cudf_fragments
     FRAGMENT asymmetric_squared_loss_udf
     SOURCE src/sample_ternary_op_kernel/jit/asymmetric_squared_loss_udf.cu
   )

`add_fragment <https://github.com/NVIDIA/cudf/blob/09c4ba814d4b38bb2496e0847dd4f7afd403e37c/cpp/cmake/Modules/AddFragment.cmake#L14>`__ is an internal cuDF build helper. Here it compiles only the UDF translation unit into a fatbin containing LTO code. The generated ``<cudf_fragments.hpp>`` header provides access to the embedded LTO bytes.

Embedding the UDF is a packaging choice. Callers can instead compile CUDA C++ with `cudf::compile_cuda_to_lto_ir <https://github.com/NVIDIA/cudf/blob/06447e1ee9c67d71c354248e67588c1d2f54449a/cpp/include/cudf/udf.hpp#L140>`__ or provide fragments from another compatible compiler, then describe them with `cudf::transform_udf <https://github.com/NVIDIA/cudf/blob/06447e1ee9c67d71c354248e67588c1d2f54449a/cpp/include/cudf/udf.hpp#L81>`__.

3. Reflect, Compile, and Link the Kernel
----------------------------------------

The following host functions are included directly from
``cpp/tests/docs/kernel_authoring_test.cu``, which also contains their required headers and test setup.
First, provide a reflection function mapping runtime types to the kernel's template arguments:

.. literalinclude:: ../../../../../../cpp/tests/docs/kernel_authoring_test.cu
   :language: cpp
   :start-at: std::string reflect_ternary_op_kernel(
   :end-before: cudf::kernel get_kernel(

For the UDF signature, use `cudf::jit::reflect_udf_signature <https://github.com/NVIDIA/cudf/blob/06447e1ee9c67d71c354248e67588c1d2f54449a/cpp/src/jit/reflect.cpp#L357>`__. Pass input/output specifications and the requested index count. This example uses logical types (``use_physical_types = false``) to match its typed column accessors. The caller must supply supported arithmetic types and a UDF with the matching signature.

.. _jit-authoring-get-kernel:

Append the kernel getter to the same file:

.. literalinclude:: ../../../../../../cpp/tests/docs/kernel_authoring_test.cu
   :language: cpp
   :start-at: cudf::kernel get_kernel(
   :end-before: cudf::transform_udf asymmetric_squared_loss_udf()

`get_udf_kernel_fragment <https://github.com/NVIDIA/cudf/blob/06447e1ee9c67d71c354248e67588c1d2f54449a/cpp/src/jit/helpers.cpp#L44>`__ specializes :ref:`ternary_op_kernel <jit-authoring-kernel>`. For the ``FLOAT64`` inputs and output, it generates the following kernel instance:

.. code-block:: cpp

   // Generated cudf/detail/kernel_instance.cuh
   #define CUDF_KERNEL_INSTANCE       cudf::detail::ternary_op_kernel<double, double, double, double>
   #define CUDF_TRANSFORM_UDF_TYPE    cudf::errc(double*, double, double, double)
   #define CUDF_TRANSFORM_UDF_INDEXED 0

:ref:`get_kernel <jit-authoring-get-kernel>` then links the kernel fragment, a forwarding adapter when needed, and all fragments supplied through ``udf.fragments``.


.. _jit-authoring-launch:

4. Launch the Kernel
--------------------

Append the following helpers to the host file. :ref:`asymmetric_squared_loss_udf <jit-authoring-launch>` packages the embedded UDF fragment.
The test uses the generated ``<cudf_test_fragments.hpp>`` header and ``cudf_test_fragments`` namespace;
when embedding the UDF on the library's ``cudf_fragments`` target as above, use
``<cudf_fragments.hpp>`` and ``cudf_fragments`` instead.

.. literalinclude:: ../../../../../../cpp/tests/docs/kernel_authoring_test.cu
   :language: cpp
   :start-at: cudf::transform_udf asymmetric_squared_loss_udf()
   :end-before: struct KernelAuthoringTest

5. Test the Example
-------------------

cuDF's ``KernelAuthoringTest.AsymmetricSquaredLoss`` test contains the full example for this JIT kernel, including the host-side setup, device kernel launch, and verification of the output.

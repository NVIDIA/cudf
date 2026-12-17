/*
 *
 *  SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *  SPDX-License-Identifier: Apache-2.0
 *
 */

package ai.rapids.cudf;


import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * This is the JNI interface to an RMM pool backed by pinned host memory.
 */
public final class PinnedMemoryPool implements AutoCloseable {
  private static final Logger log = LoggerFactory.getLogger(PinnedMemoryPool.class);

  // These static fields should only ever be accessed when class-synchronized.
  // Do NOT use singleton_ directly!  Use the getSingleton accessor instead.
  private static volatile PinnedMemoryPool singleton_ = null;
  private static volatile Future<PinnedMemoryPool> initFuture = null;
  private volatile long poolHandle;
  private long poolSize;
  // A negative count prevents a thread holding an old singleton from entering JNI.
  private final AtomicInteger activeAllocations = new AtomicInteger();

  private final class PinnedHostBufferCleaner extends MemoryBuffer.MemoryBufferCleaner {
    private long address;
    private final long origLength;

    PinnedHostBufferCleaner(long address, long length) {
      this.address = address;
      origLength = length;
    }

    @Override
    protected synchronized boolean cleanImpl(boolean logErrorIfNotClean) {
      boolean neededCleanup = false;
      long origAddress = 0;
      if (address != -1) {
        origAddress = address;
        try {
          free(address, origLength);
        } finally {
          // Always mark the resource as freed even if an exception is thrown.
          // We cannot know how far it progressed before the exception, and
          // therefore it is unsafe to retry.
          address = -1;
        }
        neededCleanup = true;
      }
      if (neededCleanup && logErrorIfNotClean) {
        log.error("A PINNED HOST BUFFER WAS LEAKED (ID: " + id + " " + Long.toHexString(origAddress) + ")");
        logRefCountDebug("Leaked pinned host buffer");
      }
      return neededCleanup;
    }

    @Override
    public boolean isClean() {
      return address == -1;
    }
  }

  private static PinnedMemoryPool getSingleton() {
    if (singleton_ == null && initFuture != null) {
      // There is an initFuture whose result is not yet retrieved.
      synchronized (PinnedMemoryPool.class) {
        if (singleton_ == null && initFuture != null) {
          try {
            singleton_ = initFuture.get();
            initFuture = null;
          } catch (InterruptedException e) {
            // Interruption does not cancel initialization; keep the future.
            Thread.currentThread().interrupt();
            throw new RuntimeException("Interrupted initializing pinned memory pool", e);
          } catch (Exception e) {
            // Null the future so this and subsequent callers can fall back or retry initialization.
            initFuture = null;
            log.error("Error initializing pinned memory pool",
                e.getCause() != null ? e.getCause() : e);
          }
        }
      }
    }
    return singleton_;
  }

  /**
   * Initialize the pool.
   *
   * @param poolSize size of the pool to initialize.
   * @note when using this method, the pinned pool will be shared with cuIO
   */
  public static synchronized void initialize(long poolSize) {
    initialize(poolSize, -1, true);
  }

  /**
   * Initialize the pool.
   *
   * @param poolSize size of the pool to initialize.
   * @param gpuId    gpu id to set to get memory pool from, -1 means to use default
   * @note when using this method, the pinned pool will be shared with cuIO
   */
  public static synchronized void initialize(long poolSize, int gpuId) {
    initialize(poolSize, gpuId, true);
  }

  /**
   * Initialize the pool.
   *
   * @param poolSize size of the pool to initialize.
   * @param gpuId    gpu id to set to get memory pool from, -1 means to use default
   * @param setCudfPinnedPoolMemoryResource true if this pinned pool should be used by cuDF for pinned memory
   */
  public static synchronized void initialize(long poolSize, int gpuId, boolean setCudfPinnedPoolMemoryResource) {
    initialize(poolSize, gpuId, setCudfPinnedPoolMemoryResource, 1);
  }

  /**
   * Initialize the pool.
   *
   * @param poolSize size of the pool to initialize.
   * @param gpuId gpu id to set to get memory pool from, -1 means to use default
   * @param setCudfPinnedPoolMemoryResource true if this pinned pool should be used by cuDF for pinned memory
   * @param initializationThreads requested number of threads used to initialize the pool's backing memory,
   *                              capped at reported hardware concurrency. A value of 1 initializes the
   *                              backing memory using {@code cudaHostAlloc}. Values greater than 1 instead
   *                              request huge pages and pre-touch pages concurrently before pinning for
   *                              faster initialization. This does not affect subsequent suballocator behavior.
   * @note on multi-NUMA systems, multithreaded initialization may scatter pages across nodes if placement
   *       is not constrained in advance. Pages cannot be migrated once pinned.
   */
  public static synchronized void initialize(long poolSize, int gpuId, boolean setCudfPinnedPoolMemoryResource,
      int initializationThreads) {
    if (initializationThreads <= 0) {
      throw new IllegalArgumentException("Initialization thread count must be positive");
    }
    if (isInitialized()) {
      throw new IllegalStateException("Pinned memory pool is already initialized.");
    }
    ExecutorService initService = Executors.newSingleThreadExecutor(runnable -> {
      Thread t = new Thread(runnable, "pinned pool init");
      t.setDaemon(true);
      return t;
    });
    initFuture = initService.submit(() ->
        new PinnedMemoryPool(poolSize, gpuId, setCudfPinnedPoolMemoryResource,
            initializationThreads));
    initService.shutdown();
  }

  /**
   * Check if the pool has been initialized or not.
   */
  public static boolean isInitialized() {
    return getSingleton() != null;
  }

  /**
   * Shut down the pinned memory pool. Finish outstanding operations and close all
   * buffers and their slices before shutting down. Callers must also ensure any
   * native users of the shared pool, such as cuIO, have finished using it.
   *
   * @throws IllegalStateException if a Java pool allocation or free is in progress
   *         or a pool buffer is still live. The pool remains initialized and shutdown
   *         can be retried.
   */
  public static synchronized void shutdown() {
    PinnedMemoryPool pool = getSingleton();
    if (pool != null) {
      pool.close();
    }
    initFuture = null;
    singleton_ = null;
  }

  /**
   * Factory method to create a pinned host memory buffer.
   *
   * <p>Returns {@code null} when the pinned pool is not initialized or cannot satisfy the
   * allocation (pool exhaustion / {@code std::bad_alloc}). Non-allocation CUDA errors
   * (including stream synchronization errors) are thrown as exceptions rather than returning
   * {@code null}.
   *
   * @param bytes size in bytes to allocate
   * @return newly created buffer, or {@code null} if the pool is uninitialized or has insufficient
   *         pinned memory
   * @throws CudaException if a CUDA error (including stream synchronization failure) occurs
   * @throws CudfException if a native cuDF error occurs
   */
  public static HostMemoryBuffer tryAllocate(long bytes) {
    HostMemoryBuffer result = null;
    PinnedMemoryPool pool = getSingleton();
    if (pool != null) {
      result = pool.tryAllocateInternal(bytes);
    }
    return result;
  }

  /**
   * Factory method to create a host buffer, preferably backed by pinned memory.
   * It is not guaranteed that the returned buffer will be backed by pinned memory: if the pinned
   * pool is uninitialized or exhausted, this method falls back to {@code hostMemoryAllocator}.
   * Non-allocation CUDA errors from {@link #tryAllocate(long)} (including stream synchronization
   * errors) propagate as exceptions rather than falling back to off-heap memory.
   *
   * @param bytes size in bytes to allocate
   * @param hostMemoryAllocator fallback allocator used when pinned memory is unavailable
   * @return newly created buffer
   * @throws CudaException if a CUDA error (including stream synchronization failure) occurs
   * @throws CudfException if a native cuDF error occurs
   */
  public static HostMemoryBuffer allocate(long bytes, HostMemoryAllocator hostMemoryAllocator) {
    HostMemoryBuffer result = tryAllocate(bytes);
    if (result == null) {
      result = hostMemoryAllocator.allocate(bytes, false);
    }
    return result;
  }

  /**
   * Factory method to create a host buffer, preferably backed by pinned memory.
   * It is not guaranteed that the returned buffer will be backed by pinned memory: if the pinned
   * pool is uninitialized or exhausted, this method falls back to
   * {@link DefaultHostMemoryAllocator#get()}. Non-allocation CUDA errors from
   * {@link #tryAllocate(long)} (including stream synchronization errors) propagate as exceptions
   * rather than falling back to off-heap memory.
   *
   * @param bytes size in bytes to allocate
   * @return newly created buffer
   * @throws CudaException if a CUDA error (including stream synchronization failure) occurs
   * @throws CudfException if a native cuDF error occurs
   */
  public static HostMemoryBuffer allocate(long bytes) {
    return allocate(bytes, DefaultHostMemoryAllocator.get());
  }

  /**
   * Get the number of bytes that the pinned memory pool was allocated with.
   */
  public static long getTotalPoolSizeBytes() {
    PinnedMemoryPool pool = getSingleton();
    if (pool != null) {
      return pool.poolSize;
    }
    return 0;
  }

  private PinnedMemoryPool(long poolSize, int gpuId, boolean setCudfPinnedPoolMemoryResource,
      int initializationThreads) {
    if (gpuId > -1) {
      // set the gpu device to use
      Cuda.setDevice(gpuId);
      Cuda.freeZero();
    }
    if (initializationThreads == 1) {
      this.poolHandle = Rmm.newPinnedPoolMemoryResource(poolSize, poolSize);
    } else {
      this.poolHandle = Rmm.newParallelPinnedPoolMemoryResource(poolSize, initializationThreads);
    }
    if (setCudfPinnedPoolMemoryResource) {
      try {
        Rmm.setCudfPinnedPoolMemoryResource(poolHandle);
      } catch (Throwable t) {
        try {
          Rmm.releasePinnedPoolMemoryResource(poolHandle);
        } catch (Throwable cleanup) {
          if (cleanup != t) {
            t.addSuppressed(cleanup);
          }
        }
        throw t;
      }
    }
    this.poolSize = poolSize;
  }

  @Override
  public void close() {
    if (!activeAllocations.compareAndSet(0, -1)) {
      throw new IllegalStateException("Pinned memory pool still has outstanding allocations");
    }
    try {
      Rmm.releasePinnedPoolMemoryResource(poolHandle);
      poolHandle = -1;
    } catch (Throwable t) {
      activeAllocations.set(0);
      throw t;
    }
  }

  /**
   * Attempts to allocate pinned memory from the pool, returning {@code null} on pool exhaustion
   * ({@code std::bad_alloc}). Non-allocation CUDA or native errors (including stream
   * synchronization errors) are thrown as exceptions instead of returning {@code null}.
   */
  private HostMemoryBuffer tryAllocateInternal(long bytes) {
    // Reserve the pool across the stream wait, rollback, and the buffer's lifetime.
    if (activeAllocations.getAndUpdate(n -> n < 0 ? n : n + 1) < 0) {
      return null;
    }
    long allocated = -1;
    PinnedHostBufferCleaner cleaner = null;
    try {
      allocated = Rmm.allocFromPinnedPool(poolHandle, bytes);
      if (allocated == -1) {
        return null;
      }
      cleaner = new PinnedHostBufferCleaner(allocated, bytes);
      return new HostMemoryBuffer(allocated, bytes, cleaner);
    } catch (Throwable t) {
      if (allocated != -1) {
        try {
          if (cleaner == null) {
            free(allocated, bytes);
          } else {
            // Constructor failure may have left this cleaner registered.
            cleaner.clean(false);
          }
        } catch (Throwable cleanup) {
          if (cleanup != t) {
            t.addSuppressed(cleanup);
          }
        }
      }
      throw t;
    } finally {
      if (allocated == -1) {
        activeAllocations.decrementAndGet();
      }
    }
  }

  private void free(long address, long size) {
    try {
      Rmm.freeFromPinnedPool(poolHandle, address, size);
    } finally {
      activeAllocations.decrementAndGet();
    }
  }

  /**
   * Sets the size of the cuDF default pinned pool.
   *
   * @note This has to be called before cuDF functions are executed.
   *
   * @param size initial and maximum size for the cuDF default pinned pool.
   *        Pass size=0 to disable the default pool.
   *
   * @return true if we were able to setup the default resource, false if there was
   *         a resource already set.
   */
  public static synchronized boolean configureDefaultCudfPinnedPoolSize(long size) {
    return Rmm.configureDefaultCudfPinnedPoolSize(size);
  }

}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package ai.rapids.cudf;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Java bindings for a subset of the CUDA runtime API.
 * Includes device management, memory copies and sets, and the {@link Cuda.Stream} and
 * {@link Cuda.Event} wrappers.
 */
public class Cuda {
  // This needs to happen first before calling any native methods.
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  // Defined in driver_types.h in cuda library.
  static final int CPU_DEVICE_ID = -1;
  static final long CUDA_STREAM_DEFAULT = 0;
  static final long CUDA_STREAM_LEGACY = 1;
  static final long CUDA_STREAM_PER_THREAD = 2;
  private final static long DEFAULT_STREAM_ID = isPtdsEnabled() ? CUDA_STREAM_PER_THREAD : CUDA_STREAM_LEGACY;
  private static final Logger log = LoggerFactory.getLogger(Cuda.class);
  private static Boolean isCompat = null;

  private static class StreamCleaner extends MemoryCleaner.Cleaner {
    private long stream;

    StreamCleaner(long stream) {
      this.stream = stream;
    }

    @Override
    protected synchronized boolean cleanImpl(boolean logErrorIfNotClean) {
      boolean neededCleanup = false;
      long origAddress = stream;
      if (stream != CUDA_STREAM_DEFAULT &&
          stream != CUDA_STREAM_LEGACY &&
          stream != CUDA_STREAM_PER_THREAD) {
        destroyStream(stream);
        stream = 0;
        neededCleanup = true;
      }
      if (neededCleanup && logErrorIfNotClean) {
        log.error("A CUDA STREAM WAS LEAKED (ID: " + id + " " + Long.toHexString(origAddress) + ")");
        logRefCountDebug("Leaked stream");
      }
      return neededCleanup;
    }

    @Override
    public boolean isClean() {
      return stream == 0;
    }
  }

  /** A class representing a CUDA stream */
  public static final class Stream implements AutoCloseable {
    private final StreamCleaner cleaner;
    boolean closed = false;
    private final long id;

    /**
     * Create a new CUDA stream
     * @param isNonBlocking whether stream should be non-blocking with respect to the default stream
     */
    public Stream(boolean isNonBlocking) {
      this.cleaner = new StreamCleaner(createStream(isNonBlocking));
      this.id = cleaner.id;
      MemoryCleaner.register(this, cleaner);
      cleaner.addRef();
    }

    private Stream() {
      // No cleaner for the default stream...
      this.cleaner = null;
      this.id = -1;
    }

    private Stream(long id) {
      this.cleaner = null;
      this.id = id;
    }

    /**
     * Wrap a given stream ID to make it accessible.
     */
    static Stream wrap(long id) {
      if (id == -1) {
        return DEFAULT_STREAM;
      }
      return new Stream(id);
    }

    /**
     * Have this stream not execute new work until the work recorded in event completes.
     * @param event the event to wait on.
     */
    public void waitOn(Event event) {
      streamWaitEvent(getStream(), event.getEvent());
    }

    public long getStream() {
      return cleaner == null ? DEFAULT_STREAM_ID : cleaner.stream;
    }

    /**
     * Block the thread to wait until all pending work on this stream completes.  Note that this
     * does not follow any of the java threading standards.  Interrupt will not work to wake up
     * the thread.
     */
    public void sync() {
      streamSynchronize(getStream());
    }

    @Override
    public String toString() {
      return "CUDA STREAM (ID: " + id + " " + Long.toHexString(getStream()) + ")";
    }

    @Override
    public synchronized void close() {
      if (cleaner != null) {
        cleaner.delRef();
      }
      if (closed) {
        if (cleaner != null) {
          cleaner.logRefCountDebug("double free " + this);
        }
        throw new IllegalStateException("Close called too many times " + this);
      }
      if (cleaner != null) {
        cleaner.clean(false);
        closed = true;
      }
    }
  }

  public static final Stream DEFAULT_STREAM = new Stream();

  private static class EventCleaner extends MemoryCleaner.Cleaner {
    private long event;

    EventCleaner(long event) {
      this.event = event;
    }

    @Override
    protected synchronized boolean cleanImpl(boolean logErrorIfNotClean) {
      boolean neededCleanup = false;
      long origAddress = event;
      if (event != 0) {
        try {
          destroyEvent(event);
        } finally {
          // Always mark the resource as freed even if an exception is thrown.
          // We cannot know how far it progressed before the exception, and
          // therefore it is unsafe to retry.
          event = 0;
        }
        neededCleanup = true;
      }
      if (neededCleanup && logErrorIfNotClean) {
        log.error("A CUDA EVENT WAS LEAKED (ID: " + id + " " + Long.toHexString(origAddress) + ")");
        logRefCountDebug("Leaked event");
      }
      return neededCleanup;
    }

    @Override
    public boolean isClean() {
      return event == 0;
    }
  }

  public static final class Event implements AutoCloseable {
    private final EventCleaner cleaner;
    boolean closed = false;

    /**
     * Create an event that is as fast as possible, timing is disabled and no blockingSync.
     */
    public Event() {
      this(false, false);
    }

    /**
     * Create an event to be used for CUDA synchronization.
     * @param enableTiming true if the event should record timing information.
     * @param blockingSync true if event should use blocking synchronization.
     *                     A host thread that calls sync() to wait on an event created with this
     *                     flag will block until the event actually completes.
     */
    public Event(boolean enableTiming, boolean blockingSync) {
      this.cleaner = new EventCleaner(createEvent(enableTiming, blockingSync));
      MemoryCleaner.register(this, cleaner);
      cleaner.addRef();
    }

    long getEvent() {
      return cleaner.event;
    }

    /**
     * Check to see if the event has completed or not. This is the equivalent of cudaEventQuery.
     * @return true it has completed else false.
     */
    public boolean hasCompleted() {
      return eventQuery(getEvent());
    }

    /**
     * Captures the contents of stream at the time of this call. This event and stream must be on
     * the same device. Calls such as hasCompleted() or Stream.waitEvent() will then examine or wait for
     * completion of the work that was captured. Uses of stream after this call do not modify event.
     * @param stream the stream to record the state of.
     */
    public void record(Stream stream) {
      eventRecord(getEvent(), stream.getStream());
    }

    /**
     * Captures the contents of the default stream at the time of this call.
     */
    public void record() {
      record(DEFAULT_STREAM);
    }

    /**
     * Block the thread to wait for the event to complete.  Note that this does not follow any of
     * the java threading standards.  Interrupt will not work to wake up the thread.
     */
    public void sync() {
      eventSynchronize(getEvent());
    }

    @Override
    public String toString() {
      return "CUDA EVENT (ID: " + cleaner.id + " " + Long.toHexString(getEvent()) + ")";
    }

    @Override
    public synchronized void close() {
      cleaner.delRef();
      if (closed) {
        cleaner.logRefCountDebug("double free " + this);
        throw new IllegalStateException("Close called too many times " + this);
      }
      cleaner.clean(false);
      closed = true;
    }
  }

  /**
   * Gets the CUDA compute mode of the current device.
   *
   * @return the enum value of CudaComputeMode
   */
  public static CudaComputeMode getComputeMode() {
    return CudaComputeMode.fromNative(Cuda.getNativeComputeMode());
  }

  /**
   * Gets the GPU UUID of the current device.
   *
   * @return UUID of the current device as a byte array.
   */
  public static byte[] getGpuUuid() {
    return getNativeGpuUuid();
  }


  /**
   * Mapping: cudaMemGetInfo(size_t *free, size_t *total)
   */
  public static native CudaMemInfo memGetInfo() throws CudaException;

  /**
   * Allocate pinned memory on the host.  This call takes a long time, but can really speed up
   * memory transfers.
   * @param size how much memory, in bytes, to allocate.
   * @return the address to the allocated memory.
   * @throws CudaException on any error.
   */
  static native long hostAllocPinned(long size) throws CudaException;

  /**
   * Free memory allocated with hostAllocPinned.
   * @param ptr the pointer returned by hostAllocPinned.
   * @throws CudaException on any error.
   */
  static native void freePinned(long ptr) throws CudaException;

  /**
   * Copies bytes between buffers using the default CUDA stream.
   * The copy has completed when this returns, but the memory copy could overlap with
   * operations occurring on other streams.
   * Specifying pointers that do not match the copy direction results in undefined behavior.
   * @param dst   - Destination memory address
   * @param src   - Source memory address
   * @param count - Size in bytes to copy
   * @param kind  - Type of transfer. {@link CudaMemcpyKind}
   */
  static void memcpy(long dst, long src, long count, CudaMemcpyKind kind) {
    memcpy(dst, src, count, kind, DEFAULT_STREAM);
  }

  /**
   * Copies bytes between buffers using the default CUDA stream.
   * The copy has not necessarily completed when this returns, but the memory copy could
   * overlap with operations occurring on other streams.
   * Source and destination buffers must remain valid and unmodified until the stream is
   * synchronized.
   * Specifying pointers that do not match the copy direction results in undefined behavior.
   * @param dst   - Destination memory address
   * @param src   - Source memory address
   * @param count - Size in bytes to copy
   * @param kind  - Type of transfer. {@link CudaMemcpyKind}
   */
  static void asyncMemcpy(long dst, long src, long count, CudaMemcpyKind kind) {
    asyncMemcpy(dst, src, count, kind, DEFAULT_STREAM);
  }

  /**
   * Sets count bytes starting at the memory area pointed to by dst, with value.
   * The operation has completed when this returns, but it could overlap with operations occurring
   * on other streams.
   * @param dst   - Destination memory address
   * @param value - Byte value to set dst with
   * @param count - Size in bytes to set
   */
  public static native void memset(long dst, byte value, long count) throws CudaException;

  /**
   * Sets count bytes starting at the memory area pointed to by dst, with value.
   * The operation has not necessarily completed when this returns, but it could overlap with
   * operations occurring on other streams.
   * @param dst   - Destination memory address
   * @param value - Byte value to set dst with
   * @param count - Size in bytes to set
   */
  public static native void asyncMemset(long dst, byte value, long count) throws CudaException;

  /**
   * Get the id of the current device.
   * @return the id of the current device
   * @throws CudaException on any error
   */
  public static native int getDevice() throws CudaException;

  /**
   * Get the device count.
   * @return returns the number of compute-capable devices
   * @throws CudaException on any error
   */
  public static native int getDeviceCount() throws CudaException;

  /**
   * Set the id of the current device.
   * <p>Note this is relative to CUDA_SET_VISIBLE_DEVICES, e.g. if
   * CUDA_SET_VISIBLE_DEVICES=1,0, and you call setDevice(0), you will get device 1.
   * <p>Note if RMM has been initialized and the requested device ID does not
   * match the device used to initialize RMM then this will throw an error.
   * @throws CudaException on any error
   */
  public static native void setDevice(int device) throws CudaException, CudfException;

  /**
   * Set the device for this thread to the appropriate one. Java loves threads, but cuda requires
   * each thread to have the device set explicitly or it falls back to CUDA_VISIBLE_DEVICES. Most
   * JNI calls through the cudf API will do this for you, but if you are writing your own JNI
   * calls that extend cudf you might want to call this before calling into your JNI APIs to
   * ensure that the device is set correctly.
   * @throws CudaException on any error
   */
  public static native void autoSetDevice() throws CudaException;

  /**
   * Get the CUDA Driver version, which is the latest version of CUDA supported by the driver.
   * The version is returned as (1000 major + 10 minor). For example, CUDA 9.2 would be
   * represented by 9020. If no driver is installed,then 0 is returned as the driver version.
   *
   * @return the CUDA driver version
   * @throws CudaException on any error
   */
  public static native int getDriverVersion() throws CudaException;

  /**
   * Get the CUDA Runtime version of the current CUDA Runtime instance. The version is returned
   * as (1000 major + 10 minor). For example, CUDA 9.2 would be represented by 9020.
   *
   * @return the CUDA Runtime version
   * @throws CudaException on any error
   */
  public static native int getRuntimeVersion() throws CudaException;

  /**
   * Gets the CUDA device compute mode of the current device.
   *
   * @return the value of cudaComputeMode
   * @throws CudaException on any error
   */
  static native int getNativeComputeMode() throws CudaException;

  /**
   * Gets the Gpu UUID of the current device.
   *
   * @return UUID of the current device as a byte array.
   * @throws CudaException on any error
   */
  static native byte[] getNativeGpuUuid() throws CudaException;

  /**
   * Gets the major CUDA compute capability of the current device.
   *
   * For reference: https://developer.nvidia.com/cuda/gpus
   * Hardware Generation	Compute Capability
   *     Ampere	                8.x
   *     Turing	                7.5
   *     Volta	                7.0, 7.2
   *     Pascal	                6.x
   *     Maxwell                5.x
   *     Kepler	                3.x
   *     Fermi	                2.x
   *
   * @return The Major compute capability version number of the current CUDA device
   * @throws CudaException on any error
   */
  public static native int getComputeCapabilityMajor() throws CudaException;

  /**
   * Gets the minor CUDA compute capability of the current device.
   *
   * For reference: https://developer.nvidia.com/cuda/gpus
   * Hardware Generation	Compute Capability
   *     Ampere	                8.x
   *     Turing	                7.5
   *     Volta	                7.0, 7.2
   *     Pascal	                6.x
   *     Maxwell                5.x
   *     Kepler	                3.x
   *     Fermi	                2.x
   *
   * @return The Minor compute capability version number of the current CUDA device
   * @throws CudaException on any error
   */
  public static native int getComputeCapabilityMinor() throws CudaException;

  /**
   * Calls cudaFree(0). This can be used to initialize the GPU after a setDevice()
   * @throws CudaException on any error
   */
  public static native void freeZero() throws CudaException;

  /**
   * Create a CUDA stream
   * @param isNonBlocking whether stream should be non-blocking with respect to the default stream
   * @return handle to a CUDA stream
   * @throws CudaException on any error
   */
  static native long createStream(boolean isNonBlocking) throws CudaException;

  /**
   * Destroy a CUDA stream
   * @param stream handle to the CUDA stream to destroy
   * @throws CudaException on any error
   */
  static native void destroyStream(long stream) throws CudaException;

  /**
   * Have this stream not execute new work until the work recorded in event completes.
   * @param stream the stream handle.
   * @param event the event handle.
   */
  static native void streamWaitEvent(long stream, long event) throws CudaException;

  /**
   * Block the thread until the pending execution on the stream completes
   * @param stream the stream handle
   * @throws CudaException on any error.
   */
  static native void streamSynchronize(long stream) throws CudaException;

  /**
   * Create a CUDA event
   * @param enableTiming true if timing should be enabled.
   * @param blockingSync true if blocking sync should be enabled.
   * @return handle to a CUDA event
   * @throws CudaException on any error
   */
  static native long createEvent(boolean enableTiming, boolean blockingSync) throws CudaException;

  /**
   * Destroy a CUDA event
   * @param event handle to the CUDA event to destroy
   * @throws CudaException on any error
   */
  static native void destroyEvent(long event) throws CudaException;

  /**
   * Check to see if the event happened or not.
   * @param event the event handle
   * @return true the event finished else false.
   * @throws CudaException on any error.
   */
  static native boolean eventQuery(long event) throws CudaException;

  /**
   * Reset the state of this event to be what is on the stream right now.
   * @param event the event handle
   * @param stream the stream handle
   * @throws CudaException on any error.
   */
  static native void eventRecord(long event, long stream) throws CudaException;

  /**
   * Block the thread until the execution recorded in the event is complete.
   * @param event the event handle
   * @throws CudaException on any error.
   */
  static native void eventSynchronize(long event) throws CudaException;

  /**
   * Copies bytes between buffers using the specified CUDA stream.
   * The copy has completed when this returns, but the memory copy could overlap with
   * operations occurring on other streams.
   * Specifying pointers that do not match the copy direction results in undefined behavior.
   * @param dst destination memory address
   * @param src source memory address
   * @param count size in bytes to copy
   * @param kind direction of transfer. {@link CudaMemcpyKind}
   * @param stream CUDA stream to use for the copy
   */
  static void memcpy(long dst, long src, long count, CudaMemcpyKind kind, Stream stream) {
    memcpyOnStream(dst, src, count, kind.getValue(), stream.getStream());
  }

  private static native void memcpyOnStream(long dst, long src, long count, int kind,
      long stream) throws CudaException;

  /**
   * Copies bytes between buffers using the specified CUDA stream.
   * The copy has not necessarily completed when this returns, but the memory copy could
   * overlap with operations occurring on other streams.
   * Source and destination buffers must remain valid and unmodified until the stream is
   * synchronized.
   * Specifying pointers that do not match the copy direction results in undefined behavior.
   * @param dst destination memory address
   * @param src source memory address
   * @param count size in bytes to copy
   * @param kind direction of transfer. {@link CudaMemcpyKind}
   * @param stream CUDA stream to use for the copy
   */
  static void asyncMemcpy(long dst, long src, long count, CudaMemcpyKind kind, Stream stream) {
    asyncMemcpyOnStream(dst, src, count, kind.getValue(), stream.getStream());
  }

  private static native void asyncMemcpyOnStream(long dst, long src, long count, int kind,
                                                 long stream) throws CudaException;

  /**
   * This should only be used for tests, to enable or disable tests if the current environment
   * is not compatible with this version of the library.  Currently it only does some very
   * basic checks, but these may be expanded in the future depending on needs.
   * @return true if it is compatible else false.
   */
  public static synchronized boolean isEnvCompatibleForTesting() {
    if (isCompat == null) {
      if (NativeDepsLoader.libraryLoaded()) {
        try {
          int device = getDevice();
          if (device >= 0) {
            isCompat = true;
            return isCompat;
          }
        } catch (Throwable e) {
          log.error("Error trying to detect device", e);
        }
      }
      isCompat = false;
    }
    return isCompat;
  }

  /**
   * Whether per-thread default stream is enabled.
   */
  public static native boolean isPtdsEnabled();

  /**
   * Copy data from multiple device buffer sources to multiple device buffer destinations.
   * For each buffer to copy there is a corresponding entry in the destination address, source
   * address, and copy size vectors.
   * The copies are async and may not have completed when this returns; source and destination
   * buffers must remain valid and unmodified until the stream is synchronized.
   * @param destAddrs vector of device destination addresses
   * @param srcAddrs vector of device source addresses
   * @param copySizes vector of copy sizes
   * @param stream CUDA stream to use for the copy
   */
  public static void multiBufferCopyAsync(long[] destAddrs,
                                          long[] srcAddrs,
                                          long[] copySizes,
                                          Stream stream) {
    if (destAddrs == null) {
      throw new NullPointerException("destAddrs is null");
    }
    if (srcAddrs == null) {
      throw new NullPointerException("srcAddrs is null");
    }
    if (copySizes == null) {
      throw new NullPointerException("copySizes is null");
    }
    if (stream == null) {
      throw new NullPointerException("stream is null");
    }
    if (destAddrs.length != srcAddrs.length || copySizes.length != destAddrs.length) {
      throw new IllegalArgumentException(
          "Mismatched array lengths: destAddrs=" + destAddrs.length +
          ", srcAddrs=" + srcAddrs.length + ", copySizes=" + copySizes.length);
    }
    if (destAddrs.length == 0) {
      return;
    }
    try (NvtxRange copyRange = new NvtxRange("multiBufferCopyAsync", NvtxColor.CYAN)) {
      multiBufferCopyOnStream(destAddrs, srcAddrs, copySizes, stream.getStream());
    }
  }

  private static native void multiBufferCopyOnStream(long[] destAddrs,
                                                     long[] srcAddrs,
                                                     long[] copySizes,
                                                     long stream) throws CudaException;
  /**
   * Begins an Nsight profiling session, if a profiler is currently attached.
   * @note if a profiler session has a already started, `profilerStart` has
   * no effect.
   */
  public static native void profilerStart();

  /**
   * Stops an active Nsight profiling session.
   * @note if a profiler session isn't active, `profilerStop` has
   * no effect.
   */
  public static native void profilerStop();

  /**
   * Synchronizes the whole device using cudaDeviceSynchronize.
   * @note this is very expensive and should almost never be used
   */
  public static native void deviceSynchronize();

  /**
   * Whether the current device supports CUDA memory pools that can be exported as POSIX file
   * descriptors. These are the checks RMM makes before creating such a pool. Required by
   * {@link RmmAllocationMode#CUDA_ASYNC_POSIX_FD} and {@link #memPoolExportToPosixFd(long)}.
   * @throws CudaException on any error.
   */
  public static native boolean isMemPoolPosixFdSupported() throws CudaException;

  /**
   * Export a CUDA memory pool as a POSIX file descriptor with
   * cudaMemPoolExportToShareableHandle, so another process on the same host can import it with
   * {@link #memPoolImportFromPosixFd(int)}. The pool must have been created with POSIX file
   * descriptor handles, for example by
   * {@link RmmCudaAsyncMemoryResource.HandleType#POSIX_FILE_DESCRIPTOR}.
   * <p><b>Ownership and order of release across processes.</b> The exporting process owns the
   * pool and every allocation in it. The importing process owns the pool and the pointers it
   * imports, and releases them before the exporting process releases the originals:
   * <ol>
   *   <li>Exporting process: export the pool with this method and send the file descriptor to
   *       the importing process, for example over a Unix domain socket. The returned file
   *       descriptor belongs to the caller, which closes it once it has been sent.</li>
   *   <li>Importing process: import the pool with {@link #memPoolImportFromPosixFd(int)}, which
   *       closes the file descriptor it is given.</li>
   *   <li>Exporting process, per allocation: once the work that writes the allocation has
   *       completed, export it with {@link #memPoolExportPointer(long)} and send the export data
   *       and the size of the allocation. Keep the allocation until the importing process
   *       reports that it freed its pointer.</li>
   *   <li>Importing process, per allocation: import it with
   *       {@link #memPoolImportPointer(long, byte[])}, use it, free it with
   *       {@link #freeAsync(long, Stream)}, synchronize that stream, then tell the exporting
   *       process the pointer is freed.</li>
   *   <li>Exporting process: free the allocation.</li>
   *   <li>Importing process: once every pointer it imported from the pool is freed, destroy the
   *       imported pool with {@link #memPoolDestroy(long)}. Until it is destroyed, the imported
   *       pool keeps the exporting process's memory allocated.</li>
   *   <li>Exporting process: close the memory resource that owns the pool after its
   *       allocations are freed; RMM destroys the pool. Do not call
   *       {@link #memPoolDestroy(long)} on a pool that RMM owns.</li>
   * </ol>
   * <p>This method is experimental and subject to change.
   * @param pool the cudaMemPool_t to export
   * @return a new file descriptor that the caller owns and must close
   * @throws CudaException on any error.
   */
  public static native int memPoolExportToPosixFd(long pool) throws CudaException;

  /**
   * Import a CUDA memory pool exported by {@link #memPoolExportToPosixFd(long)} in another
   * process, with cudaMemPoolImportFromShareableHandle. The file descriptor is closed, whether
   * or not the import succeeds; the imported pool keeps its own reference to the memory. The
   * caller must destroy the returned pool with {@link #memPoolDestroy(long)} after every pointer
   * imported from it has been freed.
   * <p>See {@link #memPoolExportToPosixFd(long)} for which process owns what and the order of
   * release across processes.
   * <p>This method is experimental and subject to change.
   * @param fd the file descriptor received from the exporting process
   * @return the imported cudaMemPool_t
   * @throws CudaException on any error.
   */
  public static native long memPoolImportFromPosixFd(int fd) throws CudaException;

  /**
   * Destroy a CUDA memory pool with cudaMemPoolDestroy. The call returns cudaErrorInvalidValue if
   * the pool cannot be destroyed.
   * <p>See {@link #memPoolExportToPosixFd(long)} for which process owns what and the order of
   * release across processes.
   * <p>This method is experimental and subject to change.
   * @param pool the cudaMemPool_t to destroy
   * @throws CudaException on any error.
   */
  public static native void memPoolDestroy(long pool) throws CudaException;

  /**
   * Get the data another process needs to import an allocation, with cudaMemPoolExportPointer.
   * The allocation must come from a pool that has already been exported with
   * {@link #memPoolExportToPosixFd(long)}; CUDA returns cudaErrorInvalidValue for a pool that
   * has not been exported.
   * <p>This API does not give the importing process the size of the allocation. The exporting
   * process must send the size along with the export data.
   * <p>Tested only with one exported pointer per allocation, at the start of that allocation.
   * Exporting several pointers into one large allocation (for example sub-buffers at different
   * offsets) is not tested.
   * <p>See {@link #memPoolExportToPosixFd(long)} for which process owns what and the order of
   * release across processes.
   * <p>This method is experimental and subject to change.
   * @param ptr the device address to export
   * @return the cudaMemPoolPtrExportData bytes, to pass to
   *         {@link #memPoolImportPointer(long, byte[])}
   * @throws CudaException on any error.
   */
  public static native byte[] memPoolExportPointer(long ptr) throws CudaException;

  /**
   * Import an allocation exported by {@link #memPoolExportPointer(long)} in another process,
   * with cudaMemPoolImportPointer. The returned pointer must be freed with
   * {@link #freeAsync(long, Stream)} before the pool is destroyed.
   * <p>The imported memory must not be accessed before the allocation completes in the exporting
   * process. Every importing process must free its pointer before the exporting process frees
   * the allocation. {@link #freeAsync(long, Stream)} only enqueues the free; it must have
   * completed on its stream (for example after {@link Stream#sync()}) before the exporting
   * process frees the allocation.
   * <p>The returned pointer carries no size; use the size the exporting process sent with the
   * export data.
   * <p>Tested only with one exported pointer per allocation, at the start of that allocation.
   * Exporting several pointers into one large allocation (for example sub-buffers at different
   * offsets) is not tested.
   * <p>See {@link #memPoolExportToPosixFd(long)} for which process owns what and the order of
   * release across processes.
   * <p>This method is experimental and subject to change.
   * @param pool the pool imported with {@link #memPoolImportFromPosixFd(int)}
   * @param exportData the bytes returned by {@link #memPoolExportPointer(long)}
   * @return the device address of the allocation in this process
   * @throws CudaException on any error.
   */
  public static native long memPoolImportPointer(long pool, byte[] exportData)
      throws CudaException;

  /**
   * Free a pointer with cudaFreeAsync on the given stream. The memory is not released until the
   * free completes on the stream. For a pointer from {@link #memPoolImportPointer(long, byte[])},
   * see {@link #memPoolExportToPosixFd(long)} for the order of release across processes.
   * @param ptr the pointer to free, for example one returned by
   *            {@link #memPoolImportPointer(long, byte[])}
   * @param stream the stream to free on
   * @throws CudaException on any error.
   */
  public static void freeAsync(long ptr, Stream stream) throws CudaException {
    freeAsync(ptr, stream.getStream());
  }

  private static native void freeAsync(long ptr, long stream) throws CudaException;
}

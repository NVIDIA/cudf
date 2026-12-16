/*
 *
 *  SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *  SPDX-License-Identifier: Apache-2.0
 *
 */

package ai.rapids.cudf;

import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.SynchronousQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import static org.junit.jupiter.api.Assertions.*;

class PinnedMemoryPoolTest extends CudfTestBase {
  private static final Logger log = LoggerFactory.getLogger(PinnedMemoryPoolTest.class);

  @AfterEach
  void teardown() {
    if (PinnedMemoryPool.isInitialized()) {
      PinnedMemoryPool.shutdown();
    }
  }

  private static void awaitFuture(Future<?> future, String workerName, long deadlineNanos)
      throws Exception {
    long remainingNanos = Math.max(1L, deadlineNanos - System.nanoTime());
    try {
      future.get(remainingNanos, TimeUnit.NANOSECONDS);
    } catch (TimeoutException e) {
      fail(workerName + " timed out waiting to finish", e);
    }
  }

  @Test
  void init() {
    assertFalse(PinnedMemoryPool.isInitialized());
    PinnedMemoryPool.initialize(1024*1024*500L);
    assertTrue(PinnedMemoryPool.isInitialized());
    PinnedMemoryPool.shutdown();
    assertFalse(PinnedMemoryPool.isInitialized());
  }

  @Test
  void initWithParallelFirstTouch() {
    final long poolSize = 16L * 1024 * 1024;
    assertFalse(PinnedMemoryPool.isInitialized());
    PinnedMemoryPool.initialize(poolSize, 0, true, 4);
    assertTrue(PinnedMemoryPool.isInitialized());
    assertEquals(poolSize, PinnedMemoryPool.getTotalPoolSizeBytes());

    try (HostMemoryBuffer buffer = PinnedMemoryPool.tryAllocate(poolSize)) {
      assertNotNull(buffer);
      buffer.setByte(0, (byte) 0x5a);
      assertEquals((byte) 0x5a, buffer.getByte(0));
      assertNull(PinnedMemoryPool.tryAllocate(1));
    }

    long fallbackPtr = Rmm.allocFromFallbackPinnedPool(1024);
    Rmm.freeFromFallbackPinnedPool(fallbackPtr, 1024);
  }

  @Test
  void initParallelPoolWithNonPageAlignedSize() {
    final long poolSize = 16L * 1024 * 1024 + 256;
    PinnedMemoryPool.initialize(poolSize, 0, true, 4);
    assertEquals(poolSize, PinnedMemoryPool.getTotalPoolSizeBytes());

    try (HostMemoryBuffer buffer = PinnedMemoryPool.tryAllocate(poolSize)) {
      assertNotNull(buffer);
      buffer.setByte(poolSize - 1, (byte) 0x5a);
      assertEquals((byte) 0x5a, buffer.getByte(poolSize - 1));
      assertNull(PinnedMemoryPool.tryAllocate(1));
    }
  }

  @Test
  void validateInitializationArguments() {
    assertThrows(IllegalArgumentException.class,
        () -> PinnedMemoryPool.initialize(16L * 1024 * 1024, 0, false, 0));
    assertFalse(PinnedMemoryPool.isInitialized());
  }

  @Test
  void failedInitFallsBackAndCanRetry() {
    // Negative pool size to intentionally fail initialization.
    PinnedMemoryPool.initialize(-1, 0, false, 2);
    try (HostMemoryBuffer buffer = PinnedMemoryPool.allocate(1024)) {
      assertNotNull(buffer);  // this falls back
    }
    assertFalse(PinnedMemoryPool.isInitialized());
    // Initialization can be retried.
    PinnedMemoryPool.initialize(16L * 1024 * 1024, 0, false, 2);
    assertTrue(PinnedMemoryPool.isInitialized());
  }

  @Test
  void allocate() {
    PinnedMemoryPool.initialize(1024*1024*500L);
    for (int i = 2048000; i < 1024*1024*1024; i = i * 2) {
      log.warn("STARTING TEST FOR size = " + i);
      HostMemoryBuffer buff = null;
      HostMemoryBuffer buff2 = null;
      HostMemoryBuffer buff3 = null;
      try {
        buff = PinnedMemoryPool.allocate(i);
        assertEquals(i, buff.length);
        buff2 = PinnedMemoryPool.allocate(i / 2);
        assertEquals(i/2, buff2.length);
        buff.close();
        buff = null;
        buff3 = PinnedMemoryPool.allocate(i * 2);
        assertEquals(i * 2, buff3.length);
      } finally {
        if (buff != null) {
          buff.close();
        }
        if (buff3 != null) {
          buff3.close();
        }
        if (buff2 != null) {
          buff2.close();
        }
      }
      log.warn("DONE TEST FOR size = " + i + "\n");
    }
  }

  @Test
  void testFragmentationAndExhaustion() {
    final long poolSize = 15 * 1024L;
    PinnedMemoryPool.initialize(poolSize);
    assertEquals(poolSize, PinnedMemoryPool.getTotalPoolSizeBytes());
    HostMemoryBuffer[] buffers = new HostMemoryBuffer[5];
    try {
      buffers[0] = PinnedMemoryPool.tryAllocate(1024);
      assertNotNull(buffers[0]);
      buffers[1] = PinnedMemoryPool.tryAllocate(2048);
      assertNotNull(buffers[1]);
      buffers[2] = PinnedMemoryPool.tryAllocate(4096);
      assertNotNull(buffers[2]);
      buffers[1].close();
      buffers[1] = null;
      buffers[1] = PinnedMemoryPool.tryAllocate(8192);
      assertNotNull(buffers[1]);
      buffers[3] = PinnedMemoryPool.tryAllocate(2048);
      assertNotNull(buffers[3]);
      buffers[4] = PinnedMemoryPool.tryAllocate(64);
      assertNull(buffers[4]);
      buffers[0].close();
      buffers[0] = null;
      buffers[4] = PinnedMemoryPool.tryAllocate(64);
      assertNotNull(buffers[4]);
    } finally {
      for (HostMemoryBuffer buffer : buffers) {
        if (buffer != null) {
          buffer.close();
        }
      }
    }
  }

  @Test
  void testTouchPinnedMemory() {
    final long poolSize = 15 * 1024L;
    PinnedMemoryPool.initialize(poolSize);
    int bufLength = 256;
    try(HostMemoryBuffer hmb = PinnedMemoryPool.allocate(bufLength);
        HostMemoryBuffer hmb2 = PinnedMemoryPool.allocate(bufLength)) {
      ByteBuffer bb = hmb.asByteBuffer(0, bufLength);
      for (int i = 0; i < bufLength; i++) {
        bb.put(i, (byte)i);
      }
      hmb2.copyFromHostBuffer(0, hmb, 0, bufLength);
      ByteBuffer bb2 = hmb2.asByteBuffer(0, bufLength);
      for (int i = 0; i < bufLength; i++) {
        assertEquals(bb.get(i), bb2.get(i));
      }
    }
  }

  @Test
  void testZeroSizedAllocation() {
    final long poolSize = 4 * 1024L;
    PinnedMemoryPool.initialize(poolSize);
    assertEquals(poolSize, PinnedMemoryPool.getTotalPoolSizeBytes());
    try (HostMemoryBuffer buffer = PinnedMemoryPool.tryAllocate(0)) {
      assertNotNull(buffer);
      assertEquals(0, buffer.getLength());
      assertThrows(IllegalStateException.class, PinnedMemoryPool::shutdown);
    }
  }

  @Test
  void testShutdownWithLiveSlice() {
    final long size = 4096;
    assertNull(PinnedMemoryPool.tryAllocate(size));
    PinnedMemoryPool.initialize(size);
    HostMemoryBuffer slice;
    try (HostMemoryBuffer buffer = PinnedMemoryPool.tryAllocate(size)) {
      assertNotNull(buffer);
      assertNull(PinnedMemoryPool.tryAllocate(size));
      slice = buffer.slice(0, 1);
    }
    try (HostMemoryBuffer held = slice) {
      assertThrows(IllegalStateException.class, PinnedMemoryPool::shutdown);
      assertTrue(PinnedMemoryPool.isInitialized());
      held.setByte(0, (byte) 42);
      assertEquals(42, held.getByte(0));
    }
    PinnedMemoryPool.shutdown();
    assertFalse(PinnedMemoryPool.isInitialized());
    PinnedMemoryPool.initialize(size);
    try (HostMemoryBuffer buffer = PinnedMemoryPool.tryAllocate(size)) {
      assertNotNull(buffer);
    }
  }

  @Test
  void testShutdownWithFallbackAllocation() {
    final long size = 4096;
    assertThrows(IllegalStateException.class, () -> Rmm.allocFromFallbackPinnedPool(size));
    PinnedMemoryPool.initialize(size);
    assertTrue(PinnedMemoryPool.isInitialized());
    for (long bytes : new long[]{size, 2 * size, 0}) {
      long ptr = Rmm.allocFromFallbackPinnedPool(bytes);
      try {
        if (ptr != 0) {
          assertThrows(IllegalStateException.class, PinnedMemoryPool::shutdown);
          assertTrue(PinnedMemoryPool.isInitialized());
        } else {
          assertEquals(0, bytes);
        }
      } finally {
        Rmm.freeFromFallbackPinnedPool(ptr, bytes);
      }
    }
    PinnedMemoryPool.shutdown();
    assertThrows(IllegalStateException.class, () -> Rmm.allocFromFallbackPinnedPool(size));
    PinnedMemoryPool.initialize(size, 0, false);
    assertTrue(PinnedMemoryPool.isInitialized());
    assertThrows(IllegalStateException.class, () -> Rmm.allocFromFallbackPinnedPool(size));
  }

  @Test
  void testOnlyOwnerCanUninstallSharedPool() {
    final long size = 4096;
    long owner = Rmm.newPinnedPoolMemoryResource(size, size);
    try {
      Rmm.setCudfPinnedPoolMemoryResource(owner);
      // A failed install must clean up its own pool, leaving the shared pool in place.
      PinnedMemoryPool.initialize(size);
      assertFalse(PinnedMemoryPool.isInitialized());
      PinnedMemoryPool.initialize(size, 0, false);
      assertTrue(PinnedMemoryPool.isInitialized());
      PinnedMemoryPool.shutdown();
      long ptr = Rmm.allocFromFallbackPinnedPool(size);
      try {
        assertNotEquals(0, ptr);
        assertEquals(-1, Rmm.allocFromPinnedPool(owner, size));
      } finally {
        Rmm.freeFromFallbackPinnedPool(ptr, size);
      }
    } finally {
      Rmm.releasePinnedPoolMemoryResource(owner);
    }
  }

  // This test simulates cuIO using our fallback pinned pool wrapper
  // we should be able to either go to the pool, in this case 15KB in size
  // or we should be falling back to pinned cudaMallocHost/cudaFreeHost.
  @Test
  void testFallbackPinnedPool() {
    final long poolSize = 15 * 1024L;
    PinnedMemoryPool.initialize(poolSize);
    assertEquals(poolSize, PinnedMemoryPool.getTotalPoolSizeBytes());

    long ptr = Rmm.allocFromFallbackPinnedPool(1347);  // this doesn't fallback
    long ptr2 = Rmm.allocFromFallbackPinnedPool(15 * 1024L);  // this does
    Rmm.freeFromFallbackPinnedPool(ptr, 1347); // free from pool
    Rmm.freeFromFallbackPinnedPool(ptr2, 15*1024); // free from fallback

    ptr = Rmm.allocFromFallbackPinnedPool(15*1024L); // this doesn't fallback
    ptr2 = Rmm.allocFromFallbackPinnedPool(15*1024L); // this does
    Rmm.freeFromFallbackPinnedPool(ptr, 15*1024L); // free from pool
    Rmm.freeFromFallbackPinnedPool(ptr2, 15*1024L); // free from fallback
  }

  @Test
  void testSharedPoolSyncBeforeHostWriteSingleThread() {
    final int size = 4 * 1024 * 1024;
    final long poolSize = ((size + 255L) & ~255L) + 4096L;
    final int iterations = 20;
    for (int workers : new int[]{1, 4}) {
      PinnedMemoryPool.initialize(poolSize, 0, true, workers);
      try (Scalar warmup = Scalar.fromString("warmup")) {
        warmup.getUTF8();
      }
      byte[] expected = new byte[size];
      for (int i = 0; i < iterations; i++) {
        byte old = (byte) ('A' + i % 26);
        byte replacement = (byte) ('a' + i % 26);
        Arrays.fill(expected, old);
        try (Scalar s = Scalar.fromUTF8String(expected);
             HostMemoryBuffer buf = PinnedMemoryPool.tryAllocate(size)) {
          assertNotNull(buf);
          buf.setMemory(size - 4096, 4096, replacement);
          buf.setMemory(0, size, replacement);
          assertArrayEquals(expected, s.getUTF8());
        }
      }
      PinnedMemoryPool.shutdown();
    }
  }

  // A worker stuck in JNI can outlive a timed wait or interruption. Give these tests
  // their own JVM so JUnit teardown cannot destroy a pool a worker may still use.
  private static void runIsolated(String scenario, Path dir) throws Exception {
    String java = Paths.get(System.getProperty("java.home"), "bin", "java").toString();
    String classPath = System.getProperty("surefire.test.class.path",
        System.getProperty("java.class.path"));
    List<String> command = new ArrayList<>(Arrays.asList(java, "-ea", "-cp", classPath));
    String nativeDir = System.getProperty("ai.rapids.cudf.lib-native-dir");
    if (nativeDir != null) {
      command.add("-Dai.rapids.cudf.lib-native-dir=" + nativeDir);
    }
    command.add(PinnedMemoryPoolTest.class.getName());
    command.add(scenario);
    Path output = dir.resolve("worker.log");
    Process child = new ProcessBuilder(command).redirectErrorStream(true)
        .redirectOutput(output.toFile()).start();
    boolean exited;
    try (AutoCloseable cleanup = () -> {
      if (child.isAlive()) {
        assertTrue(child.destroyForcibly().waitFor(10, TimeUnit.SECONDS),
            scenario + " child JVM did not exit after forced termination");
      }
    }) {
      // Two pool configurations can each spend 120s on futures and 60s on termination.
      exited = child.waitFor(7, TimeUnit.MINUTES);
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      throw e;
    }
    if (!exited || child.exitValue() != 0) {
      String reason = exited ? " exited with " + child.exitValue() : " timed out";
      String logOutput = new String(Files.readAllBytes(output), StandardCharsets.UTF_8);
      fail(scenario + reason + "\n" + logOutput);
    }
  }

  public static void main(String[] args) throws Exception {
    PinnedMemoryPoolTest test = new PinnedMemoryPoolTest();
    test.beforeEach();
    switch (args[0]) {
      case "crossThreadReuse":
        crossThreadReuse();
        break;
      case "concurrentAllocateAndFree":
        concurrentAllocateAndFree();
        break;
      case "withoutCudfDevice":
        withoutCudfDevice();
        break;
      default:
        throw new IllegalArgumentException(args[0]);
    }
    // Only a successful return guarantees that all workers have stopped.
    test.teardown();
    afterAll();
  }

  private static AutoCloseable stopWorkersOnClose(ExecutorService executor) {
    return () -> {
      executor.shutdownNow();
      assertTrue(executor.awaitTermination(60, TimeUnit.SECONDS),
          "workers did not terminate before pool teardown");
    };
  }

  @Test
  void testSharedPoolSyncCrossThreadReuse(@TempDir Path dir) throws Exception {
    runIsolated("crossThreadReuse", dir);
  }

  private static void crossThreadReuse() throws Exception {
    final int size = 4 * 1024 * 1024;
    final long poolSize = ((size + 255L) & ~255L) + 4096L;
    final int iterations = 10;
    for (int workers : new int[]{1, 4}) {
      PinnedMemoryPool.initialize(poolSize, 0, true, workers);
      try (Scalar warmup = Scalar.fromString("warmup")) {
        warmup.getUTF8();
      }
      ExecutorService executor = Executors.newFixedThreadPool(2);
      SynchronousQueue<Scalar> toConsumer = new SynchronousQueue<>();
      SynchronousQueue<Object> writeDone = new SynchronousQueue<>();
      SynchronousQueue<Object> validated = new SynchronousQueue<>();
      SynchronousQueue<Object> released = new SynchronousQueue<>();
      try (AutoCloseable workersOnClose = stopWorkersOnClose(executor)) {
        Future<?> producer = executor.submit(() -> {
          Cuda.setDevice(0);
          byte[] expected = new byte[size];
          for (int i = 0; i < iterations; i++) {
            byte old = (byte) ('A' + i % 26);
            Arrays.fill(expected, old);
            try (Scalar s = Scalar.fromUTF8String(expected)) {
              assertTrue(toConsumer.offer(s, 60, TimeUnit.SECONDS),
                  "consumer did not accept scalar");
              assertNotNull(writeDone.poll(60, TimeUnit.SECONDS),
                  "consumer did not finish host writes");
              assertArrayEquals(expected, s.getUTF8());
              assertTrue(validated.offer(new Object(), 60, TimeUnit.SECONDS),
                  "consumer did not accept validation");
              assertNotNull(released.poll(60, TimeUnit.SECONDS),
                  "consumer did not release pinned buffer");
            }
          }
          return null;
        });
        Future<?> consumer = executor.submit(() -> {
          Cuda.setDevice(0);
          for (int i = 0; i < iterations; i++) {
            Scalar s = toConsumer.poll(60, TimeUnit.SECONDS);
            assertNotNull(s, "producer did not deliver scalar");
            byte replacement = (byte) ('a' + i % 26);
            HostMemoryBuffer buf = null;
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(60);
            while (buf == null && System.nanoTime() < deadline) {
              buf = PinnedMemoryPool.tryAllocate(size);
              if (buf == null) {
                try {
                  Thread.sleep(1);
                } catch (InterruptedException e) {
                  Thread.currentThread().interrupt();
                  return null;
                }
              }
            }
            assertNotNull(buf, "timed out waiting for pinned pool buffer");
            try (HostMemoryBuffer b = buf) {
              b.setMemory(size - 4096, 4096, replacement);
              b.setMemory(0, size, replacement);
              assertTrue(writeDone.offer(new Object(), 60, TimeUnit.SECONDS),
                  "producer did not accept write completion");
              assertNotNull(validated.poll(60, TimeUnit.SECONDS),
                  "producer did not validate scalar");
            }
            assertTrue(released.offer(new Object(), 60, TimeUnit.SECONDS),
                "producer did not wait for buffer release");
          }
          return null;
        });
        final long joinDeadlineNanos = System.nanoTime() + TimeUnit.SECONDS.toNanos(120);
        awaitFuture(producer, "producer", joinDeadlineNanos);
        awaitFuture(consumer, "consumer", joinDeadlineNanos);
      }
      PinnedMemoryPool.shutdown();
    }
  }

  @Test
  void testConcurrentAllocateAndFree(@TempDir Path dir) throws Exception {
    runIsolated("concurrentAllocateAndFree", dir);
  }

  private static void concurrentAllocateAndFree() throws Exception {
    final long poolSize = 2L * 1024 * 1024;
    final long contentionSize = 1L * 1024 * 1024;
    PinnedMemoryPool.initialize(poolSize, 0, true, 4);
    final int threads = 4;
    final int rounds = 50;
    final CyclicBarrier readyToAlloc = new CyclicBarrier(threads);
    final CyclicBarrier afterAlloc = new CyclicBarrier(threads);
    final AtomicInteger allocSuccessCount = new AtomicInteger(0);
    final AtomicInteger contentionNullCount = new AtomicInteger(0);
    ExecutorService executor = Executors.newFixedThreadPool(threads);
    try (AutoCloseable workersOnClose = stopWorkersOnClose(executor)) {
      List<Future<?>> futures = new ArrayList<>();
      for (int t = 0; t < threads; t++) {
        final int id = t;
        futures.add(executor.submit(() -> {
          Cuda.setDevice(0);
          byte marker = (byte) (id + 1);
          readyToAlloc.await(60, TimeUnit.SECONDS);
          try (HostMemoryBuffer held = PinnedMemoryPool.tryAllocate(contentionSize)) {
            if (held != null) {
              allocSuccessCount.incrementAndGet();
              held.setByte(0, marker);
              held.setByte(contentionSize - 1, marker);
            } else {
              contentionNullCount.incrementAndGet();
            }
            afterAlloc.await(60, TimeUnit.SECONDS);
            if (held != null) {
              assertEquals(marker, held.getByte(0));
              assertEquals(marker, held.getByte(contentionSize - 1));
            }
          }
          Random rng = new Random(0x5EEDL + id);
          for (int r = 0; r < rounds; r++) {
            long size = 64L * 1024 * (1L << rng.nextInt(6));
            try (HostMemoryBuffer buf = PinnedMemoryPool.tryAllocate(size)) {
              if (buf == null) {
                continue;
              }
              buf.setByte(0, marker);
              buf.setByte(size - 1, marker);
              assertEquals(marker, buf.getByte(0));
              assertEquals(marker, buf.getByte(size - 1));
            }
          }
          return null;
        }));
      }
      final long joinDeadlineNanos = System.nanoTime() + TimeUnit.SECONDS.toNanos(120);
      for (int i = 0; i < futures.size(); i++) {
        awaitFuture(futures.get(i), "worker " + i, joinDeadlineNanos);
      }
    }
    assertEquals(2, allocSuccessCount.get(), "two allocations should fill the pool");
    assertEquals(2, contentionNullCount.get(), "the other two allocations should fail");
    try (HostMemoryBuffer buf = PinnedMemoryPool.tryAllocate(poolSize)) {
      assertNotNull(buf);
    }
  }

  @Test
  void testAllocateOnThreadWithoutCudfDevice(@TempDir Path dir) throws Exception {
    runIsolated("withoutCudfDevice", dir);
  }

  private static void withoutCudfDevice() throws Exception {
    // Shutting down RMM resets Cudf_device to cudaInvalidDeviceId, so
    // auto_set_device is a no-op and threads that never call Cuda.setDevice
    // have no current CUDA context. Pinned pool allocation must still
    // synchronize the default stream on such threads (cudf#25740).
    if (Rmm.isInitialized()) {
      Rmm.shutdown();
    }
    PinnedMemoryPool.initialize(4L * 1024 * 1024, -1, true, 1);
    ExecutorService poolExecutor = Executors.newSingleThreadExecutor();
    try (AutoCloseable workersOnClose = stopWorkersOnClose(poolExecutor)) {
      Future<?> poolWorker = poolExecutor.submit(() -> {
        try (HostMemoryBuffer buf = PinnedMemoryPool.tryAllocate(4096)) {
          assertNotNull(buf);
          buf.setByte(0, (byte) 0x5a);
          assertEquals((byte) 0x5a, buf.getByte(0));
        }
        try (HostMemoryBuffer buf = PinnedMemoryPool.allocate(4096)) {
          assertNotNull(buf);
          buf.setByte(0, (byte) 0x5b);
          assertEquals((byte) 0x5b, buf.getByte(0));
        }
        return null;
      });
      awaitFuture(poolWorker, "pool worker",
          System.nanoTime() + TimeUnit.SECONDS.toNanos(60));
    }
    ExecutorService fallbackExecutor = Executors.newSingleThreadExecutor();
    try (AutoCloseable workersOnClose = stopWorkersOnClose(fallbackExecutor)) {
      Future<?> fallbackWorker = fallbackExecutor.submit(() -> {
        long ptr = Rmm.allocFromFallbackPinnedPool(4096);
        assertNotEquals(0L, ptr);
        Rmm.freeFromFallbackPinnedPool(ptr, 4096);
        return null;
      });
      awaitFuture(fallbackWorker, "fallback worker",
          System.nanoTime() + TimeUnit.SECONDS.toNanos(60));
    }
  }
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

public class CudaTest {

  @Test
  public void testGetCudaRuntimeInfo() {
    // The driver version is not necessarily larger than runtime version. Drivers of previous
    // version are also able to support runtime of later version, only if they support same
    // kinds of computeModes.
    assert Cuda.getDriverVersion() >= 1000;
    assert Cuda.getRuntimeVersion() >= 1000;
    assertEquals(Cuda.getNativeComputeMode(), Cuda.getComputeMode().nativeId);

    // test UUID
    byte[] uuid = Cuda.getGpuUuid();
    assertEquals(uuid.length, 16);
    long v = 0;
    for (int i = 0; i < uuid.length; i++) {
      v += uuid[i];
    }
    assertNotEquals(0, v);
  }

  @Tag("noSanitizer")
  @Test
  public void testCudaException() {
    assertThrows(CudaException.class, () -> {
          try {
            Cuda.freePinned(-1L);
          } catch (CudaFatalException fatalEx) {
            throw new AssertionError("Expected CudaException but got fatal error", fatalEx);
          } catch (CudaException ex) {
            assertEquals(CudaException.CudaError.cudaErrorInvalidValue, ex.getCudaError());
            throw ex;
          }
        }
    );
    // non-fatal CUDA error will not fail subsequent CUDA calls
    try (ColumnVector cv = ColumnVector.fromBoxedInts(1, 2, 3, 4, 5)) {
    }
  }

  private static byte[] randomBytes(int size, long seed) {
    byte[] data = new byte[size];
    new Random(seed).nextBytes(data);
    return data;
  }

  private static void verifyMultiBufferCopy(int[] sizes, Cuda.Stream stream) {
    int n = sizes.length;
    byte[][] expected = new byte[n][];
    long[] destAddrs = new long[n];
    long[] srcAddrs = new long[n];
    long[] copySizes = new long[n];

    try (CloseableArray<DeviceMemoryBuffer> srcBufs =
             CloseableArray.wrap(new DeviceMemoryBuffer[n]);
         CloseableArray<DeviceMemoryBuffer> dstBufs =
             CloseableArray.wrap(new DeviceMemoryBuffer[n])) {
      for (int i = 0; i < n; i++) {
        int size = sizes[i];
        expected[i] = randomBytes(size, 1000L + i);
        byte[] sentinel = new byte[size];
        Arrays.fill(sentinel, (byte) 0x5A);

        DeviceMemoryBuffer src = DeviceMemoryBuffer.allocate(size, stream);
        srcBufs.set(i, src);
        DeviceMemoryBuffer dst = DeviceMemoryBuffer.allocate(size, stream);
        dstBufs.set(i, dst);

        try (HostMemoryBuffer hostInit = HostMemoryBuffer.allocate(size, false);
             HostMemoryBuffer hostSentinel = HostMemoryBuffer.allocate(size, false)) {
          hostInit.setBytes(0, expected[i], 0, size);
          hostSentinel.setBytes(0, sentinel, 0, size);
          src.copyFromHostBuffer(0, hostInit, 0, size, stream);
          dst.copyFromHostBuffer(0, hostSentinel, 0, size, stream);
        }
        destAddrs[i] = dst.getAddress();
        srcAddrs[i] = src.getAddress();
        copySizes[i] = size;
      }

      Cuda.multiBufferCopyAsync(destAddrs, srcAddrs, copySizes, stream);
      stream.sync();

      for (int i = 0; i < n; i++) {
        int size = sizes[i];
        byte[] actual = new byte[size];
        try (HostMemoryBuffer hostOut = HostMemoryBuffer.allocate(size, false)) {
          hostOut.copyFromDeviceBuffer(dstBufs.get(i), stream);
          hostOut.getBytes(actual, 0, 0, size);
        }
        assertArrayEquals(expected[i], actual, "Mismatch at buffer index " + i);
      }
    }
  }

  @Test
  public void testMultiBufferCopyAsyncEmpty() {
    long[] empty = new long[0];
    Cuda.multiBufferCopyAsync(empty, empty, empty, Cuda.DEFAULT_STREAM);
    try (Cuda.Stream stream = new Cuda.Stream(true)) {
      Cuda.multiBufferCopyAsync(empty, empty, empty, stream);
      stream.sync();
    }
  }

  @Test
  public void testMultiBufferCopyAsyncSingleSmallAndLarge() {
    try (Cuda.Stream stream = new Cuda.Stream(true)) {
      verifyMultiBufferCopy(new int[] {4 * 1024}, stream);
      verifyMultiBufferCopy(new int[] {256 * 1024}, stream);
    }
  }

  @Test
  public void testMultiBufferCopyAsyncMultipleSmall() {
    try (Cuda.Stream stream = new Cuda.Stream(true)) {
      verifyMultiBufferCopy(new int[] {17, 1024, 64 * 1024, 128 * 1024}, stream);
    }
  }

  @Test
  public void testMultiBufferCopyAsyncMultipleMixedSizes() {
    try (Cuda.Stream stream = new Cuda.Stream(true)) {
      verifyMultiBufferCopy(new int[] {31, 4 * 1024, 128 * 1024 + 1, 256 * 1024}, stream);
    }
  }

  @Test
  public void testMultiBufferCopyAsyncZeroLengthEntries() {
    int smallSize = 4 * 1024;
    int largeSize = 256 * 1024;
    byte[] expectedSmall = randomBytes(smallSize, 42L);
    byte[] expectedLarge = randomBytes(largeSize, 99L);

    try (Cuda.Stream stream = new Cuda.Stream(true);
         DeviceMemoryBuffer srcSmall = DeviceMemoryBuffer.allocate(smallSize, stream);
         DeviceMemoryBuffer dstSmall = DeviceMemoryBuffer.allocate(smallSize, stream);
         DeviceMemoryBuffer srcLarge = DeviceMemoryBuffer.allocate(largeSize, stream);
         DeviceMemoryBuffer dstLarge = DeviceMemoryBuffer.allocate(largeSize, stream);
         HostMemoryBuffer hostSmall = HostMemoryBuffer.allocate(smallSize, false);
         HostMemoryBuffer hostLarge = HostMemoryBuffer.allocate(largeSize, false)) {
      hostSmall.setBytes(0, expectedSmall, 0, smallSize);
      hostLarge.setBytes(0, expectedLarge, 0, largeSize);
      srcSmall.copyFromHostBuffer(hostSmall, stream);
      srcLarge.copyFromHostBuffer(hostLarge, stream);

      // Mix zero-length entries (including zero addresses) with small and large copies.
      long[] destAddrs = {0L, dstSmall.getAddress(), dstLarge.getAddress(), dstLarge.getAddress()};
      long[] srcAddrs = {0L, srcSmall.getAddress(), 0L, srcLarge.getAddress()};
      long[] copySizes = {0L, smallSize, 0L, largeSize};
      Cuda.multiBufferCopyAsync(destAddrs, srcAddrs, copySizes, stream);

      // All-zero-length batch must also succeed without error.
      Cuda.multiBufferCopyAsync(
          new long[] {0L, dstSmall.getAddress()},
          new long[] {0L, srcSmall.getAddress()},
          new long[] {0L, 0L},
          stream);
      stream.sync();

      byte[] actualSmall = new byte[smallSize];
      byte[] actualLarge = new byte[largeSize];
      hostSmall.copyFromDeviceBuffer(dstSmall, stream);
      hostSmall.getBytes(actualSmall, 0, 0, smallSize);
      hostLarge.copyFromDeviceBuffer(dstLarge, stream);
      hostLarge.getBytes(actualLarge, 0, 0, largeSize);
      assertArrayEquals(expectedSmall, actualSmall);
      assertArrayEquals(expectedLarge, actualLarge);
    }
  }

  @Test
  public void testMultiBufferCopyAsyncHostAndDevice() {
    int pinnedH2dSize = 4 * 1024 + 13;
    int pageableH2dSize = 128 * 1024 + 7;
    int pinnedD2hSize = 8 * 1024 + 5;
    int pageableD2hSize = 131 * 1024 + 3;
    int d2dSize = 64 * 1024 + 11;
    byte[] expectedPinnedH2d = randomBytes(pinnedH2dSize, 201L);
    byte[] expectedPageableH2d = randomBytes(pageableH2dSize, 202L);
    byte[] expectedPinnedD2h = randomBytes(pinnedD2hSize, 203L);
    byte[] expectedPageableD2h = randomBytes(pageableD2hSize, 204L);
    byte[] expectedD2d = randomBytes(d2dSize, 205L);

    boolean wasPinnedPoolInitialized = PinnedMemoryPool.isInitialized();
    try {
      // Pool size must be a multiple of 256 bytes for RMM's pool_memory_resource.
      HostMemoryBufferTest.initPinnedPoolIfNeeded(64 * 1024L);
      try (Cuda.Stream stream = new Cuda.Stream(true);
           HostMemoryBuffer pinnedSrc = PinnedMemoryPool.tryAllocate(pinnedH2dSize);
           HostMemoryBuffer pageableSrc = HostMemoryBuffer.allocate(pageableH2dSize, false);
           HostMemoryBuffer pinnedDst = PinnedMemoryPool.tryAllocate(pinnedD2hSize);
           HostMemoryBuffer pageableDst = HostMemoryBuffer.allocate(pageableD2hSize, false);
           DeviceMemoryBuffer devDstFromPinned = DeviceMemoryBuffer.allocate(pinnedH2dSize, stream);
           DeviceMemoryBuffer devDstFromPageable = DeviceMemoryBuffer.allocate(pageableH2dSize, stream);
           DeviceMemoryBuffer devSrcForPinned = DeviceMemoryBuffer.allocate(pinnedD2hSize, stream);
           DeviceMemoryBuffer devSrcForPageable = DeviceMemoryBuffer.allocate(pageableD2hSize, stream);
           DeviceMemoryBuffer devSrcD2d = DeviceMemoryBuffer.allocate(d2dSize, stream);
           DeviceMemoryBuffer devDstD2d = DeviceMemoryBuffer.allocate(d2dSize, stream)) {
        assertNotNull(pinnedSrc, "PinnedMemoryPool allocation failed for pinnedSrc");
        assertNotNull(pinnedDst, "PinnedMemoryPool allocation failed for pinnedDst");

        pinnedSrc.setBytes(0, expectedPinnedH2d, 0, pinnedH2dSize);
        pageableSrc.setBytes(0, expectedPageableH2d, 0, pageableH2dSize);

        byte[] pinnedDstSentinel = new byte[pinnedD2hSize];
        Arrays.fill(pinnedDstSentinel, (byte) 0x5A);
        pinnedDst.setBytes(0, pinnedDstSentinel, 0, pinnedD2hSize);

        byte[] pageableDstSentinel = new byte[pageableD2hSize];
        Arrays.fill(pageableDstSentinel, (byte) 0x5A);
        pageableDst.setBytes(0, pageableDstSentinel, 0, pageableD2hSize);

        try (HostMemoryBuffer initPinnedD2h = HostMemoryBuffer.allocate(pinnedD2hSize, false);
             HostMemoryBuffer initPageableD2h = HostMemoryBuffer.allocate(pageableD2hSize, false);
             HostMemoryBuffer initD2d = HostMemoryBuffer.allocate(d2dSize, false)) {
          initPinnedD2h.setBytes(0, expectedPinnedD2h, 0, pinnedD2hSize);
          initPageableD2h.setBytes(0, expectedPageableD2h, 0, pageableD2hSize);
          initD2d.setBytes(0, expectedD2d, 0, d2dSize);
          devSrcForPinned.copyFromHostBuffer(initPinnedD2h, stream);
          devSrcForPageable.copyFromHostBuffer(initPageableD2h, stream);
          devSrcD2d.copyFromHostBuffer(initD2d, stream);
        }

        long[] destAddrs = {
            devDstFromPinned.getAddress(),
            devDstFromPageable.getAddress(),
            pinnedDst.getAddress(),
            pageableDst.getAddress(),
            devDstD2d.getAddress()
        };
        long[] srcAddrs = {
            pinnedSrc.getAddress(),
            pageableSrc.getAddress(),
            devSrcForPinned.getAddress(),
            devSrcForPageable.getAddress(),
            devSrcD2d.getAddress()
        };
        long[] copySizes = {
            pinnedH2dSize,
            pageableH2dSize,
            pinnedD2hSize,
            pageableD2hSize,
            d2dSize
        };
        Cuda.multiBufferCopyAsync(destAddrs, srcAddrs, copySizes, stream);
        stream.sync();

        byte[] actualPinnedH2d = new byte[pinnedH2dSize];
        byte[] actualPageableH2d = new byte[pageableH2dSize];
        byte[] actualPinnedD2h = new byte[pinnedD2hSize];
        byte[] actualPageableD2h = new byte[pageableD2hSize];
        byte[] actualD2d = new byte[d2dSize];
        try (HostMemoryBuffer outPinnedH2d = HostMemoryBuffer.allocate(pinnedH2dSize, false);
             HostMemoryBuffer outPageableH2d = HostMemoryBuffer.allocate(pageableH2dSize, false);
             HostMemoryBuffer outD2d = HostMemoryBuffer.allocate(d2dSize, false)) {
          outPinnedH2d.copyFromDeviceBuffer(devDstFromPinned, stream);
          outPinnedH2d.getBytes(actualPinnedH2d, 0, 0, pinnedH2dSize);
          outPageableH2d.copyFromDeviceBuffer(devDstFromPageable, stream);
          outPageableH2d.getBytes(actualPageableH2d, 0, 0, pageableH2dSize);
          outD2d.copyFromDeviceBuffer(devDstD2d, stream);
          outD2d.getBytes(actualD2d, 0, 0, d2dSize);
        }
        pinnedDst.getBytes(actualPinnedD2h, 0, 0, pinnedD2hSize);
        pageableDst.getBytes(actualPageableD2h, 0, 0, pageableD2hSize);

        assertArrayEquals(expectedPinnedH2d, actualPinnedH2d, "Pinned H2D mismatch");
        assertArrayEquals(expectedPageableH2d, actualPageableH2d, "Pageable H2D mismatch");
        assertArrayEquals(expectedPinnedD2h, actualPinnedD2h, "Pinned D2H mismatch");
        assertArrayEquals(expectedPageableD2h, actualPageableD2h, "Pageable D2H mismatch");
        assertArrayEquals(expectedD2d, actualD2d, "D2D mismatch");
      }
    } finally {
      if (!wasPinnedPoolInitialized && PinnedMemoryPool.isInitialized()) {
        PinnedMemoryPool.shutdown();
      }
    }
  }

  @Test
  public void testMultiBufferCopyAsyncInvalidArguments() {
    try (Cuda.Stream stream = new Cuda.Stream(true);
         DeviceMemoryBuffer buf = DeviceMemoryBuffer.allocate(64, stream)) {
      long addr = buf.getAddress();
      long[] one = new long[] {addr};
      long[] two = new long[] {addr, addr};
      long[] sizesOne = new long[] {64L};
      long[] sizesTwo = new long[] {64L, 64L};

      assertThrows(NullPointerException.class,
          () -> Cuda.multiBufferCopyAsync(null, one, sizesOne, stream));
      assertThrows(NullPointerException.class,
          () -> Cuda.multiBufferCopyAsync(one, null, sizesOne, stream));
      assertThrows(NullPointerException.class,
          () -> Cuda.multiBufferCopyAsync(one, one, null, stream));
      assertThrows(NullPointerException.class,
          () -> Cuda.multiBufferCopyAsync(one, one, sizesOne, null));

      assertThrows(IllegalArgumentException.class,
          () -> Cuda.multiBufferCopyAsync(two, one, sizesTwo, stream));
      assertThrows(IllegalArgumentException.class,
          () -> Cuda.multiBufferCopyAsync(one, two, sizesOne, stream));
      assertThrows(IllegalArgumentException.class,
          () -> Cuda.multiBufferCopyAsync(one, one, sizesTwo, stream));

      assertThrows(IllegalArgumentException.class,
          () -> Cuda.multiBufferCopyAsync(one, one, new long[] {-1L}, stream));
      assertThrows(IllegalArgumentException.class,
          () -> Cuda.multiBufferCopyAsync(new long[] {0L}, one, sizesOne, stream));
      assertThrows(IllegalArgumentException.class,
          () -> Cuda.multiBufferCopyAsync(one, new long[] {0L}, sizesOne, stream));
    }
  }
}

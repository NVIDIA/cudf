/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package ai.rapids.cudf;

import com.github.luben.zstd.Zstd;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.PrintStream;
import java.net.URISyntaxException;
import java.net.URL;
import java.net.URLClassLoader;
import java.net.URLConnection;
import java.net.URLStreamHandler;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.attribute.PosixFilePermission;
import java.nio.file.attribute.PosixFilePermissions;
import java.util.Comparator;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Properties;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import java.util.zip.CRC32;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class NativeDepsLoaderExtractionTest {
  private static final String TEST_ARCH = "native-deps-loader-tests";
  private static final String TEST_OS = "TestOS";

  private Path resourceDir;

  @BeforeEach
  void setupResources() throws IOException, URISyntaxException {
    Path classPathRoot = Paths.get(
        NativeDepsLoaderExtractionTest.class.getProtectionDomain()
            .getCodeSource().getLocation().toURI());
    resourceDir = classPathRoot.resolve(TEST_ARCH).resolve(TEST_OS);
    Files.createDirectories(resourceDir);
  }

  @AfterEach
  void removeResources() throws IOException {
    Path testRoot = resourceDir.getParent();
    if (Files.exists(testRoot)) {
      try (Stream<Path> paths = Files.walk(testRoot)) {
        for (Path path : paths.sorted(Comparator.reverseOrder()).collect(Collectors.toList())) {
          Files.delete(path);
        }
      }
    }
  }

  @Test
  void extractsConventionalResource() throws IOException {
    String baseName = "conventionaltest";
    byte[] expected = "conventional native library".getBytes(StandardCharsets.UTF_8);
    Files.write(libraryPath(baseName), expected);

    File extracted = NativeDepsLoader.createFile(TEST_OS, TEST_ARCH, baseName);
    try {
      assertArrayEquals(expected, Files.readAllBytes(extracted.toPath()));
    } finally {
      Files.deleteIfExists(extracted.toPath());
    }
  }

  @Test
  void extractsChunkedResourceAndPrefersManifest() throws IOException {
    String baseName = "chunkedtest";
    byte[] expected = "chunked native library contents".getBytes(StandardCharsets.UTF_8);
    Files.write(libraryPath(baseName),
        "wrong conventional contents".getBytes(StandardCharsets.UTF_8));
    writeChunkedResource(baseName, expected, 8, "1", null, null);

    File extracted = NativeDepsLoader.createFile(TEST_OS, TEST_ARCH, baseName);
    try {
      assertArrayEquals(expected, Files.readAllBytes(extracted.toPath()));
    } finally {
      Files.deleteIfExists(extracted.toPath());
    }
  }

  @Test
  void extractsZstdCompressedChunks() throws IOException {
    String baseName = "zstdchunktest";
    byte[] expected = "independently compressed native library chunks"
        .getBytes(StandardCharsets.UTF_8);
    writeChunkedResource(baseName, expected, 8, "1", null, null, true);

    File extracted = NativeDepsLoader.createFile(TEST_OS, TEST_ARCH, baseName);
    try {
      assertArrayEquals(expected, Files.readAllBytes(extracted.toPath()));
    } finally {
      Files.deleteIfExists(extracted.toPath());
    }
  }

  @Test
  void rejectsCorruptZstdChunkAndDeletesPartialFile() throws IOException {
    String baseName = "corruptzstdtest";
    byte[] expected = "compressed chunk contents".getBytes(StandardCharsets.UTF_8);
    writeChunkedResource(baseName, expected, 8, "1", null, null, true);
    Path firstChunk = chunkDirectory(baseName).resolve("00000");
    byte[] compressed = Files.readAllBytes(firstChunk);
    compressed[0] = 0;
    Files.write(firstChunk, compressed);
    Set<Path> before = temporaryFiles(baseName);

    assertThrows(IOException.class,
        () -> NativeDepsLoader.createFile(TEST_OS, TEST_ARCH, baseName));

    assertEquals(before, temporaryFiles(baseName));
  }

  @Test
  void rejectsUnsupportedChunkCompression() throws IOException {
    String baseName = "badcompressiontest";
    byte[] expected = "chunk contents".getBytes(StandardCharsets.UTF_8);
    writeChunkedResource(baseName, expected, 8, "1", null, null, true);
    Path manifestPath = resourceDir.resolve(
        System.mapLibraryName(baseName) + ".chunks.properties");
    String manifest = new String(Files.readAllBytes(manifestPath), StandardCharsets.ISO_8859_1);
    Files.write(manifestPath, manifest.replace("chunk.compression=zstd",
        "chunk.compression=unsupported").getBytes(StandardCharsets.ISO_8859_1));

    assertThrows(IOException.class,
        () -> NativeDepsLoader.createFile(TEST_OS, TEST_ARCH, baseName));
  }

  @Test
  void replacesExistingDestination() throws IOException {
    String baseName = "destinationtest";
    byte[] expected = "requested destination contents".getBytes(StandardCharsets.UTF_8);
    writeChunkedResource(baseName, expected, 8, "1", null, null);
    Path destinationDirectory = Files.createTempDirectory("native-dep-destination");
    Path destination = destinationDirectory.resolve(System.mapLibraryName(baseName));
    Files.write(destination, "existing contents".getBytes(StandardCharsets.UTF_8));
    Set<PosixFilePermission> expectedPermissions = null;
    try {
      expectedPermissions = PosixFilePermissions.fromString("rw-r-----");
      Files.setPosixFilePermissions(destination, expectedPermissions);
    } catch (UnsupportedOperationException e) {
      // POSIX permissions are not available on this platform.
      expectedPermissions = null;
    }
    try {
      File extracted = NativeDepsLoader.extractNativeDep(
          TEST_OS, TEST_ARCH, baseName, destination.toFile());

      assertEquals(destination.toAbsolutePath(), extracted.toPath());
      assertArrayEquals(expected, Files.readAllBytes(destination));
      if (expectedPermissions != null) {
        assertEquals(expectedPermissions, Files.getPosixFilePermissions(destination));
      }
    } finally {
      Files.deleteIfExists(destination);
      Files.deleteIfExists(destinationDirectory);
    }
  }

  @Test
  void failedDestinationExtractionPreservesExistingFile() throws IOException {
    String baseName = "preservedestinationtest";
    byte[] expected = "chunk contents".getBytes(StandardCharsets.UTF_8);
    writeChunkedResource(baseName, expected, 8, "1", 0L, null);
    Path destinationDirectory = Files.createTempDirectory("native-dep-destination");
    Path destination = destinationDirectory.resolve(System.mapLibraryName(baseName));
    byte[] original = "existing contents".getBytes(StandardCharsets.UTF_8);
    Files.write(destination, original);
    try {
      assertThrows(IOException.class, () -> NativeDepsLoader.extractNativeDep(
          TEST_OS, TEST_ARCH, baseName, destination.toFile()));

      assertArrayEquals(original, Files.readAllBytes(destination));
    } finally {
      Files.deleteIfExists(destination);
      Files.deleteIfExists(destinationDirectory);
    }
  }

  @Test
  void nativeDepUtilExtractsResource() throws IOException {
    String baseName = "nativeutiltest";
    byte[] expected = "native util contents".getBytes(StandardCharsets.UTF_8);
    writeChunkedResource(baseName, expected, 8, "1", null, null);
    Path destinationDirectory = Files.createTempDirectory("native-dep-util");
    Path destination = destinationDirectory.resolve(System.mapLibraryName(baseName));
    try {
      File extracted = NativeDepUtil.execute(
          new String[]{"extract", baseName, destination.toString()}, TEST_OS, TEST_ARCH);

      assertEquals(destination.toAbsolutePath(), extracted.toPath());
      assertArrayEquals(expected, Files.readAllBytes(destination));
    } finally {
      Files.deleteIfExists(destination);
      Files.deleteIfExists(destinationDirectory);
    }
  }

  @Test
  void extractsChunksConcurrently() throws Exception {
    String mappedName = "libconcurrent.so";
    byte[] expected = "0123456789abcdef".getBytes(StandardCharsets.UTF_8);
    int chunkSize = 4;
    Map<String, byte[]> resources = new HashMap<>();
    String resourceRoot = "/native/" + mappedName;
    StringBuilder chunkCrcProperties = new StringBuilder();
    for (int i = 0; i < expected.length / chunkSize; i++) {
      byte[] chunk = new byte[chunkSize];
      System.arraycopy(expected, i * chunkSize, chunk, 0, chunkSize);
      resources.put(String.format(Locale.ROOT, "%s.chunks/%05d", resourceRoot, i), chunk);
      CRC32 chunkCrc = new CRC32();
      chunkCrc.update(chunk);
      chunkCrcProperties.append(String.format(
          Locale.ROOT, "chunk.%05d.crc32=%08x%n", i, chunkCrc.getValue()));
    }
    String manifest = String.format(Locale.ROOT,
        "format.version=1%n"
            + "library.size=%d%n"
            + "chunk.size=%d%n"
            + "chunk.count=%d%n",
        expected.length, chunkSize, expected.length / chunkSize)
        + chunkCrcProperties;
    resources.put(resourceRoot + ".chunks.properties",
        manifest.getBytes(StandardCharsets.ISO_8859_1));

    CountDownLatch concurrentReaders = new CountDownLatch(2);
    AtomicInteger activeReaders = new AtomicInteger();
    AtomicInteger maxReaders = new AtomicInteger();
    URL manifestUrl = new URL(null, "memory:" + resourceRoot + ".chunks.properties",
        new URLStreamHandler() {
          @Override
          protected URLConnection openConnection(URL url) {
            return new URLConnection(url) {
              @Override
              public void connect() {
              }

              @Override
              public InputStream getInputStream() throws IOException {
                byte[] contents = resources.get(url.getPath());
                if (contents == null) {
                  throw new FileNotFoundException(url.toString());
                }
                if (url.getPath().contains(".chunks/")) {
                  return coordinatedStream(
                      contents, concurrentReaders, activeReaders, maxReaders);
                }
                return new ByteArrayInputStream(contents);
              }
            };
          }
        });

    File extracted = File.createTempFile("concurrent-chunks", ".so");
    try {
      NativeDepsLoader.extractChunkedResource(manifestUrl, mappedName, extracted, 2, 10_000);
      assertArrayEquals(expected, Files.readAllBytes(extracted.toPath()));
      assertEquals(0, concurrentReaders.getCount());
      assertEquals(2, maxReaders.get());
    } finally {
      Files.deleteIfExists(extracted.toPath());
    }
  }

  @Test
  void chunkCleanupTimeoutWithoutSlf4jKeepsFailureAndInterrupt() throws Exception {
    URL[] classPath = {
        NativeDepsLoader.class.getProtectionDomain().getCodeSource().getLocation(),
        NativeDepsLoaderExtractionTest.class.getProtectionDomain().getCodeSource().getLocation()};
    // Only JDK classes are visible through the bootstrap parent, as for NativeDepUtil run with
    // just the cuDF JAR on the class path.
    try (URLClassLoader withoutSlf4j = new URLClassLoader(classPath, null)) {
      assertThrows(ClassNotFoundException.class,
          () -> Class.forName("org.slf4j.LoggerFactory", false, withoutSlf4j));
      Callable<?> probe = (Callable<?>) withoutSlf4j.loadClass(StuckChunkCleanup.class.getName())
          .getDeclaredConstructor().newInstance();

      Map<?, ?> result = (Map<?, ?>) probe.call();

      Throwable thrown = (Throwable) result.get("thrown");
      assertTrue(thrown instanceof IOException, "original failure was replaced: " + thrown);
      assertTrue(thrown.getCause() instanceof InterruptedException, "unexpected cause: " + thrown);
      assertEquals(Boolean.TRUE, result.get("interrupted"),
          "interrupted status should be restored");
      assertTrue(String.valueOf(result.get("stderr")).contains(
              "Timed out after 200 ms waiting for native dependency tasks to stop"),
          "timeout should be reported on stderr: " + result.get("stderr"));
    }
  }

  /**
   * Runs in a class loader without SLF4J, so it must use only JDK classes and NativeDepsLoader.
   * Reading the only chunk interrupts the extracting thread and then ignores interrupts until the
   * probe releases it, leaving cleanup to time out.
   */
  public static final class StuckChunkCleanup implements Callable<Map<String, Object>> {
    @Override
    public Map<String, Object> call() throws IOException {
      Thread caller = Thread.currentThread();
      CountDownLatch release = new CountDownLatch(1);
      byte[] manifest = String.format(Locale.ROOT,
          "format.version=1%nlibrary.size=1%nchunk.size=1%nchunk.count=1%n"
              + "chunk.00000.crc32=00000000%n").getBytes(StandardCharsets.ISO_8859_1);
      URL manifestUrl = new URL(null, "memory:/native/libstuck.so.chunks.properties",
          new URLStreamHandler() {
            @Override
            protected URLConnection openConnection(URL url) {
              return new URLConnection(url) {
                @Override
                public void connect() {
                }

                @Override
                public InputStream getInputStream() {
                  if (!url.getPath().contains(".chunks/")) {
                    return new ByteArrayInputStream(manifest);
                  }
                  return new InputStream() {
                    @Override
                    public int read() {
                      caller.interrupt();
                      while (release.getCount() > 0) {
                        try {
                          release.await();
                        } catch (InterruptedException ignored) {
                          // Simulate chunk I/O that does not respond to shutdownNow().
                        }
                      }
                      return -1;
                    }
                  };
                }
              };
            }
          });

      Map<String, Object> result = new HashMap<>();
      File destination = File.createTempFile("stuck-chunk", ".so");
      ByteArrayOutputStream stderr = new ByteArrayOutputStream();
      PrintStream originalStderr = System.err;
      System.setErr(new PrintStream(stderr, true, "UTF-8"));
      try {
        NativeDepsLoader.extractChunkedResource(manifestUrl, "libstuck.so", destination, 1, 200);
      } catch (Throwable t) {
        result.put("thrown", t);
      } finally {
        result.put("interrupted", Thread.interrupted());
        System.setErr(originalStderr);
        release.countDown();
        Files.deleteIfExists(destination.toPath());
      }
      result.put("stderr", stderr.toString("UTF-8"));
      return result;
    }
  }

  @Test
  void rejectsUnsupportedManifestVersionAndDeletesPartialFile() throws IOException {
    String baseName = "badversiontest";
    byte[] expected = "versioned contents".getBytes(StandardCharsets.UTF_8);
    writeChunkedResource(baseName, expected, 8, "2", null, null);
    Set<Path> before = temporaryFiles(baseName);

    assertThrows(IOException.class,
        () -> NativeDepsLoader.createFile(TEST_OS, TEST_ARCH, baseName));

    assertEquals(before, temporaryFiles(baseName));
  }

  @Test
  void rejectsInvalidChunkCount() throws IOException {
    String baseName = "badcounttest";
    byte[] expected = "invalid chunk count".getBytes(StandardCharsets.UTF_8);
    writeChunkedResource(baseName, expected, 8, "1", null, 99L);

    assertThrows(IOException.class,
        () -> NativeDepsLoader.createFile(TEST_OS, TEST_ARCH, baseName));
  }

  @Test
  void rejectsMissingChunkCrc() throws IOException {
    String baseName = "missingcrctest";
    byte[] expected = "missing chunk crc".getBytes(StandardCharsets.UTF_8);
    writeChunkedResource(baseName, expected, 8, "1", null, null);
    Path manifestPath = resourceDir.resolve(
        System.mapLibraryName(baseName) + ".chunks.properties");
    Properties manifest = new Properties();
    try (InputStream in = Files.newInputStream(manifestPath)) {
      manifest.load(in);
    }
    manifest.remove("chunk.00000.crc32");
    try (OutputStream out = Files.newOutputStream(manifestPath)) {
      manifest.store(out, null);
    }

    assertThrows(IOException.class,
        () -> NativeDepsLoader.createFile(TEST_OS, TEST_ARCH, baseName));
  }

  @Test
  void rejectsMissingChunkAndDeletesPartialFile() throws IOException {
    String baseName = "missingchunktest";
    byte[] expected = "a library with three chunks".getBytes(StandardCharsets.UTF_8);
    writeChunkedResource(baseName, expected, 10, "1", null, null);
    Files.delete(chunkDirectory(baseName).resolve("00002"));
    Set<Path> before = temporaryFiles(baseName);

    assertThrows(IOException.class,
        () -> NativeDepsLoader.createFile(TEST_OS, TEST_ARCH, baseName));

    assertEquals(before, temporaryFiles(baseName));
  }

  @Test
  void rejectsOversizedChunk() throws IOException {
    String baseName = "longchunktest";
    byte[] expected = "a library with long data".getBytes(StandardCharsets.UTF_8);
    writeChunkedResource(baseName, expected, 8, "1", null, null);
    Files.write(chunkDirectory(baseName).resolve("00000"),
        new byte[]{1, 2, 3, 4, 5, 6, 7, 8, 9});

    assertThrows(IOException.class,
        () -> NativeDepsLoader.createFile(TEST_OS, TEST_ARCH, baseName));
  }

  @Test
  void rejectsShortChunk() throws IOException {
    String baseName = "shortchunktest";
    byte[] expected = "a library with short data".getBytes(StandardCharsets.UTF_8);
    writeChunkedResource(baseName, expected, 8, "1", null, null);
    Files.write(chunkDirectory(baseName).resolve("00000"), new byte[]{1, 2, 3});

    assertThrows(IOException.class,
        () -> NativeDepsLoader.createFile(TEST_OS, TEST_ARCH, baseName));
  }

  @Test
  void rejectsCrcMismatch() throws IOException {
    String baseName = "badcrctest";
    byte[] expected = "crc checked contents".getBytes(StandardCharsets.UTF_8);
    writeChunkedResource(baseName, expected, 8, "1", 0L, null);

    assertThrows(IOException.class,
        () -> NativeDepsLoader.createFile(TEST_OS, TEST_ARCH, baseName));
  }

  private static InputStream coordinatedStream(
      byte[] contents, CountDownLatch concurrentReaders,
      AtomicInteger activeReaders, AtomicInteger maxReaders) {
    return new InputStream() {
      private final InputStream delegate = new ByteArrayInputStream(contents);
      private boolean entered;

      private void awaitConcurrentReader() throws IOException {
        if (!entered) {
          entered = true;
          int active = activeReaders.incrementAndGet();
          maxReaders.updateAndGet(previous -> Math.max(previous, active));
          concurrentReaders.countDown();
          try {
            if (!concurrentReaders.await(5, TimeUnit.SECONDS)) {
              throw new IOException("Timed out waiting for concurrent chunk extraction");
            }
          } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted waiting for concurrent chunk extraction", e);
          }
        }
      }

      @Override
      public int read() throws IOException {
        awaitConcurrentReader();
        return delegate.read();
      }

      @Override
      public int read(byte[] buffer, int offset, int length) throws IOException {
        awaitConcurrentReader();
        return delegate.read(buffer, offset, length);
      }

      @Override
      public void close() throws IOException {
        delegate.close();
        if (entered) {
          entered = false;
          activeReaders.decrementAndGet();
        }
      }
    };
  }

  private Path libraryPath(String baseName) {
    return resourceDir.resolve(System.mapLibraryName(baseName));
  }

  private Path chunkDirectory(String baseName) {
    return resourceDir.resolve(System.mapLibraryName(baseName) + ".chunks");
  }

  private void writeChunkedResource(String baseName, byte[] contents, int chunkSize,
                                    String version, Long firstChunkCrcOverride,
                                    Long countOverride) throws IOException {
    writeChunkedResource(baseName, contents, chunkSize, version, firstChunkCrcOverride,
        countOverride, false);
  }

  private void writeChunkedResource(String baseName, byte[] contents, int chunkSize,
                                    String version, Long firstChunkCrcOverride,
                                    Long countOverride, boolean zstdCompressed) throws IOException {
    String mappedName = System.mapLibraryName(baseName);
    Path chunks = chunkDirectory(baseName);
    Files.createDirectories(chunks);
    int chunkCount = (contents.length + chunkSize - 1) / chunkSize;
    StringBuilder chunkCrcProperties = new StringBuilder();
    for (int i = 0; i < chunkCount; i++) {
      int offset = i * chunkSize;
      int length = Math.min(chunkSize, contents.length - offset);
      byte[] chunk = new byte[length];
      System.arraycopy(contents, offset, chunk, 0, length);
      Files.write(chunks.resolve(String.format(Locale.ROOT, "%05d", i)),
          zstdCompressed ? Zstd.compress(chunk, 9) : chunk);
      CRC32 chunkCrc = new CRC32();
      chunkCrc.update(chunk);
      long crcValue = i == 0 && firstChunkCrcOverride != null
          ? firstChunkCrcOverride : chunkCrc.getValue();
      chunkCrcProperties.append(String.format(
          Locale.ROOT, "chunk.%05d.crc32=%08x%n", i, crcValue));
    }

    long manifestCount = countOverride == null ? chunkCount : countOverride;
    String manifest = String.format(Locale.ROOT,
        "format.version=%s%n"
            + "library.size=%d%n"
            + "chunk.size=%d%n"
            + "chunk.count=%d%n",
        version, contents.length, chunkSize, manifestCount)
        + (zstdCompressed ? "chunk.compression=zstd\n" : "")
        + chunkCrcProperties;
    Files.write(resourceDir.resolve(mappedName + ".chunks.properties"),
        manifest.getBytes(StandardCharsets.ISO_8859_1));
  }

  private static Set<Path> temporaryFiles(String prefix) throws IOException {
    Path tempDir = Paths.get(System.getProperty("java.io.tmpdir"));
    try (Stream<Path> paths = Files.list(tempDir)) {
      return paths
          .filter(path -> path.getFileName().toString().startsWith(prefix))
          .collect(Collectors.toSet());
    }
  }
}

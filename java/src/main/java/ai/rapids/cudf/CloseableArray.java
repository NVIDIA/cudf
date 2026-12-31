/*
 * SPDX-FileCopyrightText: Copyright (c) 2021, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

/** Utility class that wraps an array of closeable instances and can be closed */
public class CloseableArray<T extends AutoCloseable> implements AutoCloseable {
  private T[] array;

  public static <T extends AutoCloseable> CloseableArray<T> wrap(T[] array) {
    return new CloseableArray<T>(array);
  }

  CloseableArray(T[] array) {
    this.array = array;
  }

  public int size() {
    return array.length;
  }

  public T get(int i) {
    return array[i];
  }

  public T set(int i, T obj) {
    array[i] = obj;
    return obj;
  }

  public T[] getArray() {
    return array;
  }

  public T[] release() {
    T[] result = array;
    array = null;
    return result;
  }

  /** Close the element at {@code i}, if any, and clear that slot. A null slot is a no-op. */
  public void closeAt(int i) {
    T toClose = array[i];
    array[i] = null;
    if (toClose == null) {
      return;
    }
    try {
      toClose.close();
    } catch (RuntimeException | Error e) {
      throw e;
    } catch (Exception e) {
      // Fixed message, as in close(Throwable): do not call e.toString() here.
      throw new RuntimeException("Checked exception during close", e);
    }
  }

  @Override
  public void close() {
    close((Throwable) null);
  }

  /**
   * As {@link #close(Throwable)}, for a pending {@link Exception}. Kept for binary compatibility;
   * note that {@code close(null)} is ambiguous between the two overloads, so pass a cast, e.g.
   * {@code close((Exception) null)}, or just call {@link #close()}.
   */
  public void close(Exception pendingError) {
    close((Throwable) pendingError);
  }

  /**
   * Close every element, even if closing an earlier element fails with an {@link Error} (for
   * example an {@link OutOfMemoryError}) rather than an {@link Exception}. The first failure --
   * {@code pendingError} if given -- is rethrown after all elements have been closed, with any
   * later failures attached via {@link Throwable#addSuppressed}. An {@code Error} or
   * {@code RuntimeException} is rethrown as-is; a checked exception is wrapped in a
   * {@code RuntimeException} with a fixed message and the checked exception as its cause, as
   * before. The array is detached before anything is closed, so a retry of {@code close()} never
   * closes an element twice, and the caller's backing array is not cleared, so references they
   * retained separately can still be tracked through it. If ownership was already transferred
   * via {@link #release()} (or this array was already closed), this is a no-op and {@code
   * pendingError} remains the caller's to propagate.
   */
  public void close(Throwable pendingError) {
    T[] toClose = array;
    array = null;
    if (toClose == null) {
      // Ownership was transferred via release() (or already closed): as
      // before, there is nothing to close and pendingError remains the
      // caller's to propagate.
      return;
    }
    // A checked failure is wrapped in a RuntimeException, as before, but the
    // wrapping allocation is guarded: if it runs out of heap, the raw failure
    // is kept as the primary and wrapping is retried after every element has
    // been closed, so failure reporting never skips a remaining close.
    Throwable error = wrapChecked(pendingError);
    // The raw primary failure, so an element throwing that same instance is not
    // also recorded as suppressed on its own wrapper (where it is the cause).
    Throwable primary = pendingError;
    for (int i = 0; i < toClose.length; i++) {
      // Do not null the slot: the backing array may be the caller's, and they may
      // still track separately retained references through it. Detaching `array`
      // above is what makes a retry of close() a no-op.
      T obj = toClose[i];
      if (obj != null) {
        try {
          obj.close();
        } catch (Throwable t) {
          if (error == null) {
            primary = t;
            error = wrapChecked(t);
          } else if (t != primary) {
            // Guarded for the same reason: addSuppressed can run out of heap.
            CleanupHelpers.addSuppressed(error, t);
          }
        }
      }
    }
    if (error instanceof Error) {
      throw (Error) error;
    } else if (error instanceof RuntimeException) {
      throw (RuntimeException) error;
    } else if (error != null) {
      // Wrapping failed earlier for lack of heap; every element is closed by
      // now, so retry it and carry over any suppressed failures. Carrying them
      // over is best-effort: copying the suppressed list allocates, so it can
      // run out of heap again, and that must not mask the wrapped primary.
      RuntimeException wrapped = new RuntimeException("Checked exception during close", error);
      try {
        for (Throwable suppressed : error.getSuppressed()) {
          CleanupHelpers.addSuppressed(wrapped, suppressed);
        }
      } catch (OutOfMemoryError reportingFailure) {
        // The suppressed failures are dropped; the primary is still reported.
      }
      throw wrapped;
    }
  }

  /**
   * Return {@code failure} as-is if it is unchecked, wrapped in a {@code RuntimeException} if it
   * is checked, or the raw checked failure if wrapping runs out of heap (the caller retries the
   * wrapping once cleanup is done).
   */
  private static Throwable wrapChecked(Throwable failure) {
    if (failure == null || failure instanceof RuntimeException || failure instanceof Error) {
      return failure;
    }
    try {
      // Fixed message: RuntimeException(Throwable) would call
      // failure.toString(), which a hostile/broken Throwable can make throw
      // before any element has been closed.
      return new RuntimeException("Checked exception during close", failure);
    } catch (RuntimeException | OutOfMemoryError reportingFailure) {
      return failure;
    }
  }
}

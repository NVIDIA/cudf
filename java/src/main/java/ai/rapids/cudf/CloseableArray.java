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

  public void closeAt(int i) {
    try {
      T toClose = array[i];
      array[i] = null;
      toClose.close();
    } catch (RuntimeException e) {
      throw e;
    } catch (Exception e) {
      throw new RuntimeException(e);
    }
  }

  @Override
  public void close() {
    close((Throwable) null);
  }

  public void close(Exception pendingError) {
    close((Throwable) pendingError);
  }

  /**
   * Close every element, even if closing an earlier element fails with an {@link Error} (for
   * example an {@link OutOfMemoryError}) rather than an {@link Exception}. The first failure --
   * {@code pendingError} if given -- is rethrown after all elements have been closed, with any
   * later failures attached via {@link Throwable#addSuppressed}. An {@code Error} or
   * {@code RuntimeException} is rethrown as-is; a checked exception is wrapped in a
   * {@code RuntimeException}, as before. The array is detached before anything is closed, so a
   * retry of {@code close()} never closes an element twice.
   */
  public void close(Throwable pendingError) {
    T[] toClose = array;
    array = null;
    Throwable error = pendingError;
    if (error != null && !(error instanceof RuntimeException) && !(error instanceof Error)) {
      error = new RuntimeException(error);
    }
    if (toClose != null) {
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
              error = (t instanceof RuntimeException || t instanceof Error) ? t
                  : new RuntimeException(t);
            } else if (t != error) {
              error.addSuppressed(t);
            }
          }
        }
      }
    }
    if (error instanceof Error) {
      throw (Error) error;
    } else if (error != null) {
      throw (RuntimeException) error;
    }
  }
}

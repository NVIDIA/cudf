/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

/**
 * An owning row selection: a mapping from output rows to rows of one or more source tables.
 *
 * Each axis of the selection resolves output rows against its own source. An EXPLICIT axis
 * holds a device buffer of INT32 entries, one per output row, optionally paired with a
 * presence bitmask buffer where a clear bit marks an absent row; an absent row is distinct
 * from a present row that gathers a null source value. IDENTITY maps output row i to source
 * row i and STRIDED maps output row i to source row offset + i * stride.
 *
 * This class takes ownership of every buffer handed to it and closes them in {@link #close()}.
 * The buffers are handed to native operations by address and length, zero copy.
 */
public final class Selection implements AutoCloseable {
  /** Axis kind constants matching cudf::row_map_kind. */
  public static final int KIND_IDENTITY = 0;
  public static final int KIND_EXPLICIT = 1;
  public static final int KIND_STRIDED = 2;

  private int numRows;
  private int[] kinds = new int[0];
  private int[] offsets = new int[0];
  private int[] strides = new int[0];
  private DeviceMemoryBuffer[] maps = new DeviceMemoryBuffer[0];
  private DeviceMemoryBuffer[] presences = new DeviceMemoryBuffer[0];
  private boolean[] sorted = new boolean[0];
  private DeviceMemoryBuffer segments = null;
  private boolean closed = false;

  private Selection(int numRows) {
    assert numRows >= 0 : "numRows must not be negative";
    this.numRows = numRows;
  }

  /**
   * Creates an identity selection over numRows rows: output row i addresses source row i.
   * @param numRows number of output rows
   * @return a new selection with a single identity axis
   */
  public static Selection identity(int numRows) {
    Selection result = new Selection(numRows);
    result.addAxis(new Axis(KIND_IDENTITY, 0, 1, null, null, false));
    return result;
  }

  /**
   * Creates a strided selection: output row i addresses source row offset + i * stride.
   * @param offset source row addressed by output row 0
   * @param stride source-row increment per output row
   * @param numRows number of output rows
   * @return a new selection with a single strided axis
   */
  public static Selection strided(int offset, int stride, int numRows) {
    if (stride == 0) {
      throw new IllegalArgumentException("stride must not be zero");
    }
    Selection result = new Selection(numRows);
    result.addAxis(new Axis(KIND_STRIDED, offset, stride, null, null, false));
    return result;
  }

  /**
   * Creates an explicit selection from an owned map buffer; every row is present unless a
   * presence buffer is given.
   * @param map device buffer of INT32 entries, one per output row; its length must be a
   *        multiple of 4 and becomes the selection row count
   * @param presence device buffer of 32-bit presence words, bit i set when output row i is
   *        present, or null when every row is present
   * @param sorted whether present rows ascend in source-row order
   * @return a new selection with a single explicit axis
   */
  public static Selection explicitMap(DeviceMemoryBuffer map, DeviceMemoryBuffer presence,
                                      boolean sorted) {
    if (map == null) {
      throw new IllegalArgumentException("map buffer must not be null");
    }
    if (map.getLength() % DType.INT32.getSizeInBytes() != 0) {
      throw new IllegalArgumentException("map buffer length not a multiple of 4");
    }
    if (presence != null && presence.getLength() % DType.INT32.getSizeInBytes() != 0) {
      throw new IllegalArgumentException("presence buffer length not a multiple of 4");
    }
    int numRows = (int) (map.getLength() / DType.INT32.getSizeInBytes());
    Selection result = new Selection(numRows);
    result.addAxis(new Axis(KIND_EXPLICIT, 0, 1, map, presence, sorted));
    return result;
  }

  /**
   * One axis of a selection: how output rows resolve against one source.
   */
  private static final class Axis {
    final int kind;
    final int offset;
    final int stride;
    final DeviceMemoryBuffer map;
    final DeviceMemoryBuffer presence;
    final boolean sorted;

    Axis(int kind, int offset, int stride, DeviceMemoryBuffer map, DeviceMemoryBuffer presence,
         boolean sorted) {
      this.kind = kind;
      this.offset = offset;
      this.stride = stride;
      this.map = map;
      this.presence = presence;
      this.sorted = sorted;
    }
  }

  private void ensureOpen() {
    if (closed) {
      throw new IllegalStateException("selection is closed");
    }
  }

  private void addAxis(Axis axis) {
    ensureOpen();
    int n = kinds.length;
    int[] newKinds = new int[n + 1];
    int[] newOffsets = new int[n + 1];
    int[] newStrides = new int[n + 1];
    DeviceMemoryBuffer[] newMaps = new DeviceMemoryBuffer[n + 1];
    DeviceMemoryBuffer[] newPresences = new DeviceMemoryBuffer[n + 1];
    boolean[] newSorted = new boolean[n + 1];
    System.arraycopy(kinds, 0, newKinds, 0, n);
    System.arraycopy(offsets, 0, newOffsets, 0, n);
    System.arraycopy(strides, 0, newStrides, 0, n);
    System.arraycopy(maps, 0, newMaps, 0, n);
    System.arraycopy(presences, 0, newPresences, 0, n);
    System.arraycopy(sorted, 0, newSorted, 0, n);
    newKinds[n] = axis.kind;
    newOffsets[n] = axis.offset;
    newStrides[n] = axis.stride;
    newMaps[n] = axis.map;
    newPresences[n] = axis.presence;
    newSorted[n] = axis.sorted;
    kinds = newKinds;
    offsets = newOffsets;
    strides = newStrides;
    maps = newMaps;
    presences = newPresences;
    sorted = newSorted;
  }

  /**
   * Adds an identity axis to this selection, resolving output rows against one more source.
   * @return this selection, for chaining
   */
  public Selection addIdentityAxis() {
    addAxis(new Axis(KIND_IDENTITY, 0, 1, null, null, false));
    return this;
  }

  /**
   * Adds a strided axis to this selection, resolving output row i against
   * offset + i * stride of one more source.
   * @param offset source row addressed by output row 0
   * @param stride source-row increment per output row
   * @return this selection, for chaining
   */
  public Selection addStridedAxis(int offset, int stride) {
    if (stride == 0) {
      throw new IllegalArgumentException("stride must not be zero");
    }
    addAxis(new Axis(KIND_STRIDED, offset, stride, null, null, false));
    return this;
  }

  /**
   * Adds an explicit axis to this selection, resolving output rows against one more source.
   * @param map device buffer of INT32 entries, one per output row; its length must be a
   *        multiple of 4
   * @param presence device buffer of 32-bit presence words, bit i set when output row i is
   *        present, or null when every row is present
   * @param sorted whether present rows ascend in source-row order
   * @return this selection, for chaining
   */
  public Selection addExplicitAxis(DeviceMemoryBuffer map, DeviceMemoryBuffer presence,
                                   boolean sorted) {
    if (map == null) {
      throw new IllegalArgumentException("map buffer must not be null");
    }
    if (map.getLength() % DType.INT32.getSizeInBytes() != 0) {
      throw new IllegalArgumentException("map buffer length not a multiple of 4");
    }
    if (map.getLength() / DType.INT32.getSizeInBytes() != numRows) {
      throw new IllegalArgumentException("map buffer row count does not match the selection");
    }
    if (presence != null && presence.getLength() % DType.INT32.getSizeInBytes() != 0) {
      throw new IllegalArgumentException("presence buffer length not a multiple of 4");
    }
    addAxis(new Axis(KIND_EXPLICIT, 0, 1, map, presence, sorted));
    return this;
  }

  /**
   * Attaches run boundaries grouping the output rows into ordered runs. The buffer holds
   * runs + 1 non-decreasing INT32 boundaries in [0, numRows]. This selection takes ownership
   * of the buffer.
   * @param segments device buffer of INT32 run boundaries, or null to clear
   */
  public void setSegments(DeviceMemoryBuffer segments) {
    ensureOpen();
    if (segments != null && segments.getLength() % DType.INT32.getSizeInBytes() != 0) {
      throw new IllegalArgumentException("segments buffer length not a multiple of 4");
    }
    if (this.segments != null) {
      this.segments.close();
    }
    this.segments = segments;
  }

  /** Returns the number of output rows. */
  public int getNumRows() {
    ensureOpen();
    return numRows;
  }

  /** Returns the number of axes, one per source. */
  public int getNumAxes() {
    ensureOpen();
    return kinds.length;
  }

  // Package-private accessors handing the raw selection to Table.groupByAggregateSelected.

  int[] getKinds() {
    ensureOpen();
    return kinds;
  }

  int[] getOffsets() {
    ensureOpen();
    return offsets;
  }

  int[] getStrides() {
    ensureOpen();
    return strides;
  }

  boolean[] getSorted() {
    ensureOpen();
    return sorted;
  }

  long[] getMapAddresses() {
    ensureOpen();
    long[] result = new long[maps.length];
    for (int i = 0; i < maps.length; i++) {
      result[i] = maps[i] == null ? 0 : maps[i].getAddress();
    }
    return result;
  }

  int[] getMapLengths() {
    ensureOpen();
    int[] result = new int[maps.length];
    for (int i = 0; i < maps.length; i++) {
      result[i] = maps[i] == null ? 0 : (int) maps[i].getLength();
    }
    return result;
  }

  long[] getPresenceAddresses() {
    ensureOpen();
    long[] result = new long[presences.length];
    for (int i = 0; i < presences.length; i++) {
      result[i] = presences[i] == null ? 0 : presences[i].getAddress();
    }
    return result;
  }

  int[] getPresenceLengths() {
    ensureOpen();
    int[] result = new int[presences.length];
    for (int i = 0; i < presences.length; i++) {
      result[i] = presences[i] == null ? 0 : (int) presences[i].getLength();
    }
    return result;
  }

  long getSegmentsAddress() {
    ensureOpen();
    return segments == null ? 0 : segments.getAddress();
  }

  int getSegmentsLength() {
    ensureOpen();
    return segments == null ? 0 : (int) segments.getLength();
  }

  @Override
  public void close() {
    if (closed) {
      return;
    }
    closed = true;
    for (DeviceMemoryBuffer map : maps) {
      if (map != null) {
        map.close();
      }
    }
    for (DeviceMemoryBuffer presence : presences) {
      if (presence != null) {
        presence.close();
      }
    }
    if (segments != null) {
      segments.close();
      segments = null;
    }
    maps = new DeviceMemoryBuffer[0];
    presences = new DeviceMemoryBuffer[0];
  }
}

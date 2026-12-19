/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/interop.hpp>
#include <cudf/packed_types.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <cuda/stream>

#include <coro/task.hpp>
#include <rapidsmpf/memory/content_description.hpp>
#include <rapidsmpf/memory/packed_data.hpp>
#include <rapidsmpf/owning_wrapper.hpp>
#include <rapidsmpf/streaming/core/context.hpp>
#include <rapidsmpf/streaming/core/memory_reserve_or_wait.hpp>
#include <rapidsmpf/streaming/core/message.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>

namespace cudf_streaming {

/**
 * @brief Arrow host data and its schema.
 *
 * Returned by `table_chunk::to_arrow_host()`. Arrow data from another library is imported with
 * `from_stream()` or `from_array()`, and handed back with `release()`.
 */
struct arrow_host_table {
  cudf::unique_schema_t schema;       ///< A struct schema with one child per column
  cudf::unique_device_array_t array;  ///< A struct array in host memory

  /**
   * @brief Import an Arrow stream with at most one batch, taking ownership of its data.
   *
   * The stream is released. A stream without batches gives a table without rows.
   *
   * @param input The Arrow stream.
   * @return The schema and the batch of @p input.
   *
   * @throws std::invalid_argument If @p input has more than one batch.
   * @throws std::runtime_error If @p input fails to produce its schema or a batch.
   */
  [[nodiscard]] static arrow_host_table from_stream(ArrowArrayStream* input);

  /**
   * @brief Import an Arrow schema and host array, taking ownership of both.
   *
   * @param schema The Arrow schema, moved from.
   * @param array The Arrow host array of type @p schema, moved from.
   * @return The schema and the array.
   */
  [[nodiscard]] static arrow_host_table from_array(ArrowSchema* schema, ArrowArray* array);

  /**
   * @brief Move the data into a schema and an array allocated with `new`.
   *
   * For handing the data to another library, for example through the Arrow PyCapsule
   * interface. Free them with `delete_schema()` and `delete_array()`.
   *
   * @return The schema and the array.
   */
  [[nodiscard]] std::pair<ArrowSchema*, ArrowArray*> release() &&;

  /**
   * @brief Release and delete a schema from `release()`.
   *
   * @param schema The schema, released unless it has been moved from.
   */
  static void delete_schema(ArrowSchema* schema) noexcept;

  /**
   * @brief Release and delete an array from `release()`.
   *
   * @param array The array, released unless it has been moved from.
   */
  static void delete_array(ArrowArray* array) noexcept;
};

/**
 * @brief A unit of table data in a streaming pipeline.
 *
 * Represents either an unpacked `cudf::table` or a `PackedData`.
 *
 * table_chunks may be initially unavailable (e.g., if the data is packed or spilled),
 * and can be made available (i.e., materialized to device memory) on demand.
 */
class table_chunk {
 public:
  /**
   * @brief Indicates whether the table_chunk holds an exclusive or shared view
   * of the underlying table data.
   *
   * This boolean enum is used to explicitly express ownership semantics
   * when constructing a table_chunk from a `cudf::table_view`.
   *
   * - `exclusive_view::YES`: The table_chunk has exclusive ownership of
   *   the table's device memory and are considered spillable.
   *
   * - `exclusive_view::NO`: The table_chunk is a non-owning view of data
   *   managed elsewhere. The memory may be shared or externally owned,
   *   and the chunk is therefore not spillable.
   *
   * When rapidsmpf memory event recording is enabled, spill events will
   * be recorded by the container (e.g. in ``SpillableMessages``).
   *
   * ``table_chunk::make_available()`` and ``table_chunk::move()`` will record
   * spill events if the table chunk is moved to device memory (i.e. if it's not
   * already available).
   */
  enum class exclusive_view : bool {
    NO,
    YES,
  };

  /**
   * @brief Construct a table_chunk from a device table.
   *
   * @param table Device-resident table.
   * @param stream The CUDA stream on which the table was created.
   */
  table_chunk(std::unique_ptr<cudf::table> table, cuda::stream_ref stream);

  /**
   * @brief Construct a table_chunk from a device table view.
   *
   * The table_chunk does not take ownership of the underlying data; instead, the
   * provided @p owner object is kept alive for the lifetime of the table_chunk.
   * The caller is responsible for ensuring that the underlying device memory
   * referenced by @p table_view remains valid during this period.
   *
   * This constructor is typically used when creating a table_chunk from Python,
   * where @p owner is used to keep the corresponding Python object alive until
   * the table_chunk is destroyed.
   *
   * @param table_view Device-resident table view.
   * @param stream CUDA stream on which the table was created.
   * @param owner Object owning the memory backing @p table_view. This object will be
   * destroyed last when the table_chunk is destroyed or spilled.
   * @param exclusive_view Specifies whether this table_chunk has exclusive ownership
   * semantics over the underlying table data:
   *   - When `exclusive_view::YES`, the following guarantees must hold:
   *       - Every backing allocation is owned through @p owner, directly or
   *         through a chain of surrendered owners.
   *       - No independent reference can keep the accounted device memory
   *         alive after @p owner is destroyed.
   *     These guarantees allow the table_chunk to be spillable and ensure that
   *     destroying @p owner will correctly free the associated device memory.
   *   - When `exclusive_view::NO`, the chunk is considered a non-owning view and
   *     is therefore not spillable.
   */
  table_chunk(cudf::table_view table_view,
              cuda::stream_ref stream,
              rapidsmpf::OwningWrapper&& owner,
              exclusive_view exclusive_view);

  /**
   * @brief Construct a table_chunk from a packed data blob.
   *
   * The packed data's CUDA stream will be associated the new table chunk.
   *
   * @param packed_data Serialized host/device data with metadata.
   */
  table_chunk(std::unique_ptr<rapidsmpf::PackedData> packed_data);

  /**
   * @brief Construct a table_chunk from Arrow host data, packed into host memory.
   *
   * The data is packed with `cudf::experimental::pack_from_arrow_host` into a buffer
   * allocated from @p reservation. No device memory is used. The new chunk
   * holds packed data in host memory, the same state as a chunk spilled to host memory, so
   * it is unavailable until `make_available()` moves it to the device.
   *
   * @param table Arrow host data, a struct with one child per column. The validity of the
   * struct itself is ignored, as in `cudf::from_arrow_host`.
   * @param stream CUDA stream to associate with the new chunk.
   * @param reservation Host or pinned host memory reservation of at least
   * `from_arrow_host_cost()` bytes.
   * @return A new, unavailable table_chunk.
   *
   * @throws std::invalid_argument If @p reservation is not for host or pinned host memory.
   * @throws std::invalid_argument If the array of @p table does not match its schema or is
   * invalid.
   * @throws cudf::data_type_error If @p table contains a type that cannot be packed.
   * @throws std::overflow_error If @p table exceeds the row or size limits of cudf.
   * @throws rapidsmpf::reservation_error If @p reservation is too small.
   */
  [[nodiscard]] static table_chunk from_arrow_host(arrow_host_table const& table,
                                                   cuda::stream_ref stream,
                                                   rapidsmpf::MemoryReservation& reservation);

  /**
   * @brief Return the host memory `from_arrow_host()` reserves for the packed data.
   *
   * @param table Arrow host data, a struct with one child per column.
   * @return The cost in bytes.
   *
   * @throws std::invalid_argument If the array of @p table does not match its schema or is
   * invalid.
   * @throws cudf::data_type_error If @p table contains a type that cannot be packed.
   * @throws std::overflow_error If @p table exceeds the row or size limits of cudf.
   */
  [[nodiscard]] static std::size_t from_arrow_host_cost(arrow_host_table const& table);

  ~table_chunk() = default;

  /**
   * @brief Move constructor
   *
   * @note After this call `other.is_available() == false`.
   * @param other The table_chunk to move from.
   */
  table_chunk(table_chunk&& other) noexcept;

  /**
   * @brief Move assignment
   *
   * @note After this call `other.is_available() == false`.
   * @param other The table_chunk to move from.
   * @return Reference to this.
   */
  table_chunk& operator=(table_chunk&& other) noexcept;
  table_chunk(table_chunk const&)            = delete;
  table_chunk& operator=(table_chunk const&) = delete;

  /**
   * @brief Returns the CUDA stream on which this table chunk was created.
   *
   * @return The CUDA stream view.
   */
  [[nodiscard]] cuda::stream_ref stream() const noexcept;

  /**
   * @brief Number of bytes allocated for the data in the specified memory type.
   *
   * @param mem_type The memory type to query.
   * @return Number of bytes allocated.
   */
  [[nodiscard]] std::size_t data_alloc_size(rapidsmpf::MemoryType mem_type) const;

  /**
   * @brief Indicates whether the underlying cudf table data is fully available in
   * device memory.
   *
   * @return `true` if the table is already available; otherwise, `false`.
   */
  [[nodiscard]] bool is_available() const noexcept;

  /**
   * @brief Returns the estimated cost (in bytes) of making the table available.
   *
   * Currently, only device memory cost is tracked.
   *
   * @return The cost in bytes.
   */
  [[nodiscard]] std::size_t make_available_cost() const noexcept;

  /**
   * @brief Moves this table chunk into a new one with its cudf table made available.
   *
   * As part of the move, a copy or unpack may be performed, the associated CUDA
   * stream is used.
   *
   * @param reservation Memory reservation for allocations if needed.
   * @return A new table_chunk with data available on device.
   *
   * @note After this call, the current object is in a moved-from state;
   * only reassignment, movement, or destruction are valid.
   */
  [[nodiscard]] table_chunk make_available(rapidsmpf::MemoryReservation& reservation);

  /**
   * @brief Moves this table chunk into a new one with its cudf table made available.
   *
   * Takes ownership of the memory reservation and consumes it entirely as part
   * of making the data available on device. The full reservation is considered
   * used, even if the actual allocation requires fewer bytes.
   *
   * @param reservation Memory reservation to be consumed for allocations.
   * @return A new table_chunk with data available on device.
   *
   * @note After this call, the current object is in a moved-from state; only
   * reassignment, movement, or destruction are valid.
   */
  [[nodiscard]] table_chunk make_available(rapidsmpf::MemoryReservation&& reservation);

  /**
   * @brief Move this table chunk into a new one with its cudf table made available.
   *
   * This variant of make_available() is a coroutine that may suspend if device
   * memory is not immediately available.
   *
   * @note After this call, the current object is in a moved-from state; only
   * reassignment, movement, or destruction are valid.
   *
   * @param ctx Streaming context used to access the memory reservation mechanism.
   * @param net_memory_delta Estimated change in memory usage after the reservation
   * is granted and all work using the returned `table_chunk` has completed. See
   * `MemoryReserveOrWait::reserve_or_wait` for details.
   * @param reservation_context Opaque telemetry context attached to the memory reservation request.
   * @return A new `table_chunk` that is available on device.
   *
   * @throws std::runtime_error If shutdown occurs before the reservation can be
   * processed.
   * @throws std::overflow_error If no progress is possible within the timeout and
   * overbooking is disabled.
   */
  [[nodiscard]] coro::task<table_chunk> make_available(
    std::shared_ptr<rapidsmpf::streaming::Context> ctx,
    std::int64_t net_memory_delta =
      rapidsmpf::streaming::MemoryReserveOrWait::missing_net_memory_delta,
    rapidsmpf::ReservationContext reservation_context = {});

  /**
   * @brief Returns a view of the underlying table.
   *
   * The table must be available in device memory.
   *
   * @return cudf::table_view representing the table.
   *
   * @throws std::invalid_argument if `is_available() == false`.
   */
  [[nodiscard]] cudf::table_view table_view() const;

  /**
   * @brief Copy the table to Arrow host data.
   *
   * Packed data in host or pinned host memory is converted on the host with
   * `cudf::experimental::unpack_to_arrow_host` and `cudf::experimental::unpack_to_arrow_schema`,
   * without device memory. An available table
   * is copied with `cudf::to_arrow_host`. Packed data on disk is first read into host
   * memory allocated from @p reservation, which is released when this function returns.
   *
   * The chunk is left unchanged. It must not be modified, for example by another thread, during
   * the call.
   *
   * @param metadata Names and other metadata of the columns, one entry per column, as for
   * `cudf::to_arrow_schema`.
   * @param reservation Host memory reservation of at least `to_arrow_host_cost()` bytes.
   * @return The Arrow schema, a struct with one child per column, and the data, an
   * ArrowDeviceArray with a device type of CPU.
   *
   * @throws std::invalid_argument If the packed data is on disk and @p reservation is not
   * for host or pinned host memory.
   * @throws std::invalid_argument If the packed data is compressed.
   * @throws cudf::logic_error If @p metadata does not have one entry per column.
   * @throws rapidsmpf::reservation_error If @p reservation is too small.
   */
  [[nodiscard]] arrow_host_table to_arrow_host(std::span<cudf::column_metadata const> metadata,
                                               rapidsmpf::MemoryReservation& reservation) const;

  /**
   * @brief Return the host memory `to_arrow_host()` reserves to read packed data from disk.
   *
   * Zero unless the packed data is on disk. Does not include the memory of the Arrow
   * arrays, which are allocated outside of RapidsMPF.
   *
   * @return The cost in bytes.
   */
  [[nodiscard]] std::size_t to_arrow_host_cost() const noexcept;

  /**
   * @brief Indicates whether this table chunk can be spilled from device to host memory.
   *
   * A table chunk is considered spillable if it owns its underlying memory. This is
   * true when it was created from one of the following:
   *   - A device-owning source such as a `cudf::table`, `cudf::packed_columns`, or
   *     `PackedData`.
   *   - A `cudf::table_view` constructed with `is_exclusive_view == true`, indicating
   *     that the view is the sole representation of the underlying data and that its
   *     owner exclusively manages the table's memory.
   *
   * In contrast, chunks constructed from non-exclusive `cudf::table_view` instances are
   * non-owning views of externally managed memory and therefore not spillable.
   *
   * To spill a table chunk from device to host memory, call `move()`. If
   * `is_spillable() == true`, this releases the associated device memory.
   *
   * @return `true` if the table chunk owns its memory and can be spilled; otherwise
   * `false`.
   */
  [[nodiscard]] bool is_spillable() const;

  /**
   * @brief Create a deep copy of the table chunk.
   *
   * Allocates new memory for all buffers in the table using the specified
   * `reservation`, which determines the target memory type (e.g., host or device).
   * As a consequence, the `is_available()` status may differ in the new copy. For
   * example, copying an available table chunk from device to host memory will result
   * in an unavailable copy.
   *
   * @param reservation Memory reservation used to track and limit allocations.
   * @return A new `table_chunk` instance containing copies of all buffers and metadata.
   *
   * @throws rapidsmpf::reservation_error If the total allocation size exceeds the
   * available reservation.
   */
  [[nodiscard]] table_chunk copy(rapidsmpf::MemoryReservation& reservation) const;

  /**
   * @brief Move the table chunk into the memory of a reservation.
   *
   * Like `copy()`, but consumes this chunk, so the memory it held is released unless it
   * already resides in the reservation's memory type.
   *
   * @param reservation Memory reservation used to track and limit allocations.
   * @return A new `table_chunk` holding the data in the reservation's memory type.
   *
   * @throws std::invalid_argument If `is_spillable() == false`, in which case this chunk
   * is left untouched.
   * @throws rapidsmpf::reservation_error If the total allocation size exceeds the
   * available reservation.
   *
   * @note After this call, this object is in a moved-from state, even if the move
   * throws for any reason other than `is_spillable() == false`. Only reassignment,
   * movement, or destruction are valid.
   */
  [[nodiscard]] table_chunk move(rapidsmpf::MemoryReservation& reservation);

  /**
   * @brief Convert this table chunk to a `PackedData`, avoiding unnecessary copies.
   *
   * If the chunk's data is already in packed form (e.g., it arrived over the network
   * or was constructed from a `PackedData`), the packed data is moved out directly
   * with no copy. Otherwise the table is serialized via `cudf::pack()`, taking
   * `into_packed_data_cost()` bytes from @p reservation.
   *
   * @param reservation Memory reservation covering the pack. Must be device memory.
   * @return A unique pointer to the resulting `PackedData`.
   *
   * @throws std::invalid_argument If the data is not already packed and
   * `is_available() == false`.
   * @throws rapidsmpf::reservation_error If @p reservation is smaller than
   * `into_packed_data_cost()`.
   *
   * @note After this call, this object is in a moved-from state; only reassignment,
   * movement, or destruction are valid.
   */
  [[nodiscard]] std::unique_ptr<rapidsmpf::PackedData> into_packed_data(
    rapidsmpf::MemoryReservation& reservation) &&;

  /**
   * @brief Return the device memory `into_packed_data()` allocates.
   *
   * Zero when the data is already in packed form, since it is then moved out
   * rather than serialized.
   *
   * @return The cost in bytes.
   */
  [[nodiscard]] std::size_t into_packed_data_cost() const noexcept;

  /**
   * @brief Return the shape of the table stored by the table chunk.
   *
   * @return Pair of number of rows and number of columns.
   */
  [[nodiscard]] std::pair<cudf::size_type, cudf::size_type> shape() const noexcept;

 private:
  friend struct python_table_chunk_access;

  ///< @brief Optional owning object if the table_chunk was constructed from a
  ///< table_view.
  rapidsmpf::OwningWrapper owner_{};

  // At most, one of the following unique pointers is non-null. If all of them are null,
  // the table_chunk is a non-owning view.
  // TODO: use a variant and drop the unique pointers?
  std::unique_ptr<cudf::table> table_;
  std::unique_ptr<rapidsmpf::PackedData> packed_data_;

  // Has value iff this table_chunk is available.
  std::optional<cudf::table_view> table_view_;

  // Zero initialized data allocation size (one for each memory type).
  std::array<std::size_t, rapidsmpf::MEMORY_TYPES.size()> data_alloc_size_ = {};
  std::size_t make_available_cost_;  // For now, only device memory cost is tracked.

  cuda::stream_ref stream_{cudaStream_t{cudaStreamDefault}};
  bool is_spillable_;
  bool has_python_table_owner_ = false;
};

/**
 * @brief Generate a content description for a `table_chunk`.
 *
 * @param obj The object's content to describe.
 * @return A new content description.
 */
rapidsmpf::ContentDescription get_content_description(table_chunk const& obj);

/**
 * @brief Wrap a `table_chunk` into a `Message`.
 *
 * @param sequence_number Ordering identifier for the message.
 * @param chunk The chunk to wrap into a message.
 * @return A `Message` encapsulating the provided chunk as its payload.
 */
rapidsmpf::streaming::Message to_message(std::uint64_t sequence_number,
                                         std::unique_ptr<table_chunk> chunk);

}  // namespace cudf_streaming

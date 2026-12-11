# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pylibcudf.exception_handler cimport libcudf_exception_handler
from pylibcudf.libcudf.io.datasource cimport datasource


cdef extern from * nogil:
    """
    #include <cudf/io/datasource.hpp>

    #include <fcntl.h>
    #include <sys/stat.h>
    #include <unistd.h>

    #include <algorithm>
    #include <cerrno>
    #include <cstddef>
    #include <cstdint>
    #include <memory>
    #include <system_error>
    #include <utility>
    #include <vector>

    namespace {

    /**
     * @brief Host reads from an independently owned duplicate of a regular-file descriptor.
     */
    class file_descriptor_source final : public cudf::io::datasource {
     public:
      explicit file_descriptor_source(int fd) : _fd(::fcntl(fd, F_DUPFD_CLOEXEC, 0))
      {
        if (_fd < 0) { throw std::system_error(errno, std::generic_category()); }
      }

      ~file_descriptor_source() override { ::close(_fd); }

      file_descriptor_source(file_descriptor_source const&) = delete;
      file_descriptor_source& operator=(file_descriptor_source const&) = delete;

      [[nodiscard]] std::size_t size() const override
      {
        struct stat info{};
        if (::fstat(_fd, &info) < 0) { throw std::system_error(errno, std::generic_category()); }
        return static_cast<std::size_t>(info.st_size);
      }

      std::size_t host_read(std::size_t offset, std::size_t count, uint8_t* dst) override
      {
        auto const end = size();
        count          = std::min(count, end - std::min(offset, end));
        std::size_t total{};
        while (total < count) {
          auto const n = ::pread(_fd, dst + total, count - total, offset + total);
          if (n < 0) {
            if (errno == EINTR) { continue; }
            throw std::system_error(errno, std::generic_category());
          }
          if (n == 0) { break; }
          total += static_cast<std::size_t>(n);
        }
        return total;
      }

      std::unique_ptr<buffer> host_read(std::size_t offset, std::size_t count) override
      {
        auto const end = size();
        std::vector<uint8_t> data(std::min(count, end - std::min(offset, end)));
        data.resize(host_read(offset, data.size(), data.data()));
        return buffer::create(std::move(data));
      }

     private:
      int _fd;
    };

    }  // namespace
    """
    cdef cppclass file_descriptor_source(datasource):
        file_descriptor_source(int fd) except +libcudf_exception_handler

// SPDX-License-Identifier: Apache-2.0
// SSD cache file I/O without the interpreter: bringing the block files of a
// restore into the page cache, and the durable write of a serialized block.
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace omlx::cache_io {
namespace {

// Bytes per pread of the pages a block file lacks in the page cache: the
// chunk of the Python loop this replaces (PagedSSDCacheManager.warm_files).
constexpr size_t WARM_CHUNK_BYTES = size_t{8} << 20;
// Bytes per write(2): Darwin rejects counts above INT_MAX.
constexpr size_t MAX_WRITE_BYTES = size_t{1} << 30;
// File mode of a new block file before the umask, as Python's open(path, "wb").
constexpr mode_t NEW_FILE_MODE = 0666;

// Files fsynced by write_durable since the process started; tests read it
// through fsync_calls() to check that a written file is durable.
std::atomic<uint64_t> fsync_count{0};

// Set from Python at scheduler shutdown, read by a warm without the GIL.
class StopFlag {
 public:
  void set() {
    stopped_.store(true, std::memory_order_relaxed);
  }
  bool is_set() const {
    return stopped_.load(std::memory_order_relaxed);
  }

 private:
  std::atomic<bool> stopped_{false};
};

struct WarmCounts {
  int64_t files = 0;
  int64_t bytes_read = 0;
  int64_t bytes_resident = 0;
};

enum class Outcome { done, stopped, failed };

// Closes the descriptor on scope exit unless released.
class Descriptor {
 public:
  explicit Descriptor(int fd) : fd_(fd) {}
  ~Descriptor() {
    if (fd_ >= 0) {
      ::close(fd_);
    }
  }
  Descriptor(const Descriptor&) = delete;
  Descriptor& operator=(const Descriptor&) = delete;
  int get() const {
    return fd_;
  }
  int release() {
    const int fd = fd_;
    fd_ = -1;
    return fd;
  }

 private:
  int fd_;
};

// One byte per page of the file, MINCORE_INCORE set when the page cache holds
// the page. A file that cannot be mapped reports no page, so all of it is read.
std::vector<char> resident_pages(int fd, size_t size, size_t page) {
  std::vector<char> pages((size + page - 1) / page, 0);
  void* map = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
  if (map == MAP_FAILED) {
    return pages;
  }
  if (::mincore(map, size, pages.data()) != 0) {
    std::fill(pages.begin(), pages.end(), 0);
  }
  ::munmap(map, size);
  return pages;
}

bool is_resident(char page) {
  return (page & MINCORE_INCORE) != 0;
}

// End of the run of pages that share the residency of pages[begin].
size_t run_end(const std::vector<char>& pages, size_t begin) {
  const bool resident = is_resident(pages[begin]);
  size_t end = begin + 1;
  while (end < pages.size() && is_resident(pages[end]) == resident) {
    ++end;
  }
  return end;
}

// Reads bytes [begin, end) of fd into buffer, so the page cache holds them.
Outcome read_range(
    int fd,
    size_t begin,
    size_t end,
    char* buffer,
    const StopFlag& stop,
    WarmCounts& counts) {
  size_t offset = begin;
  while (offset < end) {
    if (stop.is_set()) {
      return Outcome::stopped;
    }
    const size_t want = std::min(WARM_CHUNK_BYTES, end - offset);
    const ssize_t got =
        ::pread(fd, buffer, want, static_cast<off_t>(offset));
    if (got < 0 && errno == EINTR) {
      continue;
    }
    if (got < 0) {
      return Outcome::failed;
    }
    if (got == 0) {
      // The file shrank since fstat: nothing is left to bring in.
      return Outcome::done;
    }
    offset += static_cast<size_t>(got);
    counts.bytes_read += got;
  }
  return Outcome::done;
}

// Reads the pages of one file that the page cache lacks.
Outcome warm_file(
    const std::string& path,
    char* buffer,
    const StopFlag& stop,
    WarmCounts& counts) {
  Descriptor file(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
  if (file.get() < 0) {
    return Outcome::failed;
  }
  struct stat info;
  if (::fstat(file.get(), &info) != 0) {
    return Outcome::failed;
  }
  const size_t size = static_cast<size_t>(info.st_size);
  if (size == 0) {
    return Outcome::done;
  }
  const size_t page = static_cast<size_t>(::getpagesize());
  const std::vector<char> pages = resident_pages(file.get(), size, page);
  for (size_t index = 0; index < pages.size();) {
    const size_t end_index = run_end(pages, index);
    const size_t begin = index * page;
    const size_t end = std::min(end_index * page, size);
    const bool resident = is_resident(pages[index]);
    index = end_index;
    if (resident) {
      counts.bytes_resident += static_cast<int64_t>(end - begin);
      continue;
    }
    const Outcome outcome =
        read_range(file.get(), begin, end, buffer, stop, counts);
    if (outcome != Outcome::done) {
      return outcome;
    }
  }
  return Outcome::done;
}

// Brings every file into the page cache in order; a file that cannot be
// opened or read (evicted meanwhile) is skipped, its restore reports it.
WarmCounts warm_paths(
    const std::vector<std::string>& paths,
    const StopFlag& stop) {
  std::unique_ptr<char[]> buffer(new char[WARM_CHUNK_BYTES]);
  WarmCounts counts;
  for (const auto& path : paths) {
    if (stop.is_set()) {
      return counts;
    }
    switch (warm_file(path, buffer.get(), stop, counts)) {
      case Outcome::done:
        ++counts.files;
        break;
      case Outcome::failed:
        continue;
      case Outcome::stopped:
        return counts;
    }
  }
  return counts;
}

std::tuple<int64_t, int64_t, int64_t> warm_files(
    const std::vector<std::string>& paths,
    const StopFlag& stop) {
  const WarmCounts counts = warm_paths(paths, stop);
  return {counts.files, counts.bytes_read, counts.bytes_resident};
}

struct Chunk {
  const char* data;
  size_t size;
};

// Writes all of chunk; returns 0 or the errno of the failing write.
int write_all(int fd, Chunk chunk) {
  while (chunk.size != 0) {
    const ssize_t wrote =
        ::write(fd, chunk.data, std::min(chunk.size, MAX_WRITE_BYTES));
    if (wrote < 0 && errno == EINTR) {
      continue;
    }
    if (wrote < 0) {
      return errno;
    }
    chunk.data += wrote;
    chunk.size -= static_cast<size_t>(wrote);
  }
  return 0;
}

// fsync(2) that counts its successes in fsync_count. Returns 0 or -1 with errno.
int fsync_counted(int fd) {
  if (::fsync(fd) != 0) {
    return -1;
  }
  fsync_count.fetch_add(1, std::memory_order_relaxed);
  return 0;
}

// Creates or truncates path, writes the chunks in order and fsyncs before the
// close, so a caller may rename the file into place. Returns 0 or an errno.
int write_durable(const std::string& path, const std::vector<Chunk>& chunks) {
  Descriptor file(::open(
      path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, NEW_FILE_MODE));
  if (file.get() < 0) {
    return errno;
  }
  for (const Chunk& chunk : chunks) {
    const int error = write_all(file.get(), chunk);
    if (error != 0) {
      return error;
    }
  }
  if (fsync_counted(file.get()) != 0) {
    return errno;
  }
  if (::close(file.release()) != 0) {
    return errno;
  }
  return 0;
}

// Raises the OSError subclass of error for path, as Python's file I/O does.
[[noreturn]] void raise_os_error(int error, const std::string& path) {
  errno = error;
  PyErr_SetFromErrnoWithFilename(PyExc_OSError, path.c_str());
  throw nb::python_error();
}

// The bytes objects stay referenced by chunks and are immutable, so they are
// read without the GIL.
int64_t write_file(
    const std::string& path,
    const std::vector<nb::bytes>& chunks) {
  std::vector<Chunk> views;
  views.reserve(chunks.size());
  int64_t total = 0;
  for (const auto& chunk : chunks) {
    views.push_back({chunk.c_str(), chunk.size()});
    total += static_cast<int64_t>(chunk.size());
  }
  int error = 0;
  {
    nb::gil_scoped_release release;
    error = write_durable(path, views);
  }
  if (error != 0) {
    raise_os_error(error, path);
  }
  return total;
}

uint64_t fsync_calls() {
  return fsync_count.load(std::memory_order_relaxed);
}

} // namespace

void register_bindings(nb::module_& parent) {
  auto m = parent.def_submodule(
      "cache_io", "SSD cache block file I/O without the interpreter");
  nb::class_<StopFlag>(m, "StopFlag")
      .def(nb::init<>())
      .def("set", &StopFlag::set)
      .def("is_set", &StopFlag::is_set);
  m.def(
      "warm_files",
      &warm_files,
      "paths"_a,
      "stop"_a,
      nb::call_guard<nb::gil_scoped_release>(),
      "Read the pages of ``paths`` that the page cache lacks, in order. "
      "Returns (files done, bytes read, bytes already cached); stops once "
      "``stop`` is set and skips files it cannot open or read.");
  m.def(
      "write_file",
      &write_file,
      "path"_a,
      "chunks"_a,
      "Create or truncate ``path``, write ``chunks`` in order and fsync it "
      "before the close. Returns the bytes written; raises OSError.");
  m.def(
      "fsync_calls",
      &fsync_calls,
      "Files fsynced by write_file since the process started.");
}

} // namespace omlx::cache_io

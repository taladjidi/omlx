// SPDX-License-Identifier: Apache-2.0
// SSD reads for the Qwen4 PLE table. Rows (or pages) are coalesced into
// preadv calls straight into their destination, on a native thread pool,
// with the GIL released for the whole call.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace omlx::ple_gather {
namespace {

// Reads in flight, threads: the queue depth of the 48-thread Python pool
// this replaces.
constexpr size_t IO_THREADS = 48;
// Rows (or pages) per coalesced read, units.
constexpr size_t RUN_MAX_UNITS = 256;
// Unrequested bytes one row read may span to reach the next row, bytes.
constexpr int64_t ROW_MAX_GAP_BYTES = 65536;
// Page touches read only the requested pages, bytes.
constexpr int64_t PAGE_MAX_GAP_BYTES = 0;
// A run is at most RUN_MAX_UNITS units and the gaps between them.
static_assert(2 * RUN_MAX_UNITS - 1 <= IOV_MAX);

// errno of a failed read, or 0 for an end of file before the requested bytes.
class ReadError : public std::runtime_error {
 public:
  ReadError(int error, const std::string& message)
      : std::runtime_error(message), error_(error) {}
  int error() const {
    return error_;
  }

 private:
  int error_;
};

// Worker threads that run one batch of indexed tasks at a time per caller.
// Leaked, so interpreter exit never joins a worker.
class IoPool {
 public:
  static IoPool& instance() {
    static IoPool* pool = new IoPool();
    return *pool;
  }

  // Runs task(0) .. task(count - 1); returns once all have finished, then
  // rethrows the first failure.
  void run(size_t count, const std::function<void(size_t)>& task) {
    if (count == 0) {
      return;
    }
    Batch batch{&task, count};
    std::unique_lock<std::mutex> lock(mutex_);
    queue_.push_back(&batch);
    wake_.notify_all();
    batch.finished.wait(lock, [&] { return batch.done == count; });
    lock.unlock();
    if (batch.error) {
      std::rethrow_exception(batch.error);
    }
  }

 private:
  struct Batch {
    const std::function<void(size_t)>* task;
    size_t count;
    size_t next = 0;
    size_t done = 0;
    std::exception_ptr error;
    std::condition_variable finished;
  };

  IoPool() {
    for (size_t i = 0; i < IO_THREADS; ++i) {
      std::thread([this] { work(); }).detach();
    }
  }

  void work() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
      wake_.wait(lock, [this] { return !queue_.empty(); });
      Batch* batch = queue_.front();
      const size_t index = batch->next++;
      if (batch->next == batch->count) {
        queue_.pop_front();
      }
      lock.unlock();
      std::exception_ptr error;
      try {
        (*batch->task)(index);
      } catch (...) {
        error = std::current_exception();
      }
      lock.lock();
      if (error && !batch->error) {
        batch->error = error;
      }
      if (++batch->done == batch->count) {
        batch->finished.notify_one();
      }
    }
  }

  std::mutex mutex_;
  std::condition_variable wake_;
  std::deque<Batch*> queue_;
};

// `count` units of `unit_bytes` at `base + unit * unit_bytes` in `fd`. Unit k
// goes to destination row positions[k]; without positions it is only read.
struct Job {
  int fd;
  int64_t base;
  int64_t unit_bytes;
  int64_t max_gap;
  int64_t end;
  const int64_t* units;
  const int64_t* positions;
  uint8_t* dest;
  size_t count;
  std::vector<size_t> order;
};

// Units job->order[begin, end), read with one preadv.
struct Run {
  const Job* job;
  size_t begin;
  size_t end;
};

std::vector<Run> plan_runs(Job& job) {
  job.order.resize(job.count);
  std::iota(job.order.begin(), job.order.end(), size_t{0});
  std::sort(job.order.begin(), job.order.end(), [&](size_t a, size_t b) {
    return job.units[a] < job.units[b];
  });
  std::vector<Run> runs;
  size_t begin = 0;
  size_t distinct = 0;
  for (size_t i = 0; i < job.count; ++i) {
    const int64_t unit = job.units[job.order[i]];
    if (i > 0) {
      const int64_t previous = job.units[job.order[i - 1]];
      if (unit == previous) {
        continue;
      }
      if ((unit - previous - 1) * job.unit_bytes > job.max_gap ||
          distinct == RUN_MAX_UNITS) {
        runs.push_back({&job, begin, i});
        begin = i;
        distinct = 0;
      }
    }
    ++distinct;
  }
  if (job.count > 0) {
    runs.push_back({&job, begin, job.count});
  }
  return runs;
}

std::string describe(int64_t offset, size_t length, size_t got) {
  return "reading " + std::to_string(length) + " bytes at offset " +
      std::to_string(offset) + " (got " + std::to_string(got) + ")";
}

// Retries partial reads and EINTR; any other failure or EOF throws.
void read_fully(int fd, int64_t offset, std::vector<iovec>& iov) {
  size_t length = 0;
  for (const auto& entry : iov) {
    length += entry.iov_len;
  }
  size_t got = 0;
  size_t first = 0;
  while (first < iov.size()) {
    const ssize_t n = ::preadv(
        fd, iov.data() + first, static_cast<int>(iov.size() - first),
        offset + static_cast<int64_t>(got));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      const int error = errno;
      throw ReadError(
          error, std::strerror(error) + std::string(" ") +
              describe(offset, length, got));
    }
    if (n == 0) {
      throw ReadError(0, "short read: end of file " + describe(offset, length, got));
    }
    got += static_cast<size_t>(n);
    size_t left = static_cast<size_t>(n);
    while (first < iov.size() && left >= iov[first].iov_len) {
      left -= iov[first].iov_len;
      ++first;
    }
    if (left > 0) {
      iov[first].iov_base = static_cast<uint8_t*>(iov[first].iov_base) + left;
      iov[first].iov_len -= left;
    }
  }
}

// Drops the bytes past `limit` from the end of the read.
void trim_to(std::vector<iovec>& iov, int64_t limit) {
  int64_t total = 0;
  size_t keep = 0;
  while (keep < iov.size() && total < limit) {
    const int64_t room = limit - total;
    if (static_cast<int64_t>(iov[keep].iov_len) > room) {
      iov[keep].iov_len = static_cast<size_t>(room);
    }
    total += static_cast<int64_t>(iov[keep].iov_len);
    ++keep;
  }
  iov.resize(keep);
}

uint8_t* destination(const Job& job, size_t unit, std::vector<uint8_t>& sink) {
  if (job.positions == nullptr) {
    return sink.data();
  }
  return job.dest + job.positions[unit] * job.unit_bytes;
}

std::vector<iovec> run_vectors(const Run& run, std::vector<uint8_t>& sink) {
  const Job& job = *run.job;
  std::vector<iovec> iov;
  int64_t previous = job.units[job.order[run.begin]] - 1;
  for (size_t i = run.begin; i < run.end; ++i) {
    const int64_t unit = job.units[job.order[i]];
    if (unit == previous) {
      continue;
    }
    if (unit > previous + 1) {
      iov.push_back(
          {sink.data(), static_cast<size_t>((unit - previous - 1) * job.unit_bytes)});
    }
    iov.push_back(
        {destination(job, job.order[i], sink), static_cast<size_t>(job.unit_bytes)});
    previous = unit;
  }
  return iov;
}

void copy_duplicates(const Run& run) {
  const Job& job = *run.job;
  for (size_t i = run.begin + 1; i < run.end; ++i) {
    const size_t unit = job.order[i];
    const size_t previous = job.order[i - 1];
    if (job.units[unit] == job.units[previous]) {
      std::memcpy(
          job.dest + job.positions[unit] * job.unit_bytes,
          job.dest + job.positions[previous] * job.unit_bytes,
          static_cast<size_t>(job.unit_bytes));
    }
  }
}

void read_run(const Run& run) {
  const Job& job = *run.job;
  thread_local std::vector<uint8_t> sink;
  sink.resize(std::max(
      sink.size(), static_cast<size_t>(std::max(job.max_gap, job.unit_bytes))));
  const int64_t offset =
      job.base + job.units[job.order[run.begin]] * job.unit_bytes;
  auto iov = run_vectors(run, sink);
  trim_to(iov, job.end - offset);
  read_fully(job.fd, offset, iov);
  if (job.positions != nullptr) {
    copy_duplicates(run);
  }
}

void read_jobs(std::vector<Job>& jobs) {
  auto& pool = IoPool::instance();
  std::vector<std::vector<Run>> planned(jobs.size());
  pool.run(jobs.size(), [&](size_t i) { planned[i] = plan_runs(jobs[i]); });
  std::vector<Run> runs;
  for (const auto& job_runs : planned) {
    runs.insert(runs.end(), job_runs.begin(), job_runs.end());
  }
  // Claimed in file order, the reads in flight sit in one narrow file window
  // and a cold gather takes 1.8x longer; a shuffled order spreads them.
  std::shuffle(runs.begin(), runs.end(), std::minstd_rand());
  pool.run(runs.size(), [&](size_t i) { read_run(runs[i]); });
}

int64_t file_size(int fd) {
  struct stat info;
  if (::fstat(fd, &info) != 0) {
    const int error = errno;
    throw ReadError(error, std::strerror(error) + std::string(" in fstat"));
  }
  return static_cast<int64_t>(info.st_size);
}

[[noreturn]] void raise_os_error(const ReadError& failure) {
  if (failure.error() == 0) {
    PyErr_SetString(PyExc_OSError, failure.what());
  } else {
    PyErr_SetObject(
        PyExc_OSError,
        nb::make_tuple(failure.error(), failure.what()).ptr());
  }
  throw nb::python_error();
}

// Runs `work` without the GIL; a failed read raises OSError.
void without_gil(const std::function<void()>& work) {
  std::optional<ReadError> failure;
  {
    nb::gil_scoped_release release;
    try {
      work();
    } catch (const ReadError& error) {
      failure = error;
    }
  }
  if (failure) {
    raise_os_error(*failure);
  }
}

using Indices = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
// No layout constraint: nanobind would satisfy one with a copy, and the
// rows would be read into that copy.
using Rows = nb::ndarray<nb::device::cpu>;
using RowSpec = std::tuple<int, int64_t, int64_t, Indices, Indices, Rows>;

void check_range(const Indices& values, int64_t limit, const char* name) {
  for (size_t i = 0; i < values.shape(0); ++i) {
    if (values(i) < 0 || values(i) >= limit) {
      throw std::invalid_argument(
          std::string("[ple_gather] ") + name + " " + std::to_string(values(i)) +
          " is outside [0, " + std::to_string(limit) + ")");
    }
  }
}

bool c_contiguous(const Rows& array) {
  int64_t expected = 1;
  for (size_t axis = array.ndim(); axis-- > 0;) {
    if (array.shape(axis) > 1 && array.stride(axis) != expected) {
      return false;
    }
    expected *= static_cast<int64_t>(array.shape(axis));
  }
  return true;
}

Job row_job(const RowSpec& spec) {
  const auto& [fd, base, row_bytes, rows, positions, dest] = spec;
  if (row_bytes <= 0 || base < 0) {
    throw std::invalid_argument(
        "[ple_gather] row_bytes must be positive and base non-negative");
  }
  if (rows.shape(0) != positions.shape(0)) {
    throw std::invalid_argument("[ple_gather] rows and positions differ in length");
  }
  if (dest.ndim() == 0 || !c_contiguous(dest) ||
      dest.nbytes() != dest.shape(0) * static_cast<size_t>(row_bytes)) {
    throw std::invalid_argument(
        "[ple_gather] destination must be C-contiguous rows of row_bytes");
  }
  check_range(rows, (std::numeric_limits<int64_t>::max() - base) / row_bytes, "row");
  check_range(positions, static_cast<int64_t>(dest.shape(0)), "position");
  return Job{
      fd,
      base,
      row_bytes,
      ROW_MAX_GAP_BYTES,
      std::numeric_limits<int64_t>::max(),
      rows.data(),
      positions.data(),
      static_cast<uint8_t*>(dest.data()),
      rows.shape(0),
      {}};
}

void read_rows(const std::vector<RowSpec>& specs) {
  std::vector<Job> jobs;
  jobs.reserve(specs.size());
  for (const auto& spec : specs) {
    jobs.push_back(row_job(spec));
  }
  without_gil([&] { read_jobs(jobs); });
}

void touch_pages(int fd, const Indices& pages, int64_t page_size) {
  if (page_size <= 0) {
    throw std::invalid_argument("[ple_gather] page_size must be positive");
  }
  check_range(pages, std::numeric_limits<int64_t>::max() / page_size, "page");
  without_gil([&] {
    std::vector<Job> jobs{Job{
        fd,
        0,
        page_size,
        PAGE_MAX_GAP_BYTES,
        file_size(fd),
        pages.data(),
        nullptr,
        nullptr,
        pages.shape(0),
        {}}};
    read_jobs(jobs);
  });
}

} // namespace

void register_bindings(nb::module_& parent) {
  auto m = parent.def_submodule(
      "ple_gather", "Coalesced PLE row and page reads on a native thread pool");
  m.def(
      "read_rows",
      &read_rows,
      "jobs"_a,
      "Read rows[i] of each (fd, base, row_bytes, rows, positions, dest) job "
      "into dest row positions[i]; adjacent rows share one preadv.");
  m.def(
      "touch_pages",
      &touch_pages,
      "fd"_a,
      "pages"_a,
      "page_size"_a,
      "Read the given pages of fd (clamped to its size) into the page cache.");
}

} // namespace omlx::ple_gather

// SPDX-License-Identifier: Apache-2.0
// Row gathers from read-only file mappings, copied on a CPU stream when the
// graph runs, so building the graph never waits for the row indices.
#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "mlx/array.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"
#include "mlx/utils.h"

namespace nb = nanobind;
namespace mx = mlx::core;
using namespace nb::literals;

namespace omlx::ple_rows {
namespace {

class MappedFile : public std::enable_shared_from_this<MappedFile> {
 public:
  explicit MappedFile(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      throw std::system_error(errno, std::generic_category(), path);
    }
    struct stat info;
    if (::fstat(fd, &info) != 0) {
      const int error = errno;
      ::close(fd);
      throw std::system_error(error, std::generic_category(), path);
    }
    size_ = static_cast<size_t>(info.st_size);
    void* data = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0);
    const int error = errno;
    ::close(fd);
    if (data == MAP_FAILED) {
      throw std::system_error(error, std::generic_category(), path);
    }
    ::madvise(data, size_, MADV_RANDOM);
    data_ = static_cast<const uint8_t*>(data);
  }
  ~MappedFile() {
    ::munmap(const_cast<uint8_t*>(data_), size_);
  }
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  const uint8_t* data() const {
    return data_;
  }
  size_t size() const {
    return size_;
  }

 private:
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
};

using Files = std::vector<std::shared_ptr<const MappedFile>>;

const uint8_t* row_address(
    const Files& files,
    int32_t file,
    int64_t offset,
    int width) {
  if (file < 0 || static_cast<size_t>(file) >= files.size() || offset < 0 ||
      static_cast<size_t>(offset) + width > files[file]->size()) {
    std::ostringstream message;
    message << "[ple_rows.gather] row at file " << file << " offset " << offset
            << " is outside the mapped files";
    throw std::out_of_range(message.str());
  }
  return files[file]->data() + offset;
}

void copy_rows(
    const Files& files,
    const std::vector<int>& widths,
    const int32_t* file_ids,
    const int64_t* offsets,
    size_t rows,
    const std::vector<uint8_t*>& outputs) {
  const uintptr_t page_mask = ~static_cast<uintptr_t>(::getpagesize() - 1);
  // Advise every row before copying any: missing pages are then read
  // together instead of one fault at a time.
  for (size_t family = 0; family < widths.size(); ++family) {
    for (size_t row = 0; row < rows; ++row) {
      const size_t index = family * rows + row;
      const auto* source =
          row_address(files, file_ids[index], offsets[index], widths[family]);
      const auto start = reinterpret_cast<uintptr_t>(source) & page_mask;
      ::madvise(
          reinterpret_cast<void*>(start),
          reinterpret_cast<uintptr_t>(source) + widths[family] - start,
          MADV_WILLNEED);
    }
  }
  for (size_t family = 0; family < widths.size(); ++family) {
    const size_t width = widths[family];
    for (size_t row = 0; row < rows; ++row) {
      const size_t index = family * rows + row;
      std::memcpy(
          outputs[family] + row * width,
          files[file_ids[index]]->data() + offsets[index],
          width);
    }
  }
}

// Inputs: file index (int32) and byte offset (int64), both [families, rows].
// Output f: [rows, widths[f]] uint8.
class GatherRows : public mx::Primitive {
 public:
  GatherRows(mx::Stream stream, Files files, std::vector<int> widths)
      : mx::Primitive(stream),
        files_(std::move(files)),
        widths_(std::move(widths)) {}

  void eval_cpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override {
    // gather() passes both inputs through mx::contiguous.
    const auto& file_ids = inputs[0];
    const auto& offsets = inputs[1];
    std::vector<uint8_t*> destinations;
    for (auto& out : outputs) {
      out.set_data(mx::allocator::malloc(out.nbytes()));
      destinations.push_back(out.data<uint8_t>());
    }
    auto& encoder = mx::cpu::get_command_encoder(stream());
    encoder.set_input_array(file_ids);
    encoder.set_input_array(offsets);
    for (auto& out : outputs) {
      encoder.set_output_array(out);
    }
    encoder.dispatch([files = files_,
                      widths = widths_,
                      ids = file_ids.data<int32_t>(),
                      byte_offsets = offsets.data<int64_t>(),
                      rows = static_cast<size_t>(file_ids.shape(1)),
                      destinations = std::move(destinations)]() {
      copy_rows(files, widths, ids, byte_offsets, rows, destinations);
    });
  }

  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&)
      override {
    throw std::runtime_error("[ple_rows.gather] runs on a CPU stream.");
  }

  DEFINE_NAME(OMLXPleGatherRows)

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override {
    std::vector<mx::Shape> shapes;
    for (int width : widths_) {
      shapes.push_back({inputs[0].shape(1), width});
    }
    return shapes;
  }

 private:
  Files files_;
  std::vector<int> widths_;
};

std::vector<mx::array> gather(
    const std::vector<MappedFile*>& files,
    const mx::array& file_ids,
    const mx::array& offsets,
    const std::vector<int>& widths) {
  if (files.empty() || widths.empty()) {
    throw std::invalid_argument("[ple_rows.gather] needs files and widths.");
  }
  if (file_ids.dtype() != mx::int32 || offsets.dtype() != mx::int64 ||
      file_ids.ndim() != 2 || file_ids.shape() != offsets.shape() ||
      file_ids.shape(0) != static_cast<int>(widths.size())) {
    throw std::invalid_argument(
        "[ple_rows.gather] expected int32 file ids and int64 offsets of "
        "shape [len(widths), rows].");
  }
  for (int width : widths) {
    if (width <= 0) {
      throw std::invalid_argument("[ple_rows.gather] widths must be positive.");
    }
  }
  Files owned;
  for (auto* file : files) {
    // The Python caster's shared_ptr may hold the interpreter; the original
    // control block is released without the GIL on the CPU stream.
    owned.push_back(file->shared_from_this());
  }
  const auto stream = mx::to_stream(std::monostate{}, mx::Device::cpu);
  const auto rows = file_ids.shape(1);
  std::vector<mx::Shape> shapes;
  for (int width : widths) {
    shapes.push_back({rows, width});
  }
  return mx::array::make_arrays(
      std::move(shapes),
      std::vector<mx::Dtype>(widths.size(), mx::uint8),
      std::make_shared<GatherRows>(stream, std::move(owned), widths),
      {mx::contiguous(file_ids), mx::contiguous(offsets)});
}

} // namespace

void register_bindings(nb::module_& parent) {
  auto m = parent.def_submodule(
      "ple_rows", "Row gathers from read-only file mappings on a CPU stream");
  nb::class_<MappedFile>(m, "MappedFile")
      .def_prop_ro("size", &MappedFile::size);
  m.def(
      "open",
      [](const std::string& path) { return std::make_shared<MappedFile>(path); },
      "path"_a);
  m.def(
      "gather",
      &gather,
      "files"_a,
      "file_ids"_a,
      "offsets"_a,
      "widths"_a);
}

} // namespace omlx::ple_rows

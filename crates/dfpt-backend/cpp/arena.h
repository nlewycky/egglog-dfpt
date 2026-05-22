// Internal C++ arena API shared across kernel translation units.
// Not part of the extern "C" ABI (that lives in dfpt_kernels.h).
//
// An Arena owns every tensor keyed by its content-addressed u64 id. It is an
// explicit object (not a global) so each Rust backend instance gets its own,
// and its lifetime is driven from Rust: a tensor is reclaimed when Rust drops
// the last ManagedTensor for that id (-> dfpt_drop -> Arena::evict), and the
// Arena itself is freed when the last reference drops (-> dfpt_arena_free).
#pragma once
#include <cstdint>
#include <complex>
#include <unordered_map>
#include <Eigen/Dense>

namespace dfpt {

using Cd = std::complex<double>;
using Mat = Eigen::MatrixXcd;  // general: scalar = 1x1, vector = Nx1, matrix = NxM

struct Arena {
  std::unordered_map<uint64_t, Mat> table;

  Mat* get(uint64_t id) {
    auto it = table.find(id);
    return it == table.end() ? nullptr : &it->second;
  }
  void put(uint64_t id, Mat m) { table[id] = std::move(m); }
  void evict(uint64_t id) { table.erase(id); }
  std::size_t count() const { return table.size(); }
};

}  // namespace dfpt

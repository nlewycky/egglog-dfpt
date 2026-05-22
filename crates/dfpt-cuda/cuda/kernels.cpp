// CUDA backend kernels (second Backend impl, plan.md Phase 10 / D7). Mirrors the
// CPU/Eigen kernels on the GPU via cuBLAS. Real double precision (note: the GTX
// 1080 is Pascal — FP64 ~1/32 FP32 — so this is the throughput path, with CPU
// Eigen the accuracy reference). Tensors live in device memory keyed by id; only
// scalar summaries cross back to the host (D1b).
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {
struct Tensor {
  double* dptr;  // column-major device storage
  int rows;
  int cols;
};

struct CudaArena {
  cublasHandle_t handle;
  std::unordered_map<uint64_t, Tensor> table;
  uint64_t next_id = 1;
};

inline CudaArena* as_arena(void* p) { return static_cast<CudaArena*>(p); }
}  // namespace

extern "C" {

void* dfpt_cuda_new() {
  CudaArena* a = new CudaArena();
  cublasCreate(&a->handle);
  return a;
}

void dfpt_cuda_free(void* arena) {
  CudaArena* a = as_arena(arena);
  for (auto& kv : a->table) cudaFree(kv.second.dptr);
  cublasDestroy(a->handle);
  delete a;
}

// Upload a row-major host matrix; stored column-major on the device. Returns id.
uint64_t dfpt_cuda_dense(void* arena, long long rows, long long cols,
                         const double* rowmajor) {
  CudaArena* a = as_arena(arena);
  const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  std::vector<double> col(n);
  for (long long i = 0; i < rows; ++i)
    for (long long j = 0; j < cols; ++j)
      col[static_cast<size_t>(j) * rows + i] = rowmajor[i * cols + j];
  double* d = nullptr;
  cudaMalloc(&d, n * sizeof(double));
  cudaMemcpy(d, col.data(), n * sizeof(double), cudaMemcpyHostToDevice);
  uint64_t id = a->next_id++;
  a->table[id] = Tensor{d, static_cast<int>(rows), static_cast<int>(cols)};
  return id;
}

// C = A * B  (cuBLAS gemm, column-major).
uint64_t dfpt_cuda_matmul(void* arena, uint64_t aid, uint64_t bid) {
  CudaArena* a = as_arena(arena);
  Tensor A = a->table[aid], B = a->table[bid];
  int m = A.rows, k = A.cols, n = B.cols;
  double* C = nullptr;
  cudaMalloc(&C, static_cast<size_t>(m) * n * sizeof(double));
  double alpha = 1.0, beta = 0.0;
  cublasDgemm(a->handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, A.dptr, m,
              B.dptr, k, &beta, C, m);
  uint64_t id = a->next_id++;
  a->table[id] = Tensor{C, m, n};
  return id;
}

// result = alpha * x + y  (same shape).
uint64_t dfpt_cuda_axpy(void* arena, double alpha, uint64_t xid, uint64_t yid) {
  CudaArena* a = as_arena(arena);
  Tensor X = a->table[xid], Y = a->table[yid];
  int len = X.rows * X.cols;
  double* R = nullptr;
  cudaMalloc(&R, static_cast<size_t>(len) * sizeof(double));
  cudaMemcpy(R, Y.dptr, len * sizeof(double), cudaMemcpyDeviceToDevice);
  cublasDaxpy(a->handle, len, &alpha, X.dptr, 1, R, 1);
  uint64_t id = a->next_id++;
  a->table[id] = Tensor{R, X.rows, X.cols};
  return id;
}

// Scalar summary: element (0,0) and the Frobenius norm (never the full tensor).
void dfpt_cuda_value_of(void* arena, uint64_t id, double* out_real, double* out_norm) {
  CudaArena* a = as_arena(arena);
  Tensor T = a->table[id];
  double e0 = 0.0;
  cudaMemcpy(&e0, T.dptr, sizeof(double), cudaMemcpyDeviceToHost);  // (0,0) col-major
  double nrm = 0.0;
  cublasDnrm2(a->handle, T.rows * T.cols, T.dptr, 1, &nrm);
  *out_real = e0;
  *out_norm = nrm;
}

}  // extern "C"

// kernels.cpp is pure *host* code calling the CUDA runtime + cuBLAS APIs (no
// __global__ device kernels), so it compiles with an ordinary C++ compiler — no
// nvcc needed. We just link the CUDA runtime and cuBLAS shared libraries.
fn main() {
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .file("cuda/kernels.cpp")
        .include("/usr/include") // cuda_runtime.h, cublas_v2.h
        .flag_if_supported("-O2")
        .compile("dfpt_cuda_kernels");

    println!("cargo:rustc-link-search=native=/usr/lib/x86_64-linux-gnu");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rerun-if-changed=cuda/kernels.cpp");
}

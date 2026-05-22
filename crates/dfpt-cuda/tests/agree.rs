use dfpt_backend::{Backend, CpuBackend};
use dfpt_cuda::CudaBackend;

const A: [f64; 4] = [1.0, 2.0, 3.0, 4.0];
const B: [f64; 4] = [5.0, 6.0, 7.0, 8.0];

// The GPU (cuBLAS) backend agrees with the CPU/Eigen reference (D7: same
// numerical boundary, two implementations). A·B = [[19,22],[43,50]].
#[test]
fn cuda_matmul_agrees_with_cpu() {
    let cpu_v = {
        let mut cpu = CpuBackend::new();
        let ca = cpu.dense("A", 2, 2, &A).unwrap();
        let cb = cpu.dense("B", 2, 2, &B).unwrap();
        let cc = cpu.matmul(&ca, &cb).unwrap();
        cpu.value_of(&cc)
    };

    let mut gpu = CudaBackend::new();
    let ga = gpu.dense(2, 2, &A);
    let gb = gpu.dense(2, 2, &B);
    let gc = gpu.matmul(ga, gb);
    let gv = gpu.value_of(gc);

    assert!((gv.real - cpu_v.real).abs() < 1e-9, "GPU (0,0) {} vs CPU {}", gv.real, cpu_v.real);
    assert!((gv.norm - cpu_v.norm).abs() < 1e-9, "GPU norm {} vs CPU {}", gv.norm, cpu_v.norm);
    assert!((gv.real - 19.0).abs() < 1e-9, "(A·B)[0,0] should be 19, got {}", gv.real);
}

#[test]
fn cuda_axpy_agrees_with_cpu() {
    let cpu_v = {
        let mut cpu = CpuBackend::new();
        let x = cpu.dense("x", 2, 1, &[1.0, 2.0]).unwrap();
        let y = cpu.dense("y", 2, 1, &[10.0, 20.0]).unwrap();
        let r = cpu.axpy((3.0, 0.0), &x, &y).unwrap(); // 3x + y = [13, 26]
        cpu.value_of(&r)
    };

    let mut gpu = CudaBackend::new();
    let x = gpu.dense(2, 1, &[1.0, 2.0]);
    let y = gpu.dense(2, 1, &[10.0, 20.0]);
    let r = gpu.axpy(3.0, x, y);
    let gv = gpu.value_of(r);

    assert!((gv.real - cpu_v.real).abs() < 1e-9, "GPU {} vs CPU {}", gv.real, cpu_v.real);
    assert!((gv.real - 13.0).abs() < 1e-9, "(3x+y)[0] should be 13, got {}", gv.real);
}

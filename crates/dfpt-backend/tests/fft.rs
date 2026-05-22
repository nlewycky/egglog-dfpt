use dfpt_backend::{Backend, CpuBackend};

#[test]
fn fft_known_transform_and_roundtrip() {
    let mut b = CpuBackend::new();
    // FFT of [1,1,1,1] is [4,0,0,0].
    let x = b.dense("ones", 4, 1, &[1.0, 1.0, 1.0, 1.0]).unwrap();
    let f = b.fft(&x).unwrap();
    let v0 = b.value_of(&f);
    assert!((v0.real - 4.0).abs() < 1e-9, "DC component {} != 4", v0.real);
    assert!((v0.norm - 4.0).abs() < 1e-9, "only DC should be nonzero, norm {}", v0.norm);

    // ifft(fft(x)) == x.
    let xr = b.ifft(&f).unwrap();
    let diff = b.axpy((-1.0, 0.0), &x, &xr).unwrap();
    assert!(b.value_of(&diff).norm < 1e-9, "FFT round-trip failed");
}

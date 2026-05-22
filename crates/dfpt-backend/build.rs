use std::path::PathBuf;

fn main() {
    let cpp_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("cpp");

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .include(&cpp_dir)
        .include("/usr/include/eigen3")
        .flag_if_supported("-O2")
        // Eigen is heavily templated; silence its internal deprecation noise.
        .flag_if_supported("-Wno-deprecated-declarations");

    // Compile every translation unit under cpp/. Re-run if any change.
    for entry in std::fs::read_dir(&cpp_dir).expect("cpp/ dir must exist") {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) == Some("cc") {
            build.file(&path);
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
    println!("cargo:rerun-if-changed={}", cpp_dir.join("dfpt_kernels.h").display());

    build.compile("dfpt_kernels");

    // FFTW is needed once fft.cc lands (step 5); harmless to link now if present.
    // Left commented until the FFT kernel is added to avoid a hard dependency.
    // println!("cargo:rustc-link-lib=fftw3");
}

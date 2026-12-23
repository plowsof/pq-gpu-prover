// With the cuda feature, nvcc builds csrc/p3gpu.cu for the GPU; without it, the C++ compiler builds the
// same file for the CPU, where tests check it against Plonky3.
use std::env;

fn main() {
    println!("cargo:rerun-if-changed=csrc/p3gpu.cu");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=P3GPU_DEFINES");
    let mut b = cc::Build::new();
    // Kernel tuning to try without editing the source, such as P3GPU_DEFINES="NTT_TILE=8 NTT_THREADS=256".
    for d in env::var("P3GPU_DEFINES").unwrap_or_default().split_whitespace() {
        let (k, v) = d.split_once('=').unwrap_or((d, "1"));
        b.define(k, v);
    }
    if env::var_os("CARGO_FEATURE_CUDA").is_some() {
        let arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "89".into());
        b.cuda(true).flag("-O3").flag(format!("-arch=sm_{arch}")).file("csrc/p3gpu.cu");
        let cuda = env::var("CUDA_PATH").unwrap_or_else(|_| "/usr/local/cuda".into());
        println!("cargo:rustc-link-search=native={cuda}/lib64");
        println!("cargo:rustc-link-lib=cudart");
        // the quotient's programs compiled at run time (driver calls are looked up through the runtime)
        println!("cargo:rustc-link-lib=nvrtc");
    } else {
        b.cpp(true).flag("-x").flag("c++").flag("-O2").file("csrc/p3gpu.cu");
    }
    b.compile("p3gpu");
}

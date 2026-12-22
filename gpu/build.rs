// With the cuda feature, nvcc builds csrc/p3gpu.cu for the GPU; without it, the C++ compiler builds the
// same file for the CPU, where tests check it against Plonky3.
use std::env;

fn main() {
    println!("cargo:rerun-if-changed=csrc/p3gpu.cu");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    let mut b = cc::Build::new();
    if env::var_os("CARGO_FEATURE_CUDA").is_some() {
        let arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "89".into());
        b.cuda(true).flag("-O3").flag(format!("-arch=sm_{arch}")).file("csrc/p3gpu.cu");
        let cuda = env::var("CUDA_PATH").unwrap_or_else(|_| "/usr/local/cuda".into());
        println!("cargo:rustc-link-search=native={cuda}/lib64");
        println!("cargo:rustc-link-lib=cudart");
    } else {
        b.cpp(true).flag("-x").flag("c++").flag("-O2").file("csrc/p3gpu.cu");
    }
    b.compile("p3gpu");
}

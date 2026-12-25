#[cfg(not(feature = "cuda"))]
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
}

#[cfg(feature = "cuda")]
fn main() -> cudaforge::Result<()> {
    cudaforge::KernelBuilder::new()
        .source_files(["src/models/flow_cuda.cu"])
        .args(["-std=c++17", "-O3"])
        .build_ptx()?;
    Ok(())
}

param(
    [Parameter(Mandatory)][ValidateSet('cpu', 'cuda')][string]$Backend,
    [Parameter(Mandatory)][string]$NativeDir
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
. "$PSScriptRoot/enter-msvc.ps1"
$prefix = (Resolve-Path $NativeDir).Path
$env:PKG_CONFIG_PATH = "$prefix/lib/pkgconfig" -replace '\\', '/'
$env:LAME_LIB_DIR = "$prefix/lib"
$env:CMAKE_GENERATOR = 'Ninja'
$env:CMAKE_POLICY_VERSION_MINIMUM = '3.5'
if ($Backend -eq 'cuda') {
    # sm_75 emits forward-compatible F32 PTX for Turing (RTX 20) through Blackwell (RTX 50) via driver JIT.
    $env:CUDA_COMPUTE_CAP = '75'
    $env:CUDAFORGE_THREADS = '4'
    cargo build --release --locked --bin gpt-sovits --features http-api,cuda --target-dir target
    cargo build --release --locked --bin gpt-sovits-convert --target-dir target
} else {
    cargo build --release --locked --bins --features http-api --target-dir target
    cargo build --release --locked --manifest-path client/Cargo.toml --target-dir target
}

# Vendored `oci-spec` 0.6.8

This directory is the published `oci-spec` 0.6.8 crate with one local change:
`once_cell` is allowed as `1.19` (`^1.19`) instead of `~1.19.0`.

`gpt-sovits-rs` needs that relaxation so the optional Candle Metal backend
(`candle-metal-kernels` 0.11.1, `once_cell` 1.21) can coexist in `Cargo.lock`
with the optional MKL stack (`intel-mkl-src` → `ocipkg` → `oci-spec` 0.6.8).
`once_cell` 1.21 remains compatible with the `Lazy` API used here.

Remove this patch when the MKL dependency chain no longer pins `oci-spec` 0.6.8
or when Candle Metal no longer requires `once_cell` 1.21.

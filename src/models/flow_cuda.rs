//! F32 kernels for the flow-matching models. Each entry point fixes its input
//! layout, output size and launch geometry. VITS does not use these kernels.
use candle_core::{
    CudaStorage, Result, Shape, Storage, Tensor,
    cuda_backend::{
        WrapErr,
        cudarc::driver::{LaunchConfig, PushKernelArg},
    },
    op::BackpropOp,
};

// v5 Dev can stack two full windows for classifier-free guidance.
const MAX_FRAMES: usize = 1000;

fn rows(x: &Tensor) -> Result<usize> {
    let n = x.dim(0)?;
    if !(1..=2 * MAX_FRAMES).contains(&n) {
        candle_core::bail!("invalid DiT row count: {n}")
    }
    Ok(n)
}

pub(crate) fn attention(
    [(q, qb), (k, kb), (v, vb)]: [(&Tensor, &Tensor); 3],
    cos: &Tensor,
    sin: &Tensor,
    skip: usize,
) -> Result<Tensor> {
    let n = rows(cos)?;
    let batch = rows(q)? / n;
    if n > MAX_FRAMES || skip >= n || !(1..=2).contains(&batch) {
        candle_core::bail!("invalid DiT attention batch or target length")
    }
    let rows = n - skip;
    let matrix = &[batch * n, 1024][..];
    let bias = &[1024][..];
    // SAFETY: each block writes 64 queries for one of 16 heads, masking the last tile.
    unsafe {
        launch(
            "dit_attention_f32",
            [
                (q, matrix),
                (qb, bias),
                (k, matrix),
                (kb, bias),
                (v, matrix),
                (vb, bias),
                (cos, &[n, 32]),
                (sin, &[n, 32]),
            ],
            (batch * rows, 1024),
            (rows.div_ceil(64) as u32, 16, batch as u32),
            128,
            &[n as i32, skip as i32],
        )
    }
}

pub(crate) fn gelu(z: &Tensor, bias: &Tensor) -> Result<Tensor> {
    let n = rows(z)?;
    // SAFETY: eight 256-thread blocks cover each 2048-element row exactly.
    unsafe {
        launch(
            "dit_gelu_f32",
            [(z, &[n, 2048]), (bias, &[2048])],
            (n, 2048),
            (n as u32 * 8, 1, 1),
            256,
            &[],
        )
    }
}

pub(crate) fn residual(z: &Tensor, bias: &Tensor, gate: &Tensor, h: &Tensor) -> Result<Tensor> {
    let n = rows(z)?;
    // SAFETY: four 256-thread blocks cover each 1024-element row exactly.
    unsafe {
        launch(
            "dit_residual_f32",
            [
                (z, &[n, 1024]),
                (bias, &[1024]),
                (gate, &[1024]),
                (h, &[n, 1024]),
            ],
            (n, 1024),
            (n as u32 * 4, 1, 1),
            256,
            &[],
        )
    }
}

/// Standalone HiFi-GAN only. Let Candle handle nonstandard checkpoints.
pub(super) fn hifigan_conv(
    x: &Tensor,
    layer: &crate::utils::Conv1dWeightNorm,
) -> Result<Option<Tensor>> {
    let (batch, c, n) = x.dims3()?;
    // Decoder::from_vocoder loads the already normalized weight verbatim.
    let w = &layer.weight_v;
    let Some(bias) = &layer.bias else {
        return Ok(None);
    };
    let (out, input, k) = w.dims3()?;
    let name = match k {
        3 => "hifigan_conv3_f32",
        7 => "hifigan_conv7_f32",
        11 => "hifigan_conv11_f32",
        _ => return Ok(None),
    };
    if batch != 1
        || !matches!(c, 16 | 32 | 64 | 128 | 256)
        || input != c
        || out != c
        || n == 0
        || x.elem_count() > i32::MAX as usize
        || layer.stride != 1
        || !(1..=5).contains(&layer.dilation)
        || layer.padding != (k / 2) * layer.dilation
        || !x.is_contiguous()
    {
        return Ok(None);
    }
    // SAFETY: 2 or 4 warps write 8 channels each. The kernel handles
    // the last partial time tile, and its halo covers dilation up to 5.
    unsafe {
        launch(
            name,
            [(x, &[1, c, n]), (w, &[c, c, k]), (bias, &[c])],
            (1, c, n),
            (n.div_ceil(128) as u32, c.div_ceil(32) as u32, 1),
            (c.min(32) * 4) as u32,
            &[n as i32, c as i32, layer.dilation as i32],
        )
        .map(Some)
    }
}

pub(crate) fn position(x: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor> {
    let n = rows(x)?;
    let x = x.t()?.contiguous()?;
    // SAFETY: two blocks per group each write 32 channels. A 31-tap
    // filter reads 15 positions on either side, with zero padding.
    let y = unsafe {
        launch(
            "dit_position_f32",
            [(&x, &[1024, n]), (weight, &[1024, 64, 31]), (bias, &[1024])],
            (1024, n),
            (n.div_ceil(128) as u32, 32, 1),
            128,
            &[n as i32],
        )?
    };
    y.t()?.contiguous()
}

pub(super) fn snake(
    x: &Tensor,
    up: &Tensor,
    down: &Tensor,
    alpha: &Tensor,
    inverse_beta: &Tensor,
) -> Result<Tensor> {
    let (b, c, n) = x.dims3()?;
    let rows = b * c;
    if rows == 0 || rows > 65535 || n == 0 || x.elem_count() > i32::MAX as usize / 2 - 256 {
        candle_core::bail!("invalid BigVGAN activation shape {:?}", x.dims())
    }
    // SAFETY: one grid row per channel, including batches. The kernel clamps
    // both FIR boundaries and masks the final partial 128-sample block.
    unsafe {
        launch(
            "snake_f32",
            [
                (x, &[b, c, n]),
                (up, &[1, 1, 12]),
                (down, &[1, 1, 12]),
                (alpha, &[1, c, 1]),
                (inverse_beta, &[1, c, 1]),
            ],
            (b, c, n),
            (n.div_ceil(128) as u32, rows as u32, 1),
            128,
            &[n as i32, c as i32],
        )
    }
}

/// # Safety
/// Match the signature in flow_cuda.cu, including pointer order and any
/// trailing i32 parameters. The grid must write exactly the output shape.
unsafe fn launch<const N: usize>(
    name: &str,
    inputs: [(&Tensor, &[usize]); N],
    output: impl Into<Shape>,
    grid_dim: (u32, u32, u32),
    threads: u32,
    params: &[i32],
) -> Result<Tensor> {
    let dev = inputs[0].0.device().as_cuda_device()?;
    let storage = inputs.map(|(x, _)| x.storage_and_layout());
    let mut views = Vec::with_capacity(N);
    for ((s, layout), (_, shape)) in storage.iter().zip(inputs) {
        let (Storage::Cuda(c), Some((start, end))) = (&**s, layout.contiguous_offsets()) else {
            candle_core::bail!("expected contiguous CUDA input for {name}")
        };
        if c.device.id() != dev.id() || layout.dims() != shape || start % 4 != 0 {
            candle_core::bail!("expected aligned {shape:?} input for {name} on the same GPU")
        }
        views.push(c.as_cuda_slice::<f32>()?.slice(start..end));
    }
    let f = dev.get_or_load_custom_func(
        name,
        "gpt_sovits_flow",
        include_str!(concat!(env!("OUT_DIR"), "/flow_cuda.ptx")),
    )?;
    let cfg = LaunchConfig {
        grid_dim,
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    let output = output.into();
    // SAFETY: the caller guarantees full initialization on this stream.
    let mut dst = unsafe { dev.alloc::<f32>(output.elem_count())? };
    let mut launch = f.builder();
    launch.arg(&mut dst);
    for input in &views {
        launch.arg(input);
    }
    for arg in params {
        launch.arg(arg);
    }
    // SAFETY: all arguments are contiguous, aligned F32 slices on this
    // device with the caller-specified shapes, followed by the scalar parameters.
    unsafe { launch.launch(cfg) }.w()?;
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(dst, dev.clone())),
        output,
        BackpropOp::none(),
        false,
    ))
}

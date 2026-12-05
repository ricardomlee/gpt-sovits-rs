//! Persistent CUDA tensors and stream-ordered updates for one decode capacity.

use super::GPTModel;
use crate::utils::{KvCacheManager, StaticKvManager};
use crate::{Error, Result};
use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::{
    CudaGraph, CudaStream, DevicePtr, DriverError, result, sys,
};
use candle_core::{DType, Storage, Tensor};
use std::sync::Arc;

const FLOAT_BYTES: usize = size_of::<f32>();

pub(in crate::models::gpt) struct AudioTables {
    pub(in crate::models::gpt) embedding: Vec<f32>,
    pub(in crate::models::gpt) position: Vec<f32>,
}

#[derive(Default)]
pub(in crate::models::gpt) struct GraphCache {
    pub(super) workspace: Option<DecodeWorkspace>,
    pub(super) disabled: bool,
}

pub(super) fn bucket_capacity(requested: usize, limit: usize) -> Option<usize> {
    [512, 1024, limit]
        .into_iter()
        .map(|capacity| capacity.min(limit))
        .find(|&capacity| capacity >= requested)
}

pub(super) struct DecodeWorkspace {
    // The graph must be destroyed before the tensors it references.
    captured: Option<CapturedDecode>,
    pub(super) kv: StaticKvManager,
    stream: Arc<CudaStream>,
}

struct CapturedDecode {
    graph: CudaGraph,
    buffers: DecodeBuffers,
}

// cuGraph objects accept cross-thread calls with external serialization.
// GPTModel's mutex covers all accesses and launches, and the workspace binds
// the stream's CUDA context before destroying the graph.
unsafe impl Send for CapturedDecode {}

struct DecodeBuffers {
    input: Tensor,
    mask: Tensor,
    logits: Tensor,
    input_ptr: u64,
    mask_ptr: u64,
    position_ptr: u64,
    logits_ptr: u64,
    input_staging: Vec<f32>,
    position_staging: Vec<i64>,
}

impl DecodeWorkspace {
    pub(super) fn new(
        stream: Arc<CudaStream>,
        dynamic: KvCacheManager,
        capacity: usize,
    ) -> Result<Self> {
        pool_release_threshold(&stream, false)?;
        Ok(Self {
            captured: None,
            kv: StaticKvManager::from_dynamic(dynamic, capacity)?,
            stream,
        })
    }

    pub(super) fn has_graph(&self) -> bool {
        self.captured.is_some()
    }

    pub(super) fn reset_kv(&mut self, dynamic: KvCacheManager) -> Result<()> {
        if dynamic.num_layers() != self.kv.num_layers() {
            return Err(Error::InferenceError(
                "CUDA Graph KV layer count changed".into(),
            ));
        }
        for (layer, source) in self.kv.layers.iter_mut().zip(dynamic.into_caches()) {
            let (Some(k), Some(v)) = source.into_tensors() else {
                return Err(Error::InferenceError(
                    "CUDA Graph prefill did not produce KV tensors".into(),
                ));
            };
            // The dynamic cache counts update calls, so one prefill update can
            // represent many tokens. Only the tensor's sequence axis is authoritative.
            let length = k.dim(2)?;
            copy_prefix(&self.stream, layer.k(), &k)?;
            copy_prefix(&self.stream, layer.v(), &v)?;
            layer.len = length;
        }
        Ok(())
    }

    pub(super) fn capture(&mut self, model: &GPTModel) -> Result<()> {
        let (first, rest) = self.kv.layers.split_first_mut().ok_or_else(|| {
            Error::InferenceError("CUDA Graph requires at least one transformer layer".into())
        })?;
        for layer in rest {
            layer.pos_idx = first.pos_idx.clone();
        }
        let buffers = DecodeBuffers::new(model, &first.pos_idx, self.kv.max_len, &self.stream)?;
        self.stream
            .synchronize()
            .map_err(|error| driver_error("sync before capture", error))?;
        pool_release_threshold(&self.stream, true)?;

        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
            .map_err(|error| driver_error("begin capture", error))?;
        // Always end the capture, including when a Candle operation fails.
        let recorded = self.record_step(model, &buffers);
        let graph = self.stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        recorded?;
        let graph = graph
            .map_err(|error| driver_error("end capture", error))?
            .ok_or_else(|| {
                Error::InferenceError("CUDA Graph capture recorded no operations".into())
            })?;
        self.captured = Some(CapturedDecode { graph, buffers });
        Ok(())
    }

    fn record_step(&self, model: &GPTModel, buffers: &DecodeBuffers) -> Result<()> {
        let logits = model
            .transformer
            .forward_from_embedding_graphable(&buffers.input, &self.kv, &buffers.mask)?
            .squeeze(0)?
            .matmul(&model.ar_predict_layer_t)?
            .squeeze(0)?;
        let source = device_pointer(&logits, &self.stream)?;
        // SAFETY: Both buffers hold contiguous logits on the capture stream. The
        // temporary's allocation and free are recorded around this copy.
        unsafe {
            result::memcpy_dtod_async(
                buffers.logits_ptr,
                source,
                logits.elem_count() * FLOAT_BYTES,
                self.stream.cu_stream(),
            )
        }
        .map_err(|error| driver_error("record logits copy", error))?;
        Ok(())
    }

    pub(super) fn reset_mask(&self) -> Result<()> {
        let buffers = &self.captured.as_ref().expect("captured workspace").buffers;
        let capacity = self.kv.max_len;
        let heads = buffers.mask.dim(1)?;
        let prefix = self.kv.len();
        memset_rows(&self.stream, buffers.mask_ptr, capacity, heads, prefix, 0)?;
        memset_rows(
            &self.stream,
            buffers.mask_ptr + (prefix * FLOAT_BYTES) as u64,
            capacity,
            heads,
            capacity - prefix,
            (-1e9f32).to_bits(),
        )
    }

    pub(super) fn replay(
        &mut self,
        audio: &AudioTables,
        token: usize,
        audio_pos: usize,
    ) -> Result<&Tensor> {
        let captured = self.captured.as_mut().expect("captured workspace");
        let position = self.kv.len();
        if position >= self.kv.max_len {
            return Err(Error::InferenceError("CUDA Graph KV cache is full".into()));
        }
        captured
            .buffers
            .stage_input(audio, token, audio_pos, position)?;
        let launched = captured.buffers.upload(&self.stream).and_then(|()| {
            memset_rows(
                &self.stream,
                captured.buffers.mask_ptr + (position * FLOAT_BYTES) as u64,
                self.kv.max_len,
                captured.buffers.mask.dim(1)?,
                1,
                0,
            )?;
            captured
                .graph
                .launch()
                .map_err(|error| driver_error("launch", error))
        });
        // Keep host staging buffers alive and unchanged until the queued work completes.
        let synchronized = self.stream.synchronize();
        launched?;
        synchronized.map_err(|error| driver_error("sync after replay", error))?;
        self.kv.step();
        Ok(&captured.buffers.logits)
    }
}

impl Drop for DecodeWorkspace {
    fn drop(&mut self) {
        if self.captured.is_some() {
            let _ = self.stream.synchronize();
        }
    }
}

impl DecodeBuffers {
    fn new(
        model: &GPTModel,
        position: &Tensor,
        capacity: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        let hidden = model.transformer.config.hidden_size;
        let heads = model.transformer.config.num_attention_heads;
        let input = Tensor::zeros((1, 1, hidden), DType::F32, &model.device)?;
        let mask = Tensor::zeros((1, heads, 1, capacity), DType::F32, &model.device)?;
        let logits = Tensor::zeros(model.ar_predict_layer.dim(0)?, DType::F32, &model.device)?;
        Ok(Self {
            input_ptr: device_pointer(&input, stream)?,
            mask_ptr: device_pointer(&mask, stream)?,
            position_ptr: device_pointer(position, stream)?,
            logits_ptr: device_pointer(&logits, stream)?,
            input,
            mask,
            logits,
            input_staging: vec![0.0; hidden],
            position_staging: vec![0; position.elem_count()],
        })
    }

    fn stage_input(
        &mut self,
        audio: &AudioTables,
        token: usize,
        audio_pos: usize,
        position: usize,
    ) -> Result<()> {
        let hidden = self.input_staging.len();
        let lookup = |index: usize| {
            let start = index * hidden;
            start..start + hidden
        };
        let embedding = audio.embedding.get(lookup(token));
        let positional = audio.position.get(lookup(audio_pos));
        let (Some(embedding), Some(positional)) = (embedding, positional) else {
            return Err(Error::InferenceError(
                "CUDA Graph audio index is outside the loaded tables".into(),
            ));
        };
        for ((output, left), right) in self.input_staging.iter_mut().zip(embedding).zip(positional)
        {
            *output = left + right;
        }
        self.position_staging.fill(position as i64);
        Ok(())
    }

    fn upload(&self, stream: &CudaStream) -> Result<()> {
        // SAFETY: The owning workspace keeps the device buffers and host slices
        // alive through synchronization of the stream that runs these copies.
        unsafe {
            result::memcpy_htod_async(self.input_ptr, &self.input_staging, stream.cu_stream())
                .map_err(|error| driver_error("upload audio token", error))?;
            result::memcpy_htod_async(
                self.position_ptr,
                &self.position_staging,
                stream.cu_stream(),
            )
            .map_err(|error| driver_error("upload KV position", error))?;
        }
        Ok(())
    }
}

fn driver_error(operation: &str, error: DriverError) -> Error {
    Error::InferenceError(format!("CUDA Graph {operation}: {error}"))
}

fn device_pointer(tensor: &Tensor, stream: &CudaStream) -> Result<u64> {
    let (storage, layout) = tensor.storage_and_layout();
    let pointer = match &*storage {
        Storage::Cuda(storage) => match &storage.slice {
            CudaStorageSlice::F32(slice) => slice.device_ptr(stream).0,
            CudaStorageSlice::I64(slice) => slice.device_ptr(stream).0,
            _ => {
                return Err(Error::InferenceError(
                    "CUDA Graph buffer must be F32 or I64".into(),
                ));
            }
        },
        _ => {
            return Err(Error::InferenceError(
                "CUDA Graph buffer is not on CUDA".into(),
            ));
        }
    };
    Ok(pointer + (layout.start_offset() * tensor.dtype().size_in_bytes()) as u64)
}

fn pool_release_threshold(stream: &CudaStream, trim: bool) -> Result<()> {
    stream
        .context()
        .bind_to_thread()
        .map_err(|error| driver_error("bind context", error))?;
    // SAFETY: The device and pool belong to this stream's bound context.
    unsafe {
        let pool = result::device::get_default_mem_pool(stream.context().cu_device())
            .map_err(|error| driver_error("get default memory pool", error))?;
        if trim {
            result::mem_pool::trim_to(pool, 0)
                .map_err(|error| driver_error("trim memory pool", error))?;
        }
        let mut threshold = u64::MAX;
        result::mem_pool::set_attribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            (&mut threshold as *mut u64).cast(),
        )
        .map_err(|error| driver_error("set memory pool release threshold", error))?;
    }
    Ok(())
}

fn memset_rows(
    stream: &CudaStream,
    pointer: u64,
    pitch: usize,
    rows: usize,
    columns: usize,
    value: u32,
) -> Result<()> {
    if columns == 0 {
        return Ok(());
    }
    // SAFETY: Callers compute the row pitch and span from their contiguous F32 buffers.
    unsafe {
        sys::cuMemsetD2D32Async(
            pointer,
            pitch * FLOAT_BYTES,
            value,
            columns,
            rows,
            stream.cu_stream(),
        )
        .result()
    }
    .map_err(|error| driver_error("reset buffer rows", error))?;
    Ok(())
}

fn copy_prefix(stream: &CudaStream, destination: &Tensor, source: &Tensor) -> Result<()> {
    let (batch, heads, length, width) = source.dims4()?;
    let (dst_batch, dst_heads, capacity, dst_width) = destination.dims4()?;
    if batch != 1
        || dst_batch != 1
        || heads != dst_heads
        || width != dst_width
        || length > capacity
        || source.stride()[3] != 1
        || !destination.is_contiguous()
        || source.dtype() != DType::F32
        || destination.dtype() != DType::F32
    {
        return Err(Error::InferenceError(
            "CUDA Graph prefill KV layout changed".into(),
        ));
    }
    let dst = device_pointer(destination, stream)?;
    let src = device_pointer(source, stream)?;
    let row = width * FLOAT_BYTES;
    // Prefill's token-major layout is a transposed view. Copy each attention
    // head's token rows directly to the head-major static cache.
    let mut copy = sys::CUDA_MEMCPY2D {
        srcXInBytes: 0,
        srcY: 0,
        srcMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
        srcHost: std::ptr::null(),
        srcDevice: src,
        srcArray: std::ptr::null_mut(),
        srcPitch: source.stride()[2] * FLOAT_BYTES,
        dstXInBytes: 0,
        dstY: 0,
        dstMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
        dstHost: std::ptr::null_mut(),
        dstDevice: dst,
        dstArray: std::ptr::null_mut(),
        dstPitch: row,
        WidthInBytes: row,
        Height: length,
    };
    for head in 0..heads {
        copy.srcDevice = src + (head * source.stride()[1] * FLOAT_BYTES) as u64;
        copy.dstDevice = dst + (head * capacity * row) as u64;
        // SAFETY: Every row is within the validated source view and destination head.
        // Both tensors use this stream, including the source's ordered deallocation.
        unsafe { sys::cuMemcpy2DAsync_v2(&copy, stream.cu_stream()).result() }
            .map_err(|error| driver_error("copy prefill KV", error))?;
    }
    // Zero padding so a stale NaN in a masked value cannot affect the next request.
    memset_rows(
        stream,
        dst + (length * row) as u64,
        capacity * width,
        heads,
        (capacity - length) * width,
        0,
    )
}

#[cfg(test)]
mod tests {
    use super::bucket_capacity;

    #[test]
    fn capacities_round_up_to_a_bounded_bucket() {
        for (requested, limit, expected) in [
            (1, 2048, Some(512)),
            (512, 2048, Some(512)),
            (513, 2048, Some(1024)),
            (1024, 2048, Some(1024)),
            (1025, 2048, Some(2048)),
            (2048, 2048, Some(2048)),
            (2049, 2048, None),
            (450, 450, Some(450)),
        ] {
            assert_eq!(bucket_capacity(requested, limit), expected);
        }
    }

    #[test]
    fn cuda_reset_copies_the_entire_prefill_and_clears_old_tokens() -> crate::Result<()> {
        if std::env::var("GPT_SOVITS_RUN_CUDA_TESTS").as_deref() != Ok("1") {
            return Ok(());
        }
        use super::{DecodeWorkspace, KvCacheManager, Tensor};
        use candle_core::Device;

        let device = Device::new_cuda_with_stream(0)?;
        let Device::Cuda(cuda) = &device else {
            unreachable!()
        };
        unsafe { cuda.disable_event_tracking() };
        let prefill = |length: usize, offset: f32| -> crate::Result<_> {
            let values: Vec<f32> = (0..length * 2 * 32).map(|i| offset + i as f32).collect();
            let k = Tensor::from_vec(values, (1, length, 2, 32), &device)?.transpose(1, 2)?;
            let v = k.affine(2.0, 1.0)?;
            let mut dynamic = KvCacheManager::new(1);
            dynamic.get_or_create(0).update(k.clone(), v.clone())?;
            Ok((dynamic, k, v))
        };
        let (initial, _, _) = prefill(5, 10.0)?;
        let mut workspace = DecodeWorkspace::new(cuda.cuda_stream(), initial, 8)?;
        let (next, k, v) = prefill(3, 250.0)?;
        workspace.reset_kv(next)?;
        assert_eq!(workspace.kv.len(), 3);
        let layer = &workspace.kv.layers[0];
        for (buffer, expected) in [(layer.k(), k), (layer.v(), v)] {
            assert_eq!(
                buffer.narrow(2, 0, 3)?.flatten_all()?.to_vec1::<f32>()?,
                expected.flatten_all()?.to_vec1::<f32>()?
            );
            assert!(
                buffer
                    .narrow(2, 3, 5)?
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .iter()
                    .all(|x| *x == 0.0)
            );
        }
        Ok(())
    }
}

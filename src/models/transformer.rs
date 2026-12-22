//! Transformer Module for GPT Model
//!
//! Implementation of transformer encoder-decoder architecture

use crate::Result;
use crate::utils::{
    Embedding, KvCacheManager, LayerNorm, Linear, StateDict, StaticKvLayer, StaticKvManager,
};
use candle_core::{CpuStorage, D, DType, Device, Layout, Shape, Tensor};

/// Fused single-token CPU F32 scaled dot-product attention (`Q @ K^T * scale -> softmax -> P @ V`).
/// Eliminates 32 per-layer Rayon GEMM barriers and intermediate `[1, H, 1, S]` score/prob allocations.
struct FusedCpuDecodeAttention {
    scale: f32,
}

impl candle_core::CustomOp3 for FusedCpuDecodeAttention {
    fn name(&self) -> &'static str {
        "fused-cpu-decode-attention"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        use candle_core::backend::BackendStorage;

        let (CpuStorage::F32(q_all), CpuStorage::F32(k_all), CpuStorage::F32(v_all)) = (s1, s2, s3)
        else {
            return Err(candle_core::Error::UnsupportedDTypeForOp(
                s1.dtype(),
                self.name(),
            ));
        };

        let (_, n_heads, q_len, head_dim) = l1.shape().dims4()?;
        let (_, k_heads, kv_len, k_dim) = l2.shape().dims4()?;
        let (_, v_heads, v_len, v_dim) = l3.shape().dims4()?;
        if q_len != 1
            || n_heads != k_heads
            || n_heads != v_heads
            || kv_len != v_len
            || head_dim != k_dim
            || head_dim != v_dim
        {
            candle_core::bail!(
                "fused-cpu-decode-attention shape mismatch: q={:?}, k={:?}, v={:?}",
                l1.dims(),
                l2.dims(),
                l3.dims()
            );
        }

        let qs = l1.stride();
        let ks = l2.stride();
        let vs = l3.stride();
        let qo = l1.start_offset();
        let ko = l2.start_offset();
        let vo = l3.start_offset();

        let mut out = vec![0.0f32; n_heads * head_dim];
        if kv_len == 0 || head_dim == 0 {
            return Ok((
                CpuStorage::F32(out),
                Shape::from((1usize, 1usize, n_heads * head_dim)),
            ));
        }

        let fast_inner = qs[3] == 1 && ks[3] == 1 && vs[3] == 1;
        let mut scores = vec![0.0f32; kv_len];

        for h in 0..n_heads {
            let mut max_score = f32::NEG_INFINITY;
            if fast_inner {
                let q_row = &q_all[qo + h * qs[1]..qo + h * qs[1] + head_dim];
                let k_head = ko + h * ks[1];
                let k_step = ks[2];
                for (t, score_slot) in scores.iter_mut().enumerate() {
                    let k_row = &k_all[k_head + t * k_step..k_head + t * k_step + head_dim];
                    let mut acc = 0.0f32;
                    for (&qv, &kv) in q_row.iter().zip(k_row) {
                        acc += qv * kv;
                    }
                    let s = acc * self.scale;
                    *score_slot = s;
                    if s > max_score {
                        max_score = s;
                    }
                }

                let mut sum_exp = 0.0f32;
                for s in &mut scores {
                    let e = (*s - max_score).exp();
                    *s = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0f32 / sum_exp;

                let out_h = &mut out[h * head_dim..(h + 1) * head_dim];
                let v_head = vo + h * vs[1];
                let v_step = vs[2];
                for (t, &e) in scores.iter().enumerate() {
                    let p = e * inv_sum;
                    let v_row = &v_all[v_head + t * v_step..v_head + t * v_step + head_dim];
                    for (dst, &vv) in out_h.iter_mut().zip(v_row) {
                        *dst += p * vv;
                    }
                }
            } else {
                for (t, score_slot) in scores.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    for d in 0..head_dim {
                        acc += q_all[qo + h * qs[1] + d * qs[3]]
                            * k_all[ko + h * ks[1] + t * ks[2] + d * ks[3]];
                    }
                    let s = acc * self.scale;
                    *score_slot = s;
                    if s > max_score {
                        max_score = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in &mut scores {
                    let e = (*s - max_score).exp();
                    *s = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0f32 / sum_exp;
                let out_h = &mut out[h * head_dim..(h + 1) * head_dim];
                for (t, &e) in scores.iter().enumerate() {
                    let p = e * inv_sum;
                    for (d, dst) in out_h.iter_mut().enumerate() {
                        *dst += p * v_all[vo + h * vs[1] + t * vs[2] + d * vs[3]];
                    }
                }
            }
        }

        Ok((
            CpuStorage::F32(out),
            Shape::from((1usize, 1usize, n_heads * head_dim)),
        ))
    }
}

/// Convert a `0.0` (attend) / `1.0` (masked) attention mask into a broadcastable additive
/// bias (`0.0` / `-1e9`) once so all transformer layers share a single `[B|1, 1, Q, K]` tensor.
fn prepare_additive_mask(mask: &Tensor, dtype: DType) -> Result<Tensor> {
    let bias = mask
        .to_dtype(DType::F32)?
        .affine(-1e9f32 as f64, 0.0)?
        .to_dtype(dtype)?;
    match bias.rank() {
        2 => Ok(bias.unsqueeze(0)?.unsqueeze(0)?),
        3 => Ok(bias.unsqueeze(1)?),
        _ => Ok(bias),
    }
}

/// Multi-head attention mechanism
#[derive(Debug, Clone)]
pub struct MultiHeadAttention {
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wo: Linear,
    /// Fused QKV projection weight [3*hidden, hidden] + bias [3*hidden].
    /// When set, replaces 3 separate wq/wk/wv matmuls with a single matmul.
    w_qkv: Option<Linear>,
    pub n_heads: usize,
    pub head_dim: usize,
    pub scale: f64,
}

impl MultiHeadAttention {
    pub fn new(q: Linear, k: Linear, v: Linear, o: Linear, n_heads: usize) -> Self {
        let out_features = q.out_features();
        let head_dim = out_features / n_heads;
        let scale = 1.0 / (head_dim as f64).sqrt();
        Self {
            wq: q,
            wk: k,
            wv: v,
            wo: o,
            w_qkv: None,
            n_heads,
            head_dim,
            scale,
        }
    }

    /// Constructor that keeps the fused QKV weight for a single matmul at inference time.
    /// `w_qkv` weight is `[3*hidden, hidden]`, bias is `[3*hidden]`.
    pub fn new_fused(
        q: Linear,
        k: Linear,
        v: Linear,
        o: Linear,
        n_heads: usize,
        w_qkv: Linear,
    ) -> Self {
        let out_features = q.out_features();
        let head_dim = out_features / n_heads;
        let scale = 1.0 / (head_dim as f64).sqrt();
        Self {
            wq: q,
            wk: k,
            wv: v,
            wo: o,
            w_qkv: Some(w_qkv),
            n_heads,
            head_dim,
            scale,
        }
    }

    /// Compute Q, K, V — uses fused matmul when available, else 3 separate projections.
    fn project_qkv(&self, x: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let hidden = self.n_heads * self.head_dim;
        if let Some(w) = &self.w_qkv {
            let qkv = w.forward(x)?; // [batch, seq, 3*hidden]
            let q = qkv.narrow(D::Minus1, 0, hidden)?.contiguous()?;
            let k = qkv.narrow(D::Minus1, hidden, hidden)?.contiguous()?;
            let v = qkv.narrow(D::Minus1, hidden * 2, hidden)?.contiguous()?;
            Ok((q, k, v))
        } else {
            Ok((
                self.wq.forward(x)?,
                self.wk.forward(x)?,
                self.wv.forward(x)?,
            ))
        }
    }

    /// Compute Q, K, V directly as `[batch, n_heads, seq_len, head_dim]` views without
    /// materializing intermediate `[batch, seq_len, hidden]` slices first.
    fn project_qkv_heads(&self, x: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let (batch, seq_len, _) = x.dims3()?;
        if let Some(w) = &self.w_qkv {
            let qkv = w
                .forward(x)?
                .reshape((batch, seq_len, 3, self.n_heads, self.head_dim))?;
            let q = qkv.get_on_dim(2, 0)?.transpose(1, 2)?;
            let k = qkv.get_on_dim(2, 1)?.transpose(1, 2)?;
            let v = qkv.get_on_dim(2, 2)?.transpose(1, 2)?;
            Ok((q, k, v))
        } else {
            Ok((
                self.split_heads(&self.wq.forward(x)?, batch, seq_len)?,
                self.split_heads(&self.wk.forward(x)?, batch, seq_len)?,
                self.split_heads(&self.wv.forward(x)?, batch, seq_len)?,
            ))
        }
    }

    /// Split tensor into multiple heads
    fn split_heads(&self, x: &Tensor, batch_size: usize, seq_len: usize) -> Result<Tensor> {
        // x: [batch, seq_len, hidden_size] -> [batch, n_heads, seq_len, head_dim]
        x.reshape((batch_size, seq_len, self.n_heads, self.head_dim))?
            .transpose(1, 2)
            .map_err(|e| e.into())
    }

    #[inline]
    fn merge_heads(
        &self,
        attn_output: Tensor,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<Tensor> {
        let hidden = self.n_heads * self.head_dim;
        if seq_len == 1 {
            // [batch, n_heads, 1, head_dim] is already contiguous in identical element order.
            attn_output
                .reshape((batch_size, 1, hidden))
                .map_err(Into::into)
        } else {
            attn_output
                .transpose(1, 2)?
                .contiguous()?
                .reshape((batch_size, seq_len, hidden))
                .map_err(Into::into)
        }
    }

    pub fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let mask_bias = mask
            .map(|m| prepare_additive_mask(m, x.dtype()))
            .transpose()?;
        self.forward_with_bias(x, mask_bias.as_ref())
    }

    pub(crate) fn forward_with_bias(
        &self,
        x: &Tensor,
        mask_bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (batch_size, seq_len, _) = x.dims3()?;
        let (q, k, v) = self.project_qkv_heads(x)?;

        let q = q.contiguous()?;
        let k = k.contiguous()?;
        let v = v.contiguous()?;

        // Scaled dot-product attention: attn = softmax(Q @ K^T / sqrt(d_k))
        let k_t = k.transpose(D::Minus2, D::Minus1)?;
        let attn_weights = q.matmul(&k_t)?.affine(self.scale, 0.0)?;

        let attn_weights = match mask_bias {
            Some(bias) => attn_weights.broadcast_add(bias)?,
            None => attn_weights,
        };

        // Softmax over last dimension
        let attn_probs = candle_nn::ops::softmax_last_dim(&attn_weights)?;

        // Apply attention to values: [batch, n_heads, seq_len, head_dim]
        let attn_output = attn_probs.matmul(&v)?;
        let attn_output = self.merge_heads(attn_output, batch_size, seq_len)?;

        // Output projection
        self.wo.forward(&attn_output)
    }

    /// Forward with KV cache for inference
    ///
    /// # Arguments
    /// * `x` - Input tensor [batch, seq_len, hidden_size]
    /// * `mask` - Optional attention mask
    /// * `cache` - Optional KV cache for this layer
    /// * `use_cache` - Whether to update cache (for inference) or just read (for prefill)
    ///
    /// # Returns
    /// Output tensor and optionally updated KV cache
    pub fn forward_kv(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        cache: Option<&mut crate::utils::KvCache>,
        use_cache: bool,
    ) -> Result<Tensor> {
        let mask_bias = mask
            .map(|m| prepare_additive_mask(m, x.dtype()))
            .transpose()?;
        self.forward_kv_with_bias(x, mask_bias.as_ref(), cache, use_cache)
    }

    pub(crate) fn forward_kv_with_bias(
        &self,
        x: &Tensor,
        mask_bias: Option<&Tensor>,
        cache: Option<&mut crate::utils::KvCache>,
        use_cache: bool,
    ) -> Result<Tensor> {
        let (batch_size, seq_len, _) = x.dims3()?;
        let (q, k, v) = self.project_qkv_heads(x)?;

        // Update KV cache if enabled
        let (k, v) = if use_cache {
            if let Some(cache) = cache {
                cache.update(k, v)?
            } else {
                (k.contiguous()?, v.contiguous()?)
            }
        } else {
            (k.contiguous()?, v.contiguous()?)
        };

        if batch_size == 1
            && seq_len == 1
            && mask_bias.is_none()
            && q.device().is_cpu()
            && q.dtype() == DType::F32
        {
            let attn_output = q.apply_op3_no_bwd(
                &k,
                &v,
                &FusedCpuDecodeAttention {
                    scale: self.scale as f32,
                },
            )?;
            return self.wo.forward(&attn_output);
        }

        // Scaled dot-product attention with cached K, V.
        // `k` and `v` are narrowed prefix views of contiguous [batch, n_heads, cap, head_dim]
        // buffers, so `k.transpose(-2, -1)` and `v` satisfy strided GEMM directly on CPU/CUDA/Metal.
        let q = q.contiguous()?;
        let k_t = k.transpose(D::Minus2, D::Minus1)?;
        let attn_weights = q.matmul(&k_t)?.affine(self.scale, 0.0)?;

        let attn_weights = if let Some(bias) = mask_bias {
            let total_seq_len = k.dims()[2];
            let bias_for_q =
                if seq_len == 1 && total_seq_len > 1 && bias.dim(D::Minus2)? == total_seq_len {
                    bias.narrow(D::Minus2, total_seq_len - 1, 1)?
                } else {
                    bias.clone()
                };
            attn_weights.broadcast_add(&bias_for_q)?
        } else {
            attn_weights
        };

        let attn_probs = candle_nn::ops::softmax_last_dim(&attn_weights)?;
        let attn_output = attn_probs.matmul(&v)?;
        let attn_output = self.merge_heads(attn_output, batch_size, seq_len)?;

        // Output projection
        self.wo.forward(&attn_output)
    }

    /// Decode one token using a pre-allocated static KV cache (no dynamic tensor::cat).
    /// - `x`: [batch=1, seq=1, hidden]
    /// - `static_cache`: mutable ref to the layer's pre-allocated K/V buffers
    ///
    /// The valid cache view is built after append, so the new token can attend to its own K.
    pub fn forward_kv_static(
        &self,
        x: &Tensor,
        static_cache: &mut StaticKvLayer,
    ) -> Result<Tensor> {
        let (batch, seq, _) = x.dims3()?;
        let (q, k, v) = self.project_qkv_heads(x)?;

        // Write K, V into the pre-allocated buffer at position `static_cache.len`.
        static_cache.append(&k, &v)?;

        let valid_len = static_cache.len();
        let k_valid = static_cache.k().narrow(2, 0, valid_len)?;
        let v_valid = static_cache.v().narrow(2, 0, valid_len)?;

        if batch == 1 && seq == 1 && q.device().is_cpu() && q.dtype() == DType::F32 {
            let attn_output = q.apply_op3_no_bwd(
                &k_valid,
                &v_valid,
                &FusedCpuDecodeAttention {
                    scale: self.scale as f32,
                },
            )?;
            return self.wo.forward(&attn_output);
        }

        // Attend only to initialized positions without copying transposed K or strided V.
        let q = q.contiguous()?;
        let k_t = k_valid.transpose(D::Minus2, D::Minus1)?;
        let attn_weights = q.matmul(&k_t)?.affine(self.scale, 0.0)?;

        let attn_probs = candle_nn::ops::softmax_last_dim(&attn_weights)?;
        let attn_output = attn_probs.matmul(&v_valid)?;
        let attn_output = self.merge_heads(attn_output, batch, seq)?;

        self.wo.forward(&attn_output)
    }

    /// Like `forward_kv_static` but uses the pre-allocated `static_cache.pos_idx` for
    /// scatter_set instead of creating a new index tensor each call.
    /// This variant is safe to run inside a CUDA graph capture region because all
    /// tensor addresses are stable (pre-allocated before capture).
    ///
    /// `attn_mask` must be pre-expanded to [1, n_heads, 1, max_len] and contiguous
    /// (NOT a broadcast expand view). A contiguous mask avoids the strides-buffer
    /// cuMemAllocAsync allocation that `expand()` would introduce inside the graph,
    /// which causes CUDA_ERROR_ILLEGAL_ADDRESS on second replay.
    pub fn forward_kv_graphable(
        &self,
        x: &Tensor,
        static_cache: &StaticKvLayer, // immutable: caller updated pos_idx externally
        attn_mask: &Tensor,           // [1, n_heads, 1, max_len] — pre-expanded, contiguous
    ) -> Result<Tensor> {
        let (batch, seq, _) = x.dims3()?;

        let (q, k, v) = self.project_qkv(x)?;
        let q = self.split_heads(&q, batch, seq)?;
        let k = self.split_heads(&k, batch, seq)?;
        let v = self.split_heads(&v, batch, seq)?;

        // Write at position pos_idx (pre-allocated, stable address)
        static_cache.append_with_fixed_idx(&k, &v)?;

        let k_full = static_cache.k();
        let v_full = static_cache.v();

        // Pass transpose view directly — candle's gemm_config detects rhs_m1==k && rhs_m2==1
        // and uses CUBLAS_OP_T, avoiding a ucopy_f32 inside the CUDA graph.
        let attn_weights = q.matmul(&k_full.transpose(D::Minus2, D::Minus1)?)?;
        let attn_weights = attn_weights.affine(self.scale, 0.0)?;

        // attn_mask is [1, n_heads, 1, max_len] — same shape as attn_weights, contiguous.
        // Both tensors contiguous → SlicePtrOrNull::Null → no strides-buffer pool alloc.
        let attn_weights = attn_weights.add(attn_mask)?;

        let attn_probs = candle_nn::ops::softmax_last_dim(&attn_weights)?;
        // v_full is [1, n_heads, max_kv_len, head_dim], pre-allocated contiguous buffer.
        let attn_output = attn_probs.matmul(v_full)?;

        // attn_output is [1, n_heads, 1, head_dim], already contiguous — reshape directly
        // without transpose+contiguous (data order is identical: n_heads * head_dim consecutive).
        let attn_output = attn_output.reshape((batch, seq, self.n_heads * self.head_dim))?;

        self.wo.forward(&attn_output)
    }
}

/// Feed-forward network with SwiGLU activation
#[derive(Debug, Clone)]
pub struct FeedForward {
    linear1: Linear, // up projection [hidden, intermediate]
    linear2: Linear, // down projection [intermediate, hidden]
}

impl FeedForward {
    pub fn new(linear1: Linear, linear2: Linear) -> Self {
        Self { linear1, linear2 }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // ReLU FFN: linear2(relu(linear1(x))) - matching Python
        let hidden = self.linear1.forward(x)?;
        let activated = hidden.relu()?;
        self.linear2.forward(&activated)
    }

    pub fn linear1_forward(&self, x: &Tensor) -> Result<Tensor> {
        self.linear1.forward(x)
    }

    pub fn linear2_forward(&self, x: &Tensor) -> Result<Tensor> {
        self.linear2.forward(x)
    }
}

/// Transformer block
#[derive(Debug, Clone)]
pub struct TransformerBlock {
    pub attention: MultiHeadAttention,
    pub feed_forward: FeedForward,
    pub attn_norm: LayerNorm,
    pub ffn_norm: LayerNorm,
}

impl TransformerBlock {
    pub fn new(
        attn: MultiHeadAttention,
        ff: FeedForward,
        attn_norm: LayerNorm,
        ffn_norm: LayerNorm,
    ) -> Self {
        Self {
            attention: attn,
            feed_forward: ff,
            attn_norm,
            ffn_norm,
        }
    }

    pub fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        // Post-LN: x = norm1(x + attn(x)), x = norm2(x + ff(x)) — matches Python T2SBlock
        let attn_output = self.attention.forward(x, mask)?;
        let x = self.attn_norm.forward(&x.add(&attn_output)?)?;
        let ff_output = self.feed_forward.forward(&x)?;
        self.ffn_norm.forward(&x.add(&ff_output)?)
    }

    pub(crate) fn forward_with_bias(
        &self,
        x: &Tensor,
        mask_bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        let attn_output = self.attention.forward_with_bias(x, mask_bias)?;
        let x = self.attn_norm.forward(&x.add(&attn_output)?)?;
        let ff_output = self.feed_forward.forward(&x)?;
        self.ffn_norm.forward(&x.add(&ff_output)?)
    }

    /// Forward with KV cache for inference
    pub fn forward_kv(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        cache: Option<&mut crate::utils::KvCache>,
        use_cache: bool,
    ) -> Result<Tensor> {
        // Post-LN: x = norm1(x + attn(x)), x = norm2(x + ff(x))
        let attn_output = self.attention.forward_kv(x, mask, cache, use_cache)?;
        let x = self.attn_norm.forward(&x.add(&attn_output)?)?;
        let ff_output = self.feed_forward.forward(&x)?;
        self.ffn_norm.forward(&x.add(&ff_output)?)
    }

    pub(crate) fn forward_kv_with_bias(
        &self,
        x: &Tensor,
        mask_bias: Option<&Tensor>,
        cache: Option<&mut crate::utils::KvCache>,
        use_cache: bool,
    ) -> Result<Tensor> {
        let attn_output = self
            .attention
            .forward_kv_with_bias(x, mask_bias, cache, use_cache)?;
        let x = self.attn_norm.forward(&x.add(&attn_output)?)?;
        let ff_output = self.feed_forward.forward(&x)?;
        self.ffn_norm.forward(&x.add(&ff_output)?)
    }

    /// Forward with a pre-allocated static KV cache (fixed-shape decode).
    pub fn forward_kv_static(
        &self,
        x: &Tensor,
        static_cache: &mut StaticKvLayer,
    ) -> Result<Tensor> {
        let attn_output = self.attention.forward_kv_static(x, static_cache)?;
        let x = self.attn_norm.forward(&x.add(&attn_output)?)?;
        let ff_output = self.feed_forward.forward(&x)?;
        self.ffn_norm.forward(&x.add(&ff_output)?)
    }

    /// CUDA-graph-safe variant: uses pre-allocated pos_idx (caller updates externally).
    pub fn forward_kv_graphable(
        &self,
        x: &Tensor,
        static_cache: &StaticKvLayer,
        attn_mask: &Tensor,
    ) -> Result<Tensor> {
        let attn_output = self
            .attention
            .forward_kv_graphable(x, static_cache, attn_mask)?;
        let x = self.attn_norm.forward(&x.add(&attn_output)?)?;
        let ff_output = self.feed_forward.forward(&x)?;
        self.ffn_norm.forward(&x.add(&ff_output)?)
    }

    /// Forward with debug intermediates: returns (attn_out, norm1_out, linear1_out, relu_out, final_out)
    pub fn forward_debug(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
        // Post-LN: attn on raw x, norm1 after residual
        let attn_output = self.attention.forward(x, mask)?;
        let norm1_out = self.attn_norm.forward(&x.add(&attn_output)?)?;
        let linear1_out = self.feed_forward.linear1_forward(&norm1_out)?;
        let relu_out = linear1_out.relu()?;
        let ffn_out = self.feed_forward.linear2_forward(&relu_out)?;
        let final_out = self.ffn_norm.forward(&norm1_out.add(&ffn_out)?)?;
        Ok((attn_output, norm1_out, linear1_out, relu_out, final_out))
    }

    /// Forward debug with Q,K,V projections and attention output exposed
    pub fn forward_debug_qkv(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        // Post-LN: QKV on raw x
        let q_raw = self.attention.wq.forward(x)?;
        let k_raw = self.attention.wk.forward(x)?;
        let v_raw = self.attention.wv.forward(x)?;
        let attn_output = self.attention.forward(x, mask)?;
        let x_after_attn = self.attn_norm.forward(&x.add(&attn_output)?)?;
        let ffn_out = self.feed_forward.forward(&x_after_attn)?;
        let final_out = self.ffn_norm.forward(&x_after_attn.add(&ffn_out)?)?;
        Ok((q_raw, k_raw, v_raw, final_out))
    }
}

/// Transformer model configuration
#[derive(Debug, Clone)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub max_seq_len: usize,
}

impl Default for TransformerConfig {
    fn default() -> Self {
        Self {
            vocab_size: 512,
            hidden_size: 512,
            intermediate_size: 2048,
            num_hidden_layers: 8,
            num_attention_heads: 8,
            max_seq_len: 1024,
        }
    }
}

/// Transformer model for GPT-based semantic prediction
#[derive(Debug, Clone)]
pub struct Transformer {
    pub config: TransformerConfig,
    token_embedding: Embedding,
    position_embedding: Tensor,
    layers: Vec<TransformerBlock>,
    norm: LayerNorm,
    output_projection: Linear,
    device: Device,
}

impl Transformer {
    pub fn new(config: TransformerConfig, weights: &StateDict, device: &Device) -> Result<Self> {
        // Create embeddings
        let token_embedding = weights.get_embedding("tok_emb.weight")?;

        // Create position embeddings
        let pos_emb = weights
            .get("pos_emb.weight")?
            .narrow(0, 0, config.max_seq_len)?
            .to_device(device)?
            .clone();

        // Create transformer layers
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let prefix = format!("layers.{}", i);

            // Attention projections
            let wq = weights.get_linear(&format!("{}.attention.wq", prefix))?;
            let wk = weights.get_linear(&format!("{}.attention.wk", prefix))?;
            let wv = weights.get_linear(&format!("{}.attention.wv", prefix))?;
            let wo = weights.get_linear(&format!("{}.attention.wo", prefix))?;
            let attn = MultiHeadAttention::new(wq, wk, wv, wo, config.num_attention_heads);

            // Feed-forward network (ReLU)
            let w1 = Linear::new(
                weights
                    .get(&format!("{}.ffn.w1.weight", prefix))?
                    .to_device(device)?
                    .to_dtype(DType::F32)?,
                weights
                    .get(&format!("{}.ffn.w1.bias", prefix))
                    .ok()
                    .and_then(|t| t.to_device(device).ok())
                    .and_then(|t| t.to_dtype(DType::F32).ok()),
            );
            let w2 = Linear::new(
                weights
                    .get(&format!("{}.ffn.w2.weight", prefix))?
                    .to_device(device)?
                    .to_dtype(DType::F32)?,
                weights
                    .get(&format!("{}.ffn.w2.bias", prefix))
                    .ok()
                    .and_then(|t| t.to_device(device).ok())
                    .and_then(|t| t.to_dtype(DType::F32).ok()),
            );
            let ff = FeedForward::new(w1, w2);

            // Layer norms with F32 conversion
            let attn_norm = LayerNorm::new(
                weights
                    .get(&format!("{}.attn_norm.weight", prefix))?
                    .to_device(device)?
                    .to_dtype(DType::F32)?,
                weights
                    .get(&format!("{}.attn_norm.bias", prefix))?
                    .to_device(device)?
                    .to_dtype(DType::F32)?,
            );
            let ffn_norm = LayerNorm::new(
                weights
                    .get(&format!("{}.ffn_norm.weight", prefix))?
                    .to_device(device)?
                    .to_dtype(DType::F32)?,
                weights
                    .get(&format!("{}.ffn_norm.bias", prefix))?
                    .to_device(device)?
                    .to_dtype(DType::F32)?,
            );

            let block = TransformerBlock::new(attn, ff, attn_norm, ffn_norm);
            layers.push(block);
        }

        // Create final norm with F32 conversion
        let norm = LayerNorm::new(
            weights
                .get("norm.weight")?
                .to_device(device)?
                .to_dtype(DType::F32)?,
            weights
                .get("norm.bias")?
                .to_device(device)?
                .to_dtype(DType::F32)?,
        );

        // Create output projection with F32 conversion
        let output_projection = Linear::new(
            weights
                .get("output.weight")?
                .to_device(device)?
                .to_dtype(DType::F32)?,
            weights
                .get("output.bias")
                .ok()
                .and_then(|t| t.to_device(device).ok())
                .and_then(|t| t.to_dtype(DType::F32).ok()),
        );

        Ok(Self {
            config,
            token_embedding,
            position_embedding: pos_emb,
            layers,
            norm,
            output_projection,
            device: device.clone(),
        })
    }

    /// Create causal attention mask
    pub fn create_causal_mask(seq_len: usize, device: &Device) -> Result<Tensor> {
        let mask: Vec<f32> = (0..seq_len)
            .flat_map(|i| {
                (0..seq_len)
                    .map(move |j| if i >= j { 1.0f32 } else { 0.0f32 })
                    .collect::<Vec<_>>()
            })
            .collect();
        Tensor::from_vec(mask, (seq_len, seq_len), device).map_err(|e| e.into())
    }

    /// Forward pass
    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let (_, seq_len) = input_ids.dims2()?;

        // Get embeddings
        let token_emb = self.token_embedding.forward(input_ids)?;

        // Get position embeddings
        let pos_emb = self.position_embedding.narrow(0, 0, seq_len)?;

        // Combine embeddings
        let mut x = token_emb.broadcast_add(&pos_emb)?;

        // Create causal mask bias once for all layers
        let causal_mask = Self::create_causal_mask(seq_len, &self.device)?;
        let mask_bias = prepare_additive_mask(&causal_mask, x.dtype())?;

        // Apply transformer layers
        for layer in &self.layers {
            x = layer.forward_with_bias(&x, Some(&mask_bias))?;
        }

        // Final normalization
        x = self.norm.forward(&x)?;

        // Output projection
        self.output_projection.forward(&x)
    }

    /// Generate tokens autoregressively
    ///
    /// # Arguments
    /// * `prompt` - Input prompt tensor
    /// * `max_tokens` - Maximum number of tokens to generate
    /// * `temperature` - Sampling temperature
    /// * `top_k` - Top-k filtering
    /// * `top_p` - Top-p (nucleus) filtering
    pub fn generate(
        &self,
        prompt: &Tensor,
        max_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
    ) -> Result<Vec<u32>> {
        use candle_core::D;
        use candle_nn::ops::softmax;

        let mut current = prompt.clone();
        let mut generated = Vec::new();

        for _ in 0..max_tokens {
            let seq_len = current.dims()[1];

            // Forward pass
            let logits = self.forward(&current)?;

            // Get logits for last position: [batch, seq_len, vocab] -> [vocab]
            let last_logits = logits.narrow(1, seq_len - 1, 1)?.squeeze(0)?;

            // Apply temperature
            let mut logits = last_logits.to_dtype(candle_core::DType::F32)?;
            if temperature != 1.0 && temperature > 0.0 {
                logits = logits.affine((temperature as f64).recip(), 0.0)?;
            }

            // Softmax to get probabilities
            let probs = softmax(&logits, D::Minus1)?;
            let probs_vec: Vec<f32> = probs.to_vec1()?;

            // Create (prob, index) pairs and sort descending
            let mut indexed_probs: Vec<(f32, usize)> = probs_vec
                .into_iter()
                .enumerate()
                .map(|(i, p)| (p, i))
                .collect();
            indexed_probs
                .sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

            // Apply top-k
            if top_k < indexed_probs.len() && top_k > 0 {
                indexed_probs.truncate(top_k);
            }

            // Apply top-p (nucleus) sampling
            let mut cumsum = 0.0f32;
            let mut cutoff = indexed_probs.len();
            for (i, (prob, _)) in indexed_probs.iter().enumerate() {
                cumsum += *prob;
                if cumsum >= top_p {
                    cutoff = i + 1;
                    break;
                }
            }
            indexed_probs.truncate(cutoff);

            // Renormalize
            let total: f32 = indexed_probs.iter().map(|(p, _)| p).sum();
            if total > 0.0 {
                for (prob, _) in indexed_probs.iter_mut() {
                    *prob /= total;
                }
            }

            // Sample
            let rand_val = rand::random::<f32>();
            let mut cumsum = 0.0f32;
            let next_token = indexed_probs
                .iter()
                .find(|&&(prob, _)| {
                    cumsum += prob;
                    rand_val <= cumsum
                })
                .map(|(_, idx)| *idx as u32)
                .unwrap_or(indexed_probs.first().map(|(_, i)| *i as u32).unwrap_or(0));

            // Check for EOS (last token in vocab)
            if next_token >= (self.config.vocab_size - 1) as u32 {
                break;
            }

            generated.push(next_token);

            // Append to input for next iteration
            let next_tensor =
                candle_core::Tensor::new(&[next_token as i64], &self.device)?.unsqueeze(0)?;
            current = candle_core::Tensor::cat(&[current, next_tensor], 1)?;
        }

        Ok(generated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_causal_mask() {
        let mask = Transformer::create_causal_mask(4, &Device::Cpu).unwrap();
        let mask_vec: Vec<f32> = mask.to_vec2().unwrap().iter().flatten().copied().collect();

        // First row should be [1, 0, 0, 0]
        assert_eq!(mask_vec[0], 1.0);
        assert_eq!(mask_vec[1], 0.0);
    }
}

/// Transformer for GPT-SoVITS with fused QKV and SwiGLU
#[derive(Debug, Clone)]
pub struct TransformerGPTSoVITS {
    pub config: TransformerConfig,
    token_embedding: Embedding,
    pub layers: Vec<TransformerBlock>,
    device: Device,
}

impl TransformerGPTSoVITS {
    pub fn new(
        config: TransformerConfig,
        weights: &StateDict,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        // Load text embedding with dtype conversion
        let token_embedding_weight = weights
            .get("model.ar_text_embedding.word_embeddings.weight")?
            .to_device(device)?
            .to_dtype(dtype)?;
        let token_embedding = Embedding::new(token_embedding_weight);

        // Create transformer layers with GPT-SoVITS format
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let prefix = format!("model.h.layers.{}", i);

            // Load fused QKV projection: weight [3*hidden, hidden], bias [3*hidden]
            // Keep the fused weight for a single matmul at inference time.
            let in_proj_weight = weights
                .get(&format!("{}.self_attn.in_proj_weight", prefix))?
                .to_device(device)?
                .to_dtype(dtype)?
                .contiguous()?;
            let in_proj_bias = weights
                .get(&format!("{}.self_attn.in_proj_bias", prefix))?
                .to_device(device)?
                .to_dtype(dtype)?
                .contiguous()?;
            let w_qkv = Linear::new(in_proj_weight.clone(), Some(in_proj_bias.clone()));

            // Also split for the separate wq/wk/wv fields (used by forward_debug_qkv only)
            let hidden = config.hidden_size;
            let q_weight = in_proj_weight.narrow(0, 0, hidden)?.contiguous()?;
            let k_weight = in_proj_weight.narrow(0, hidden, hidden)?.contiguous()?;
            let v_weight = in_proj_weight.narrow(0, hidden * 2, hidden)?.contiguous()?;
            let q_bias = in_proj_bias.narrow(0, 0, hidden)?.contiguous()?;
            let k_bias = in_proj_bias.narrow(0, hidden, hidden)?.contiguous()?;
            let v_bias = in_proj_bias.narrow(0, hidden * 2, hidden)?.contiguous()?;
            let wq = Linear::new(q_weight, Some(q_bias));
            let wk = Linear::new(k_weight, Some(k_bias));
            let wv = Linear::new(v_weight, Some(v_bias));

            // Load output projection with dtype conversion
            let wo_weight = weights
                .get(&format!("{}.self_attn.out_proj.weight", prefix))?
                .to_device(device)?
                .to_dtype(dtype)?;
            let wo_bias = weights
                .get(&format!("{}.self_attn.out_proj.bias", prefix))?
                .to_device(device)?
                .to_dtype(dtype)?;
            let wo = Linear::new(wo_weight, Some(wo_bias));

            let attn =
                MultiHeadAttention::new_fused(wq, wk, wv, wo, config.num_attention_heads, w_qkv);

            // Load FFN with dtype conversion
            let linear1_weight = weights
                .get(&format!("{}.linear1.weight", prefix))?
                .to_device(device)?
                .to_dtype(dtype)?;
            let linear1_bias = weights
                .get(&format!("{}.linear1.bias", prefix))?
                .to_device(device)?
                .to_dtype(dtype)?;
            let linear2_weight = weights
                .get(&format!("{}.linear2.weight", prefix))?
                .to_device(device)?
                .to_dtype(dtype)?;
            let linear2_bias = weights
                .get(&format!("{}.linear2.bias", prefix))?
                .to_device(device)?
                .to_dtype(dtype)?;

            // Simple ReLU FFN: linear2(relu(linear1(x))) - matching Python
            let w1 = Linear::new(linear1_weight, Some(linear1_bias));
            let w2 = Linear::new(linear2_weight, Some(linear2_bias));

            let ff = FeedForward::new(w1, w2);

            // Load layer norms: keep F32 for numerical stability
            let attn_norm_weight = weights
                .get(&format!("{}.norm1.weight", prefix))?
                .to_device(device)?
                .to_dtype(DType::F32)?;
            let attn_norm_bias = weights
                .get(&format!("{}.norm1.bias", prefix))?
                .to_device(device)?
                .to_dtype(DType::F32)?;
            let attn_norm = LayerNorm::new(attn_norm_weight, attn_norm_bias);

            let ffn_norm_weight = weights
                .get(&format!("{}.norm2.weight", prefix))?
                .to_device(device)?
                .to_dtype(DType::F32)?;
            let ffn_norm_bias = weights
                .get(&format!("{}.norm2.bias", prefix))?
                .to_device(device)?
                .to_dtype(DType::F32)?;
            let ffn_norm = LayerNorm::new(ffn_norm_weight, ffn_norm_bias);

            let block = TransformerBlock::new(attn, ff, attn_norm, ffn_norm);
            layers.push(block);
        }

        // GPT-SoVITS doesn't have a final layer norm

        Ok(Self {
            config,
            token_embedding,
            layers,
            device: device.clone(),
        })
    }

    /// Create causal attention mask
    pub fn create_causal_mask(seq_len: usize, device: &Device) -> Result<Tensor> {
        Transformer::create_causal_mask(seq_len, device)
    }

    /// Forward pass without position embeddings (uses RoPE internally or none)
    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let (_, seq_len) = input_ids.dims2()?;

        // Get token embeddings
        let mut x = self.token_embedding.forward(input_ids)?;

        // Create causal mask bias once for all layers
        let causal_mask = Self::create_causal_mask(seq_len, &self.device)?;
        let mask_bias = prepare_additive_mask(&causal_mask, x.dtype())?;

        // Apply transformer layers
        for layer in &self.layers {
            x = layer.forward_with_bias(&x, Some(&mask_bias))?;
        }

        Ok(x)
    }

    /// Forward pass from pre-computed embeddings
    pub fn forward_from_embedding(&self, embeddings: &Tensor) -> Result<Tensor> {
        let (_, seq_len, _) = embeddings.dims3()?;
        let causal_mask = Self::create_causal_mask(seq_len, &self.device)?;
        self.forward_all_layers_with_mask(embeddings, &causal_mask)
    }

    /// Forward from embeddings with KV cache support
    pub fn forward_from_embedding_kv(
        &self,
        embeddings: &Tensor,
        mask: Option<&Tensor>,
        kv_cache_manager: &mut KvCacheManager,
    ) -> Result<Tensor> {
        let mut x = embeddings.clone();
        let mask_bias = mask
            .map(|m| prepare_additive_mask(m, x.dtype()))
            .transpose()?;

        // Pass precomputed additive mask bias through all layers:
        // - Some(mask_bias): used for prefill with hybrid/causal mask
        // - None: single-token decode — new token attends to ALL cached K/V (no masking needed)
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let cache = kv_cache_manager.get_or_create(layer_idx);
            x = layer.forward_kv_with_bias(&x, mask_bias.as_ref(), Some(cache), true)?;
        }

        Ok(x)
    }

    /// Single-token decode using a pre-allocated static KV cache (no dynamic tensor::cat).
    /// All K/V shapes are fixed at [1, n_heads, max_len, head_dim] for CUDA graph compatibility.
    /// The mask is [1, 1, 1, max_len] with 0.0 for valid and -1e9 for padding positions.
    pub fn forward_from_embedding_static(
        &self,
        embeddings: &Tensor,
        static_kv: &mut StaticKvManager,
    ) -> Result<Tensor> {
        let mut x = embeddings.clone();
        for (layer, cache) in self.layers.iter().zip(static_kv.layers.iter_mut()) {
            x = layer.forward_kv_static(&x, cache)?;
        }
        Ok(x)
    }

    /// Captured decode reads the position indices and attention mask at stable addresses.
    /// The caller updates their contents on the same stream before each replay.
    pub fn forward_from_embedding_graphable(
        &self,
        embeddings: &Tensor,
        static_kv: &StaticKvManager,
        attn_mask: &Tensor,
    ) -> Result<Tensor> {
        let mut x = embeddings.clone();
        for (layer, cache) in self.layers.iter().zip(static_kv.layers.iter()) {
            x = layer.forward_kv_graphable(&x, cache, attn_mask)?;
        }
        Ok(x)
    }

    /// Forward through only the first transformer layer
    pub fn forward_first_layer(&self, embeddings: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let mut x = embeddings.clone();
        if self.layers.is_empty() {
            return Err(crate::Error::InferenceError(
                "No transformer layers available".to_string(),
            ));
        }
        x = self.layers[0].forward(&x, Some(mask))?;
        Ok(x)
    }

    /// Forward through all transformer layers with provided mask
    pub fn forward_all_layers_with_mask(
        &self,
        embeddings: &Tensor,
        mask: &Tensor,
    ) -> Result<Tensor> {
        let mut x = embeddings.clone();
        let mask_bias = prepare_additive_mask(mask, x.dtype())?;
        for layer in &self.layers {
            x = layer.forward_with_bias(&x, Some(&mask_bias))?;
        }
        Ok(x)
    }

    /// Forward through all transformer layers with causal mask
    pub fn forward_all_layers(&self, embeddings: &Tensor) -> Result<Tensor> {
        let (_, seq_len, _) = embeddings.dims3()?;
        let causal_mask = Self::create_causal_mask(seq_len, &self.device)?;
        self.forward_all_layers_with_mask(embeddings, &causal_mask)
    }

    /// Forward through first layer, returning all intermediates for debugging
    pub fn forward_first_layer_debug(
        &self,
        embeddings: &Tensor,
        mask: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
        // (attn_out, norm1_out, linear1_out, relu_out, final_out)
        if self.layers.is_empty() {
            return Err(crate::Error::InferenceError(
                "No transformer layers available".to_string(),
            ));
        }
        let block = &self.layers[0];
        block.forward_debug(embeddings, Some(mask))
    }

    /// Get hidden size
    pub fn hidden_size(&self) -> usize {
        self.config.hidden_size
    }
}

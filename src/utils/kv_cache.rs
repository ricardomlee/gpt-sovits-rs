//! KV Cache for Transformer Attention
//!
//! # KV Cache原理
//!
//! 在 Transformer 的自注意力机制中，对于每个 token，我们计算：
//! - Q (Query): 当前 token 的查询向量
//! - K (Key): 用于与其他 token 匹配的键向量
//! - V (Value): 实际传递的信息向量
//!
//! Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
//!
//! ## 问题：为什么需要 KV Cache？
//!
//! 在自回归生成中，每次生成新 token 时：
//! - 传统方法：重新计算所有 token 的 Q, K, V → O(n²) 复杂度
//! - KV Cache：只计算新 token 的 Q, K, V，复用之前的 K, V → O(n) 复杂度
//!
//! ## 示例
//!
//! 生成序列 "你好世界"：
//!
//! 步骤 1: 输入"你"
//!   - 计算 Q₁, K₁, V₁
//!   - 输出 P("好" | "你")
//!   - Cache: {K₁, V₁}
//!
//! 步骤 2: 输入"好"
//!   - 计算 Q₂, K₂, V₂ (只计算新 token!)
//!   - 拼接 Cache: K = [K₁, K₂], V = [V₁, V₂]
//!   - 输出 P("世" | "你好")
//!   - Cache: {K₁, V₁, K₂, V₂}
//!
//! 步骤 3: 输入"世"
//!   - 计算 Q₃, K₃, V₃
//!   - 拼接 Cache: K = [K₁, K₂, K₃], V = [V₁, V₂, V₃]
//!   - 输出 P("界" | "你好世")
//!   - Cache: {K₁, V₁, K₂, V₂, K₃, V₃}
//!
//! ## 性能提升
//!
//! 对于生成 500 个 token:
//! - 无 Cache: 500×501/2 = 125,250 次 KV 计算
//! - 有 Cache: 500 次 KV 计算
//! - 理论加速：250x (实际 5-10x，因为有内存开销)

use crate::Result;
use candle_core::{DType, Tensor};

/// KV Cache for a single transformer layer
#[derive(Debug)]
pub struct KvCache {
    /// Contiguous backing key buffer: [batch, num_heads, capacity, head_dim]
    k_buf: Option<Tensor>,
    /// Contiguous backing value buffer: [batch, num_heads, capacity, head_dim]
    v_buf: Option<Tensor>,
    /// Active key prefix view: [batch, num_heads, len, head_dim]
    k_cache: Option<Tensor>,
    /// Active value prefix view: [batch, num_heads, len, head_dim]
    v_cache: Option<Tensor>,
    /// Number of valid tokens in cache
    len: usize,
    /// Requested initial token capacity (allocated lazily on first `update`)
    initial_capacity: usize,
}

impl Clone for KvCache {
    /// Cheap, infallible fork of the cache.
    ///
    /// The clone shares the active prefix storage but records a backing buffer
    /// that is exactly `len` tokens wide, so its first non-empty `update`
    /// always reallocates before writing. The original only ever writes at
    /// sequence positions `>= len`, which the clone never reads. Neither side
    /// can therefore observe the other's appends.
    fn clone(&self) -> Self {
        Self {
            k_buf: self.k_cache.clone(),
            v_buf: self.v_cache.clone(),
            k_cache: self.k_cache.clone(),
            v_cache: self.v_cache.clone(),
            len: self.len,
            initial_capacity: self.initial_capacity,
        }
    }
}

impl KvCache {
    /// Create a new empty KV cache
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    /// Create a new empty KV cache that pre-allocates room for `capacity` tokens on first write.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            k_buf: None,
            v_buf: None,
            k_cache: None,
            v_cache: None,
            len: 0,
            initial_capacity: capacity,
        }
    }

    /// Get the current length of the cache
    pub fn len(&self) -> usize {
        self.len
    }

    /// Get the currently allocated token capacity (or requested initial capacity before first write)
    pub fn capacity(&self) -> usize {
        self.k_buf
            .as_ref()
            .and_then(|buf| buf.dims().get(2).copied())
            .unwrap_or(self.initial_capacity)
    }

    /// Check if cache is empty
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Update cache with new K and V tensors
    ///
    /// # Arguments
    /// * `k` - New key tensor [batch, num_heads, add_len, head_dim]
    /// * `v` - New value tensor [batch, num_heads, add_len, head_dim]
    ///
    /// # Returns
    /// Updated active K and V tensors (`[batch, num_heads, total_len, head_dim]`)
    pub fn update(&mut self, k: Tensor, v: Tensor) -> Result<(Tensor, Tensor)> {
        let (batch, n_heads, add_len, head_dim) = k.dims4()?;
        let k_contig = k.contiguous()?;
        let v_contig = v.contiguous()?;

        if self.k_buf.is_none() {
            if self.initial_capacity <= add_len {
                self.k_buf = Some(k_contig.clone());
                self.v_buf = Some(v_contig.clone());
                self.k_cache = Some(k_contig.clone());
                self.v_cache = Some(v_contig.clone());
                self.len = add_len;
                return Ok((k_contig, v_contig));
            }

            let cap = self.initial_capacity;
            let k_buf = Tensor::zeros(
                (batch, n_heads, cap, head_dim),
                k_contig.dtype(),
                k_contig.device(),
            )?;
            let v_buf = Tensor::zeros(
                (batch, n_heads, cap, head_dim),
                v_contig.dtype(),
                v_contig.device(),
            )?;
            if add_len > 0 {
                k_buf.slice_set(&k_contig, 2, 0)?;
                v_buf.slice_set(&v_contig, 2, 0)?;
            }
            let k_out = k_buf.narrow(2, 0, add_len)?;
            let v_out = v_buf.narrow(2, 0, add_len)?;
            self.k_buf = Some(k_buf);
            self.v_buf = Some(v_buf);
            self.k_cache = Some(k_out.clone());
            self.v_cache = Some(v_out.clone());
            self.len = add_len;
            return Ok((k_out, v_out));
        }

        let new_len = self.len + add_len;
        let cur_cap = self.k_buf.as_ref().unwrap().dims()[2];
        if new_len > cur_cap {
            let new_cap = (cur_cap.saturating_mul(2)).max(new_len).max(32);
            let new_k_buf = Tensor::zeros(
                (batch, n_heads, new_cap, head_dim),
                k_contig.dtype(),
                k_contig.device(),
            )?;
            let new_v_buf = Tensor::zeros(
                (batch, n_heads, new_cap, head_dim),
                v_contig.dtype(),
                v_contig.device(),
            )?;
            if self.len > 0 {
                let prev_k = self.k_cache.as_ref().unwrap().contiguous()?;
                let prev_v = self.v_cache.as_ref().unwrap().contiguous()?;
                new_k_buf.slice_set(&prev_k, 2, 0)?;
                new_v_buf.slice_set(&prev_v, 2, 0)?;
            }
            self.k_buf = Some(new_k_buf);
            self.v_buf = Some(new_v_buf);
        }

        let k_buf = self.k_buf.as_ref().unwrap();
        let v_buf = self.v_buf.as_ref().unwrap();
        if add_len > 0 {
            k_buf.slice_set(&k_contig, 2, self.len)?;
            v_buf.slice_set(&v_contig, 2, self.len)?;
        }
        self.len = new_len;
        let k_out = k_buf.narrow(2, 0, new_len)?;
        let v_out = v_buf.narrow(2, 0, new_len)?;
        self.k_cache = Some(k_out.clone());
        self.v_cache = Some(v_out.clone());
        Ok((k_out, v_out))
    }

    /// Consume the cache, returning the raw K and V tensors.
    pub fn into_tensors(self) -> (Option<Tensor>, Option<Tensor>) {
        (self.k_cache, self.v_cache)
    }

    /// Reset the cache
    pub fn reset(&mut self) {
        self.k_buf = None;
        self.v_buf = None;
        self.k_cache = None;
        self.v_cache = None;
        self.len = 0;
    }

    /// Get cached K tensor
    pub fn k(&self) -> Option<&Tensor> {
        self.k_cache.as_ref()
    }

    /// Get cached V tensor
    pub fn v(&self) -> Option<&Tensor> {
        self.v_cache.as_ref()
    }
}

impl Default for KvCache {
    fn default() -> Self {
        Self::new()
    }
}

/// KV Cache manager for all transformer layers
#[derive(Debug, Clone)]
pub struct KvCacheManager {
    /// One KV cache per transformer layer
    caches: Vec<KvCache>,
    initial_capacity: usize,
}

impl KvCacheManager {
    /// Create a new KV cache manager for `num_layers` transformer layers
    pub fn new(num_layers: usize) -> Self {
        Self::with_capacity(num_layers, 0)
    }

    /// Create a new KV cache manager pre-configured to allocate `capacity` tokens per layer.
    pub fn with_capacity(num_layers: usize, capacity: usize) -> Self {
        Self {
            caches: (0..num_layers)
                .map(|_| KvCache::with_capacity(capacity))
                .collect(),
            initial_capacity: capacity,
        }
    }

    /// Get the number of layers
    pub fn num_layers(&self) -> usize {
        self.caches.len()
    }

    /// Get cache for a specific layer
    pub fn cache(&self, layer_idx: usize) -> Option<&KvCache> {
        self.caches.get(layer_idx)
    }

    /// Get mutable cache for a specific layer
    pub fn cache_mut(&mut self, layer_idx: usize) -> Option<&mut KvCache> {
        self.caches.get_mut(layer_idx)
    }

    /// Get or create cache for a layer
    pub fn get_or_create(&mut self, layer_idx: usize) -> &mut KvCache {
        if layer_idx >= self.caches.len() {
            // Extend the vector if needed
            while self.caches.len() <= layer_idx {
                self.caches
                    .push(KvCache::with_capacity(self.initial_capacity));
            }
        }
        &mut self.caches[layer_idx]
    }

    /// Reset all caches
    pub fn reset(&mut self) {
        for cache in &mut self.caches {
            cache.reset();
        }
    }

    /// Get the current sequence length (assumes all layers have same length)
    pub fn len(&self) -> usize {
        self.caches.first().map(|c| c.len()).unwrap_or(0)
    }

    /// Check whether the manager has no cached tokens.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for KvCacheManager {
    fn default() -> Self {
        Self::new(0)
    }
}

impl KvCacheManager {
    /// Consume the manager and return the raw per-layer caches.
    pub fn into_caches(self) -> Vec<KvCache> {
        self.caches
    }
}

// ---------------------------------------------------------------------------
// Static (pre-allocated) KV cache for fixed-shape decode
// ---------------------------------------------------------------------------

/// Pre-allocated KV cache for a single transformer layer.
/// Eliminates per-step tensor allocations during autoregressive decode.
/// K/V are stored in fixed-size buffers; eager appends write via `slice_set` and
/// CUDA-graph captured appends write via `scatter_set` with a stable device index.
pub struct StaticKvLayer {
    /// [1, n_heads, max_len, head_dim]
    k_buf: Tensor,
    /// [1, n_heads, max_len, head_dim]
    v_buf: Tensor,
    /// Number of filled positions (0..max_len)
    pub len: usize,
    pub max_len: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    /// Index for captured K/V writes: [batch, n_heads, 1, head_dim] (i64).
    /// CUDA graph decode shares this read-only input across layers during replay.
    pub pos_idx: Tensor,
}

impl StaticKvLayer {
    /// Create from the dynamic KV tensors accumulated during prefill.
    /// Allocates buffers of size `max_len` and copies prefill data in.
    pub fn from_dynamic(k: Tensor, v: Tensor, max_len: usize) -> Result<Self> {
        let (batch, n_heads, cur_len, head_dim) = k.dims4()?;
        assert!(
            cur_len <= max_len,
            "static KV max_len ({max_len}) must be >= prefill length ({cur_len})"
        );
        let device = k.device().clone();
        let dtype = k.dtype();

        // Pre-allocate full-length zero buffers and copy prefill K/V in-place
        let k_buf = Tensor::zeros((batch, n_heads, max_len, head_dim), dtype, &device)?;
        let v_buf = Tensor::zeros((batch, n_heads, max_len, head_dim), dtype, &device)?;
        if cur_len > 0 {
            k_buf.slice_set(&k.contiguous()?, 2, 0)?;
            v_buf.slice_set(&v.contiguous()?, 2, 0)?;
        }

        // Pre-allocate position-index tensor (stable address for CUDA graph capture)
        let pos_idx = Tensor::full(cur_len as i64, (batch, n_heads, 1usize, head_dim), &device)?
            .to_dtype(DType::I64)?;

        Ok(Self {
            k_buf,
            v_buf,
            len: cur_len,
            max_len,
            n_heads,
            head_dim,
            pos_idx,
        })
    }

    /// Append a single decode token's K and V (in-place via `slice_set`).
    /// Used in eager (non-graph) decode mode.
    pub fn append(&mut self, k_new: &Tensor, v_new: &Tensor) -> Result<()> {
        if self.len >= self.max_len {
            return Err(candle_core::Error::Msg(format!(
                "StaticKvLayer: KV cache full ({}/{})",
                self.len, self.max_len
            ))
            .into());
        }
        let k_contig = k_new.contiguous()?;
        let v_contig = v_new.contiguous()?;
        self.k_buf.slice_set(&k_contig, 2, self.len)?;
        self.v_buf.slice_set(&v_contig, 2, self.len)?;
        self.len += 1;
        Ok(())
    }

    /// Append using the pre-allocated `self.pos_idx` tensor (stable CUDA address).
    /// Caller MUST have updated `pos_idx` to the current position via an H2D copy
    /// before calling this — this is the path used inside a captured CUDA graph.
    pub fn append_with_fixed_idx(&self, k_new: &Tensor, v_new: &Tensor) -> Result<()> {
        self.k_buf.scatter_set(&self.pos_idx, k_new, 2)?;
        self.v_buf.scatter_set(&self.pos_idx, v_new, 2)?;
        // NOTE: `self.len` is intentionally NOT incremented here.
        //        The caller increments `static_kv.len` (via StaticKvManager) after replay.
        Ok(())
    }

    /// Full K buffer [1, n_heads, max_len, head_dim] — includes padding zeros beyond `len`.
    pub fn k(&self) -> &Tensor {
        &self.k_buf
    }
    /// Full V buffer [1, n_heads, max_len, head_dim] — includes padding zeros beyond `len`.
    pub fn v(&self) -> &Tensor {
        &self.v_buf
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    fn fork_valid(&self) -> Result<Self> {
        let k = self.k_buf.narrow(2, 0, self.len)?;
        let v = self.v_buf.narrow(2, 0, self.len)?;
        Self::from_dynamic(k, v, self.max_len)
    }

    /// Build an attention mask: 0.0 for valid positions, -1e9 for padding.
    /// Shape: [1, 1, 1, max_len] — broadcast to [batch, n_heads, 1, max_len] in attention.
    pub fn make_mask(&self) -> Result<Tensor> {
        let device = self.k_buf.device();
        let dtype = self.k_buf.dtype();
        let mut vals = vec![0f32; self.max_len];
        // Positions from self.len onward are unused — mask them out
        for v in vals.iter_mut().take(self.max_len).skip(self.len) {
            *v = -1e9f32;
        }
        Ok(
            Tensor::from_slice(&vals, (1usize, 1usize, 1usize, self.max_len), device)?
                .to_dtype(dtype)?,
        )
    }
}

/// Pre-allocated KV cache manager for all transformer layers.
pub struct StaticKvManager {
    pub layers: Vec<StaticKvLayer>,
    pub max_len: usize,
}

impl StaticKvManager {
    /// Build from a dynamic `KvCacheManager` produced by prefill.
    pub fn from_dynamic(dynamic: KvCacheManager, max_len: usize) -> Result<Self> {
        let layers = dynamic
            .into_caches()
            .into_iter()
            .map(|cache| {
                let (k_opt, v_opt) = cache.into_tensors();
                let k = k_opt.ok_or_else(|| {
                    candle_core::Error::Msg(
                        "StaticKvManager: missing K tensor in prefill cache".into(),
                    )
                })?;
                let v = v_opt.ok_or_else(|| {
                    candle_core::Error::Msg(
                        "StaticKvManager: missing V tensor in prefill cache".into(),
                    )
                })?;
                StaticKvLayer::from_dynamic(k, v, max_len)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { layers, max_len })
    }

    /// Current valid sequence length (same for all layers after prefill).
    pub fn len(&self) -> usize {
        self.layers.first().map(|l| l.len).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn fork_valid(&self) -> Result<Self> {
        let layers = self
            .layers
            .iter()
            .map(StaticKvLayer::fork_valid)
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            layers,
            max_len: self.max_len,
        })
    }

    /// Increment each layer's `len` by 1 (called after a graph-replay decode step).
    pub fn step(&mut self) {
        for layer in &mut self.layers {
            layer.len += 1;
        }
    }

    /// Build a fresh mask for the current cache length.
    /// Returns `None` when all positions are valid (no padding yet — impossible since we always
    /// have padding beyond the prefill length).
    pub fn make_mask(&self) -> Result<Tensor> {
        self.layers
            .first()
            .ok_or_else(|| candle_core::Error::Msg("StaticKvManager: no layers".into()))?
            .make_mask()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;
    use candle_core::Device;

    #[test]
    fn test_kv_cache_update() -> Result<()> {
        let device = Device::Cpu;
        let mut cache = KvCache::new();

        // First token: [batch=1, heads=8, seq=1, head_dim=64]
        let k1 = Tensor::ones((1, 8, 1, 64), DType::F32, &device)?;
        let v1 = Tensor::ones((1, 8, 1, 64), DType::F32, &device)?;

        let (k_out, v_out) = cache.update(k1, v1)?;
        assert_eq!(k_out.dims(), &[1, 8, 1, 64]);
        assert_eq!(v_out.dims(), &[1, 8, 1, 64]);
        assert_eq!(cache.len(), 1);

        // Second token
        let k2 = Tensor::ones((1, 8, 1, 64), DType::F32, &device)?;
        let v2 = Tensor::ones((1, 8, 1, 64), DType::F32, &device)?;

        let (k_out, v_out) = cache.update(k2, v2)?;
        assert_eq!(k_out.dims(), &[1, 8, 2, 64]);
        assert_eq!(v_out.dims(), &[1, 8, 2, 64]);
        assert_eq!(cache.len(), 2);

        // Third token
        let k3 = Tensor::ones((1, 8, 1, 64), DType::F32, &device)?;
        let v3 = Tensor::ones((1, 8, 1, 64), DType::F32, &device)?;

        let (k_out, v_out) = cache.update(k3, v3)?;
        assert_eq!(k_out.dims(), &[1, 8, 3, 64]);
        assert_eq!(v_out.dims(), &[1, 8, 3, 64]);
        assert_eq!(cache.len(), 3);

        Ok(())
    }

    #[test]
    fn test_kv_cache_manager() -> Result<()> {
        let device = Device::Cpu;
        let mut manager = KvCacheManager::new(4);

        assert_eq!(manager.num_layers(), 4);
        assert_eq!(manager.len(), 0);

        // Update cache for layer 0
        let cache = manager.get_or_create(0);
        let k = Tensor::ones((1, 8, 1, 64), DType::F32, &device)?;
        let v = Tensor::ones((1, 8, 1, 64), DType::F32, &device)?;
        cache.update(k, v)?;

        assert_eq!(manager.len(), 1);

        // Reset all
        manager.reset();
        assert_eq!(manager.len(), 0);

        Ok(())
    }

    #[test]
    fn static_kv_fork_preserves_valid_prefix() -> Result<()> {
        let device = Device::Cpu;
        let mut dynamic = KvCacheManager::new(1);
        let k = Tensor::arange(0f32, 4f32, &device)?.reshape((1, 1, 2, 2))?;
        let v = (&k + 10.0)?;
        dynamic.get_or_create(0).update(k, v)?;

        let static_kv = StaticKvManager::from_dynamic(dynamic, 8)?;
        let fork = static_kv.fork_valid()?;

        assert_eq!(fork.len(), 2);
        assert_eq!(fork.max_len, 8);
        assert_eq!(
            fork.layers[0]
                .k()
                .narrow(2, 0, fork.len())?
                .flatten_all()?
                .to_vec1::<f32>()?,
            vec![0.0, 1.0, 2.0, 3.0]
        );
        assert_eq!(
            fork.layers[0]
                .v()
                .narrow(2, 0, fork.len())?
                .flatten_all()?
                .to_vec1::<f32>()?,
            vec![10.0, 11.0, 12.0, 13.0]
        );
        Ok(())
    }

    #[test]
    fn kv_cache_preallocated_growth_and_clone_isolation_preserve_values() -> Result<()> {
        let device = Device::Cpu;
        let mut cache = KvCache::with_capacity(4);

        // Prefill 3 tokens into capacity 4
        let pre_k = Tensor::arange(0f32, 6f32, &device)?.reshape((1, 1, 3, 2))?;
        let pre_v = (&pre_k + 100.0)?;
        let (k0, v0) = cache.update(pre_k, pre_v)?;
        assert_eq!(k0.dims(), &[1, 1, 3, 2]);
        assert_eq!(v0.dims(), &[1, 1, 3, 2]);
        assert_eq!(cache.capacity(), 4);

        // Clone before in-place append; mutating original or clone must never alias storage.
        let mut forked = cache.clone();
        // A fork has no spare room, so its first append must reallocate instead of sharing storage.
        assert_eq!(forked.capacity(), forked.len());
        let step_a_k = Tensor::new(&[10f32, 11.0], &device)?.reshape((1, 1, 1, 2))?;
        let step_a_v = (&step_a_k + 100.0)?;
        let (ka, _) = cache.update(step_a_k, step_a_v)?;

        let step_b_k = Tensor::new(&[90f32, 91.0], &device)?.reshape((1, 1, 1, 2))?;
        let step_b_v = (&step_b_k + 100.0)?;
        let (kb, _) = forked.update(step_b_k, step_b_v)?;

        assert_eq!(
            ka.flatten_all()?.to_vec1::<f32>()?,
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 11.0]
        );
        assert_eq!(
            kb.flatten_all()?.to_vec1::<f32>()?,
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 90.0, 91.0]
        );

        // Append past capacity 4 to verify geometric growth preserves all previous tokens.
        let step_c_k = Tensor::new(&[12f32, 13.0], &device)?.reshape((1, 1, 1, 2))?;
        let step_c_v = (&step_c_k + 100.0)?;
        let (kc, vc) = cache.update(step_c_k, step_c_v)?;
        assert!(cache.capacity() >= 5);
        assert_eq!(
            kc.flatten_all()?.to_vec1::<f32>()?,
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 11.0, 12.0, 13.0]
        );
        assert_eq!(
            vc.flatten_all()?.to_vec1::<f32>()?,
            vec![
                100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 110.0, 111.0, 112.0, 113.0
            ]
        );
        Ok(())
    }

    #[test]
    fn static_kv_eager_append_matches_fixed_index_scatter() -> Result<()> {
        let device = Device::Cpu;
        let pre_k = Tensor::arange(0f32, 8f32, &device)?.reshape((1, 2, 2, 2))?;
        let pre_v = (&pre_k + 20.0)?;

        let mut eager = StaticKvLayer::from_dynamic(pre_k.clone(), pre_v.clone(), 6)?;
        let mut graph = StaticKvLayer::from_dynamic(pre_k, pre_v, 6)?;

        for step in 0..3 {
            let base = (100 + step * 10) as f32;
            let k_new = Tensor::arange(base, base + 4.0, &device)?.reshape((1, 2, 1, 2))?;
            let v_new = (&k_new + 5.0)?;

            eager.append(&k_new, &v_new)?;
            graph.pos_idx = Tensor::full(graph.len as i64, graph.pos_idx.shape(), &device)?
                .to_dtype(DType::I64)?;
            graph.append_with_fixed_idx(&k_new, &v_new)?;
            graph.len += 1;
        }

        assert_eq!(eager.len(), graph.len());
        assert_eq!(
            eager.k().flatten_all()?.to_vec1::<f32>()?,
            graph.k().flatten_all()?.to_vec1::<f32>()?
        );
        assert_eq!(
            eager.v().flatten_all()?.to_vec1::<f32>()?,
            graph.v().flatten_all()?.to_vec1::<f32>()?
        );
        Ok(())
    }
}

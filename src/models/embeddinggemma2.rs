//! EmbeddingGemma 2 (`google/embeddinggemma-2`) text-tower inference implementation.
//!
//! Text-only port of the `EmbeddingGemma2Model` language tower (vision/audio towers
//! are out of scope and their tensors are ignored). The architecture is a
//! gemma4-generation bidirectional encoder with:
//!
//! - per-layer attention shapes (head_dim 256 default; layers 5/11/17/23 use
//!   head_dim 512 with 1 KV head, from `per_layer_config`),
//! - dual RoPE theta selected by `layer_types` (sliding theta=1e4, full theta=1e6),
//! - Gemma3n-style per-layer embeddings (PLE): a projection-only variant that
//!   derives the per-layer signal from the input embeddings alone,
//! - four norms per layer, `gelu_pytorch_tanh` MLPs,
//! - a final `embedding_projection` (hidden -> `embedding_dim`) owned by the
//!   text tower, so the composite model needs no pooling-side head.
//!
//! Ported from HuggingFace transformers
//! `models/embedding_gemma2/modeling_embedding_gemma2.py` (transformers 5.x),
//! following the fork style of the other candle embedders in this crate.

use std::collections::HashMap;
use std::sync::Arc;

use candle_core::{DType, Device, Error, Module, Result, Tensor, D};
use candle_nn::{linear_b as linear, Activation, Linear, VarBuilder};
use tokenizers::{Override, Tokenizer, TruncationParams};

/// A zero-token encoding has no embedding to pool: error instead of
/// silently leaving an empty row. Unreachable with the shipped
/// tokenizer (`<bos>`/`<eos>` plus `check_special_tokens`), kept as a
/// defensive guard on the length only.
fn require_nonempty_encoding(seq: usize) -> Result<()> {
    if seq == 0 {
        return Err(Error::Msg(
            "tokenizer produced a zero-token encoding; embedding is undefined".into(),
        ));
    }
    Ok(())
}

/// Additive band mask `[1, 1, qlen, klen]` (F32) for query positions
/// `[a, a + qlen)` against kv positions `[k_start, k_start + klen)`:
/// `0.0` where `|i - j| <= window`, `-inf` outside. Built with `arange` +
/// broadcasting, like `Model::base_mask`.
#[cfg(feature = "metal")]
fn band_mask(
    a: usize,
    qlen: usize,
    k_start: usize,
    klen: usize,
    window: usize,
    dev: &Device,
) -> Result<Tensor> {
    let qi = Tensor::arange(a as i64, (a + qlen) as i64, dev)?
        .to_dtype(DType::F32)?
        .unsqueeze(1)?; // [qlen, 1]
    let kj = Tensor::arange(k_start as i64, (k_start + klen) as i64, dev)?
        .to_dtype(DType::F32)?
        .unsqueeze(0)?; // [1, klen]
    let in_band = qi.broadcast_sub(&kj)?.abs()?.lt((window + 1) as f64)?;
    let zeros = Tensor::zeros((qlen, klen), DType::F32, dev)?;
    let neg_inf = Tensor::full(f32::NEG_INFINITY, (qlen, klen), dev)?;
    in_band
        .where_cond(&zeros, &neg_inf)?
        .unsqueeze(0)?
        .unsqueeze(0)
}

/// `[B, Hkv, S, D]` -> `[B, Hkv * groups, S, D]` by repeating each kv head
/// contiguously. Local duplicate of the private helper in `qwen3.rs` /
/// `qwen3_sdpa_bthd.rs`, so the `embeddinggemma-2` feature does not depend
/// on `qwen3-text` for one function.
fn repeat_kv(x: Tensor, groups: usize) -> Result<Tensor> {
    if groups == 1 {
        return Ok(x);
    }
    let (b, hkv, s, d) = x.dims4()?;
    x.unsqueeze(2)?
        .broadcast_as((b, hkv, groups, s, d))?
        .reshape((b, hkv * groups, s, d))?
        .contiguous()
}

/// Per-layer attention shape override: full-attention layers in EG2 use a
/// wider head_dim (512) than the sliding-attention layers (256).
#[derive(serde::Deserialize, Debug, Clone)]
pub struct PerLayerConfig {
    pub head_dim: usize,
    pub num_key_value_heads: usize,
}

#[derive(serde::Deserialize, Debug, Clone)]
pub struct RopeParams {
    pub rope_theta: f64,
}

/// The EG2 text config. The checkpoint stores it nested under `text_config`
/// in the top-level `config.json`; serde ignores the surrounding multimodal
/// fields.
#[derive(serde::Deserialize, Debug, Clone)]
pub struct TextConfig {
    pub attention_bias: bool,
    pub head_dim: usize,
    pub hidden_activation: Activation,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f64,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub sliding_window: usize,
    pub layer_types: Vec<String>,
    /// Keyed by zero-padded layer index strings ("05", "11", "17", "23").
    #[serde(default)]
    pub per_layer_config: HashMap<String, PerLayerConfig>,
    /// Keyed by layer type ("full_attention" / "sliding_attention").
    pub rope_parameters: HashMap<String, RopeParams>,
    pub hidden_size_per_layer_input: usize,
    pub embedding_dim: usize,
}

/// RoPE theta fallback for layer types missing from `rope_parameters` (the
/// checkpoint ships both sliding- and full-attention entries, so this should
/// not fire for `google/embeddinggemma-2`).
const DEFAULT_ROPE_THETA: f64 = 10_000.0;

impl TextConfig {
    fn layer_override(&self, layer_idx: usize) -> (usize, usize) {
        // Keys are zero-padded in the checkpoint config; accept unpadded too.
        let padded = format!("{layer_idx:02}");
        let plain = format!("{layer_idx}");
        match self
            .per_layer_config
            .get(&padded)
            .or_else(|| self.per_layer_config.get(&plain))
        {
            Some(cfg) => (cfg.head_dim, cfg.num_key_value_heads),
            None => (self.head_dim, self.num_key_value_heads),
        }
    }

    fn rope_theta_for(&self, layer_type: &str) -> f64 {
        self.rope_parameters
            .get(layer_type)
            .map(|p| p.rope_theta)
            .unwrap_or(DEFAULT_ROPE_THETA)
    }

    /// Whether `layer_type` is a sliding-window layer. Only the two types
    /// the checkpoint uses are accepted; anything else (typo, or a future
    /// variant this port does not implement) errors at load time instead
    /// of silently falling through to full attention.
    fn is_sliding_layer(layer_type: &str) -> candle_core::Result<bool> {
        match layer_type {
            "sliding_attention" => Ok(true),
            "full_attention" => Ok(false),
            other => Err(candle_core::Error::Msg(format!(
                "unknown layer_type {other:?}; expected \"sliding_attention\" or \"full_attention\""
            ))),
        }
    }
}

/// Top-level EG2 config; only `text_config` is consumed (text-only scope).
#[derive(serde::Deserialize, Debug, Clone)]
pub struct Config {
    pub text_config: TextConfig,
}

impl Config {
    pub fn text(&self) -> &TextConfig {
        &self.text_config
    }
}

/// Standard RMSNorm (no delta-weight `+1.0` convention, unlike HF Gemma3).
/// `with_scale = false` reproduces transformers' scale-less norms (used for
/// the value-state norm in EG2 attention).
#[derive(Debug, Clone)]
struct RmsNorm {
    weight: Option<Tensor>,
    eps: f64,
}

impl RmsNorm {
    fn new(dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get(dim, "weight")?;
        Ok(Self {
            weight: Some(weight),
            eps,
        })
    }

    fn unscaled(eps: f64) -> Self {
        Self { weight: None, eps }
    }
}

impl Module for RmsNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x_dtype = x.dtype();
        // Upcast F16/BF16 to F32 for the norm, matching torch's RMSNorm
        // (the transformers port this models follows). F16 is rejected at
        // load time by the EG2 embedder, so the F16 arm here is defensive.
        let internal_dtype = match x_dtype {
            DType::F16 | DType::BF16 => DType::F32,
            d => d,
        };
        let hidden_size = x.dim(D::Minus1)?;
        let x = x.to_dtype(internal_dtype)?;
        let norm_x = (x.sqr()?.sum_keepdim(D::Minus1)? / hidden_size as f64)?;
        let x_normed = x.broadcast_div(&(norm_x + self.eps)?.sqrt()?)?;
        match &self.weight {
            Some(weight) => x_normed.to_dtype(x_dtype)?.broadcast_mul(weight),
            None => x_normed.to_dtype(x_dtype),
        }
    }
}

/// Plain RoPE (no scaling) with an explicit table length, sized to the
/// truncation length rather than `max_position_embeddings` (262144) to keep
/// the sin/cos tables small.
#[derive(Debug, Clone)]
struct RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
}

impl RotaryEmbedding {
    /// Tables are always built in F32, matching HF: `inv_freq` and
    /// `position_ids * inv_freq` are computed in float32 and only the
    /// narrowed cos/sin are cast to the model dtype at the use sites.
    /// Quantizing the position vector to BF16 loses up to 16 positions
    /// of resolution near 8192 (BF16 spacing 32 there).
    fn new(rope_theta: f64, dim: usize, max_seq_len: usize, dev: &Device) -> Result<Self> {
        let inv_freq: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self {
            sin: freqs.sin()?,
            cos: freqs.cos()?,
        })
    }

    fn apply_rotary_emb_qkv(
        &self,
        q: &Tensor,
        k: &Tensor,
        seqlen_offset: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (_b_sz, _h, seq_len, _n_embd) = q.dims4()?;
        let cos = self
            .cos
            .narrow(0, seqlen_offset, seq_len)?
            .to_dtype(q.dtype())?;
        let sin = self
            .sin
            .narrow(0, seqlen_offset, seq_len)?
            .to_dtype(q.dtype())?;
        let q_embed = candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
        let k_embed = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;
        Ok((q_embed, k_embed))
    }
}

#[derive(Debug, Clone)]
#[allow(clippy::upper_case_acronyms)]
struct MLP {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    act_fn: Activation,
}

impl MLP {
    fn new(cfg: &TextConfig, vb: VarBuilder) -> Result<Self> {
        let hidden_sz = cfg.hidden_size;
        let intermediate_sz = cfg.intermediate_size;
        let gate_proj = linear(hidden_sz, intermediate_sz, false, vb.pp("gate_proj"))?;
        let up_proj = linear(hidden_sz, intermediate_sz, false, vb.pp("up_proj"))?;
        let down_proj = linear(intermediate_sz, hidden_sz, false, vb.pp("down_proj"))?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
            act_fn: cfg.hidden_activation,
        })
    }
}

impl Module for MLP {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "metal")]
        if xs.device().is_metal() && self.act_fn == Activation::GeluPytorchTanh {
            return crate::models::eg2_gelu_mul::gelu_mul(
                &xs.apply(&self.gate_proj)?,
                &xs.apply(&self.up_proj)?,
            )?
            .apply(&self.down_proj);
        }
        let lhs = xs.apply(&self.gate_proj)?.apply(&self.act_fn)?;
        let rhs = xs.apply(&self.up_proj)?;
        (lhs * rhs)?.apply(&self.down_proj)
    }
}

#[derive(Debug, Clone)]
struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    v_norm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    #[cfg(feature = "metal")]
    sliding_window: usize,
    rotary_emb: Arc<RotaryEmbedding>,
}

impl Attention {
    #[allow(clippy::too_many_arguments)]
    fn new(
        rotary_emb: Arc<RotaryEmbedding>,
        cfg: &TextConfig,
        head_dim: usize,
        num_kv_heads: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let hidden_sz = cfg.hidden_size;
        let num_heads = cfg.num_attention_heads;
        let num_kv_groups = num_heads / num_kv_heads;
        let bias = cfg.attention_bias;
        let q_proj = linear(hidden_sz, num_heads * head_dim, bias, vb.pp("q_proj"))?;
        let k_proj = linear(hidden_sz, num_kv_heads * head_dim, bias, vb.pp("k_proj"))?;
        let v_proj = linear(hidden_sz, num_kv_heads * head_dim, bias, vb.pp("v_proj"))?;
        let o_proj = linear(num_heads * head_dim, hidden_sz, bias, vb.pp("o_proj"))?;
        let q_norm = RmsNorm::new(head_dim, cfg.rms_norm_eps, vb.pp("q_norm"))?;
        let k_norm = RmsNorm::new(head_dim, cfg.rms_norm_eps, vb.pp("k_norm"))?;
        // v_norm is a scale-less RMSNorm (no weight tensor in the checkpoint).
        let v_norm = RmsNorm::unscaled(cfg.rms_norm_eps);
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            v_norm,
            num_heads,
            num_kv_heads,
            num_kv_groups,
            head_dim,
            #[cfg(feature = "metal")]
            sliding_window: cfg.sliding_window,
            rotary_emb,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        attention_mask: Option<&Tensor>,
        is_sliding: bool,
        padding_free: bool,
    ) -> Result<Tensor> {
        let (b_sz, q_len, _) = xs.dims3()?;

        let query_states = self.q_proj.forward(xs)?;
        let key_states = self.k_proj.forward(xs)?;
        let value_states = self.v_proj.forward(xs)?;

        let query_states = query_states
            .reshape((b_sz, q_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let key_states = key_states
            .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let value_states = value_states
            .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        #[cfg(feature = "metal")]
        // BF16 only, as with the SDPA path: the fused helper's Metal path
        // fails on F32 at EG2's shapes, so Metal F32 keeps the eager
        // norm+RoPE below.
        if xs.device().is_metal() && xs.dtype() == DType::BF16 {
            // Fused q/k norm+RoPE in `[B, T, H, D]` layout: one pass over
            // each of q and k instead of a norm pass plus a RoPE pass. The
            // transpose views cost nothing; the helper makes the one copy.
            let cos = self
                .rotary_emb
                .cos
                .narrow(0, 0, q_len)?
                .to_dtype(xs.dtype())?;
            let sin = self
                .rotary_emb
                .sin
                .narrow(0, 0, q_len)?
                .to_dtype(xs.dtype())?;
            let q_weight = self
                .q_norm
                .weight
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("q_norm has no weight".to_string()))?;
            let k_weight = self
                .k_norm
                .weight
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("k_norm has no weight".to_string()))?;
            let query_states = crate::models::qwen3_qk_norm_rope::rms_norm_rope_thd(
                &query_states.transpose(1, 2)?,
                q_weight,
                &cos,
                &sin,
                self.q_norm.eps as f32,
            )?
            .transpose(1, 2)?
            .contiguous()?;
            let key_states = crate::models::qwen3_qk_norm_rope::rms_norm_rope_thd(
                &key_states.transpose(1, 2)?,
                k_weight,
                &cos,
                &sin,
                self.k_norm.eps as f32,
            )?
            .transpose(1, 2)?
            .contiguous()?;
            let value_states = self.v_norm.forward(&value_states)?;
            return self.attend(
                b_sz,
                q_len,
                query_states,
                key_states,
                value_states,
                attention_mask,
                is_sliding,
                padding_free,
            );
        }
        let query_states = self.q_norm.forward(&query_states)?;
        let key_states = self.k_norm.forward(&key_states)?;
        let value_states = self.v_norm.forward(&value_states)?;

        let (query_states, key_states) =
            self.rotary_emb
                .apply_rotary_emb_qkv(&query_states, &key_states, 0)?;
        self.attend(
            b_sz,
            q_len,
            query_states,
            key_states,
            value_states,
            attention_mask,
            is_sliding,
            padding_free,
        )
    }

    /// Query-block size for chunked full attention (see
    /// `attend_chunked`): bounds the `[B, H, block, T]` scores/probs
    /// residency of the full-attention layers (536 MiB at B=32, T=8192).
    /// 256 rather than 512: candle's Metal buffer pool rounds allocations
    /// up to a power of two and retains them until a synchronize, so
    /// halving the block halves two retained pool buffers per full layer.
    const FULL_ATTENTION_CHUNK: usize = 256;

    /// Attention proper, after q/k norms and RoPE: fused SDPA on Metal
    /// (BF16, sliding layers only), eager matmul + softmax elsewhere.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        b_sz: usize,
        q_len: usize,
        query_states: Tensor,
        key_states: Tensor,
        value_states: Tensor,
        attention_mask: Option<&Tensor>,
        is_sliding: bool,
        padding_free: bool,
    ) -> Result<Tensor> {
        #[cfg(not(feature = "metal"))]
        let _ = padding_free; // only the Metal banded gate consumes it
        #[cfg(feature = "metal")]
        // Padding-free only: `attend_banded` builds its own band mask and
        // has no place for a padding bias, so padded calls fall through
        // to the dense SDPA path below, which takes the mask.
        // `padding_free` is the caller's `attention_mask.is_none()`,
        // captured in `Model::forward` before the synthesized sliding
        // mask replaces `None` — gating on the mask here would never
        // fire for `seq_len > 1`. The synthesized mask handed in on
        // this path is ignored.
        if is_sliding
            && padding_free
            && query_states.device().is_metal()
            && query_states.dtype() == DType::BF16
            && self.head_dim <= 256
            && q_len > self.sliding_window + 1
        {
            return self.attend_banded(b_sz, q_len, query_states, key_states, value_states);
        }
        #[cfg(feature = "metal")]
        // BF16, sliding layers only: candle's Metal SDPA kernel has no F32
        // pipeline for EG2's head dims (D=256 fails, D=512 is explicitly
        // unsupported), and its BF16 D=512 kernel is ~20x slower than the
        // eager matmul at T=8192 (see the tests in `qwen3_sdpa_bthd`).
        // Everything else keeps the eager path below.
        if query_states.device().is_metal()
            && query_states.dtype() == DType::BF16
            && self.head_dim <= 256
        {
            // Fused SDPA: expands GQA heads internally and writes
            // `[B, T, H, D]` directly. The mask is broadcast from
            // `[B, 1, T, T]` to `[B, H, T, T]` as a stride-0 view, which
            // is what the kernel's mask check accepts; no materialization.
            // Bidirectional attention: no causal mask, scale fixed at 1.0.
            let mask = match attention_mask {
                Some(m) => Some(m.broadcast_as((b_sz, self.num_heads, q_len, q_len))?),
                None => None,
            };
            let attn_output = crate::models::qwen3_sdpa_bthd::sdpa_bthd(
                &query_states,
                &key_states,
                &value_states,
                mask.as_ref(),
                false,
                1.0,
            )?;
            return attn_output.reshape((b_sz, q_len, ()))?.apply(&self.o_proj);
        }

        let key_states = repeat_kv(key_states, self.num_kv_groups)?.contiguous()?;
        let value_states = repeat_kv(value_states, self.num_kv_groups)?.contiguous()?;

        // Full-attention layers at long T chunk the queries (see
        // `attend_chunked`); sliding layers and short sequences keep the
        // dense path below.
        if !is_sliding && q_len > Self::FULL_ATTENTION_CHUNK {
            return self.attend_chunked(
                b_sz,
                q_len,
                query_states,
                key_states,
                value_states,
                attention_mask,
            );
        }

        self.attend_dense(
            b_sz,
            q_len,
            query_states,
            key_states,
            value_states,
            attention_mask,
        )
    }

    /// Dense full attention: eager matmul + softmax over all keys. EG2
    /// attention uses a fixed scaling of 1.0 (q/k are pre-normalized),
    /// not head_dim**-0.5.
    fn attend_dense(
        &self,
        b_sz: usize,
        q_len: usize,
        query_states: Tensor,
        key_states: Tensor,
        value_states: Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let attn_weights = query_states.matmul(&key_states.transpose(2, 3)?)?;

        let attn_weights = match attention_mask {
            None => attn_weights,
            Some(mask) => attn_weights.broadcast_add(mask)?,
        };
        let attn_weights = candle_nn::ops::softmax_last_dim(&attn_weights)?;
        let attn_output = attn_weights.matmul(&value_states)?;

        attn_output
            .transpose(1, 2)?
            .reshape((b_sz, q_len, ()))?
            .apply(&self.o_proj)
    }
    /// Full attention with bounded scores residency: queries are
    /// processed in blocks of `FULL_ATTENTION_CHUNK` rows, each scoring
    /// against **all** keys, so every softmax row is complete and no
    /// online-softmax correction is needed. Only matmul tiling changes
    /// vs. the dense path. With a padding mask, its query rows are
    /// narrowed per block; with none, the dense path's zero-mask
    /// `broadcast_add` is skipped. Every device and dtype (plain
    /// tensor ops); full layers only, callers keep the dense path
    /// for `q_len <= FULL_ATTENTION_CHUNK`.
    #[allow(clippy::too_many_arguments)]
    fn attend_chunked(
        &self,
        b_sz: usize,
        q_len: usize,
        query_states: Tensor,
        key_states: Tensor,
        value_states: Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let chunk = Self::FULL_ATTENTION_CHUNK;
        let key_t = key_states.transpose(2, 3)?;
        let mut outs = Vec::with_capacity(q_len.div_ceil(chunk));
        let mut a = 0;
        while a < q_len {
            let qlen = chunk.min(q_len - a);
            let mut scores = query_states.narrow(2, a, qlen)?.matmul(&key_t)?;
            if let Some(mask) = attention_mask {
                scores = scores.broadcast_add(&mask.narrow(2, a, qlen)?)?;
            }
            let probs = candle_nn::ops::softmax_last_dim(&scores)?;
            outs.push(probs.matmul(&value_states)?);
            a += qlen;
        }
        Tensor::cat(&outs, 2)?
            .transpose(1, 2)?
            .reshape((b_sz, q_len, ()))?
            .apply(&self.o_proj)
    }

    /// Sliding-window attention without the `[B, H, T, T]` mask and scores:
    /// queries are processed in blocks of `sliding_window + 1`, each block
    /// attending (via SDPA) to the gathered kv range
    /// `[a - W, a + qlen - 1 + W]` with a small band mask. Every query still
    /// attends to exactly `{j : |i - j| <= W}`. Metal BF16 sliding layers
    /// only; callers keep the dense paths everywhere else.
    #[cfg(feature = "metal")]
    fn attend_banded(
        &self,
        b_sz: usize,
        q_len: usize,
        query_states: Tensor,
        key_states: Tensor,
        value_states: Tensor,
    ) -> Result<Tensor> {
        let w = self.sliding_window;
        let tile = w + 1;
        let mut outs = Vec::with_capacity(q_len.div_ceil(tile));
        let mut a = 0;
        while a < q_len {
            let qlen = tile.min(q_len - a);
            let k_start = a.saturating_sub(w);
            let k_end = (a + qlen + w).min(q_len);
            let klen = k_end - k_start;
            let mask = band_mask(a, qlen, k_start, klen, w, query_states.device())?
                .to_dtype(query_states.dtype())?;
            let out = crate::models::qwen3_sdpa_bthd::sdpa_bthd(
                &query_states.narrow(2, a, qlen)?,
                &key_states.narrow(2, k_start, klen)?,
                &value_states.narrow(2, k_start, klen)?,
                Some(&mask.broadcast_as((b_sz, self.num_heads, qlen, klen))?),
                false,
                1.0,
            )?;
            outs.push(out);
            a += qlen;
        }
        Tensor::cat(&outs, 1)?
            .reshape((b_sz, q_len, ()))?
            .apply(&self.o_proj)
    }
}

/// Projection-only PLE: derives the per-layer residual signal from the input
/// embeddings alone (no token-identity lookup, no blending scale).
///
/// `per_layer_model_projection(inputs_embeds) * hidden_size**-0.5`,
/// restricted to one layer's rows of the projection weight, then
/// RMS-normed (see [`PLE::forward_layer`]).
#[derive(Debug, Clone)]
#[allow(clippy::upper_case_acronyms)]
struct PLE {
    per_layer_model_projection: Linear,
    per_layer_projection_norm: RmsNorm,
    scale: f64,
    hidden_size_per_layer_input: usize,
}

impl PLE {
    fn new(cfg: &TextConfig, vb: VarBuilder) -> Result<Self> {
        let per_layer_model_projection = linear(
            cfg.hidden_size,
            cfg.num_hidden_layers * cfg.hidden_size_per_layer_input,
            false,
            vb.pp("per_layer_model_projection"),
        )?;
        let per_layer_projection_norm = RmsNorm::new(
            cfg.hidden_size_per_layer_input,
            cfg.rms_norm_eps,
            vb.pp("per_layer_projection_norm"),
        )?;
        Ok(Self {
            per_layer_model_projection,
            per_layer_projection_norm,
            scale: (cfg.hidden_size as f64).powf(-0.5),
            hidden_size_per_layer_input: cfg.hidden_size_per_layer_input,
        })
    }

    /// One layer's per-layer input, `[b, s, hidden_size_per_layer_input]`:
    /// `projection(inputs_embeds) * hidden_size**-0.5` restricted to
    /// `layer_idx`'s rows of the projection weight, then RMS-normed.
    ///
    /// Computed per layer, on demand, from the input embeddings only —
    /// never materializing the full `[b, s, num_layers, hidden]` tensor.
    /// At B=32, T=8192 that full tensor is 6.4 GiB BF16 (8 GiB in
    /// candle's power-of-two Metal buffer pool), and its RMSNorm upcasts
    /// it to F32 (~38 GiB whole-tensor peak). Per layer the projection
    /// is `[b, s, 512]`; the total FLOPs are unchanged (the weight rows
    /// partition the full projection), and the norm is over the same
    /// last dim, so each element's computation is the same as the
    /// full-tensor version.
    fn forward_layer(&self, inputs_embeds: &Tensor, layer_idx: usize) -> Result<Tensor> {
        let (b, s, hidden) = inputs_embeds.dims3()?;
        let weight = self.per_layer_model_projection.weight().narrow(
            0,
            layer_idx * self.hidden_size_per_layer_input,
            self.hidden_size_per_layer_input,
        )?;
        // Fold the batch into the row dim for the 2-D matmul, as
        // `Linear::forward` does for 3-D inputs.
        let per_layer_projection = (inputs_embeds
            .reshape((b * s, hidden))?
            .matmul(&weight.t()?)?
            * self.scale)?
            .reshape((b, s, self.hidden_size_per_layer_input))?;
        self.per_layer_projection_norm
            .forward(&per_layer_projection)
    }
}

/// Third residual sub-block of a decoder layer (after attention and the MLP):
/// `residual + post_norm(projection(gelu(gate(h)) * per_layer_input))`.
#[derive(Debug, Clone)]
struct PleBlock {
    per_layer_input_gate: Linear,
    per_layer_projection: Linear,
    post_per_layer_input_norm: RmsNorm,
    act_fn: Activation,
}

impl PleBlock {
    fn new(cfg: &TextConfig, vb: VarBuilder) -> Result<Self> {
        let per_layer_input_gate = linear(
            cfg.hidden_size,
            cfg.hidden_size_per_layer_input,
            false,
            vb.pp("per_layer_input_gate"),
        )?;
        let per_layer_projection = linear(
            cfg.hidden_size_per_layer_input,
            cfg.hidden_size,
            false,
            vb.pp("per_layer_projection"),
        )?;
        let post_per_layer_input_norm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_per_layer_input_norm"),
        )?;
        Ok(Self {
            per_layer_input_gate,
            per_layer_projection,
            post_per_layer_input_norm,
            act_fn: cfg.hidden_activation,
        })
    }

    fn forward(&self, hidden_states: &Tensor, per_layer_input: &Tensor) -> Result<Tensor> {
        let residual = hidden_states;
        let mut xs = self.per_layer_input_gate.forward(hidden_states)?;
        xs = xs.apply(&self.act_fn)?;
        xs = xs.broadcast_mul(per_layer_input)?;
        xs = self.per_layer_projection.forward(&xs)?;
        xs = self.post_per_layer_input_norm.forward(&xs)?;
        residual + xs
    }
}

/// Named an encoder layer because attention is bidirectional (no KV cache).
#[derive(Debug, Clone)]
struct EncoderLayer {
    self_attn: Attention,
    mlp: MLP,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    pre_feedforward_layernorm: RmsNorm,
    post_feedforward_layernorm: RmsNorm,
    ple_block: PleBlock,
    /// Per-layer residual scaling (buffer, shape `[1]`).
    layer_scalar: Tensor,
    is_sliding: bool,
}

impl EncoderLayer {
    fn new(
        rotary_emb: Arc<RotaryEmbedding>,
        cfg: &TextConfig,
        head_dim: usize,
        num_kv_heads: usize,
        is_sliding: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let self_attn =
            Attention::new(rotary_emb, cfg, head_dim, num_kv_heads, vb.pp("self_attn"))?;
        let mlp = MLP::new(cfg, vb.pp("mlp"))?;
        let input_layernorm =
            RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?;
        let post_attention_layernorm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_attention_layernorm"),
        )?;
        let pre_feedforward_layernorm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("pre_feedforward_layernorm"),
        )?;
        let post_feedforward_layernorm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_feedforward_layernorm"),
        )?;
        let ple_block = PleBlock::new(cfg, vb.pp("ple_block"))?;
        // layer_scalar is a buffer; default to ones if the checkpoint lacks it.
        let layer_scalar = vb
            .get(1, "layer_scalar")
            .unwrap_or_else(|_| Tensor::ones((1,), vb.dtype(), vb.device()).unwrap());
        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
            pre_feedforward_layernorm,
            post_feedforward_layernorm,
            ple_block,
            layer_scalar,
            is_sliding,
        })
    }

    fn forward(
        &mut self,
        xs: &Tensor,
        per_layer_input: &Tensor,
        attention_mask: Option<&Tensor>,
        padding_free: bool,
    ) -> Result<Tensor> {
        let residual = xs;
        let xs = self.input_layernorm.forward(xs)?;
        let xs = self
            .self_attn
            .forward(&xs, attention_mask, self.is_sliding, padding_free)?;
        let xs = xs.apply(&self.post_attention_layernorm)?;
        let xs = (xs + residual)?;

        let residual = &xs;
        let xs = xs.apply(&self.pre_feedforward_layernorm)?;
        let xs = xs.apply(&self.mlp)?;
        let xs = xs.apply(&self.post_feedforward_layernorm)?;
        let xs = (residual + xs)?;

        let xs = self.ple_block.forward(&xs, per_layer_input)?;
        xs.broadcast_mul(&self.layer_scalar)
    }
}

#[derive(Debug, Clone)]
pub struct Model {
    embed_tokens: candle_nn::Embedding,
    layers: Vec<EncoderLayer>,
    norm: RmsNorm,
    ple: PLE,
    /// hidden -> embedding_dim projection owned by the text tower.
    embedding_projection: Linear,
    device: Device,
    dtype: DType,
    hidden_size: usize,
    sliding_window: usize,
    /// Padding-free attention biases, keyed by `(tgt_len, window)`.
    mask_cache: HashMap<(usize, Option<usize>), Tensor>,
}

impl Model {
    /// Hard cap on RoPE table length, the documented 8,192-token
    /// context window (the config's max_position_embeddings is 262144;
    /// a 262144-entry table would waste ~1 GB F32). Tables are sized to
    /// the caller's resolved `max_length`, capped here: ~24 MiB F32
    /// across the two tables at 8192 (sliding head_dim
    /// 256, full-attention head_dim 512). Tables are always F32
    /// (see `RotaryEmbedding::new`), so ~24 MiB at 8192 in any dtype.
    const MAX_ROPE_TABLE_LEN: usize = 8192;

    /// `max_length` is the resolved tokenizer truncation cap (validated
    /// to `1..=MAX_ROPE_TABLE_LEN` by the embedder), so no sequence can
    /// exceed the tables sized here.
    pub fn new(cfg: &Config, vb: VarBuilder, max_length: usize) -> Result<Self> {
        let cfg = cfg.text();
        let vb_lm = vb.pp("language_model");
        let embed_tokens =
            candle_nn::embedding(cfg.vocab_size, cfg.hidden_size, vb_lm.pp("embed_tokens"))?;

        let ple = PLE::new(cfg, vb_lm.pp("ple"))?;

        // Per-layer shapes and types, resolved before building RoPE tables so
        // each table is sized to the head dim actually used by its layer type.
        let layer_shapes: Vec<(String, usize, usize)> = (0..cfg.num_hidden_layers)
            .map(|layer_idx| {
                let layer_type = cfg
                    .layer_types
                    .get(layer_idx)
                    .cloned()
                    .unwrap_or_else(|| "sliding_attention".to_string());
                let (head_dim, num_kv_heads) = cfg.layer_override(layer_idx);
                (layer_type, head_dim, num_kv_heads)
            })
            .collect();

        // Dual RoPE: one table per (layer type, head_dim) pair, sized to the
        // head dim actually used by the layer. Keying by layer type alone
        // would silently reuse the first head_dim seen for a type if a
        // variant mixed head_dims within one type; for
        // `google/embeddinggemma-2` sliding is always 256 and full is
        // always 512, so this changes no behavior for that checkpoint.
        let max_seq_len = max_length.min(Self::MAX_ROPE_TABLE_LEN);
        let mut rotary_embs: HashMap<(String, usize), Arc<RotaryEmbedding>> = HashMap::new();
        for (layer_type, head_dim, _num_kv_heads) in &layer_shapes {
            if rotary_embs.contains_key(&(layer_type.clone(), *head_dim)) {
                continue;
            }
            let theta = cfg.rope_theta_for(layer_type);
            let emb = Arc::new(RotaryEmbedding::new(
                theta,
                *head_dim,
                max_seq_len,
                vb.device(),
            )?);
            rotary_embs.insert((layer_type.clone(), *head_dim), emb);
        }

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let vb_l = vb_lm.pp("layers");
        for (layer_idx, (layer_type, head_dim, num_kv_heads)) in
            layer_shapes.into_iter().enumerate()
        {
            let is_sliding = TextConfig::is_sliding_layer(&layer_type)?;
            let rotary_emb = rotary_embs
                .get(&(layer_type.clone(), head_dim))
                .cloned()
                .ok_or_else(|| {
                    candle_core::Error::Msg(format!("unknown layer type {layer_type}"))
                })?;
            let layer = EncoderLayer::new(
                rotary_emb,
                cfg,
                head_dim,
                num_kv_heads,
                is_sliding,
                vb_l.pp(layer_idx),
            )?;
            layers.push(layer)
        }

        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb_lm.pp("norm"))?;
        let embedding_projection = linear(
            cfg.hidden_size,
            cfg.embedding_dim,
            false,
            vb_lm.pp("embedding_projection"),
        )?;

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            ple,
            embedding_projection,
            device: vb.device().clone(),
            dtype: vb.dtype(),
            hidden_size: cfg.hidden_size,
            sliding_window: cfg.sliding_window,
            mask_cache: HashMap::new(),
        })
    }

    /// Padding-free additive attention bias `[T, T]` for EG2's bidirectional
    /// attention: `0.0` everywhere, or `-inf` outside the symmetric band
    /// `|i - j| < window` for sliding-attention layers. Computed with
    /// `arange` + broadcasting (no per-element host loop) and cached per
    /// distinct sequence length; a cached hit is a plain clone.
    ///
    /// Note the window semantics: transformers masks when `|i - j| >
    /// sliding_window`, i.e. the band is inclusive of both edges. Callers pass
    /// `sliding_window + 1` as `window` because this helper masks at
    /// `|i - j| >= window`.
    fn base_mask(&mut self, tgt_len: usize, window: Option<usize>) -> Result<Tensor> {
        let key = (tgt_len, window);
        if let Some(cached) = self.mask_cache.get(&key) {
            // Cached in F32; convert on the way out, as the build path does.
            return cached.to_dtype(self.dtype);
        }
        let q = Tensor::arange(0i64, tgt_len as i64, &self.device)?
            .unsqueeze(1)?
            .to_dtype(DType::F32)?; // [T, 1]
        let k = Tensor::arange(0i64, tgt_len as i64, &self.device)?
            .unsqueeze(0)?
            .to_dtype(DType::F32)?; // [1, T]
        let bias = match window {
            Some(w) => {
                let in_band = q.broadcast_sub(&k)?.abs()?.lt(w as f64)?;
                let zeros = Tensor::zeros((tgt_len, tgt_len), DType::F32, &self.device)?;
                let neg_inf = Tensor::full(f32::NEG_INFINITY, (tgt_len, tgt_len), &self.device)?;
                in_band.where_cond(&zeros, &neg_inf)?
            }
            None => Tensor::zeros((tgt_len, tgt_len), DType::F32, &self.device)?,
        };
        // Bound the cache by bytes, not entries: a cached F32 bias is
        // `4 * T^2` bytes (268 MB at T=8192), so an entry-count cap
        // would still retain gigabytes over a long run of distinct
        // lengths. Clear before inserting when over budget.
        const MAX_MASK_CACHE_BYTES: usize = 1 << 30; // 1 GiB
        let cached_bytes: usize = self
            .mask_cache
            .keys()
            .map(|(len, _)| 4 * len.saturating_mul(*len))
            .sum();
        if cached_bytes + 4 * tgt_len.saturating_mul(tgt_len) > MAX_MASK_CACHE_BYTES {
            self.mask_cache.clear();
        }
        self.mask_cache.insert(key, bias.clone());
        bias.to_dtype(self.dtype)
    }

    /// Additive attention bias `[B, 1, T, T]` for EG2's bidirectional
    /// attention: a token may attend to every non-padding token, and
    /// sliding-attention layers are additionally restricted to the band
    /// from [`Self::base_mask`]. The padding-free case is a broadcast view
    /// of the cached base mask; sliding layers on the banded path ignore
    /// it (see `padding_free` in [`Self::forward`]) and build their own
    /// band per tile.
    fn bidirectional_mask(
        &mut self,
        attention_mask: Option<&Tensor>,
        b_size: usize,
        tgt_len: usize,
        window: Option<usize>,
    ) -> Result<Tensor> {
        let base = self.base_mask(tgt_len, window)?; // [T, T]
        match attention_mask {
            None => base
                .unsqueeze(0)?
                .unsqueeze(0)?
                .broadcast_as((b_size, 1, tgt_len, tgt_len)),
            Some(am) => {
                // -inf on padding keys, broadcast over query positions.
                let real = am.to_dtype(DType::F32)?.unsqueeze(1)?; // [B, 1, T]
                let zeros = Tensor::zeros((1,), DType::F32, &self.device)?
                    .broadcast_as((b_size, 1, tgt_len))?;
                let neg_inf = Tensor::full(f32::NEG_INFINITY, (1,), &self.device)?
                    .broadcast_as((b_size, 1, tgt_len))?;
                let pad_bias = real.ne(0.0)?.where_cond(&zeros, &neg_inf)?; // [B, 1, T]
                                                                            // `base` is in model dtype; binary ops require matching
                                                                            // dtypes, so convert before adding rather than
                                                                            // converting the finished mask.
                base.broadcast_add(&pad_bias.to_dtype(self.dtype)?)?
                    .unsqueeze(1)
            }
        }
    }

    /// Forward pass. Returns the projected hidden states `[b, s, embedding_dim]`
    /// (mean pooling + L2 normalization happen in the embedder).
    pub fn forward(
        &mut self,
        input_ids: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b_size, seq_len) = input_ids.dims2()?;
        // No padding in the caller's mask. `Model::forward` synthesizes
        // sliding/full biases for `seq_len > 1`, so layers cannot tell
        // padding-free from padded by inspecting `attention_mask` alone;
        // this flag carries that fact down to `attend`, where
        // `attend_banded` may ignore the synthesized mask.
        let padding_free = attention_mask.is_none();
        // Padding-free only: the full-attention bias is all zeros, a no-op
        // in every attention path, so skip building it. The sliding bias
        // is skipped only when every sliding layer takes the banded path
        // (same gate as `attend`, derived from the layers themselves);
        // other paths still need it. Padded calls build both masks as
        // before, since the bias carries the padding information. The
        // `cfg!` mirrors `attend`'s `#[cfg(feature = "metal")]` gate:
        // without it, candle Metal enabled directly (without this
        // crate's `metal` feature) would drop the mask while
        // `attend_banded` is compiled out.
        let sliding_banded = cfg!(feature = "metal")
            && padding_free
            && self.device.is_metal()
            && self.dtype == DType::BF16
            && seq_len > self.sliding_window + 1
            && self
                .layers
                .iter()
                .filter(|layer| layer.is_sliding)
                .all(|layer| layer.self_attn.head_dim <= 256);
        let (full_mask, sliding_mask) = if seq_len <= 1 {
            (None, None)
        } else if padding_free {
            (
                None,
                if sliding_banded {
                    None
                } else {
                    Some(self.bidirectional_mask(
                        None,
                        b_size,
                        seq_len,
                        Some(self.sliding_window + 1),
                    )?)
                },
            )
        } else {
            (
                Some(self.bidirectional_mask(attention_mask, b_size, seq_len, None)?),
                Some(self.bidirectional_mask(
                    attention_mask,
                    b_size,
                    seq_len,
                    Some(self.sliding_window + 1),
                )?),
            )
        };
        let xs = self.embed_tokens.forward(input_ids)?;
        // EG2 scales token embeddings by sqrt(hidden_size).
        let mut xs = (xs * (self.hidden_size as f64).sqrt())?;

        // Per-layer PLE inputs derive from the input embeddings alone,
        // so keep the embeddings (a handle clone, no data copy) and
        // compute each layer's input on demand in the loop below —
        // never materializing all layers' inputs at once.
        let inputs_embeds = xs.clone();
        // The device handle is cloned up front: the layer loop borrows
        // `self.layers` mutably, so `&self` is unavailable inside it.
        let pool_device = self.device.clone();

        for (i, layer) in self.layers.iter_mut().enumerate() {
            let mask = if layer.is_sliding {
                sliding_mask.as_ref()
            } else {
                full_mask.as_ref()
            };
            let per_layer_input = self.ple.forward_layer(&inputs_embeds, i)?;
            let is_sliding = layer.is_sliding;
            xs = layer.forward(&xs, &per_layer_input, mask, padding_free)?;
            if !is_sliding {
                // Full-attention layers hold the largest transient
                // buffers (scores/probs); drop them from the pool
                // before the next layer allocates.
                sync_metal_pool(&pool_device);
            }
        }

        let xs = xs.apply(&self.norm)?;
        xs.apply(&self.embedding_projection)
    }
}

/// On Metal, wait for queued work and drop unused buffers from
/// candle's Metal buffer pool (allocations are power-of-two rounded
/// and retained until a synchronize, so without this the pool's
/// high-water mark accumulates across phases of a long forward).
/// No-op elsewhere.
#[cfg(feature = "metal")]
fn sync_metal_pool(device: &Device) {
    let _ = device.synchronize();
}

#[cfg(not(feature = "metal"))]
fn sync_metal_pool(_device: &Device) {}

/// Documented context window of `google/embeddinggemma-2` (model card spec
/// table). `max_length` is validated against it; RoPE tables are sized to
/// the resolved `max_length`, capped at `Model::MAX_ROPE_TABLE_LEN`.
const CONTEXT_WINDOW: usize = 8192;

fn map_err<E: std::fmt::Display>(err: E) -> candle_core::Error {
    candle_core::Error::Msg(err.to_string())
}

/// A task-prompt embedding model on the candle backend: the EmbeddingGemma 2
/// text tower, loaded from a Hugging Face repo.
///
/// `embed` embeds raw text (the model's sentence-transformers default,
/// `default_prompt_name: null`). Task prompts — the named prefixes shipped
/// in the repo's `config_sentence_transformers.json`, e.g. `"SearchQuery"`
/// or `"Document"` — are available through `embed_with_prompt` only.
///
/// Prompted embeddings are reachable only on this concrete type, not
/// through any generic interface (fastembed candle embedders are
/// standalone structs with no shared trait).
///
/// Float16 is rejected at load time: the model's activation range exceeds
/// float16's dynamic range, producing NaN or silently degraded
/// embeddings. Use BF16 or F32 instead.
///
/// Embeddings are the mean of the per-token projected states, grouped
/// by exact token length so no padding is ever pooled, L2-normalized,
/// so each vector has unit length. `embed` / `embed_with_prompt` take
/// `&self` and serialize on the model's `RwLock`, so concurrent calls
/// on one embedder are safe.
pub struct EmbeddingGemma2TextEmbedding {
    /// `Model::forward` takes `&mut self` while `embed` takes `&self`.
    model: std::sync::RwLock<Model>,
    cfg: Config,
    tokenizer: Tokenizer,
    device: Device,
    max_length: usize,
    truncation: TruncationParams,
    batch_size: usize,
    /// Length of the vectors `embed` returns; `embedding_dim` (768)
    /// unless shortened with `with_output_dim` (MRL truncation).
    output_dim: usize,
    /// Task prompt map from `config_sentence_transformers.json` (empty if the
    /// repo does not ship one).
    prompts: HashMap<String, String>,
}

impl EmbeddingGemma2TextEmbedding {
    /// Load the EmbeddingGemma 2 checkpoint (`config.json`, `tokenizer.json`,
    /// safetensors) from a Hugging Face repo. `dtype` applies to the weights.
    /// `max_length` must be in `1..=8192` (the documented context window) and
    /// sizes the RoPE tables and truncation.
    pub fn from_hf(
        repo_id: &str,
        device: &Device,
        dtype: DType,
        max_length: usize,
    ) -> Result<Self> {
        match dtype {
            DType::F32 | DType::BF16 => {}
            DType::F16 => {
                return Err(Error::Msg(
                    "EmbeddingGemma 2 does not support float16: activations exceed float16's \
                     dynamic range, producing NaN or silently degraded embeddings. \
                     Use BF16 or F32 instead."
                        .into(),
                ));
            }
            other => {
                return Err(Error::Msg(format!(
                    "EmbeddingGemma 2 only supports BF16 or F32, got {other:?}"
                )));
            }
        }
        if !(1..=CONTEXT_WINDOW).contains(&max_length) {
            return Err(Error::Msg(format!(
                "EmbeddingGemma 2 max_length must be 1..={CONTEXT_WINDOW} (the model \
                 card's documented context window), got {max_length}"
            )));
        }

        let repo =
            crate::common::pull_from_hf(repo_id.to_string(), crate::get_cache_dir().into(), true)
                .map_err(map_err)?;
        let cfg_path = repo.get("config.json").map_err(map_err)?;
        let cfg_bytes = std::fs::read(&cfg_path).map_err(map_err)?;
        let cfg: Config = serde_json::from_slice(&cfg_bytes).map_err(map_err)?;

        let weight_files = crate::common::safetensors_weight_files(&repo)
            .map_err(|e| candle_core::Error::Msg(crate::common::error_with_cause(e)))?;
        // The checkpoint bundles vision/audio towers alongside the text
        // tower; mmap is lazy and `VarBuilder` has no key-filtering API, so
        // load everything and simply never touch the tower tensors.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&weight_files, dtype, device)? };
        let model = Model::new(&cfg, vb, max_length)?;

        let tok_path = repo.get("tokenizer.json").map_err(map_err)?;
        let tokenizer = tokenizers::from_file(&tok_path).map_err(map_err)?;
        let truncation = crate::common::truncation_to(&tokenizer, max_length).map_err(map_err)?;
        let embedding_dim = cfg.text_config.embedding_dim;

        Ok(Self {
            model: std::sync::RwLock::new(model),
            cfg,
            tokenizer,
            device: device.clone(),
            max_length,
            truncation,
            batch_size: 32,
            output_dim: embedding_dim,
            prompts: Self::load_prompts(&repo, repo_id)?,
        })
    }

    /// Load the sentence-transformers task prompt map. A download failure is
    /// warned about and yields an empty map (prompts unavailable); a
    /// read/parse failure is an error. A missing `prompts` key is an empty
    /// map.
    fn load_prompts(
        repo: &crate::common::HubRepo,
        repo_id: &str,
    ) -> Result<HashMap<String, String>> {
        let path = match repo.get("config_sentence_transformers.json") {
            Ok(path) => path,
            Err(err) => {
                eprintln!(
                    "failed to download config_sentence_transformers.json for {repo_id}; \
                     task prompts will be unavailable: {err}"
                );
                return Ok(HashMap::new());
            }
        };
        let bytes = std::fs::read(&path).map_err(map_err)?;
        Self::parse_prompts(&bytes)
    }

    /// Parse the `prompts` map from a `config_sentence_transformers.json`
    /// payload. Non-string prompt values are skipped (the loader is
    /// lenient here by design); a missing `prompts` key yields an empty
    /// map, while malformed JSON is an error.
    fn parse_prompts(bytes: &[u8]) -> Result<HashMap<String, String>> {
        let json: serde_json::Value = serde_json::from_slice(bytes).map_err(map_err)?;
        let mut prompts = HashMap::new();
        if let Some(map) = json.get("prompts").and_then(|p| p.as_object()) {
            for (name, prefix) in map {
                if let Some(prefix) = prefix.as_str() {
                    prompts.insert(name.clone(), prefix.to_string());
                }
            }
        }
        Ok(prompts)
    }

    /// Texts embedded per forward pass. Texts are grouped by exact token
    /// length (no padding), so each forward pass sees at most this many
    /// texts, all of the same length. Values below 1 are clamped to 1.
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    /// Return vectors of `dim` numbers: each vector's leading `dim`
    /// dimensions, L2-normalized again. EmbeddingGemma 2 is trained with
    /// Matryoshka Representation Learning, so shorter prefixes still work;
    /// the model card lists 768, 512, 256 and 128 as the supported
    /// dimensions, and any `dim` in `128..=768` is accepted but other
    /// values are unbenchmarked. `dim` equal to the embedding dimension
    /// (768) gives the full vectors unchanged. Queries and documents must
    /// share a dimension.
    pub fn with_output_dim(mut self, dim: usize) -> Result<Self> {
        // Check against the full embedding dimension, not the current
        // `output_dim`: callers may shrink and later grow the size again
        // without reloading the model.
        if !(128..=self.cfg.text_config.embedding_dim).contains(&dim) {
            return Err(Error::Msg(format!(
                "output dim {dim} must be between 128 and the embedding dimension {}",
                self.cfg.text_config.embedding_dim
            )));
        }
        self.output_dim = dim;
        Ok(self)
    }

    /// The length of the vectors `embed` returns.
    pub fn output_dim(&self) -> usize {
        self.output_dim
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn max_length(&self) -> usize {
        self.max_length
    }

    /// Embed texts in order, returning unit-norm vectors of
    /// [`Self::output_dim`] floats (768 unless shortened with
    /// [`Self::with_output_dim`]). No task prompt is applied.
    pub fn embed<S: AsRef<str>>(&self, texts: &[S]) -> Result<Vec<Vec<f32>>> {
        self.embed_with_prompt(texts, None)
    }

    /// Embed texts with an optional task prompt, keyed by name in the repo's
    /// `config_sentence_transformers.json` prompt map (e.g. `"SearchQuery"`
    /// or `"Document"`). The prompt prefix is prepended to every text before
    /// tokenization, matching sentence-transformers' `prompt_name` behavior.
    /// An unknown prompt name is an error. `None` embeds raw text.
    pub fn embed_with_prompt<S: AsRef<str>>(
        &self,
        texts: &[S],
        prompt_name: Option<&str>,
    ) -> Result<Vec<Vec<f32>>> {
        let prefix = match prompt_name {
            Some(name) => self
                .prompts
                .get(name)
                .ok_or_else(|| Error::Msg(format!("unknown prompt name '{name}'")))?
                .clone(),
            None => String::new(),
        };
        self.embed_with_prompt_text(texts, &prefix)
    }

    /// Embed texts with a raw prompt `prefix` prepended to every text
    /// before tokenization, mirroring sentence-transformers' `prompt=`
    /// argument. Use this for document variants the prompt map cannot
    /// express, e.g. titled documents: `title: {title} | text: ` (the
    /// named `"Document"` prompt always uses `title: none`). An empty
    /// prefix embeds raw text.
    pub fn embed_with_prompt_text<S: AsRef<str>>(
        &self,
        texts: &[S],
        prefix: &str,
    ) -> Result<Vec<Vec<f32>>> {
        if prefix.is_empty() {
            return self.embed_inner(texts);
        }
        let prefixed: Vec<String> = texts
            .iter()
            .map(|t| format!("{prefix}{}", t.as_ref()))
            .collect();
        let refs: Vec<&str> = prefixed.iter().map(String::as_str).collect();
        self.embed_inner(&refs)
    }

    fn embed_inner<S: AsRef<str>>(&self, texts: &[S]) -> Result<Vec<Vec<f32>>> {
        let inputs: Vec<&str> = texts.iter().map(AsRef::as_ref).collect();
        // Padding is handled manually below, so the tokenizer's own padding is off.
        let options =
            crate::common::encode_options(Override::Off, Override::With(self.truncation.clone()));
        let encodings = self
            .tokenizer
            .encode(inputs, &options)
            .wait()
            .map_err(map_err)?;
        // Group by exact token length: every row in a forward pass has the
        // same length, so no padding is needed and the model takes
        // `attention_mask: None` (all-real). RoPE scores depend only on
        // relative positions, so this is equivalent to a left-padded
        // batch of the same texts; the batch-invariance goldens guard
        // the claim.
        let mut groups: std::collections::BTreeMap<usize, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (i, e) in encodings.iter().enumerate() {
            groups.entry(e.ids().len()).or_default().push(i);
        }
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); encodings.len()];
        for (seq, idxs) in &groups {
            require_nonempty_encoding(*seq)?;
            for chunk in idxs.chunks(self.batch_size) {
                let batch = chunk.len();
                let mut ids = Vec::with_capacity(batch * seq);
                for &i in chunk {
                    ids.extend_from_slice(encodings[i].ids());
                }
                let input_ids = Tensor::from_vec(ids, (batch, *seq), &self.device)?;
                let hidden = self
                    .model
                    .write()
                    .map_err(|_| Error::Msg("model lock poisoned".into()))?
                    .forward(&input_ids, None)?
                    .to_dtype(DType::F32)?;
                let pooled = hidden.mean(1)?;
                let norm = pooled.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
                for (row, &i) in pooled
                    .broadcast_div(&norm)?
                    .to_vec2::<f32>()?
                    .iter()
                    .zip(chunk)
                {
                    out[i] = if self.output_dim < row.len() {
                        // MRL truncation: keep the leading dimensions and
                        // re-normalize; slicing a unit vector does not
                        // preserve unit length.
                        let truncated = &row[..self.output_dim];
                        let norm: f32 = truncated.iter().map(|x| x * x).sum::<f32>().sqrt();
                        truncated.iter().map(|x| x / norm).collect()
                    } else {
                        row.clone()
                    };
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Loader smoke test: loads the real checkpoint once and forwards a
    /// left-padded 2-sequence batch through `embed`, asserting the shape
    /// and finite, unit-norm values. Also pins the V7 truncation-strategy
    /// assumption: `common::truncation_to` must yield `LongestFirst` under
    /// tokenizers 1.0.
    #[cfg(feature = "hf-hub")]
    #[test]
    fn test_embeddinggemma2_loader_smoke() {
        let embedder = EmbeddingGemma2TextEmbedding::from_hf(
            "google/embeddinggemma-2",
            &Device::Cpu,
            DType::F32,
            8192,
        )
        .expect("failed to load google/embeddinggemma-2");
        assert_eq!(
            embedder.truncation.strategy,
            tokenizers::TruncationStrategy::LongestFirst
        );
        let embeddings = embedder
            .embed(&["Hello, world!", "I am a rust programmer now"])
            .unwrap();
        assert_eq!(embeddings.len(), 2);
        for emb in &embeddings {
            assert_eq!(emb.len(), 768);
            let norm: f32 = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!(emb.iter().all(|v| v.is_finite()));
            assert!((norm - 1.0).abs() < 1e-5, "norm {norm}");
        }
    }

    /// The dual-RoPE tables (theta=1e4 sliding vs theta=1e6 full) must
    /// differ. Behavioral proxies don't actually exercise dual-theta RoPE;
    /// the golden embedding tests are the real coverage.
    #[test]
    fn test_zero_token_encoding_is_error() {
        assert!(require_nonempty_encoding(0).is_err());
        assert!(require_nonempty_encoding(1).is_ok());
        assert!(require_nonempty_encoding(2).is_ok());
    }

    #[test]
    fn test_embeddinggemma2_dual_rope_tables_differ() {
        let dev = Device::Cpu;
        let sliding = RotaryEmbedding::new(10_000.0, 256, 64, &dev).unwrap();
        let full = RotaryEmbedding::new(1_000_000.0, 256, 64, &dev).unwrap();
        let sliding_cos = sliding.cos.to_vec2::<f32>().unwrap();
        let full_cos = full.cos.to_vec2::<f32>().unwrap();
        assert_ne!(sliding_cos, full_cos);
    }

    #[test]
    fn test_embeddinggemma2_is_sliding_layer_rejects_unknown() {
        assert!(TextConfig::is_sliding_layer("sliding_attention").unwrap());
        assert!(!TextConfig::is_sliding_layer("full_attention").unwrap());
        for unknown in [
            "sliding-attention",
            "chunked_attention",
            "",
            "SLIDING_ATTENTION",
        ] {
            assert!(
                TextConfig::is_sliding_layer(unknown).is_err(),
                "{unknown:?} must be rejected"
            );
        }
    }

    #[test]
    fn test_embeddinggemma2_parse_prompts() {
        let valid = br#"{"prompts": {"SearchQuery": "task: search result | query: ", "Document": "title: none | text: "}, "default_prompt_name": null}"#;
        let prompts = EmbeddingGemma2TextEmbedding::parse_prompts(valid).unwrap();
        assert_eq!(prompts["SearchQuery"], "task: search result | query: ");
        assert_eq!(prompts["Document"], "title: none | text: ");

        // Missing `prompts` key -> empty map (no prompts available).
        let none = EmbeddingGemma2TextEmbedding::parse_prompts(br#"{"default_prompt_name": null}"#)
            .unwrap();
        assert!(none.is_empty());

        // Non-string values are skipped, not fatal.
        let mixed = br#"{"prompts": {"Good": "prefix: ", "Bad": 42, "AlsoBad": null}}"#;
        let prompts = EmbeddingGemma2TextEmbedding::parse_prompts(mixed).unwrap();
        assert_eq!(prompts.len(), 1);
        assert_eq!(prompts["Good"], "prefix: ");

        assert!(EmbeddingGemma2TextEmbedding::parse_prompts(b"{not json").is_err());
    }

    // EG2 architecture constants from config.json (`text_config`), used by
    // the PLE shape test below.
    const HIDDEN_SIZE: usize = 512; // == hidden_size_per_layer_input
    const INTERMEDIATE_SIZE: usize = 2048;
    const NUM_ATTENTION_HEADS: usize = 4;
    const NUM_KV_HEADS: usize = 2;
    const NUM_LAYERS: usize = 24;
    const HEAD_DIM: usize = 256;
    const RMS_NORM_EPS: f64 = 1e-6;
    const VOCAB_SIZE: usize = 262_144; // max_position_embeddings is the same
    const SLIDING_WINDOW: usize = 512;
    const EMBEDDING_DIM: usize = 768;

    /// PLE per-layer inputs have shape `[b, s, num_layers, hidden_per_layer]`
    /// (here `[2, 4, 24, 512]` with random weights).
    #[test]
    fn test_embeddinggemma2_ple_shape() {
        let dev = Device::Cpu;
        let hidden = HIDDEN_SIZE;
        let num_layers = NUM_LAYERS;
        let mut tensors = std::collections::HashMap::new();
        tensors.insert(
            "per_layer_model_projection.weight".to_string(),
            Tensor::rand(0f32, 1e-2, (num_layers * hidden, hidden), &dev).unwrap(),
        );
        tensors.insert(
            "per_layer_projection_norm.weight".to_string(),
            Tensor::ones(hidden, DType::F32, &dev).unwrap(),
        );
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &dev);
        let cfg = TextConfig {
            attention_bias: false,
            head_dim: HEAD_DIM,
            hidden_activation: candle_nn::Activation::GeluPytorchTanh,
            hidden_size: hidden,
            intermediate_size: INTERMEDIATE_SIZE,
            num_attention_heads: NUM_ATTENTION_HEADS,
            num_hidden_layers: num_layers,
            num_key_value_heads: NUM_KV_HEADS,
            rms_norm_eps: RMS_NORM_EPS,
            vocab_size: VOCAB_SIZE,
            max_position_embeddings: VOCAB_SIZE,
            sliding_window: SLIDING_WINDOW,
            layer_types: vec!["sliding_attention".to_string(); num_layers],
            per_layer_config: Default::default(),
            rope_parameters: Default::default(),
            hidden_size_per_layer_input: hidden,
            embedding_dim: EMBEDDING_DIM,
        };
        let ple = PLE::new(&cfg, vb).unwrap();
        let xs = Tensor::rand(0f32, 1.0, (2, 4, hidden), &dev).unwrap();
        // One layer at a time (as `Model::forward` does): each layer's
        // input is `[b, s, hidden]`, and the layers partition the
        // projection weight's rows.
        for layer_idx in [0, num_layers / 2, num_layers - 1] {
            let per_layer = ple.forward_layer(&xs, layer_idx).unwrap();
            assert_eq!(per_layer.dims(), &[2, 4, hidden]);
        }
    }

    /// `attend_banded` must agree with dense SDPA under the explicit
    /// band mask for the same random-weight sliding layer, exercising
    /// the `padding_free` gate, the fused norm+RoPE path, and
    /// `attend_banded`'s `narrow` views into `sdpa_bthd`. No model
    /// download. The (1, 600) case is two edge tiles; (2, 2048) adds
    /// interior tiles (gathered from both sides) and a second batch
    /// row, exercising the per-batch strides.
    #[cfg(feature = "metal")]
    #[test]
    fn test_embeddinggemma2_banded_matches_dense_sdpa() {
        let dev = Device::new_metal(0).unwrap();
        let bf16_rand = |shape: &[usize]| {
            Tensor::rand(0f32, 1e-2, shape, &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
        };
        let mut tensors = std::collections::HashMap::new();
        tensors.insert(
            "q_proj.weight".to_string(),
            bf16_rand(&[NUM_ATTENTION_HEADS * HEAD_DIM, HIDDEN_SIZE]),
        );
        tensors.insert(
            "k_proj.weight".to_string(),
            bf16_rand(&[NUM_KV_HEADS * HEAD_DIM, HIDDEN_SIZE]),
        );
        tensors.insert(
            "v_proj.weight".to_string(),
            bf16_rand(&[NUM_KV_HEADS * HEAD_DIM, HIDDEN_SIZE]),
        );
        tensors.insert(
            "o_proj.weight".to_string(),
            bf16_rand(&[HIDDEN_SIZE, NUM_ATTENTION_HEADS * HEAD_DIM]),
        );
        tensors.insert(
            "q_norm.weight".to_string(),
            Tensor::ones(HEAD_DIM, DType::BF16, &dev).unwrap(),
        );
        tensors.insert(
            "k_norm.weight".to_string(),
            Tensor::ones(HEAD_DIM, DType::BF16, &dev).unwrap(),
        );
        let vb = VarBuilder::from_tensors(tensors, DType::BF16, &dev);
        let cfg = TextConfig {
            attention_bias: false,
            head_dim: HEAD_DIM,
            hidden_activation: candle_nn::Activation::GeluPytorchTanh,
            hidden_size: HIDDEN_SIZE,
            intermediate_size: INTERMEDIATE_SIZE,
            num_attention_heads: NUM_ATTENTION_HEADS,
            num_hidden_layers: NUM_LAYERS,
            num_key_value_heads: NUM_KV_HEADS,
            rms_norm_eps: RMS_NORM_EPS,
            vocab_size: VOCAB_SIZE,
            max_position_embeddings: VOCAB_SIZE,
            sliding_window: SLIDING_WINDOW,
            layer_types: vec!["sliding_attention".to_string(); NUM_LAYERS],
            per_layer_config: Default::default(),
            rope_parameters: Default::default(),
            hidden_size_per_layer_input: HIDDEN_SIZE,
            embedding_dim: EMBEDDING_DIM,
        };
        let rotary_emb = Arc::new(RotaryEmbedding::new(10_000.0, HEAD_DIM, 2048, &dev).unwrap());
        let attn = Attention::new(rotary_emb, &cfg, HEAD_DIM, NUM_KV_HEADS, vb).unwrap();
        for (batch, seq) in [(1usize, 600usize), (2usize, 2048usize)] {
            let xs = Tensor::rand(0f32, 1.0, (batch, seq, HIDDEN_SIZE), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            // Padding-free: `attend_banded` builds the band per tile.
            let banded = attn.forward(&xs, None, true, true).unwrap();
            // Explicit band mask, not padding-free: dense SDPA path.
            let mask = band_mask(0, seq, 0, seq, SLIDING_WINDOW, &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
                .broadcast_as((batch, 1, seq, seq))
                .unwrap();
            let dense = attn.forward(&xs, Some(&mask), true, false).unwrap();
            assert_eq!(banded.dims(), dense.dims());
            let a = banded
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let b = dense
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            let cosine = dot / (na * nb);
            assert!(
                cosine > 0.999,
                "banded vs dense SDPA cosine {cosine} at batch {batch}, seq {seq}"
            );
        }
    }

    /// Pins the `FULL_ATTENTION_CHUNK` (256) seam: `attend_chunked` must
    /// match `attend_dense` at and around the block boundary (255/256/257,
    /// two blocks 512/513, and a multi-block 600). Both paths are plain
    /// tensor ops, so this runs on CPU under the bare `embeddinggemma-2`
    /// feature. q/k/v are fed already head-repeated, as `attend` passes
    /// them after `repeat_kv`.
    #[test]
    fn test_embeddinggemma2_chunked_matches_dense() {
        let dev = Device::Cpu;
        for dtype in [DType::F32, DType::BF16] {
            let rand_in = |shape: &[usize]| {
                Tensor::rand(0f32, 1e-2, shape, &dev)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
            };
            let mut tensors = std::collections::HashMap::new();
            tensors.insert(
                "q_proj.weight".to_string(),
                rand_in(&[NUM_ATTENTION_HEADS * HEAD_DIM, HIDDEN_SIZE]),
            );
            tensors.insert(
                "k_proj.weight".to_string(),
                rand_in(&[NUM_KV_HEADS * HEAD_DIM, HIDDEN_SIZE]),
            );
            tensors.insert(
                "v_proj.weight".to_string(),
                rand_in(&[NUM_KV_HEADS * HEAD_DIM, HIDDEN_SIZE]),
            );
            tensors.insert(
                "o_proj.weight".to_string(),
                rand_in(&[HIDDEN_SIZE, NUM_ATTENTION_HEADS * HEAD_DIM]),
            );
            tensors.insert(
                "q_norm.weight".to_string(),
                Tensor::ones(HEAD_DIM, dtype, &dev).unwrap(),
            );
            tensors.insert(
                "k_norm.weight".to_string(),
                Tensor::ones(HEAD_DIM, dtype, &dev).unwrap(),
            );
            let vb = VarBuilder::from_tensors(tensors, dtype, &dev);
            let cfg = TextConfig {
                attention_bias: false,
                head_dim: HEAD_DIM,
                hidden_activation: candle_nn::Activation::GeluPytorchTanh,
                hidden_size: HIDDEN_SIZE,
                intermediate_size: INTERMEDIATE_SIZE,
                num_attention_heads: NUM_ATTENTION_HEADS,
                num_hidden_layers: NUM_LAYERS,
                num_key_value_heads: NUM_KV_HEADS,
                rms_norm_eps: RMS_NORM_EPS,
                vocab_size: VOCAB_SIZE,
                max_position_embeddings: VOCAB_SIZE,
                sliding_window: SLIDING_WINDOW,
                layer_types: vec!["full_attention".to_string(); NUM_LAYERS],
                per_layer_config: Default::default(),
                rope_parameters: Default::default(),
                hidden_size_per_layer_input: HIDDEN_SIZE,
                embedding_dim: EMBEDDING_DIM,
            };
            let rotary_emb =
                Arc::new(RotaryEmbedding::new(1_000_000.0, HEAD_DIM, 1024, &dev).unwrap());
            let attn = Attention::new(rotary_emb, &cfg, HEAD_DIM, NUM_KV_HEADS, vb).unwrap();
            let tol = match dtype {
                DType::BF16 => 1e-2,
                _ => 1e-5,
            };
            for q_len in [255usize, 256, 257, 512, 513, 600] {
                let q = rand_in(&[1, NUM_ATTENTION_HEADS, q_len, HEAD_DIM]);
                let k = rand_in(&[1, NUM_ATTENTION_HEADS, q_len, HEAD_DIM]);
                let v = rand_in(&[1, NUM_ATTENTION_HEADS, q_len, HEAD_DIM]);
                let chunked = attn
                    .attend_chunked(1, q_len, q.clone(), k.clone(), v.clone(), None)
                    .unwrap();
                let dense = attn.attend_dense(1, q_len, q, k, v, None).unwrap();
                assert_eq!(chunked.dims(), dense.dims(), "{dtype:?} q_len {q_len}");
                let a = chunked
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let b = dense
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let max_diff = a
                    .iter()
                    .zip(&b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f32, f32::max);
                assert!(
                    max_diff < tol,
                    "{dtype:?} q_len {q_len}: max abs diff {max_diff} >= {tol}"
                );
            }
        }
    }

    /// Regression test for the padding path: `Model::forward` with
    /// a padding mask on Metal BF16 must (a) not error on the mask dtype
    /// and (b) not take the banded path, which builds its own band mask
    /// and has no place for padding. Real positions of a padded row must
    /// match the same row forwarded with an all-real mask. The prefix
    /// length (600) is past the `T > sliding_window + 1` banded gate, so
    /// the prefix arm goes through `attend_banded` and the padded arm
    /// through dense SDPA with the mask.
    #[cfg(all(feature = "metal", feature = "hf-hub"))]
    #[test]
    fn test_embeddinggemma2_padded_forward_matches_all_real() {
        let device = Device::new_metal(0).unwrap();
        let embedder = EmbeddingGemma2TextEmbedding::from_hf(
            "google/embeddinggemma-2",
            &device,
            DType::BF16,
            8192,
        )
        .expect("failed to load google/embeddinggemma-2");
        let (seq, real) = (700usize, 600usize);
        let mut ids = Vec::with_capacity(2 * seq);
        let mut mask = Vec::with_capacity(2 * seq);
        for row in 0..2 {
            for j in 0..seq {
                let padded = row == 1 && j >= real;
                ids.push(if padded {
                    0
                } else {
                    ((j * 17 + 31) % 100_000) as u32
                });
                mask.push(if padded { 0u32 } else { 1 });
            }
        }
        let input_ids = Tensor::from_vec(ids.clone(), (2, seq), &device).unwrap();
        let attention_mask = Tensor::from_vec(mask, (2, seq), &device).unwrap();
        let padded = embedder
            .model
            .write()
            .unwrap()
            .forward(&input_ids, Some(&attention_mask))
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .reshape((2, seq * 768))
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        // The real prefix alone, forwarded with no mask (600 tokens, past
        // the banded gate): same RoPE positions, same PLE, and the same
        // attended key set, via `attend_banded` vs the padded arm's dense
        // SDPA.
        let prefix_ids = Tensor::from_vec(ids[..real].to_vec(), (1, real), &device).unwrap();
        let all_real = embedder
            .model
            .write()
            .unwrap()
            .forward(&prefix_ids, None)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .reshape((1, real * 768))
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert!(padded[1].iter().all(|v| v.is_finite()));
        let (a, b) = (&padded[1][..real * 768], &all_real[0]);
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        let cosine = dot / (na * nb);
        // Measured 2026: banded (prefix, T=600) vs dense SDPA (padded,
        // T=700) cosine 0.9957 on this machine. The gap is BF16
        // kernel-tiling numerics amplified over 24 layers (same-seq
        // banded-vs-dense: 0.9959, attended key sets identical), not a
        // mask difference — attending to the pad keys as real tokens
        // measures 0.836. Threshold 0.99 keeps headroom below the
        // measured value while still rejecting a mask bug by a wide
        // margin.
        assert!(cosine > 0.99, "padded vs prefix-only cosine {cosine}");
    }
}

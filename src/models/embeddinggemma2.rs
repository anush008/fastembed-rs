//! EmbeddingGemma 2 (`google/embeddinggemma-2`) text tower on candle.
//!
//! A bidirectional Gemma encoder: sliding layers (head_dim 256) and full-attention layers
//! (head_dim 512, one KV head), each with its own RoPE theta, per-layer embeddings (PLE), and a
//! final `embedding_projection`. Ported from transformers'
//! `models/embedding_gemma2/modeling_embedding_gemma2.py`. The vision and audio towers are
//! never loaded.

use std::borrow::Cow;
use std::collections::{hash_map::Entry, BTreeMap, HashMap};
use std::sync::Arc;

use candle_core::{bail, DType, Device, Error, Module, Result, Tensor, D};
use candle_nn::{linear_b as linear, Activation, Linear, VarBuilder};
use tokenizers::{Override, Tokenizer, TruncationParams};

/// The documented context window. The config's `max_position_embeddings` is 262144.
const CONTEXT_WINDOW: usize = 8192;

/// Query rows per block of eager attention, so the `[B, H, T, T]` scores never exist at once.
const QUERY_CHUNK: usize = 256;

#[derive(serde::Deserialize, Debug, Clone)]
pub struct PerLayerConfig {
    pub head_dim: usize,
    pub num_key_value_heads: usize,
}

#[derive(serde::Deserialize, Debug, Clone)]
pub struct RopeParams {
    pub rope_theta: f64,
}

/// The `text_config` section of the checkpoint's `config.json`.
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
    /// Shape overrides keyed by zero-padded layer index ("05", "11", ...).
    #[serde(default)]
    pub per_layer_config: HashMap<String, PerLayerConfig>,
    /// Keyed by layer type.
    pub rope_parameters: HashMap<String, RopeParams>,
    pub hidden_size_per_layer_input: usize,
    pub embedding_dim: usize,
}

impl TextConfig {
    /// `(head_dim, num_key_value_heads)` of a layer.
    fn layer_shape(&self, layer_idx: usize) -> (usize, usize) {
        match self.per_layer_config.get(&format!("{layer_idx:02}")) {
            Some(cfg) => (cfg.head_dim, cfg.num_key_value_heads),
            None => (self.head_dim, self.num_key_value_heads),
        }
    }

    fn is_sliding_layer(layer_type: &str) -> Result<bool> {
        match layer_type {
            "sliding_attention" => Ok(true),
            "full_attention" => Ok(false),
            other => bail!("unknown layer_type {other:?}"),
        }
    }
}

/// The checkpoint's `config.json`. Only `text_config` is used.
#[derive(serde::Deserialize, Debug, Clone)]
pub struct Config {
    pub text_config: TextConfig,
}

impl Config {
    pub fn text(&self) -> &TextConfig {
        &self.text_config
    }
}

/// RMS-normalizes the last dim in F32, as torch does, and casts back.
fn rms_normalize(x: &Tensor, eps: f64) -> Result<Tensor> {
    let dtype = x.dtype();
    let x = x.to_dtype(DType::F32)?;
    let mean_sq = x.sqr()?.mean_keepdim(D::Minus1)?;
    x.broadcast_div(&(mean_sq + eps)?.sqrt()?)?.to_dtype(dtype)
}

/// Plain RMSNorm: no Gemma `1 + weight` offset.
#[derive(Debug, Clone)]
struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    fn new(dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get(dim, "weight")?,
            eps,
        })
    }
}

impl Module for RmsNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        rms_normalize(x, self.eps)?.broadcast_mul(&self.weight)
    }
}

/// RoPE tables, kept in F32 like transformers: BF16 positions lose resolution near 8192.
#[derive(Debug, Clone)]
struct RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
}

impl RotaryEmbedding {
    fn new(rope_theta: f64, dim: usize, max_seq_len: usize, dev: &Device) -> Result<Self> {
        let inv_freq: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let inv_freq = Tensor::from_vec(inv_freq, (1, dim / 2), dev)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self {
            sin: freqs.sin()?,
            cos: freqs.cos()?,
        })
    }

    /// `(cos, sin)` for positions `0..len`, in `dtype`.
    fn tables(&self, len: usize, dtype: DType) -> Result<(Tensor, Tensor)> {
        Ok((
            self.cos.narrow(0, 0, len)?.to_dtype(dtype)?,
            self.sin.narrow(0, 0, len)?.to_dtype(dtype)?,
        ))
    }
}

/// Additive mask `[1, 1, qlen, klen]` (F32) for queries `a..a + qlen` against keys
/// `k_start..k_start + klen`: `0` where `|i - j| <= window`, `-inf` elsewhere.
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
        .unsqueeze(1)?;
    let kj = Tensor::arange(k_start as i64, (k_start + klen) as i64, dev)?
        .to_dtype(DType::F32)?
        .unsqueeze(0)?;
    let zeros = Tensor::zeros((1, 1), DType::F32, dev)?.broadcast_as((qlen, klen))?;
    let neg_inf = Tensor::full(f32::NEG_INFINITY, (1, 1), dev)?.broadcast_as((qlen, klen))?;
    qi.broadcast_sub(&kj)?
        .abs()?
        .le(window as f64)?
        .where_cond(&zeros, &neg_inf)?
        .unsqueeze(0)?
        .unsqueeze(0)
}

/// `[B, Hkv, S, D]` -> `[B, Hkv * groups, S, D]`.
fn repeat_kv(x: Tensor, groups: usize) -> Result<Tensor> {
    if groups == 1 {
        return Ok(x);
    }
    let (b, hkv, s, d) = x.dims4()?;
    x.unsqueeze(2)?
        .broadcast_as((b, hkv, groups, s, d))?
        .reshape((b, hkv * groups, s, d))
}

/// `softmax(q kᵀ + mask) v` over `[B, H, T, D]` inputs, in blocks of `QUERY_CHUNK` queries.
/// The scale is 1.0 because q and k are already normalized.
fn attend_eager(q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
    let t = q.dim(2)?;
    let k_t = k.t()?;
    let mut outs = Vec::with_capacity(t.div_ceil(QUERY_CHUNK));
    for start in (0..t).step_by(QUERY_CHUNK) {
        let len = QUERY_CHUNK.min(t - start);
        let mut scores = q.narrow(2, start, len)?.matmul(&k_t)?;
        if let Some(mask) = mask {
            scores = scores.broadcast_add(&mask.narrow(2, start, len)?)?;
        }
        outs.push(candle_nn::ops::softmax_last_dim(&scores)?.matmul(v)?);
    }
    Tensor::cat(&outs, 2)
}

/// Sliding-window attention through Metal SDPA without a `[T, T]` mask: each block of
/// `window + 1` queries attends to the keys within `window` of it. Returns `[B, T, H, D]`.
#[cfg(feature = "metal")]
fn attend_banded(q: &Tensor, k: &Tensor, v: &Tensor, window: usize) -> Result<Tensor> {
    let (b, h, t, _) = q.dims4()?;
    let tile = window + 1;
    let mut outs = Vec::with_capacity(t.div_ceil(tile));
    for start in (0..t).step_by(tile) {
        let len = tile.min(t - start);
        let k_start = start.saturating_sub(window);
        let k_len = (start + len + window).min(t) - k_start;
        let mask = band_mask(start, len, k_start, k_len, window, q.device())?
            .to_dtype(q.dtype())?
            .broadcast_as((b, h, len, k_len))?;
        outs.push(crate::models::qwen3_sdpa_bthd::sdpa_bthd(
            &q.narrow(2, start, len)?,
            &k.narrow(2, k_start, k_len)?,
            &v.narrow(2, k_start, k_len)?,
            Some(&mask),
            false,
            1.0,
        )?);
    }
    Tensor::cat(&outs, 1)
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
        let (hidden, intermediate) = (cfg.hidden_size, cfg.intermediate_size);
        Ok(Self {
            gate_proj: linear(hidden, intermediate, false, vb.pp("gate_proj"))?,
            up_proj: linear(hidden, intermediate, false, vb.pp("up_proj"))?,
            down_proj: linear(intermediate, hidden, false, vb.pp("down_proj"))?,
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
        let gate = xs.apply(&self.gate_proj)?.apply(&self.act_fn)?;
        (gate * xs.apply(&self.up_proj)?)?.apply(&self.down_proj)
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
    rms_norm_eps: f64,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    /// `Some` on sliding-window layers.
    sliding_window: Option<usize>,
    rotary_emb: Arc<RotaryEmbedding>,
}

impl Attention {
    fn new(
        rotary_emb: Arc<RotaryEmbedding>,
        cfg: &TextConfig,
        head_dim: usize,
        num_kv_heads: usize,
        sliding_window: Option<usize>,
        vb: VarBuilder,
    ) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let num_heads = cfg.num_attention_heads;
        let bias = cfg.attention_bias;
        Ok(Self {
            q_proj: linear(hidden, num_heads * head_dim, bias, vb.pp("q_proj"))?,
            k_proj: linear(hidden, num_kv_heads * head_dim, bias, vb.pp("k_proj"))?,
            v_proj: linear(hidden, num_kv_heads * head_dim, bias, vb.pp("v_proj"))?,
            o_proj: linear(num_heads * head_dim, hidden, bias, vb.pp("o_proj"))?,
            q_norm: RmsNorm::new(head_dim, cfg.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: RmsNorm::new(head_dim, cfg.rms_norm_eps, vb.pp("k_norm"))?,
            rms_norm_eps: cfg.rms_norm_eps,
            num_heads,
            num_kv_heads,
            head_dim,
            sliding_window,
            rotary_emb,
        })
    }

    /// Whether this layer runs candle's Metal SDPA. Its F32 kernels fail at these head dims and
    /// its BF16 D=512 kernel is slower than eager attention, so BF16 with D <= 256 only.
    fn uses_sdpa(&self, dtype: DType, device: &Device) -> bool {
        cfg!(feature = "metal") && device.is_metal() && dtype == DType::BF16 && self.head_dim <= 256
    }

    /// `mask` is the sliding band, needed only on the eager path and for `T > window + 1`.
    fn forward(&self, xs: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (b, t, _) = xs.dims3()?;
        let q = xs
            .apply(&self.q_proj)?
            .reshape((b, t, self.num_heads, self.head_dim))?;
        let k = xs
            .apply(&self.k_proj)?
            .reshape((b, t, self.num_kv_heads, self.head_dim))?;
        let v = xs
            .apply(&self.v_proj)?
            .reshape((b, t, self.num_kv_heads, self.head_dim))?;
        let (q, k) = self.norm_rope(&q, &k)?;
        // v_norm has no weight.
        let v = rms_normalize(&v, self.rms_norm_eps)?
            .transpose(1, 2)?
            .contiguous()?;

        #[cfg(feature = "metal")]
        if self.uses_sdpa(q.dtype(), q.device()) {
            let out = match self.sliding_window {
                Some(w) if t > w + 1 => attend_banded(&q, &k, &v, w)?,
                _ => crate::models::qwen3_sdpa_bthd::sdpa_bthd(&q, &k, &v, None, false, 1.0)?,
            };
            return out.reshape((b, t, ()))?.apply(&self.o_proj);
        }

        let groups = self.num_heads / self.num_kv_heads;
        attend_eager(&q, &repeat_kv(k, groups)?, &repeat_kv(v, groups)?, mask)?
            .transpose(1, 2)?
            .reshape((b, t, ()))?
            .apply(&self.o_proj)
    }

    /// q/k norm and RoPE on `[B, T, H, D]` inputs, returning `[B, H, T, D]`.
    fn norm_rope(&self, q: &Tensor, k: &Tensor) -> Result<(Tensor, Tensor)> {
        let t = q.dim(1)?;
        let (cos, sin) = self.rotary_emb.tables(t, q.dtype())?;

        // One fused kernel per tensor on Metal. Its F32 path fails at these shapes.
        #[cfg(feature = "metal")]
        if q.device().is_metal() && q.dtype() == DType::BF16 {
            let fused = |x: &Tensor, norm: &RmsNorm| {
                crate::models::qwen3_qk_norm_rope::rms_norm_rope_thd(
                    x,
                    &norm.weight,
                    &cos,
                    &sin,
                    norm.eps as f32,
                )?
                .transpose(1, 2)?
                .contiguous()
            };
            return Ok((fused(q, &self.q_norm)?, fused(k, &self.k_norm)?));
        }

        let eager = |x: &Tensor, norm: &RmsNorm| {
            let x = norm.forward(&x.transpose(1, 2)?)?.contiguous()?;
            candle_nn::rotary_emb::rope(&x, &cos, &sin)
        };
        Ok((eager(q, &self.q_norm)?, eager(k, &self.k_norm)?))
    }
}

/// Projection-only per-layer embeddings: each layer's extra input comes from the token
/// embeddings alone.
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
        Ok(Self {
            per_layer_model_projection: linear(
                cfg.hidden_size,
                cfg.num_hidden_layers * cfg.hidden_size_per_layer_input,
                false,
                vb.pp("per_layer_model_projection"),
            )?,
            per_layer_projection_norm: RmsNorm::new(
                cfg.hidden_size_per_layer_input,
                cfg.rms_norm_eps,
                vb.pp("per_layer_projection_norm"),
            )?,
            scale: (cfg.hidden_size as f64).powf(-0.5),
            hidden_size_per_layer_input: cfg.hidden_size_per_layer_input,
        })
    }

    /// `norm(projection(inputs_embeds) * hidden_size^-0.5)` for one layer's slice of the
    /// projection. Computing one layer at a time keeps the full
    /// `[B, T, num_layers, hidden]` tensor (6.4 GiB at B=32, T=8192) from ever existing.
    fn forward_layer(&self, inputs_embeds: &Tensor, layer_idx: usize) -> Result<Tensor> {
        let (b, s, hidden) = inputs_embeds.dims3()?;
        let n = self.hidden_size_per_layer_input;
        let weight = self
            .per_layer_model_projection
            .weight()
            .narrow(0, layer_idx * n, n)?;
        let projected = (inputs_embeds
            .reshape((b * s, hidden))?
            .matmul(&weight.t()?)?
            * self.scale)?
            .reshape((b, s, n))?;
        self.per_layer_projection_norm.forward(&projected)
    }
}

/// The third residual block of each layer, after attention and the MLP.
#[derive(Debug, Clone)]
struct PleBlock {
    per_layer_input_gate: Linear,
    per_layer_projection: Linear,
    post_per_layer_input_norm: RmsNorm,
    act_fn: Activation,
}

impl PleBlock {
    fn new(cfg: &TextConfig, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            per_layer_input_gate: linear(
                cfg.hidden_size,
                cfg.hidden_size_per_layer_input,
                false,
                vb.pp("per_layer_input_gate"),
            )?,
            per_layer_projection: linear(
                cfg.hidden_size_per_layer_input,
                cfg.hidden_size,
                false,
                vb.pp("per_layer_projection"),
            )?,
            post_per_layer_input_norm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_per_layer_input_norm"),
            )?,
            act_fn: cfg.hidden_activation,
        })
    }

    fn forward(&self, xs: &Tensor, per_layer_input: &Tensor) -> Result<Tensor> {
        let ys = xs
            .apply(&self.per_layer_input_gate)?
            .apply(&self.act_fn)?
            .broadcast_mul(per_layer_input)?
            .apply(&self.per_layer_projection)?
            .apply(&self.post_per_layer_input_norm)?;
        xs + ys
    }
}

#[derive(Debug, Clone)]
struct EncoderLayer {
    self_attn: Attention,
    mlp: MLP,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    pre_feedforward_layernorm: RmsNorm,
    post_feedforward_layernorm: RmsNorm,
    ple_block: PleBlock,
    layer_scalar: Tensor,
}

impl EncoderLayer {
    fn new(self_attn: Attention, cfg: &TextConfig, vb: VarBuilder) -> Result<Self> {
        let norm = |name: &str| RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp(name));
        Ok(Self {
            self_attn,
            mlp: MLP::new(cfg, vb.pp("mlp"))?,
            input_layernorm: norm("input_layernorm")?,
            post_attention_layernorm: norm("post_attention_layernorm")?,
            pre_feedforward_layernorm: norm("pre_feedforward_layernorm")?,
            post_feedforward_layernorm: norm("post_feedforward_layernorm")?,
            ple_block: PleBlock::new(cfg, vb.pp("ple_block"))?,
            layer_scalar: vb.get(1, "layer_scalar")?,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        per_layer_input: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let attn = self
            .self_attn
            .forward(&xs.apply(&self.input_layernorm)?, mask)?
            .apply(&self.post_attention_layernorm)?;
        let xs = (xs + attn)?;
        let mlp = xs
            .apply(&self.pre_feedforward_layernorm)?
            .apply(&self.mlp)?
            .apply(&self.post_feedforward_layernorm)?;
        let xs = (xs + mlp)?;
        self.ple_block
            .forward(&xs, per_layer_input)?
            .broadcast_mul(&self.layer_scalar)
    }
}

#[derive(Debug, Clone)]
struct Model {
    embed_tokens: candle_nn::Embedding,
    layers: Vec<EncoderLayer>,
    norm: RmsNorm,
    ple: PLE,
    embedding_projection: Linear,
    device: Device,
    dtype: DType,
    hidden_size: usize,
    sliding_window: usize,
}

impl Model {
    /// The RoPE tables are sized to `max_length`.
    fn new(cfg: &TextConfig, vb: VarBuilder, max_length: usize) -> Result<Self> {
        if cfg.layer_types.len() != cfg.num_hidden_layers {
            bail!(
                "config has {} layer_types for {} layers",
                cfg.layer_types.len(),
                cfg.num_hidden_layers
            );
        }
        let vb_lm = vb.pp("language_model");
        let mut rotary_embs = HashMap::new();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (idx, layer_type) in cfg.layer_types.iter().enumerate() {
            let sliding = TextConfig::is_sliding_layer(layer_type)?;
            let (head_dim, num_kv_heads) = cfg.layer_shape(idx);
            let rotary_emb = match rotary_embs.entry((layer_type.as_str(), head_dim)) {
                Entry::Occupied(e) => Arc::clone(e.get()),
                Entry::Vacant(e) => {
                    let theta = cfg
                        .rope_parameters
                        .get(layer_type)
                        .ok_or_else(|| Error::Msg(format!("no rope_parameters for {layer_type}")))?
                        .rope_theta;
                    let emb = RotaryEmbedding::new(theta, head_dim, max_length, vb.device())?;
                    Arc::clone(e.insert(Arc::new(emb)))
                }
            };
            let vb_layer = vb_lm.pp("layers").pp(idx);
            let attn = Attention::new(
                rotary_emb,
                cfg,
                head_dim,
                num_kv_heads,
                sliding.then_some(cfg.sliding_window),
                vb_layer.pp("self_attn"),
            )?;
            layers.push(EncoderLayer::new(attn, cfg, vb_layer)?);
        }

        Ok(Self {
            embed_tokens: candle_nn::embedding(
                cfg.vocab_size,
                cfg.hidden_size,
                vb_lm.pp("embed_tokens"),
            )?,
            layers,
            norm: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb_lm.pp("norm"))?,
            ple: PLE::new(cfg, vb_lm.pp("ple"))?,
            embedding_projection: linear(
                cfg.hidden_size,
                cfg.embedding_dim,
                false,
                vb_lm.pp("embedding_projection"),
            )?,
            device: vb.device().clone(),
            dtype: vb.dtype(),
            hidden_size: cfg.hidden_size,
            sliding_window: cfg.sliding_window,
        })
    }

    /// Projected hidden states `[B, T, embedding_dim]` of unpadded `[B, T]` token ids.
    fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let seq_len = input_ids.dim(1)?;
        let w = self.sliding_window;
        let needs_mask = seq_len > w + 1
            && self.layers.iter().any(|layer| {
                let attn = &layer.self_attn;
                attn.sliding_window.is_some() && !attn.uses_sdpa(self.dtype, &self.device)
            });
        let sliding_mask = if needs_mask {
            Some(band_mask(0, seq_len, 0, seq_len, w, &self.device)?.to_dtype(self.dtype)?)
        } else {
            None
        };

        let inputs_embeds =
            (self.embed_tokens.forward(input_ids)? * (self.hidden_size as f64).sqrt())?;
        let mut xs = inputs_embeds.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            let sliding = layer.self_attn.sliding_window.is_some();
            let per_layer_input = self.ple.forward_layer(&inputs_embeds, i)?;
            let mask = if sliding { sliding_mask.as_ref() } else { None };
            xs = layer.forward(&xs, &per_layer_input, mask)?;
            if !sliding && self.device.is_metal() {
                // Lets candle's Metal pool drop the large full-attention buffers.
                self.device.synchronize()?;
            }
        }
        xs.apply(&self.norm)?.apply(&self.embedding_projection)
    }
}

fn map_err<E: std::fmt::Display>(err: E) -> Error {
    Error::Msg(err.to_string())
}

/// `google/embeddinggemma-2` on the candle backend.
///
/// Returns mean-pooled, L2-normalized vectors. `embed` uses no prompt (the model's default);
/// `embed_with_prompt` prepends one of the task prompts from the repo's
/// `config_sentence_transformers.json`. Only BF16 and F32 are supported: activations overflow
/// float16.
pub struct EmbeddingGemma2TextEmbedding {
    model: Model,
    cfg: Config,
    tokenizer: Tokenizer,
    device: Device,
    max_length: usize,
    truncation: TruncationParams,
    batch_size: usize,
    output_dim: usize,
    prompts: HashMap<String, String>,
}

impl EmbeddingGemma2TextEmbedding {
    /// Loads the checkpoint from a Hugging Face repo. `max_length` must be in `1..=8192`.
    pub fn from_hf(
        repo_id: &str,
        device: &Device,
        dtype: DType,
        max_length: usize,
    ) -> Result<Self> {
        match dtype {
            DType::F32 | DType::BF16 => {}
            DType::F16 => {
                bail!("EmbeddingGemma 2 does not support float16, its activations overflow it")
            }
            other => bail!("EmbeddingGemma 2 only supports BF16 or F32, got {other:?}"),
        }
        if !(1..=CONTEXT_WINDOW).contains(&max_length) {
            bail!("EmbeddingGemma 2 max_length must be in 1..={CONTEXT_WINDOW}, got {max_length}");
        }

        let repo =
            crate::common::pull_from_hf(repo_id.to_string(), crate::get_cache_dir().into(), true)
                .map_err(map_err)?;
        let cfg_bytes = std::fs::read(repo.get("config.json").map_err(map_err)?)?;
        let cfg: Config = serde_json::from_slice(&cfg_bytes).map_err(map_err)?;

        let weight_files = crate::common::safetensors_weight_files(&repo)
            .map_err(|e| Error::Msg(crate::common::error_with_cause(e)))?;
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&weight_files, dtype, device)? };
        let model = Model::new(cfg.text(), vb, max_length)?;

        let tokenizer =
            tokenizers::from_file(repo.get("tokenizer.json").map_err(map_err)?).map_err(map_err)?;
        let truncation = crate::common::truncation_to(&tokenizer, max_length).map_err(map_err)?;

        let prompts = match repo.get("config_sentence_transformers.json") {
            Ok(path) => Self::parse_prompts(&std::fs::read(path)?)?,
            Err(err) => {
                eprintln!("no task prompts for {repo_id}: {err}");
                HashMap::new()
            }
        };

        Ok(Self {
            model,
            output_dim: cfg.text_config.embedding_dim,
            cfg,
            tokenizer,
            device: device.clone(),
            max_length,
            truncation,
            batch_size: 32,
            prompts,
        })
    }

    /// The string values of the `prompts` map in `config_sentence_transformers.json`.
    fn parse_prompts(bytes: &[u8]) -> Result<HashMap<String, String>> {
        let json: serde_json::Value = serde_json::from_slice(bytes).map_err(map_err)?;
        Ok(json
            .get("prompts")
            .and_then(|p| p.as_object())
            .into_iter()
            .flatten()
            .filter_map(|(name, prefix)| Some((name.clone(), prefix.as_str()?.to_string())))
            .collect())
    }

    /// The most texts per forward pass, at least 1.
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    /// Shortens the vectors to their leading `dim` values, re-normalized (Matryoshka). The
    /// model card benchmarks 768, 512, 256 and 128; any `dim` in `128..=768` is accepted.
    pub fn with_output_dim(mut self, dim: usize) -> Result<Self> {
        let full = self.cfg.text_config.embedding_dim;
        if !(128..=full).contains(&dim) {
            bail!("output dim {dim} must be between 128 and {full}");
        }
        self.output_dim = dim;
        Ok(self)
    }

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

    /// Embeds texts without a prompt.
    pub fn embed<S: AsRef<str>>(&self, texts: &[S]) -> Result<Vec<Vec<f32>>> {
        self.embed_with_prompt_text(texts, "")
    }

    /// Embeds texts with a named task prompt, such as `"SearchQuery"` or `"Document"`. `None`
    /// uses no prompt.
    pub fn embed_with_prompt<S: AsRef<str>>(
        &self,
        texts: &[S],
        prompt_name: Option<&str>,
    ) -> Result<Vec<Vec<f32>>> {
        let prefix = match prompt_name {
            Some(name) => self
                .prompts
                .get(name)
                .map(String::as_str)
                .ok_or_else(|| Error::Msg(format!("unknown prompt name '{name}'")))?,
            None => "",
        };
        self.embed_with_prompt_text(texts, prefix)
    }

    /// Embeds texts with a raw prompt prefix, such as `"title: {title} | text: "` for titled
    /// documents.
    pub fn embed_with_prompt_text<S: AsRef<str>>(
        &self,
        texts: &[S],
        prefix: &str,
    ) -> Result<Vec<Vec<f32>>> {
        let inputs: Vec<Cow<str>> = texts
            .iter()
            .map(|t| match prefix {
                "" => Cow::Borrowed(t.as_ref()),
                _ => Cow::Owned(format!("{prefix}{}", t.as_ref())),
            })
            .collect();
        let options =
            crate::common::encode_options(Override::Off, Override::With(self.truncation.clone()));
        let encodings = self
            .tokenizer
            .encode(
                inputs.iter().map(AsRef::as_ref).collect::<Vec<&str>>(),
                &options,
            )
            .wait()
            .map_err(map_err)?;

        // Batch texts of equal token length together, so nothing is ever padded.
        let mut by_len: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, e) in encodings.iter().enumerate() {
            by_len.entry(e.ids().len()).or_default().push(i);
        }
        let mut out = vec![Vec::new(); encodings.len()];
        for (&seq_len, idxs) in &by_len {
            for chunk in idxs.chunks(self.batch_size) {
                let ids: Vec<u32> = chunk
                    .iter()
                    .flat_map(|&i| encodings[i].ids().iter().copied())
                    .collect();
                let input_ids = Tensor::from_vec(ids, (chunk.len(), seq_len), &self.device)?;
                let pooled = self
                    .model
                    .forward(&input_ids)?
                    .to_dtype(DType::F32)?
                    .mean(1)?
                    .narrow(1, 0, self.output_dim)?;
                let norm = pooled.sqr()?.sum_keepdim(1)?.sqrt()?;
                let rows = pooled.broadcast_div(&norm)?.to_vec2::<f32>()?;
                for (row, &i) in rows.into_iter().zip(chunk) {
                    out[i] = row;
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a.to_dtype(DType::F32).unwrap() - b.to_dtype(DType::F32).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    #[test]
    fn rejects_unknown_layer_types() {
        assert!(TextConfig::is_sliding_layer("sliding_attention").unwrap());
        assert!(!TextConfig::is_sliding_layer("full_attention").unwrap());
        for unknown in ["sliding-attention", "chunked_attention", ""] {
            assert!(
                TextConfig::is_sliding_layer(unknown).is_err(),
                "{unknown:?}"
            );
        }
    }

    #[test]
    fn parses_prompts() {
        let json = br#"{"prompts": {"SearchQuery": "task: search result | query: ", "Bad": 42}}"#;
        let prompts = EmbeddingGemma2TextEmbedding::parse_prompts(json).unwrap();
        assert_eq!(prompts.len(), 1);
        assert_eq!(prompts["SearchQuery"], "task: search result | query: ");
        assert!(EmbeddingGemma2TextEmbedding::parse_prompts(b"{}")
            .unwrap()
            .is_empty());
        assert!(EmbeddingGemma2TextEmbedding::parse_prompts(b"{not json").is_err());
    }

    /// Chunked eager attention against one unchunked softmax, around the chunk boundary.
    #[test]
    fn chunked_attention_matches_dense() {
        let dev = Device::Cpu;
        for dtype in [DType::F32, DType::BF16] {
            let tol = if dtype == DType::BF16 { 1e-2 } else { 1e-5 };
            for t in [255usize, 256, 257, 600] {
                let rand = || {
                    Tensor::rand(0f32, 0.1, (1, 4, t, 64), &dev)
                        .unwrap()
                        .to_dtype(dtype)
                        .unwrap()
                };
                let (q, k, v) = (rand(), rand(), rand());
                let mask = band_mask(0, t, 0, t, 100, &dev)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap();
                let chunked = attend_eager(&q, &k, &v, Some(&mask)).unwrap();
                let scores = q
                    .matmul(&k.t().unwrap())
                    .unwrap()
                    .broadcast_add(&mask)
                    .unwrap();
                let dense = candle_nn::ops::softmax_last_dim(&scores)
                    .unwrap()
                    .matmul(&v)
                    .unwrap();
                let diff = max_abs_diff(&chunked, &dense);
                assert!(diff < tol, "{dtype:?} t={t}: {diff}");
            }
        }
    }

    /// Banded SDPA against dense SDPA under the full band mask: edge tiles only (600) and
    /// interior tiles with a second batch row (2048).
    #[cfg(feature = "metal")]
    #[test]
    fn banded_attention_matches_dense() {
        let dev = Device::new_metal(0).unwrap();
        let w = 512;
        for (b, t) in [(1usize, 600usize), (2, 2048)] {
            let rand = |heads: usize| {
                Tensor::rand(0f32, 0.1, (b, heads, t, 256), &dev)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap()
            };
            let (q, k, v) = (rand(4), rand(2), rand(2));
            let banded = attend_banded(&q, &k, &v, w).unwrap();
            let mask = band_mask(0, t, 0, t, w, &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
                .broadcast_as((b, 4, t, t))
                .unwrap();
            let dense =
                crate::models::qwen3_sdpa_bthd::sdpa_bthd(&q, &k, &v, Some(&mask), false, 1.0)
                    .unwrap();
            let diff = max_abs_diff(&banded, &dense);
            assert!(diff < 2e-2, "b={b} t={t}: {diff}");
        }
    }
}

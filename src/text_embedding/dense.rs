//! The Dense layer that some sentence-transformers models run after pooling.

use crate::common::{Error, Result};
#[cfg(any(test, feature = "hf-hub"))]
use safetensors::{Dtype, SafeTensors};

#[derive(Debug, Clone)]
pub(crate) struct Dense {
    /// `out_features` rows of `in_features` values.
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
    in_features: usize,
    tanh: bool,
}

impl Dense {
    /// A layer from its `config.json` and `model.safetensors`.
    #[cfg(any(test, feature = "hf-hub"))]
    pub(crate) fn new(config: &serde_json::Value, model: &[u8]) -> Result<Self> {
        let invalid = |reason: String| Error::InvalidArgument(format!("Dense layer: {reason}"));
        let size = |key: &str| {
            config[key]
                .as_u64()
                .map(|n| n as usize)
                .ok_or_else(|| invalid(format!("config.json has no {key}")))
        };
        let (in_features, out_features) = (size("in_features")?, size("out_features")?);
        in_features
            .checked_mul(out_features)
            .filter(|&n| n > 0 && n.checked_mul(4).is_some())
            .ok_or_else(|| {
                invalid(format!(
                    "{out_features} x {in_features} is not a valid size"
                ))
            })?;
        let activation = config["activation_function"]
            .as_str()
            .unwrap_or("torch.nn.modules.activation.Tanh");
        let tanh = match activation.rsplit('.').next() {
            Some("Tanh") => true,
            Some("Identity") => false,
            _ => return Err(invalid(format!("{activation} is not supported"))),
        };
        let tensors = SafeTensors::deserialize(model).map_err(|e| invalid(e.to_string()))?;
        let tensor = |name: &str, shape: &[usize]| -> Result<Vec<f32>> {
            let tensor = tensors.tensor(name).map_err(|e| invalid(e.to_string()))?;
            if tensor.dtype() != Dtype::F32 || tensor.shape() != shape {
                return Err(invalid(format!(
                    "{name} is {:?} {:?}, not F32 {shape:?}",
                    tensor.dtype(),
                    tensor.shape()
                )));
            }
            Ok(tensor
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| f32::from_le_bytes(*bytes))
                .collect())
        };
        let weight = tensor("linear.weight", &[out_features, in_features])?;
        let bias = match config["bias"].as_bool().unwrap_or(true) {
            true => Some(tensor("linear.bias", &[out_features])?),
            false => None,
        };
        Ok(Self {
            weight,
            bias,
            in_features,
            tanh,
        })
    }

    pub(crate) fn apply(&self, input: &[f32]) -> Result<Vec<f32>> {
        if input.len() != self.in_features {
            return Err(Error::InvalidShape(format!(
                "The Dense layer takes {} values, got {}",
                self.in_features,
                input.len()
            )));
        }
        Ok(self
            .weight
            .chunks_exact(self.in_features)
            .enumerate()
            .map(|(i, row)| {
                let bias = self.bias.as_ref().map_or(0.0, |bias| bias[i]);
                let value = bias + row.iter().zip(input).map(|(w, x)| w * x).sum::<f32>();
                if self.tanh {
                    value.tanh()
                } else {
                    value
                }
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn safetensors(weight: &[f32], bias: &[f32], out: usize, inp: usize) -> Vec<u8> {
        let bytes =
            |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let header = serde_json::json!({
            "linear.weight": { "dtype": "F32", "shape": [out, inp], "data_offsets": [0, weight.len() * 4] },
            "linear.bias": {
                "dtype": "F32", "shape": [out],
                "data_offsets": [weight.len() * 4, (weight.len() + bias.len()) * 4]
            },
        });
        let header = serde_json::to_vec(&header).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(bytes(weight));
        file.extend(bytes(bias));
        file
    }

    #[test]
    fn applies_the_weights_bias_and_activation() {
        let model = safetensors(&[1.0, 2.0, 0.0, -1.0], &[0.5, 0.0], 2, 2);
        let config = |activation: &str| {
            serde_json::json!({
                "in_features": 2, "out_features": 2, "bias": true,
                "activation_function": activation,
            })
        };
        let identity = Dense::new(&config("torch.nn.modules.linear.Identity"), &model).unwrap();
        assert_eq!(identity.apply(&[1.0, 1.0]).unwrap(), vec![3.5, -1.0]);
        let tanh = Dense::new(&config("torch.nn.modules.activation.Tanh"), &model).unwrap();
        assert_eq!(
            tanh.apply(&[1.0, 1.0]).unwrap(),
            vec![3.5f32.tanh(), (-1.0f32).tanh()]
        );
        assert!(tanh.apply(&[1.0]).is_err());
        assert!(Dense::new(&config("torch.nn.modules.activation.ReLU"), &model).is_err());
        let huge = serde_json::json!({ "in_features": u64::MAX, "out_features": 2 });
        assert!(Dense::new(&huge, &model).is_err());
        let empty = serde_json::json!({ "in_features": 0, "out_features": 2 });
        assert!(Dense::new(&empty, &model).is_err());
        let transposed = safetensors(&[1.0, 2.0, 0.0, -1.0, 3.0, 4.0], &[0.0, 0.0, 0.0], 2, 3);
        let config = serde_json::json!({ "in_features": 2, "out_features": 3 });
        assert!(Dense::new(&config, &transposed).is_err());
    }
}

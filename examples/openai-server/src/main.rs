use std::sync::Arc;

use axum::{
    Json, Router,
    extract::{State, rejection::JsonRejection},
    http::StatusCode,
    routing::post,
};
use base64::{Engine, engine::general_purpose::STANDARD};
use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};
use serde::Deserialize;
use serde_json::{Value, json};

// OpenAI's own limit.
const MAX_INPUTS: usize = 2048;

struct Server {
    model: TextEmbedding,
    name: String,
    dim: usize,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Input {
    One(String),
    Many(Vec<String>),
    Tokens(#[expect(dead_code)] Vec<Value>),
}

#[derive(Deserialize)]
struct Request {
    input: Input,
    #[serde(default)]
    encoding_format: Option<String>,
    #[serde(default)]
    dimensions: Option<usize>,
}

type Response = Result<Json<Value>, (StatusCode, Json<Value>)>;

fn error(status: StatusCode, message: impl ToString) -> (StatusCode, Json<Value>) {
    let kind = match status {
        StatusCode::BAD_REQUEST => "invalid_request_error",
        _ => "server_error",
    };
    let body = json!({ "error": { "message": message.to_string(), "type": kind } });
    (status, Json(body))
}

async fn embeddings(
    State(server): State<Arc<Server>>,
    request: Result<Json<Request>, JsonRejection>,
) -> Response {
    let Json(request) = request.map_err(|e| error(StatusCode::BAD_REQUEST, e.body_text()))?;
    let texts = match request.input {
        Input::One(text) => vec![text],
        Input::Many(texts) => texts,
        // Token ids from another tokenizer can't be decoded here.
        Input::Tokens(_) => {
            let message = "input must be a string or a list of strings, not token ids";
            return Err(error(StatusCode::BAD_REQUEST, message));
        }
    };
    if texts.len() > MAX_INPUTS {
        let message = format!("input can have at most {MAX_INPUTS} texts");
        return Err(error(StatusCode::BAD_REQUEST, message));
    }
    if let Some(dim) = request.dimensions
        && dim != server.dim
    {
        let message = format!("dimensions must be {}", server.dim);
        return Err(error(StatusCode::BAD_REQUEST, message));
    }
    let base64 = match request.encoding_format.as_deref() {
        None | Some("float") => false,
        Some("base64") => true,
        Some(other) => {
            return Err(error(
                StatusCode::BAD_REQUEST,
                format!("unknown encoding_format {other}"),
            ));
        }
    };

    let worker = server.clone();
    let result = tokio::task::spawn_blocking(move || {
        let counts = worker.model.token_counts(&texts)?;
        // Like OpenAI, refuse a text that would be truncated rather than embed part of it.
        if let Some(max) = worker.model.max_length()
            && let Some(index) = counts.iter().position(|&count| count > max)
        {
            let count = counts[index];
            return Ok(Err(format!(
                "input {index} has {count} tokens, over the limit of {max}"
            )));
        }
        let tokens: usize = counts.iter().sum();
        Ok::<_, fastembed::Error>(Ok((worker.model.embed(&texts, None)?, tokens)))
    })
    .await
    .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e))?
    .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    let (embeddings, tokens) = result.map_err(|e| error(StatusCode::BAD_REQUEST, e))?;

    let data: Vec<Value> = embeddings
        .into_iter()
        .enumerate()
        .map(|(index, embedding)| {
            let embedding = if base64 {
                let bytes: Vec<u8> = embedding.iter().flat_map(|x| x.to_le_bytes()).collect();
                json!(STANDARD.encode(bytes))
            } else {
                json!(embedding)
            };
            json!({ "object": "embedding", "index": index, "embedding": embedding })
        })
        .collect();
    Ok(Json(json!({
        "object": "list",
        "data": data,
        "model": server.name,
        "usage": { "prompt_tokens": tokens, "total_tokens": tokens },
    })))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let name = args.next().unwrap_or_else(|| "BGESmallENV15".to_string());
    let address = args.next().unwrap_or_else(|| "127.0.0.1:8080".to_string());

    let model = if name.contains('/') {
        TextEmbedding::from_hf(name.as_str(), Default::default())?
    } else {
        TextEmbedding::try_new(TextInitOptions::new(name.parse::<EmbeddingModel>()?))?
    };
    let dim = match model.output_dim() {
        Some(dim) => dim,
        None => model.embed(["dim"], None)?[0].len(),
    };
    let server = Arc::new(Server { model, name, dim });

    let app = Router::new()
        .route("/v1/embeddings", post(embeddings))
        .with_state(server);
    let listener = tokio::net::TcpListener::bind(&address).await?;
    println!("Listening on http://{address}/v1/embeddings");
    axum::serve(listener, app).await?;
    Ok(())
}

use std::{sync::Arc, time::Duration};

use axum::{
    Json, Router,
    body::{Body, to_bytes},
    extract::{Extension, Request as HttpRequest, State, rejection::JsonRejection},
    http::StatusCode,
    middleware::{self, Next},
    response::{IntoResponse, Response as HttpResponse},
    routing::post,
};
use base64::{Engine, engine::general_purpose::STANDARD};
use fastembed::{
    EmbeddingModel, RerankInitOptions, RerankerModel, TextEmbedding, TextInitOptions, TextRerank,
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

const BODY_DEADLINE: Duration = Duration::from_secs(10);
// axum's default limit for a JSON body.
const MAX_BODY_BYTES: usize = 2 * 1024 * 1024;
// OpenAI's own limit.
const MAX_INPUTS: usize = 2048;
// Requests past this many in flight are refused rather than queued.
const MAX_IN_FLIGHT: usize = 64;

struct Server {
    model: TextEmbedding,
    name: String,
    dim: usize,
    reranker: Option<(TextRerank, String)>,
    in_flight: Arc<Semaphore>,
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

#[derive(Deserialize)]
struct RerankRequest {
    query: String,
    documents: Vec<String>,
    #[serde(default)]
    top_n: Option<usize>,
    #[serde(default)]
    return_documents: bool,
}

type Permit = Arc<OwnedSemaphorePermit>;

// Takes a slot before the body is read, and gives the whole body 10 seconds to arrive. The
// handler hands the slot to its blocking job, which keeps it after a client hangs up.
async fn limit(
    State(server): State<Arc<Server>>,
    request: HttpRequest,
    next: Next,
) -> HttpResponse {
    let Ok(permit) = server.in_flight.clone().try_acquire_owned() else {
        let message = "the server is busy, try again later";
        return error(StatusCode::SERVICE_UNAVAILABLE, message).into_response();
    };
    let (parts, body) = request.into_parts();
    let body = match tokio::time::timeout(BODY_DEADLINE, to_bytes(body, MAX_BODY_BYTES)).await {
        Ok(Ok(body)) => body,
        Ok(Err(e)) => return error(StatusCode::BAD_REQUEST, e).into_response(),
        Err(_) => {
            let message = "the request body took too long to arrive";
            return error(StatusCode::REQUEST_TIMEOUT, message).into_response();
        }
    };
    let mut request = HttpRequest::from_parts(parts, Body::from(body));
    let permit: Permit = Arc::new(permit);
    request.extensions_mut().insert(permit.clone());
    // `next` returns once the reply is serialized, so the slot covers that too.
    let response = next.run(request).await;
    drop(permit);
    response
}

type Response = Result<Json<Value>, (StatusCode, Json<Value>)>;

fn error(status: StatusCode, message: impl ToString) -> (StatusCode, Json<Value>) {
    let kind = match status.is_client_error() {
        true => "invalid_request_error",
        false => "server_error",
    };
    let body = json!({ "error": { "message": message.to_string(), "type": kind } });
    (status, Json(body))
}

async fn embeddings(
    State(server): State<Arc<Server>>,
    Extension(permit): Extension<Permit>,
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

    let (worker, slot) = (server.clone(), permit.clone());
    let result = tokio::task::spawn_blocking(move || {
        // Held until the work ends, even if the client has gone.
        let _slot = slot;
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

async fn rerank(
    State(server): State<Arc<Server>>,
    Extension(permit): Extension<Permit>,
    request: Result<Json<RerankRequest>, JsonRejection>,
) -> Response {
    let Json(request) = request.map_err(|e| error(StatusCode::BAD_REQUEST, e.body_text()))?;
    if server.reranker.is_none() {
        let message = "start the server with --reranker to rerank";
        return Err(error(StatusCode::NOT_FOUND, message));
    }
    if request.documents.len() > MAX_INPUTS {
        let message = format!("documents can have at most {MAX_INPUTS} texts");
        return Err(error(StatusCode::BAD_REQUEST, message));
    }

    let worker = server.clone();
    let RerankRequest {
        query,
        documents,
        top_n,
        return_documents,
    } = request;
    let slot = permit.clone();
    let (results, documents) = tokio::task::spawn_blocking(move || {
        let _slot = slot;
        let (reranker, _) = worker.reranker.as_ref().expect("checked above");
        let results = reranker.rerank(&query, &documents, false, None)?;
        Ok::<_, fastembed::Error>((results, documents))
    })
    .await
    .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e))?
    .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e))?;

    let results: Vec<Value> = results
        .into_iter()
        .take(top_n.unwrap_or(usize::MAX))
        .map(|result| {
            // Scores in 0..1, as other rerank APIs return them.
            let score = 1.0 / (1.0 + (-result.score).exp());
            let mut entry = json!({ "index": result.index, "relevance_score": score });
            if return_documents {
                entry["document"] = json!({ "text": documents[result.index] });
            }
            entry
        })
        .collect();
    let (_, name) = server.reranker.as_ref().expect("checked above");
    Ok(Json(json!({ "model": name, "results": results })))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut name = "BGESmallENV15".to_string();
    let mut reranker_name = None;
    let mut address = "127.0.0.1:8080".to_string();
    let mut args = std::env::args().skip(1).peekable();
    // The model and address can also come first, without flags.
    if let Some(model) = args.next_if(|arg| !arg.starts_with("--")) {
        name = model;
    }
    if let Some(value) = args.next_if(|arg| !arg.starts_with("--")) {
        address = value;
    }
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--model" => name = value,
            "--reranker" => reranker_name = Some(value),
            "--address" => address = value,
            _ => return Err(format!("unknown argument {flag}").into()),
        }
    }

    let model = if name.contains('/') {
        TextEmbedding::from_hf(name.as_str(), Default::default())?
    } else {
        TextEmbedding::try_new(TextInitOptions::new(name.parse::<EmbeddingModel>()?))?
    };
    let dim = match model.output_dim() {
        Some(dim) => dim,
        None => model.embed(["dim"], None)?[0].len(),
    };
    let reranker = match reranker_name {
        Some(name) => {
            let model = name.parse::<RerankerModel>()?;
            Some((TextRerank::try_new(RerankInitOptions::new(model))?, name))
        }
        None => None,
    };
    let server = Arc::new(Server {
        model,
        name,
        dim,
        reranker,
        in_flight: Arc::new(Semaphore::new(MAX_IN_FLIGHT)),
    });

    let app = Router::new()
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/rerank", post(rerank))
        .layer(middleware::from_fn_with_state(server.clone(), limit))
        .with_state(server);
    let listener = tokio::net::TcpListener::bind(&address).await?;
    println!("Listening on http://{address}/v1");
    axum::serve(listener, app).await?;
    Ok(())
}

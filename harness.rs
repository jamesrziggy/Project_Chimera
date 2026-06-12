//! Foreign-harness server: BCPL-style numbered functions over JSON-lines stdio.
//!
//! Run `cargo run --bin harness`, then write one JSON request per line to
//! stdin and read one JSON response per line from stdout:
//!
//!   {"id":1,"fno":101,"args":[[0,1.5707963267948966]]}
//!   {"id":2,"fno":202,"args":[{"s":"how does rust handle concurrency"},2],"as":"text"}
//!
//! Built-in slots: 101 sin, 102 cos, 103 ln, 104 add_two, 105 sum_all,
//! 200 index(docs) -> doc count, 201 retrieve(query,k) -> (ids;scores;contents),
//! 202 prompt(query,k) -> ChatML prompt text.

use std::io::{self, BufRead, Write};
use std::sync::{Arc, RwLock};

use kona_rs::ffi;
use kona_rs::k::{K, KData};
use kona_rs::rag::{format_hermes_prompt, Document, RetrievalPipeline};
use kona_rs::wire;

const SYSTEM_PROMPT: &str = "You are a helpful, respectful, and honest assistant. Answer the user question based on the context provided.";

fn default_docs() -> Vec<Document> {
    let sample = [
        "Rust is a systems programming language focused on safety, speed, and concurrency.",
        "Project Chimera is a cutting-edge retrieval-augmented generation (RAG) pipeline.",
        "TF-IDF stands for Term Frequency-Inverse Document Frequency, a numerical statistic.",
        "Hermes 2 is a state-of-the-art model that uses ChatML templates for prompt formatting.",
        "Concurrency in Rust is safe and efficient due to ownership and lifetimes.",
    ];
    sample
        .iter()
        .enumerate()
        .map(|(i, c)| Document {
            id: i + 1,
            content: c.to_string(),
        })
        .collect()
}

fn int_arg(k: &K) -> Result<i64, String> {
    match &k.data {
        KData::Ints(v) if !v.is_empty() => Ok(v[0]),
        _ => Err("type error: expected an integer argument".to_string()),
    }
}

fn register_rag_slots() {
    let pipeline = Arc::new(RwLock::new(RetrievalPipeline::new(default_docs())));
    let mut reg = ffi::registry().write().expect("ffi registry");

    // 200: index(docs) — replace the document set, returns the doc count
    let p = pipeline.clone();
    reg.register(200, 1, move |args| {
        if args[0].t != 0 {
            return Err("type error: 200 expects a general list of document strings".to_string());
        }
        let mut docs = Vec::new();
        for (i, item) in args[0].kk_data().iter().enumerate() {
            docs.push(Document {
                id: i + 1,
                content: wire::k_to_string(item)?,
            });
        }
        if docs.is_empty() {
            return Err("length error: 200 needs at least one document".to_string());
        }
        let n = docs.len() as i64;
        *p.write().map_err(|_| "pipeline lock poisoned".to_string())? =
            RetrievalPipeline::new(docs);
        Ok(K::ki(n))
    });

    // 201: retrieve(query, k) -> (ids; scores; contents)
    let p = pipeline.clone();
    reg.register(201, 2, move |args| {
        let query = wire::k_to_string(&args[0])?;
        let top_k = int_arg(&args[1])?.max(0) as usize;
        let pl = p.read().map_err(|_| "pipeline lock poisoned".to_string())?;
        let results = pl.retrieve(&query, top_k);
        let ids = K::from_ints(results.iter().map(|(d, _)| d.id as i64).collect());
        let scores = K::from_floats(results.iter().map(|(_, s)| *s).collect());
        let contents = K::from_list(
            results
                .iter()
                .map(|(d, _)| wire::str_to_k(&d.content))
                .collect(),
        );
        Ok(K::from_list(vec![ids, scores, contents]))
    });

    // 202: prompt(query, k) -> finished ChatML prompt with retrieved context
    let p = pipeline;
    reg.register(202, 2, move |args| {
        let query = wire::k_to_string(&args[0])?;
        let top_k = int_arg(&args[1])?.max(0) as usize;
        let pl = p.read().map_err(|_| "pipeline lock poisoned".to_string())?;
        let results = pl.retrieve(&query, top_k);
        let mut context = String::new();
        for (doc, score) in &results {
            if *score > 0.0 {
                if !context.is_empty() {
                    context.push('\n');
                }
                context.push_str("- ");
                context.push_str(&doc.content);
            }
        }
        Ok(wire::str_to_k(&format_hermes_prompt(
            SYSTEM_PROMPT,
            &context,
            &query,
        )))
    });
}

fn main() {
    register_rag_slots();
    eprintln!("Project Chimera harness ready: JSON-lines on stdio (fno 101-105, 200-202).");
    let stdin = io::stdin();
    let mut out = io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        if line.trim().is_empty() {
            continue;
        }
        let resp = wire::handle_line(&line);
        if writeln!(out, "{}", resp).is_err() {
            break;
        }
        if out.flush().is_err() {
            break;
        }
    }
}

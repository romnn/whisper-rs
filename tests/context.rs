//! Tests against the models without weights that whisper.cpp ships for its own tests.

use whisper_rs::{WhisperContext, WhisperContextParameters, WhisperError};

const MODEL_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/sys/whisper.cpp/models/for-tests-ggml-tiny.en.bin"
);

fn context() -> WhisperContext {
    WhisperContext::new_with_params(MODEL_PATH, WhisperContextParameters::default())
        .expect("load the test model")
}

#[test]
fn tokenize_round_trips() {
    let ctx = context();
    let text = " And so my fellow Americans, ask not what your country can do for you";
    let tokens = ctx.tokenize(text, 1024).expect("tokenize");
    let decoded: String = tokens
        .into_iter()
        .map(|token| ctx.token_to_str(token).expect("token text"))
        .collect();
    assert_eq!(decoded, text);
}

/// A text over the budget is an error that names the budget it needs.
#[test]
fn tokenize_reports_the_needed_budget() {
    let ctx = context();
    let text = " the quick brown fox";
    let needed = ctx.tokenize(text, 1024).expect("tokenize").len();
    assert!(needed > 2);

    for max in [0, 1, needed - 1] {
        match ctx.tokenize(text, max) {
            Err(WhisperError::TooManyTokens { needed: n, max: m }) => {
                assert_eq!((n, m), (needed, max));
            }
            other => panic!("expected too many tokens, got {other:?}"),
        }
    }
    assert_eq!(ctx.tokenize(text, needed).expect("tokenize").len(), needed);
}

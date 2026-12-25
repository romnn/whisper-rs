//! Tests against the models without weights that whisper.cpp ships for its own tests.

use whisper_rs::{
    DtwAhead, DtwMode, FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters,
    WhisperError, WhisperGrammarElement, WhisperGrammarElementType,
};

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

/// The decoder takes at least one token and as many as the text context has positions.
#[test]
fn decode_checks_the_number_of_tokens() {
    let ctx = context();
    let max = ctx.n_text_ctx() as usize;
    let mut state = ctx.create_state().expect("create a state");

    state.decode(&vec![100; max], 0, 2).expect("a full context");
    state.decode(&[100], max - 1, 2).expect("the last position");

    assert!(matches!(
        state.decode(&[], 0, 2),
        Err(WhisperError::NoTokens)
    ));
    for (tokens, n_past) in [(vec![100; max + 1], 0), (vec![100], max)] {
        match state.decode(&tokens, n_past, 2) {
            Err(WhisperError::TooManyTokens { needed, max: m }) => {
                assert_eq!((needed, m), (max + 1, max));
            }
            other => panic!("expected too many tokens, got {other:?}"),
        }
    }
}

/// An abort surfaces as the error of the stage it stops.
#[test]
fn full_names_the_stage_that_failed() {
    let mut state = context().create_state().expect("create a state");
    // whisper.cpp asks once after the encoder and once after each run of the decoder.
    let mut abort_at_call = |abort_at: usize| {
        let mut calls = 0;
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_abort_callback_safe(move || {
            calls += 1;
            calls == abort_at
        });
        state.full(params, &[0.0; 16_000])
    };

    assert!(matches!(
        abort_at_call(1),
        Err(WhisperError::FailedToEncode)
    ));
    assert!(matches!(
        abort_at_call(2),
        Err(WhisperError::FailedToDecode)
    ));
    assert!(matches!(
        abort_at_call(3),
        Err(WhisperError::FailedToDecode)
    ));
}

/// whisper.cpp reads the heads again for every state, long after the parameters were built.
#[test]
fn custom_dtw_heads_live_as_long_as_the_context() {
    let head = |n_text_layer| DtwAhead {
        n_text_layer,
        n_head: 0,
    };
    let mut parameters = WhisperContextParameters::default();
    parameters.dtw_parameters.mode = DtwMode::Custom {
        aheads: vec![head(1); 8],
    };
    let ctx = WhisperContext::new_with_params(MODEL_PATH, parameters).expect("load the test model");

    // Anything that was freed by now is overwritten with a layer no model has.
    let _reused: Vec<_> = (0..1000).map(|_| vec![head(1_000_000); 8]).collect();
    ctx.create_state().expect("create a state");
}

#[test]
fn full_accepts_a_grammar_from_a_clone_of_the_params() {
    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    params.set_grammar(Some(&[
        vec![WhisperGrammarElement::new(
            WhisperGrammarElementType::RuleReference,
            1,
        )],
        vec![WhisperGrammarElement::new(
            WhisperGrammarElementType::Character,
            u32::from('a'),
        )],
    ]));
    let clone = params.clone();
    drop(params);

    let mut state = context().create_state().expect("create a state");
    state.full(clone, &[0.0; 16_000]).expect("transcribe");
}

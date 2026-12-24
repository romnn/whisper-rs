use crate::whisper_grammar::{WhisperGrammarElement, WhisperGrammarElementType};
use std::ffi::{c_float, c_int, CStr, CString};
use std::fmt::Debug;
use std::fmt::Formatter;
use std::fmt::Result as FmtResult;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, PoisonError};
use whisper_rs_sys::whisper_token;

/// The sampling strategy to use to pick tokens from a list of likely possibilities.
#[derive(Debug, Clone)]
pub enum SamplingStrategy {
    /// Greedy sampling: picks the token with the highest probability after having seen `best_of` tokens.
    Greedy {
        /// Defaults to 5 in `whisper.cpp`. Will be clamped to at least 1.
        best_of: c_int,
    },
    /// Beam search. Much harder to explain in a blurb.
    /// Tends to be more accurate in exchange for more CPU time.
    BeamSearch {
        /// The maximum width of the beam.
        /// Higher values are better (to a point) at the cost of exponential CPU time.
        ///
        /// Defaults to 5 in `whisper.cpp`. Will be clamped to at least 1.
        beam_size: c_int,
        /// Not implemented in `whisper.cpp` as of this writing (02-08-2025, `whisper.cpp` v1.7.6).
        ///
        /// Defaults to -1.0.
        patience: c_float,
    },
}

#[derive(Debug, Clone)]
pub struct SegmentCallbackData {
    pub segment: i32,
    pub start_timestamp: i64,
    pub end_timestamp: i64,
    pub text: String,
}

// The closures the safe callback setters install, each owned by the params whose raw callback
// points at it. Clones of the params share it, and two of them can run at once on different
// threads, so calls go through the mutex.
type SegmentCallbackFn = Mutex<Box<dyn FnMut(SegmentCallbackData) + Send>>;
type ProgressCallbackFn = Mutex<Box<dyn FnMut(i32) + Send>>;
type AbortCallbackFn = Mutex<Box<dyn FnMut() -> bool + Send>>;

/// A grammar in the shape whisper.cpp reads it.
struct Grammar {
    rules: Vec<Vec<whisper_rs_sys::whisper_grammar_element>>,
    /// Points at the elements of each rule in `rules`.
    table: Vec<*const whisper_rs_sys::whisper_grammar_element>,
}

// SAFETY: `table` points only into `rules`, and nothing changes either of them.
unsafe impl Send for Grammar {}
unsafe impl Sync for Grammar {}

#[derive(Clone)]
pub struct FullParams<'a, 'b> {
    pub(crate) fp: whisper_rs_sys::whisper_full_params,
    phantom_lang: PhantomData<&'a str>,
    phantom_tokens: PhantomData<&'b [c_int]>,
    // What `fp` points at.
    // Clones of the params share it, as they copy the pointers.
    language: Option<Arc<CStr>>,
    initial_prompt: Option<Arc<CStr>>,
    grammar: Option<Arc<Grammar>>,
    progress_callback_safe: Option<Arc<ProgressCallbackFn>>,
    abort_callback_safe: Option<Arc<AbortCallbackFn>>,
    segment_calllback_safe: Option<Arc<SegmentCallbackFn>>,
}

impl<'a, 'b> FullParams<'a, 'b> {
    /// Create a new set of parameters for the decoder.
    pub fn new(sampling_strategy: SamplingStrategy) -> FullParams<'a, 'b> {
        let mut fp = unsafe {
            whisper_rs_sys::whisper_full_default_params(match sampling_strategy {
                SamplingStrategy::Greedy { .. } => {
                    whisper_rs_sys::whisper_sampling_strategy_WHISPER_SAMPLING_GREEDY
                }
                SamplingStrategy::BeamSearch { .. } => {
                    whisper_rs_sys::whisper_sampling_strategy_WHISPER_SAMPLING_BEAM_SEARCH
                }
            } as _)
        };

        match sampling_strategy {
            SamplingStrategy::Greedy { best_of } => {
                fp.greedy.best_of = best_of;
            }
            SamplingStrategy::BeamSearch {
                mut beam_size,
                patience,
            } => {
                if beam_size < 1 {
                    beam_size = 1;
                }

                fp.beam_search.beam_size = beam_size;
                fp.beam_search.patience = patience;
            }
        }

        Self {
            fp,
            phantom_lang: PhantomData,
            phantom_tokens: PhantomData,
            language: None,
            initial_prompt: None,
            grammar: None,
            progress_callback_safe: None,
            abort_callback_safe: None,
            segment_calllback_safe: None,
        }
    }

    /// Set the number of threads to use for decoding.
    ///
    /// Defaults to min(4, std::thread::hardware_concurrency()).
    pub fn set_n_threads(&mut self, n_threads: c_int) {
        self.fp.n_threads = n_threads;
    }

    /// Max tokens to use from past text as prompt for the decoder
    ///
    /// Defaults to 16384.
    pub fn set_n_max_text_ctx(&mut self, n_max_text_ctx: c_int) {
        self.fp.n_max_text_ctx = n_max_text_ctx;
    }

    /// Set the start offset in milliseconds to use for decoding.
    ///
    /// Defaults to 0.
    pub fn set_offset_ms(&mut self, offset_ms: c_int) {
        self.fp.offset_ms = offset_ms;
    }

    /// Set the audio duration to process in milliseconds.
    ///
    /// Defaults to 0.
    pub fn set_duration_ms(&mut self, duration_ms: c_int) {
        self.fp.duration_ms = duration_ms;
    }

    /// Set whether to translate the output. This only translates to English.
    ///
    /// Defaults to false.
    pub fn set_translate(&mut self, translate: bool) {
        self.fp.translate = translate;
    }

    /// Do not use past transcription (if any) as initial prompt for the decoder.
    ///
    /// Defaults to false.
    pub fn set_no_context(&mut self, no_context: bool) {
        self.fp.no_context = no_context;
    }

    /// Prepend the initial prompt to every decode window, not only the first.
    ///
    /// The text decoded so far then fills only what [`Self::set_n_max_text_ctx`] leaves after
    /// the prompt and the token that marks it as previous text.
    /// A budget of the prompt's length plus one therefore conditions every window on the prompt
    /// alone.
    ///
    /// Defaults to false.
    pub fn set_carry_initial_prompt(&mut self, carry_initial_prompt: bool) {
        self.fp.carry_initial_prompt = carry_initial_prompt;
    }

    /// Do not generate timestamps.
    ///
    /// Defaults to false.
    pub fn set_no_timestamps(&mut self, no_timestamps: bool) {
        self.fp.no_timestamps = no_timestamps;
    }

    /// Force single segment output. This may be useful for streaming.
    ///
    /// Defaults to false.
    pub fn set_single_segment(&mut self, single_segment: bool) {
        self.fp.single_segment = single_segment;
    }

    /// Print special tokens (e.g. `<SOT>`, `<EOT>`, `<BEG>`, etc.)
    ///
    /// Defaults to false.
    pub fn set_print_special(&mut self, print_special: bool) {
        self.fp.print_special = print_special;
    }

    /// Set whether to print progress.
    ///
    /// Defaults to true.
    pub fn set_print_progress(&mut self, print_progress: bool) {
        self.fp.print_progress = print_progress;
    }

    /// Print results from within whisper.cpp.
    /// Try to use the callback methods instead: [set_new_segment_callback](FullParams::set_new_segment_callback),
    /// [set_new_segment_callback_user_data](FullParams::set_new_segment_callback_user_data).
    ///
    /// Defaults to false.
    pub fn set_print_realtime(&mut self, print_realtime: bool) {
        self.fp.print_realtime = print_realtime;
    }

    /// Print timestamps for each text segment when printing realtime. Only has an effect if
    /// [set_print_realtime](FullParams::set_print_realtime) is set to true.
    ///
    /// Defaults to true.
    pub fn set_print_timestamps(&mut self, print_timestamps: bool) {
        self.fp.print_timestamps = print_timestamps;
    }

    /// # EXPERIMENTAL
    ///
    /// Enable token-level timestamps.
    ///
    /// Defaults to false.
    pub fn set_token_timestamps(&mut self, token_timestamps: bool) {
        self.fp.token_timestamps = token_timestamps;
    }

    /// # EXPERIMENTAL
    ///
    /// Set timestamp token probability threshold.
    ///
    /// Defaults to 0.01.
    pub fn set_thold_pt(&mut self, thold_pt: f32) {
        self.fp.thold_pt = thold_pt;
    }

    /// # EXPERIMENTAL
    ///
    /// Set timestamp token sum probability threshold.
    ///
    /// Defaults to 0.01.
    pub fn set_thold_ptsum(&mut self, thold_ptsum: f32) {
        self.fp.thold_ptsum = thold_ptsum;
    }

    /// # EXPERIMENTAL
    ///
    /// Set maximum segment length in characters.
    ///
    /// Defaults to 0.
    pub fn set_max_len(&mut self, max_len: c_int) {
        self.fp.max_len = max_len;
    }

    /// # EXPERIMENTAL
    ///
    /// Should the timestamps be split on words instead of characters?
    ///
    /// Defaults to false.
    pub fn set_split_on_word(&mut self, split_on_word: bool) {
        self.fp.split_on_word = split_on_word;
    }

    /// # EXPERIMENTAL
    ///
    /// Set maximum tokens per segment. 0 means no limit.
    ///
    /// Defaults to 0.
    pub fn set_max_tokens(&mut self, max_tokens: c_int) {
        self.fp.max_tokens = max_tokens;
    }

    /// # EXPERIMENTAL
    ///
    /// Enables debug mode, such as dumping the log mel spectrogram.
    ///
    /// Defaults to false.
    pub fn set_debug_mode(&mut self, debug: bool) {
        self.fp.debug_mode = debug;
    }

    /// # EXPERIMENTAL
    ///
    /// Overwrite the audio context size. 0 = default.
    ///
    /// Defaults to 0.
    pub fn set_audio_ctx(&mut self, audio_ctx: c_int) {
        self.fp.audio_ctx = audio_ctx;
    }

    /// # EXPERIMENTAL
    ///
    /// Enable tinydiarize support.
    /// Experimental speaker turn detection.
    ///
    /// Defaults to false.
    pub fn set_tdrz_enable(&mut self, tdrz_enable: bool) {
        self.fp.tdrz_enable = tdrz_enable;
    }

    /// Set tokens to provide the model as initial input.
    ///
    /// These tokens are prepended to any existing text content from a previous call.
    ///
    /// Calling this more than once will overwrite the previous tokens.
    ///
    /// Defaults to an empty vector.
    pub fn set_tokens(&mut self, tokens: &'b [c_int]) {
        // turn into ptr and len
        let tokens_ptr: *const whisper_token = tokens.as_ptr();
        let tokens_len: c_int = tokens.len() as c_int;

        // set the tokens
        self.fp.prompt_tokens = tokens_ptr;
        self.fp.prompt_n_tokens = tokens_len;
    }

    /// Set the target language.
    ///
    /// For auto-detection, set this to either "auto" or None, or set [`Self::set_detect_language`] to true.
    /// Either has the same effect.
    ///
    /// Defaults to "en".
    pub fn set_language(&mut self, language: Option<&str>) {
        self.language = language.map(|language| {
            CString::new(language)
                .expect("Language contains null byte")
                .into()
        });
        self.fp.language = self
            .language
            .as_ref()
            .map_or(std::ptr::null(), |language| language.as_ptr());
    }

    /// Set `detect_language`.
    ///
    /// Has the same effect as setting the language to "auto" or None.
    ///
    /// Defaults to false.
    pub fn set_detect_language(&mut self, detect_language: bool) {
        self.fp.detect_language = detect_language;
    }

    /// Set suppress_blank.
    /// See <https://github.com/openai/whisper/blob/f82bc59f5ea234d4b97fb2860842ed38519f7e65/whisper/decoding.py#L89>
    /// for more information.
    ///
    /// Defaults to true.
    pub fn set_suppress_blank(&mut self, suppress_blank: bool) {
        self.fp.suppress_blank = suppress_blank;
    }

    /// Set suppress_non_speech_tokens.
    /// See <https://github.com/openai/whisper/blob/7858aa9c08d98f75575035ecd6481f462d66ca27/whisper/tokenizer.py#L224-L253>
    /// for more information.
    ///
    /// Defaults to false.
    pub fn set_suppress_nst(&mut self, suppress_nst: bool) {
        self.fp.suppress_nst = suppress_nst;
    }

    /// Set initial decoding temperature.
    /// See <https://ai.stackexchange.com/a/32478> for more information.
    ///
    /// Defaults to 0.0.
    pub fn set_temperature(&mut self, temperature: f32) {
        self.fp.temperature = temperature;
    }

    /// Set max_initial_ts.
    /// See <https://github.com/openai/whisper/blob/f82bc59f5ea234d4b97fb2860842ed38519f7e65/whisper/decoding.py#L97>
    /// for more information.
    ///
    /// Defaults to 1.0.
    pub fn set_max_initial_ts(&mut self, max_initial_ts: f32) {
        self.fp.max_initial_ts = max_initial_ts;
    }

    /// Set length_penalty.
    /// See <https://github.com/openai/whisper/blob/f82bc59f5ea234d4b97fb2860842ed38519f7e65/whisper/transcribe.py#L267>
    /// for more information.
    ///
    /// Defaults to -1.0.
    pub fn set_length_penalty(&mut self, length_penalty: f32) {
        self.fp.length_penalty = length_penalty;
    }

    /// Set temperature_inc.
    /// See <https://github.com/openai/whisper/blob/f82bc59f5ea234d4b97fb2860842ed38519f7e65/whisper/transcribe.py#L274-L278>
    /// for more information.
    ///
    /// Defaults to 0.2.
    pub fn set_temperature_inc(&mut self, temperature_inc: f32) {
        self.fp.temperature_inc = temperature_inc;
    }

    /// Set entropy_thold. Similar to OpenAI's compression_ratio_threshold.
    /// See <https://github.com/openai/whisper/blob/f82bc59f5ea234d4b97fb2860842ed38519f7e65/whisper/transcribe.py#L274-L278> for more information.
    ///
    /// Defaults to 2.4.
    pub fn set_entropy_thold(&mut self, entropy_thold: f32) {
        self.fp.entropy_thold = entropy_thold;
    }

    /// Set logprob_thold.
    /// See <https://github.com/openai/whisper/blob/f82bc59f5ea234d4b97fb2860842ed38519f7e65/whisper/transcribe.py#L274-L278>
    /// for more information.
    ///
    /// Defaults to -1.0.
    pub fn set_logprob_thold(&mut self, logprob_thold: f32) {
        self.fp.logprob_thold = logprob_thold;
    }

    /// Set no_speech_thold. Currently (as of v1.3.0) not implemented.
    ///
    /// Defaults to 0.6.
    pub fn set_no_speech_thold(&mut self, no_speech_thold: f32) {
        self.fp.no_speech_thold = no_speech_thold;
    }

    /// Set the callback for new segments.
    ///
    /// Note that this callback has not been Rustified yet (and likely never will be, unless someone else feels the need to do so).
    /// It is still a C callback.
    ///
    /// # Safety
    /// Do not use this function unless you know what you are doing.
    /// * Be careful not to mutate the state of the whisper_context pointer returned in the callback.
    ///   This could cause undefined behavior, as this violates the thread-safety guarantees of the underlying C library.
    ///
    /// **Warning** Can't be used with DTW. DTW will produce inconsistent callback invocation
    ///
    /// Defaults to None.
    pub unsafe fn set_new_segment_callback(
        &mut self,
        new_segment_callback: crate::WhisperNewSegmentCallback,
    ) {
        self.fp.new_segment_callback = new_segment_callback;
    }

    /// Set the user data to be passed to the new segment callback.
    ///
    /// # Safety
    /// See the safety notes for `set_new_segment_callback`.
    /// **Warning** Can't be used with DTW. DTW will produce inconsistent callback invocation
    ///
    /// Defaults to None.
    pub unsafe fn set_new_segment_callback_user_data(&mut self, user_data: *mut std::ffi::c_void) {
        self.fp.new_segment_callback_user_data = user_data;
    }

    /// Set the callback for segment updates.
    ///
    /// Provides a limited segment_callback to ensure safety.
    /// See `set_new_segment_callback` if you need to use `whisper_context` and `whisper_state`
    /// **Warning** Can't be used with DTW. DTW will produce inconsistent callback invocation
    ///
    /// A segment whose text is not valid UTF-8 is skipped.
    /// The params own the closure, and clones of them share it, so it lives exactly as long as
    /// the last params that can call it.
    ///
    /// Defaults to None.
    pub fn set_segment_callback_safe<O, F>(&mut self, closure: O)
    where
        F: FnMut(SegmentCallbackData) + Send + 'static,
        O: Into<Option<F>>,
    {
        use std::ffi::c_void;
        use whisper_rs_sys::{whisper_context, whisper_state};

        unsafe extern "C" fn trampoline(
            _: *mut whisper_context,
            state: *mut whisper_state,
            n_new: c_int,
            user_data: *mut c_void,
        ) {
            // SAFETY: whisper.cpp calls this with the state it decodes on and the user data the
            // setter installed, which `segment_calllback_safe` keeps alive.
            unsafe { deliver_new_segments(state, n_new, user_data, false) }
        }

        self.install_segment_callback(
            closure
                .into()
                .map(|closure| Box::new(closure) as Box<dyn FnMut(SegmentCallbackData) + Send>),
            trampoline,
        );
    }

    /// Set the callback for segment updates.
    ///
    /// Provides a limited segment_callback to ensure safety with lossy handling of bad UTF-8 characters.
    /// See `set_new_segment_callback` if you need to use `whisper_context` and `whisper_state`.
    /// **Warning** Can't be used with DTW. DTW will produce inconsistent callback invocation
    ///
    /// The params own the closure, and clones of them share it, so it lives exactly as long as
    /// the last params that can call it.
    ///
    /// Defaults to None.
    pub fn set_segment_callback_safe_lossy<O, F>(&mut self, closure: O)
    where
        F: FnMut(SegmentCallbackData) + Send + 'static,
        O: Into<Option<F>>,
    {
        use std::ffi::c_void;
        use whisper_rs_sys::{whisper_context, whisper_state};

        unsafe extern "C" fn trampoline(
            _: *mut whisper_context,
            state: *mut whisper_state,
            n_new: c_int,
            user_data: *mut c_void,
        ) {
            // SAFETY: whisper.cpp calls this with the state it decodes on and the user data the
            // setter installed, which `segment_calllback_safe` keeps alive.
            unsafe { deliver_new_segments(state, n_new, user_data, true) }
        }

        self.install_segment_callback(
            closure
                .into()
                .map(|closure| Box::new(closure) as Box<dyn FnMut(SegmentCallbackData) + Send>),
            trampoline,
        );
    }

    /// Installs `closure` as the segment callback `trampoline` calls, or clears it for `None`.
    fn install_segment_callback(
        &mut self,
        closure: Option<Box<dyn FnMut(SegmentCallbackData) + Send>>,
        trampoline: unsafe extern "C" fn(
            *mut whisper_rs_sys::whisper_context,
            *mut whisper_rs_sys::whisper_state,
            c_int,
            *mut std::ffi::c_void,
        ),
    ) {
        match closure {
            Some(closure) => {
                let callback: Arc<SegmentCallbackFn> = Arc::new(Mutex::new(closure));
                self.fp.new_segment_callback = Some(trampoline);
                self.fp.new_segment_callback_user_data =
                    Arc::as_ptr(&callback) as *mut std::ffi::c_void;
                self.segment_calllback_safe = Some(callback);
            }
            None => {
                self.fp.new_segment_callback = None;
                self.fp.new_segment_callback_user_data = std::ptr::null_mut();
                self.segment_calllback_safe = None;
            }
        }
    }

    /// Set the callback for progress updates.
    ///
    /// Note that is still a C callback.
    /// See `set_progress_callback_safe` for a limited yet safe version.
    ///
    /// # Safety
    /// Do not use this function unless you know what you are doing.
    /// * Be careful not to mutate the state of the whisper_context pointer returned in the callback.
    ///   This could cause undefined behavior, as this violates the thread-safety guarantees of the underlying C library.
    ///
    /// Defaults to None.
    pub unsafe fn set_progress_callback(
        &mut self,
        progress_callback: crate::WhisperProgressCallback,
    ) {
        self.fp.progress_callback = progress_callback;
    }

    /// Set the callback for progress updates, potentially using a closure.
    ///
    /// Note that, in order to ensure safety, the callback only accepts the progress in percent.
    /// See `set_progress_callback` if you need to use `whisper_context` and `whisper_state`
    /// (or extend this one to support their use).
    ///
    /// The params own the closure, and clones of them share it, so it lives exactly as long as
    /// the last params that can call it.
    ///
    /// Defaults to None.
    pub fn set_progress_callback_safe<O, F>(&mut self, closure: O)
    where
        F: FnMut(i32) + Send + 'static,
        O: Into<Option<F>>,
    {
        use std::ffi::c_void;
        use whisper_rs_sys::{whisper_context, whisper_state};

        unsafe extern "C" fn trampoline(
            _: *mut whisper_context,
            _: *mut whisper_state,
            progress: c_int,
            user_data: *mut c_void,
        ) {
            // SAFETY: `user_data` points at the `ProgressCallbackFn` that
            // `progress_callback_safe` keeps alive for as long as these params, or a clone of
            // them, can run.
            let callback = unsafe { &*(user_data as *const ProgressCallbackFn) };
            let mut callback = callback.lock().unwrap_or_else(PoisonError::into_inner);
            callback(progress);
        }

        match closure.into() {
            Some(closure) => {
                let callback: Arc<ProgressCallbackFn> = Arc::new(Mutex::new(Box::new(closure)));
                self.fp.progress_callback = Some(trampoline);
                self.fp.progress_callback_user_data = Arc::as_ptr(&callback) as *mut c_void;
                self.progress_callback_safe = Some(callback);
            }
            None => {
                self.fp.progress_callback = None;
                self.fp.progress_callback_user_data = std::ptr::null_mut::<c_void>();
                self.progress_callback_safe = None;
            }
        }
    }

    /// Set the callback for abort conditions, potentially using a closure.
    ///
    /// Note that, for safety, the callback only accepts a function that returns a boolean
    /// indicating whether to abort or not.
    ///
    /// The params own the closure, and clones of them share it, so it lives exactly as long as
    /// the last params that can call it.
    ///
    /// See `set_progress_callback` if you need to use `whisper_context` and `whisper_state`,
    /// or extend this one to support their use.
    ///
    /// Defaults to None.
    pub fn set_abort_callback_safe<O, F>(&mut self, closure: O)
    where
        F: FnMut() -> bool + Send + 'static,
        O: Into<Option<F>>,
    {
        use std::ffi::c_void;

        unsafe extern "C" fn trampoline(user_data: *mut c_void) -> bool {
            // SAFETY: `user_data` points at the `AbortCallbackFn` that `abort_callback_safe`
            // keeps alive for as long as these params, or a clone of them, can run.
            let callback = unsafe { &*(user_data as *const AbortCallbackFn) };
            let mut callback = callback.lock().unwrap_or_else(PoisonError::into_inner);
            callback()
        }

        match closure.into() {
            Some(closure) => {
                let callback: Arc<AbortCallbackFn> = Arc::new(Mutex::new(Box::new(closure)));
                self.fp.abort_callback = Some(trampoline);
                self.fp.abort_callback_user_data = Arc::as_ptr(&callback) as *mut c_void;
                self.abort_callback_safe = Some(callback);
            }
            None => {
                self.fp.abort_callback = None;
                self.fp.abort_callback_user_data = std::ptr::null_mut::<c_void>();
                self.abort_callback_safe = None;
            }
        }
    }

    /// Set the user data to be passed to the progress callback.
    ///
    /// # Safety
    /// See the safety notes for `set_progress_callback`.
    ///
    /// Defaults to None.
    pub unsafe fn set_progress_callback_user_data(&mut self, user_data: *mut std::ffi::c_void) {
        self.fp.progress_callback_user_data = user_data;
    }

    /// Set the callback that is called each time before the encoder begins.
    ///
    /// Note that this callback has not been Rustified yet (and likely never will be, unless someone else feels the need to do so).
    /// It is still a C callback.
    ///
    /// # Safety
    /// Do not use this function unless you know what you are doing.
    /// * Be careful not to mutate the state of the whisper_context pointer returned in the callback.
    ///   This could cause undefined behavior, as this violates the thread-safety guarantees of the underlying C library.
    ///
    /// Defaults to None.
    pub unsafe fn set_start_encoder_callback(
        &mut self,
        start_encoder_callback: crate::WhisperStartEncoderCallback,
    ) {
        self.fp.encoder_begin_callback = start_encoder_callback;
    }

    /// Set the user data to be passed to the start encoder callback.
    ///
    /// # Safety
    /// See the safety notes for `set_start_encoder_callback`.
    ///
    /// Defaults to None.
    pub unsafe fn set_start_encoder_callback_user_data(
        &mut self,
        user_data: *mut std::ffi::c_void,
    ) {
        self.fp.encoder_begin_callback_user_data = user_data;
    }

    /// Set the callback that is called by each decoder to filter obtained logits.
    ///
    /// Note that this callback has not been Rustified yet (and likely never will be, unless someone else feels the need to do so).
    /// It is still a C callback.
    ///
    /// # Safety
    /// Do not use this function unless you know what you are doing.
    /// * Be careful not to mutate the state of the whisper_context pointer returned in the callback.
    ///   This could cause undefined behavior, as this violates the thread-safety guarantees of the underlying C library.
    ///
    /// Defaults to None.
    pub unsafe fn set_filter_logits_callback(
        &mut self,
        logits_filter_callback: crate::WhisperLogitsFilterCallback,
    ) {
        self.fp.logits_filter_callback = logits_filter_callback;
    }

    /// Set the user data to be passed to the logits filter callback.
    ///
    /// # Safety
    /// See the safety notes for `set_filter_logits_callback`.
    ///
    /// Defaults to None.
    pub unsafe fn set_filter_logits_callback_user_data(
        &mut self,
        user_data: *mut std::ffi::c_void,
    ) {
        self.fp.logits_filter_callback_user_data = user_data;
    }

    /// Set the callback that is called each time before ggml computation starts.
    ///
    /// Note that this callback has not been Rustified yet (and likely never will be, unless someone else feels the need to do so).
    /// It is still a C callback.
    ///
    /// # Safety
    /// Do not use this function unless you know what you are doing.
    /// * Be careful not to mutate the state of the whisper_context pointer returned in the callback.
    ///   This could cause undefined behavior, as this violates the thread-safety guarantees of the underlying C library.
    ///
    /// Defaults to None.
    pub unsafe fn set_abort_callback(&mut self, abort_callback: crate::WhisperAbortCallback) {
        self.fp.abort_callback = abort_callback;
    }

    /// Set the user data to be passed to the abort callback.
    ///
    /// # Safety
    /// See the safety notes for `set_abort_callback`.
    ///
    /// Defaults to None.
    pub unsafe fn set_abort_callback_user_data(&mut self, user_data: *mut std::ffi::c_void) {
        self.fp.abort_callback_user_data = user_data;
    }

    /// Constrain the output to a grammar, given as one list of elements per rule.
    ///
    /// A [`WhisperGrammarElementType::RuleReference`] names a rule by its index in `rules`.
    /// The closing [`WhisperGrammarElementType::End`] of a rule is optional.
    /// Decoding starts at rule 0, unless [`Self::set_start_rule`] picks another one afterwards.
    ///
    /// whisper.cpp aborts the process when a rule can reach itself before it consumes a character,
    /// or starts with a [`WhisperGrammarElementType::CharacterAlternate`] or
    /// [`WhisperGrammarElementType::CharacterRangeUpper`].
    ///
    /// Defaults to None.
    ///
    /// # Panics
    /// This method will panic if `rules` is empty or references a rule that it does not contain.
    pub fn set_grammar(&mut self, rules: Option<&[Vec<WhisperGrammarElement>]>) {
        self.grammar = rules.map(|rules| Arc::new(Grammar::new(rules)));
        let table = self.grammar.as_ref().map(|grammar| &grammar.table);
        self.fp.grammar_rules = table.map_or(std::ptr::null_mut(), |table| {
            table.as_ptr() as *mut *const _
        });
        self.fp.n_grammar_rules = table.map_or(0, Vec::len);
        self.fp.i_start_rule = 0;
    }

    /// Set the start grammar rule. Does nothing if no grammar is set.
    ///
    /// Defaults to 0.
    ///
    /// # Panics
    /// This method will panic if the grammar has no rule `start_rule`.
    pub fn set_start_rule(&mut self, start_rule: usize) {
        if let Some(grammar) = &self.grammar {
            assert!(
                start_rule < grammar.rules.len(),
                "Start rule {start_rule} is not in the grammar"
            );
            self.fp.i_start_rule = start_rule;
        }
    }

    /// Set grammar penalty.
    ///
    /// Defaults to 100.0.
    pub fn set_grammar_penalty(&mut self, grammar_penalty: f32) {
        self.fp.grammar_penalty = grammar_penalty;
    }

    /// Set the initial prompt for the model.
    ///
    /// This is the text that will be used as the starting point for the model's decoding.
    /// Calling this more than once will overwrite the previous initial prompt.
    ///
    /// # Arguments
    /// * `initial_prompt` - A string slice representing the initial prompt text.
    ///
    /// # Panics
    /// This method will panic if `initial_prompt` contains a null byte, as it cannot be converted into a `CString`.
    ///
    /// # Examples
    /// ```
    /// # use whisper_rs::{FullParams, SamplingStrategy};
    /// let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 5 });
    /// params.set_initial_prompt("Hello, world!");
    /// // ... further usage of params ...
    /// ```
    pub fn set_initial_prompt(&mut self, initial_prompt: &str) {
        let initial_prompt: Arc<CStr> = CString::new(initial_prompt)
            .expect("Initial prompt contains null byte")
            .into();
        self.fp.initial_prompt = initial_prompt.as_ptr();
        self.initial_prompt = Some(initial_prompt);
    }
}

impl Grammar {
    fn new(rules: &[Vec<WhisperGrammarElement>]) -> Self {
        assert!(!rules.is_empty(), "Grammar has no rules");
        let is_missing = |element: &WhisperGrammarElement| {
            element.element_type == WhisperGrammarElementType::RuleReference
                && element.value as usize >= rules.len()
        };
        assert!(
            !rules.iter().flatten().any(is_missing),
            "Grammar references a rule that it does not contain"
        );

        // whisper.cpp reads a rule up to its first end element.
        let end = WhisperGrammarElement::new(WhisperGrammarElementType::End, 0);
        let rules: Vec<Vec<_>> = rules
            .iter()
            .map(|rule| rule.iter().chain([&end]).map(|e| e.to_c_type()).collect())
            .collect();
        let table = rules.iter().map(|rule| rule.as_ptr()).collect();
        Self { rules, table }
    }
}

/// Calls the segment closure behind `user_data` with each of the `n_new` segments `state` just
/// decoded, passing text that is not valid UTF-8 lossily when `lossy` and skipping it otherwise.
///
/// # Safety
///
/// `state` is the state whisper.cpp called the segment callback with, and `user_data` points at
/// a live `SegmentCallbackFn`.
unsafe fn deliver_new_segments(
    state: *mut whisper_rs_sys::whisper_state,
    n_new: c_int,
    user_data: *mut std::ffi::c_void,
    lossy: bool,
) {
    // SAFETY: the caller guarantees `user_data` points at a live `SegmentCallbackFn`.
    let callback = unsafe { &*(user_data as *const SegmentCallbackFn) };
    let mut callback = callback.lock().unwrap_or_else(PoisonError::into_inner);
    // SAFETY: the caller guarantees `state` is the state whisper.cpp decodes on, whose segments
    // stay valid for the duration of the callback.
    unsafe {
        let n_segments = whisper_rs_sys::whisper_full_n_segments_from_state(state);
        // whisper.cpp never reports more new segments than it holds; a negative index would
        // read outside them.
        for i in n_segments.saturating_sub(n_new).max(0)..n_segments {
            let text = whisper_rs_sys::whisper_full_get_segment_text_from_state(state, i);
            let text = std::ffi::CStr::from_ptr(text);
            let text = if lossy {
                text.to_string_lossy().into_owned()
            } else {
                match text.to_str() {
                    Ok(text) => text.to_owned(),
                    Err(_) => continue,
                }
            };
            callback(SegmentCallbackData {
                segment: i,
                start_timestamp: whisper_rs_sys::whisper_full_get_segment_t0_from_state(state, i),
                end_timestamp: whisper_rs_sys::whisper_full_get_segment_t1_from_state(state, i),
                text,
            });
        }
    }
}

impl Debug for FullParams<'_, '_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("FullParams")
            .field("fp", &self.fp)
            .field(
                "grammar",
                &self.grammar.as_ref().map(|grammar| &grammar.rules),
            )
            .field(
                "progress_callback_safe",
                &self
                    .progress_callback_safe
                    .as_ref()
                    .map_or("None", |_| "Some"),
            )
            .field(
                "abort_callback_safe",
                &self.abort_callback_safe.as_ref().map_or("None", |_| "Some"),
            )
            .field(
                "segment_calllback_safe",
                &self
                    .segment_calllback_safe
                    .as_ref()
                    .map_or("None", |_| "Some"),
            )
            .finish()
    }
}

// following implementations are safe
// see https://github.com/ggerganov/whisper.cpp/issues/32#issuecomment-1272790388
// concurrent usage is prevented by &mut self on methods that modify the struct
unsafe impl Send for FullParams<'_, '_> {}
unsafe impl Sync for FullParams<'_, '_> {}

#[cfg(test)]
mod test_whisper_params_initial_prompt {
    use super::*;

    impl<'a, 'b> FullParams<'a, 'b> {
        pub fn get_initial_prompt(&self) -> &str {
            // SAFETY: Ensure this is safe and respects the lifetime of the string in self.fp
            unsafe {
                std::ffi::CStr::from_ptr(self.fp.initial_prompt)
                    .to_str()
                    .unwrap()
            }
        }
    }

    #[test]
    fn test_initial_prompt_normal_usage() {
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 5 });
        let prompt = "Hello, world!";
        params.set_initial_prompt(prompt);
        assert_eq!(params.get_initial_prompt(), prompt);
    }

    #[test]
    #[should_panic(expected = "Initial prompt contains null byte")]
    fn test_initial_prompt_null_byte() {
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 5 });
        let prompt = "Hello\0, world!";
        params.set_initial_prompt(prompt);
        // Should panic
    }

    #[test]
    fn test_initial_prompt_empty_string() {
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 5 });
        let prompt = "";
        params.set_initial_prompt(prompt);

        assert_eq!(
            params.get_initial_prompt(),
            prompt,
            "The initial prompt should be an empty string."
        );
    }

    #[test]
    fn test_initial_prompt_repeated_calls() {
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 5 });
        params.set_initial_prompt("First prompt");
        assert_eq!(
            params.get_initial_prompt(),
            "First prompt",
            "The initial prompt should be 'First prompt'."
        );

        params.set_initial_prompt("Second prompt");
        assert_eq!(
            params.get_initial_prompt(),
            "Second prompt",
            "The initial prompt should be 'Second prompt' after second set."
        );
    }

    #[test]
    fn test_initial_prompt_long_string() {
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 5 });
        let long_prompt = "a".repeat(10000); // a long string of 10,000 'a' characters
        params.set_initial_prompt(&long_prompt);

        assert_eq!(
            params.get_initial_prompt(),
            long_prompt.as_str(),
            "The initial prompt should match the long string provided."
        );
    }
}

#[cfg(test)]
mod test_whisper_params_strings {
    use super::*;

    #[test]
    fn test_strings_are_dropped_with_the_last_params() {
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_language(Some("de"));
        params.set_initial_prompt("Hello, world!");
        let language = Arc::downgrade(params.language.as_ref().unwrap());
        let initial_prompt = Arc::downgrade(params.initial_prompt.as_ref().unwrap());
        let clone = params.clone();

        drop(params);
        assert_eq!(unsafe { CStr::from_ptr(clone.fp.language) }, c"de");
        assert_eq!(clone.get_initial_prompt(), "Hello, world!");
        drop(clone);
        assert!(language.upgrade().is_none(), "the language was freed");
        assert!(initial_prompt.upgrade().is_none(), "the prompt was freed");
    }
}

#[cfg(test)]
mod test_whisper_params_grammar {
    use super::*;

    fn reference(rule: u32) -> WhisperGrammarElement {
        WhisperGrammarElement::new(WhisperGrammarElementType::RuleReference, rule)
    }

    #[test]
    #[should_panic(expected = "references a rule that it does not contain")]
    fn test_grammar_with_a_missing_rule() {
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_grammar(Some(&[vec![reference(1)]]));
    }

    #[test]
    #[should_panic(expected = "Start rule 1 is not in the grammar")]
    fn test_start_rule_outside_the_grammar() {
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_grammar(Some(&[vec![reference(0)]]));
        params.set_start_rule(1);
    }
}

#[cfg(test)]
mod test_whisper_params_safe_callbacks {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    /// Calls the abort callback the way whisper.cpp does, through the raw function and user data.
    fn call_abort_callback(params: &FullParams) -> bool {
        let callback = params
            .fp
            .abort_callback
            .expect("an abort callback is installed");
        unsafe { callback(params.fp.abort_callback_user_data) }
    }

    #[test]
    fn test_abort_callback_reaches_the_closure() {
        let abort = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(AtomicUsize::new(0));
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_abort_callback_safe({
            let abort = Arc::clone(&abort);
            let calls = Arc::clone(&calls);
            move || {
                calls.fetch_add(1, Ordering::Relaxed);
                abort.load(Ordering::Relaxed)
            }
        });

        assert!(!call_abort_callback(&params));
        abort.store(true, Ordering::Relaxed);
        assert!(call_abort_callback(&params.clone()));
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn test_abort_callback_is_dropped_with_the_last_params() {
        let captured = Arc::new(());
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_abort_callback_safe({
            let captured = Arc::clone(&captured);
            move || Arc::strong_count(&captured) == 0
        });
        let clone = params.clone();

        drop(params);
        assert_eq!(
            Arc::strong_count(&captured),
            2,
            "the clone still holds the closure"
        );
        assert!(!call_abort_callback(&clone));
        drop(clone);
        assert_eq!(Arc::strong_count(&captured), 1, "the closure was freed");
    }

    #[test]
    fn test_abort_callback_replacement_frees_the_previous_closure() {
        let captured = Arc::new(());
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_abort_callback_safe({
            let captured = Arc::clone(&captured);
            move || Arc::strong_count(&captured) == 0
        });

        params.set_abort_callback_safe::<_, fn() -> bool>(None);

        assert_eq!(Arc::strong_count(&captured), 1);
        assert!(params.fp.abort_callback.is_none());
        assert!(params.fp.abort_callback_user_data.is_null());
    }

    /// Calls the progress callback the way whisper.cpp does, through the raw function and user
    /// data.
    fn call_progress_callback(params: &FullParams, progress: c_int) {
        let callback = params
            .fp
            .progress_callback
            .expect("a progress callback is installed");
        unsafe {
            callback(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                progress,
                params.fp.progress_callback_user_data,
            )
        }
    }

    #[test]
    fn test_progress_callback_reaches_the_closure_and_is_dropped_with_the_last_params() {
        let reported = Arc::new(Mutex::new(Vec::new()));
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_progress_callback_safe({
            let reported = Arc::clone(&reported);
            move |progress| reported.lock().unwrap().push(progress)
        });
        let clone = params.clone();

        call_progress_callback(&params, 10);
        drop(params);
        call_progress_callback(&clone, 20);
        assert_eq!(*reported.lock().unwrap(), vec![10, 20]);
        assert_eq!(
            Arc::strong_count(&reported),
            2,
            "the clone still holds the closure"
        );
        drop(clone);
        assert_eq!(Arc::strong_count(&reported), 1, "the closure was freed");
    }

    #[test]
    fn test_segment_callbacks_are_owned_by_the_params() {
        let captured = Arc::new(());
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_segment_callback_safe({
            let captured = Arc::clone(&captured);
            move |_segment| drop(Arc::clone(&captured))
        });
        assert!(params.fp.new_segment_callback.is_some());
        let clone = params.clone();
        drop(params);
        assert_eq!(
            Arc::strong_count(&captured),
            2,
            "the clone still holds the closure"
        );

        // Replacing the closure, here with the lossy variant, frees the one it replaces.
        let mut params = clone;
        params.set_segment_callback_safe_lossy({
            let captured = Arc::clone(&captured);
            move |_segment| drop(Arc::clone(&captured))
        });
        assert_eq!(
            Arc::strong_count(&captured),
            2,
            "only the new closure holds it"
        );
        params.set_segment_callback_safe::<_, fn(SegmentCallbackData)>(None);
        assert_eq!(Arc::strong_count(&captured), 1, "the closure was freed");
        assert!(params.fp.new_segment_callback.is_none());
        assert!(params.fp.new_segment_callback_user_data.is_null());
    }
}

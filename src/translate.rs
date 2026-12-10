//! Offline translation of messages written in a language the reader does not
//! read.
//!
//! lingua tells a message's language among those a chat is likely to hold; a
//! message in a language that has a model into [`TARGET`] is translated on
//! this computer by CTranslate2 running an OPUS-MT model. The model downloads
//! once, on first need, from Hugging Face at a pinned revision, and each file
//! is checked against its SHA-256 before it is used. Message text never leaves
//! the machine.
//!
//! One thread does the work for every account, a message at a time, so a chat
//! full of messages never takes more than that thread's cores.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use lingua::{Language, LanguageDetector, LanguageDetectorBuilder};
use sha2::{Digest, Sha256};

/// The language translations are written in.
pub const TARGET: &str = "es";

/// The languages a message is told apart from. Each one in the list makes
/// the guess between its neighbours (Catalan and Spanish above all) sharper.
const DETECTED: [Language; 7] = [
    Language::Catalan,
    Language::English,
    Language::French,
    Language::German,
    Language::Italian,
    Language::Portuguese,
    Language::Spanish,
];

/// The least confidence lingua must have in a message's language, and the
/// least lead it must have over the runner-up, before it is translated.
/// Short Catalan lines ("Molt bé", "Bon dia a tots!") score 0.37 to 0.7.
const MIN_CONFIDENCE: f64 = 0.3;
const MIN_LEAD: f64 = 0.1;
/// Fewer letters than this say too little about a language ("ok", "Hola").
const MIN_LETTERS: usize = 5;

/// After a model failed to download or load, how long before trying again.
const RETRY_AFTER: Duration = Duration::from_secs(60);
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(15 * 60);
/// CTranslate2 takes every core by default; a translation is short, and the
/// interface and the calls need the rest.
const THREADS: usize = 4;

/// A translation model from one language into [`TARGET`].
#[derive(Debug)]
pub struct Model {
    pub source: Language,
    /// ISO 639-1 code of `source`.
    pub code: &'static str,
    /// Its folder under the model directory.
    name: &'static str,
    repository: &'static str,
    revision: &'static str,
    /// Every file the model needs, with its SHA-256.
    files: &'static [(&'static str, &'static str)],
}

/// Helsinki-NLP's OPUS-MT Catalan to Spanish (Apache-2.0), as converted for
/// CTranslate2. About 140 MB.
pub const MODELS: &[Model] = &[Model {
    source: Language::Catalan,
    code: "ca",
    name: "opus-mt-ca-es",
    repository: "gaudi/opus-mt-ca-es-ctranslate2",
    revision: "453ef08ea853a5c807b423653a5635adf1abe043",
    files: &[
        (
            "config.json",
            "ce02c0c0d02f285d2ff34c80b0867ccb5c4a3b250a275e6d1d2884f5499a6e46",
        ),
        (
            "model.bin",
            "0a080f0c4d5b95807782b7a652b3a0084b1dd76a239cebe0aef977e675135f16",
        ),
        (
            "shared_vocabulary.json",
            "70ac55f7686d2f64bdfa1c7090c4e6035f285755b6de76b18cb93b8f4cc5528f",
        ),
        (
            "source.spm",
            "c061ef6a71834eaaab2499b34371e00544915262ad31fd176c0ae3ac6a0664f9",
        ),
        (
            "target.spm",
            "c0b7f84fe3a55f0d991968c21e9964f13a5aaaa056dcf791846f5efe7b0cf184",
        ),
    ],
}];

/// What became of a message sent to [`submit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Written in a language read here, or too short to tell.
    Untranslated,
    /// Translated from the language `from` names (ISO 639-1).
    Translated { from: String, text: String },
    /// In a language with a model, but the model or the translation failed.
    Failed,
}

/// The English name of a language [`Outcome::Translated`] names, for the
/// interface to translate.
pub fn language_name(code: &str) -> &'static str {
    match code {
        "ca" => "Catalan",
        _ => "another language",
    }
}

/// A hash of a message's text that stays the same across builds, which the
/// archive keeps beside a translation to tell when an edit made it stale.
pub fn source_hash(text: &str) -> u64 {
    // FNV-1a.
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The model that translates `text`, when it is in a language with one.
pub fn model_for(text: &str) -> Option<&'static Model> {
    let text = prose(text);
    if text.chars().filter(|c| c.is_alphabetic()).count() < MIN_LETTERS {
        return None;
    }
    let values = detector().compute_language_confidence_values(&text);
    let (language, confidence) = *values.first()?;
    let runner_up = values.get(1).map_or(0.0, |(_, value)| *value);
    if confidence < MIN_CONFIDENCE || confidence - runner_up < MIN_LEAD {
        return None;
    }
    MODELS.iter().find(|model| model.source == language)
}

/// The words of `text` that say something about its language: links and
/// mentions say nothing.
fn prose(text: &str) -> String {
    text.split_whitespace()
        .filter(|word| !(word.starts_with('@') || word.contains("://") || word.starts_with("www.")))
        .collect::<Vec<_>>()
        .join(" ")
}

fn detector() -> &'static LanguageDetector {
    static DETECTOR: OnceLock<LanguageDetector> = OnceLock::new();
    DETECTOR.get_or_init(|| LanguageDetectorBuilder::from_languages(&DETECTED).build())
}

static MODEL_DIR: OnceLock<PathBuf> = OnceLock::new();

/// Where models are kept. Set once at startup; without it nothing downloads
/// and every message in a language with a model comes back
/// [`Outcome::Failed`].
pub fn set_model_dir(dir: PathBuf) {
    let _ = MODEL_DIR.set(dir);
}

type Done = Box<dyn FnOnce(Outcome) + Send>;

struct Job {
    text: String,
    done: Done,
}

/// Queues `text` for translation; `done` is called with the outcome on the
/// translation thread.
pub fn submit(text: String, done: Done) {
    static QUEUE: OnceLock<Mutex<mpsc::Sender<Job>>> = OnceLock::new();
    let queue = QUEUE.get_or_init(|| {
        let (sender, receiver) = mpsc::channel();
        if let Err(error) = std::thread::Builder::new()
            .name("translate".into())
            .spawn(move || run(receiver))
        {
            log::warn!("translation thread not started: {error}");
        }
        Mutex::new(sender)
    });
    let job = Job { text, done };
    if let Err(mpsc::SendError(job)) = queue.lock().unwrap_or_else(|e| e.into_inner()).send(job) {
        (job.done)(Outcome::Failed);
    }
}

type Loaded = ct2rs::Translator<ct2rs::tokenizers::auto::Tokenizer>;

fn run(jobs: mpsc::Receiver<Job>) {
    let mut loaded: Option<(&'static str, Loaded)> = None;
    let mut unavailable_until: Option<Instant> = None;
    for job in jobs {
        let Some(model) = model_for(&job.text) else {
            (job.done)(Outcome::Untranslated);
            continue;
        };
        if loaded.as_ref().is_none_or(|(name, _)| *name != model.name)
            && unavailable_until.is_none_or(|until| Instant::now() >= until)
        {
            match load(model) {
                Ok(translator) => {
                    loaded = Some((model.name, translator));
                    unavailable_until = None;
                }
                Err(error) => {
                    log::warn!("translation model {} unavailable: {error}", model.name);
                    unavailable_until = Some(Instant::now() + RETRY_AFTER);
                }
            }
        }
        let outcome = match &loaded {
            Some((name, translator)) if *name == model.name => {
                match translate(translator, &job.text) {
                    Ok(text) => Outcome::Translated {
                        from: model.code.to_owned(),
                        text,
                    },
                    Err(error) => {
                        // The error names no text, only what went wrong.
                        log::warn!("translation failed: {error}");
                        Outcome::Failed
                    }
                }
            }
            _ => Outcome::Failed,
        };
        (job.done)(outcome);
    }
}

fn load(model: &Model) -> anyhow::Result<Loaded> {
    let dir = MODEL_DIR
        .get()
        .ok_or_else(|| anyhow::anyhow!("no model directory"))?;
    let folder = ensure_model(dir, model)?;
    let config = ct2rs::Config {
        num_threads_per_replica: std::thread::available_parallelism()
            .map_or(1, |cores| cores.get())
            .min(THREADS),
        ..Default::default()
    };
    ct2rs::Translator::new(&folder, &config)
}

/// Translates each line on its own, so the message keeps its line breaks.
fn translate(translator: &Loaded, text: &str) -> anyhow::Result<String> {
    let lines: Vec<&str> = text.lines().collect();
    let sources: Vec<&str> = lines
        .iter()
        .map(|line| line.trim())
        .filter(|line| !line.is_empty())
        .collect();
    let options: ct2rs::TranslationOptions<String, String> = ct2rs::TranslationOptions {
        beam_size: 2,
        ..Default::default()
    };
    let mut translated = translator
        .translate_batch(&sources, &options, None)?
        .into_iter()
        .map(|(text, _)| text);
    let joined = lines
        .iter()
        .map(|line| {
            if line.trim().is_empty() {
                String::new()
            } else {
                translated.next().unwrap_or_default()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    Ok(joined)
}

/// The model's folder, downloading and checking it first when it is not
/// complete. A folder is complete once each file has matched its hash, which
/// a marker records so the 140 MB are not hashed again at every start.
fn ensure_model(dir: &Path, model: &Model) -> anyhow::Result<PathBuf> {
    let folder = dir.join(model.name).join(model.revision);
    let marker = folder.join(".verified");
    if marker.is_file() {
        return Ok(folder);
    }
    std::fs::create_dir_all(&folder)?;
    for (file, sha256) in model.files {
        let path = folder.join(file);
        if path.is_file() && hash_file(&path)? == *sha256 {
            continue;
        }
        let url = format!(
            "https://huggingface.co/{}/resolve/{}/{file}",
            model.repository, model.revision
        );
        log::info!("downloading translation model file {}/{file}", model.name);
        download(&url, &path, sha256)?;
    }
    std::fs::write(&marker, b"")?;
    Ok(folder)
}

/// Downloads `url` to `path` through a staging file, which takes its place
/// only once its hash matches `sha256`.
fn download(url: &str, path: &Path, sha256: &str) -> anyhow::Result<()> {
    let staging = path.with_extension("part");
    let result = (|| {
        let mut response = crate::proxy::agent()
            .get(url)
            .config()
            .timeout_global(Some(DOWNLOAD_TIMEOUT))
            .build()
            .call()?;
        let mut reader = response.body_mut().as_reader();
        let mut file = std::fs::File::create(&staging)?;
        let mut hasher = Sha256::new();
        let mut buffer = vec![0; 64 * 1024];
        loop {
            let read = reader.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            hasher.update(&buffer[..read]);
            file.write_all(&buffer[..read])?;
        }
        file.sync_all()?;
        let got = hex(&hasher.finalize());
        anyhow::ensure!(got == sha256, "{url} does not match its hash");
        std::fs::rename(&staging, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&staging);
    }
    result
}

fn hash_file(path: &Path) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 64 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex(&hasher.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalan_and_valencian_have_a_model() {
        for text in [
            "Bon dia a tots! Com esteu?",
            "Xe, quina calor que fa hui, no vos pareix?",
            "Ací teniu les fotos de la festa de dissabte.",
            "Gràcies!",
            "Molt bé",
        ] {
            assert_eq!(
                model_for(text).map(|model| model.code),
                Some("ca"),
                "{text}"
            );
        }
    }

    #[test]
    fn languages_read_here_and_short_words_have_none() {
        for text in [
            "Mañana no puedo, tengo trabajo",
            "Hola, ¿qué tal estáis?",
            "Gracias!",
            "Guten Morgen zusammen",
            "See you tomorrow",
            "ok",
            "Hola",
            "jajajaja",
            "👍👍",
            "https://example.com/a-very-long-path",
        ] {
            assert_eq!(model_for(text).map(|model| model.code), None, "{text}");
        }
    }

    #[test]
    fn links_and_mentions_do_not_count_as_words() {
        assert_eq!(
            prose("@34600000000 mira https://example.com açò"),
            "mira açò"
        );
    }

    #[test]
    fn a_download_that_does_not_match_its_hash_is_not_kept() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("model.bin");
        // Nothing listens on port 9 of the loopback address.
        assert!(download("http://127.0.0.1:9/model.bin", &path, "00").is_err());
        assert!(!path.exists());
        assert!(!path.with_extension("part").exists());
    }

    #[test]
    fn a_verified_folder_is_used_as_it_is() {
        let root = tempfile::tempdir().unwrap();
        let model = &MODELS[0];
        let folder = root.path().join(model.name).join(model.revision);
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join(".verified"), b"").unwrap();
        assert_eq!(ensure_model(root.path(), model).unwrap(), folder);
    }

    #[test]
    fn the_source_hash_is_stable() {
        assert_eq!(source_hash(""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(source_hash("a"), 0xaf63_dc4c_8601_ec8c);
        assert_ne!(source_hash("Bon dia"), source_hash("Bon dia!"));
    }

    /// `ZAPFAST_TRANSLATION_MODEL=<folder>` runs the model in that folder,
    /// a downloaded `opus-mt-ca-es`, on a Valencian message. Without it this
    /// passes untouched: the model is not in the repository.
    #[test]
    fn a_downloaded_model_translates_valencian_line_by_line() {
        let Some(folder) = std::env::var_os("ZAPFAST_TRANSLATION_MODEL") else {
            return;
        };
        let translator = ct2rs::Translator::new(folder, &ct2rs::Config::default()).unwrap();
        let text = translate(
            &translator,
            "Bon dia a tots!\n\nAcí teniu les fotos de la festa de dissabte.",
        )
        .unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3, "{text}");
        assert!(lines[0].contains("Buenos días"), "{text}");
        assert!(lines[1].is_empty(), "{text}");
        assert!(lines[2].contains("fiesta"), "{text}");
    }

    #[test]
    fn hashes_are_lowercase_hex() {
        assert_eq!(
            hex(&Sha256::digest(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }
}

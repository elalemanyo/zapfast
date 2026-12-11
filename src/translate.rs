//! Offline translation of messages written in a language the reader does not
//! read.
//!
//! lingua tells a message's language among [`LANGUAGES`]; a message in a
//! language the reader does not read is translated into the first language
//! they do ([`Want`]) on this computer, by CTranslate2 running OPUS-MT models:
//! the pair's own model, or two through English. Each model downloads once,
//! on first need, from Hugging Face at a pinned revision, and each file is
//! checked against its SHA-256 before it is used. Message text never leaves
//! the machine.
//!
//! One thread does the work for every account, a message at a time, so a chat
//! full of messages never takes more than that thread's cores.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use lingua::{Language, LanguageDetector, LanguageDetectorBuilder};
use sha2::{Digest, Sha256};

mod models;
pub use models::MODELS;

/// The languages a message is told apart from and translated between: ISO
/// 639-1 code, lingua's language, English name. Each one makes the app about
/// 4 MB larger, for lingua's statistics; each one also sharpens the guess
/// between its neighbours (Catalan and Spanish above all).
/// `.github/scripts/translation-models.py` lists the same codes.
pub const LANGUAGES: &[(&str, Language, &str)] = &[
    ("ar", Language::Arabic, "Arabic"),
    ("eu", Language::Basque, "Basque"),
    ("ca", Language::Catalan, "Catalan"),
    ("zh", Language::Chinese, "Chinese"),
    ("nl", Language::Dutch, "Dutch"),
    ("en", Language::English, "English"),
    ("fr", Language::French, "French"),
    ("de", Language::German, "German"),
    ("it", Language::Italian, "Italian"),
    ("pl", Language::Polish, "Polish"),
    ("pt", Language::Portuguese, "Portuguese"),
    ("ru", Language::Russian, "Russian"),
    ("es", Language::Spanish, "Spanish"),
    ("tr", Language::Turkish, "Turkish"),
    ("uk", Language::Ukrainian, "Ukrainian"),
];

/// The least confidence lingua must have in a message's language, and the
/// least lead it must have over the runner-up, before it is translated.
/// Short Catalan lines ("Molt bé", "Bon dia a tots!") score 0.3 to 0.7.
const MIN_CONFIDENCE: f64 = 0.25;
const MIN_LEAD: f64 = 0.1;
/// Fewer letters than this say too little about a language ("ok", "Hola").
const MIN_LETTERS: usize = 5;

/// After a model failed to download or load, how long before trying again.
const RETRY_AFTER: Duration = Duration::from_secs(60);
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(15 * 60);
/// CTranslate2 takes every core by default; a translation is short, and the
/// interface and the calls need the rest.
const THREADS: usize = 4;
/// Models kept loaded at once: a translation through English needs two, and
/// a chat seldom mixes more than a couple of languages.
const LOADED: usize = 3;

/// A translation model from one language into another, as
/// `.github/scripts/translation-models.py` pinned it.
#[derive(Debug)]
pub struct Model {
    /// ISO 639-1 code of the language it reads, or `mul` for many.
    pub source: &'static str,
    /// ISO 639-1 code of the language it writes.
    pub target: &'static str,
    repository: &'static str,
    revision: &'static str,
    /// Its files' size together, in bytes.
    pub size: u64,
    /// The token a model writing several languages wants before the text,
    /// naming the one to write.
    target_token: Option<&'static str>,
    /// Every file the model needs, with its SHA-256.
    files: &'static [(&'static str, &'static str)],
}

impl Model {
    /// Its folder under the model directory.
    fn folder(&self, dir: &Path) -> PathBuf {
        dir.join(format!("opus-mt-{}-{}", self.source, self.target))
            .join(self.revision)
    }
}

/// What the reader reads, and so what is translated into what.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Want {
    /// The language translations are written in.
    pub into: String,
    /// Every language the reader reads, `into` among them.
    pub read: Vec<String>,
}

impl Want {
    /// What `read`, in the reader's order, asks for: translations go into
    /// the first language there is a way to translate into. `None` when
    /// there is none.
    pub fn new(read: &[String]) -> Option<Self> {
        let into = read.iter().find(|code| can_translate_into(code))?;
        Some(Self {
            into: into.clone(),
            read: read.to_vec(),
        })
    }

    /// A hash of what is asked, which [`request_hash`] starts from.
    pub fn key(&self) -> u64 {
        fnv(
            0xcbf2_9ce4_8422_2325,
            &format!("{}\u{1f}{}\u{1f}", self.into, self.read.join(",")),
        )
    }
}

/// What became of a message sent to [`submit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Written in a language read here, or too short to tell.
    Untranslated,
    /// In the language `from` names (ISO 639-1), and being translated: its
    /// model may still be downloading.
    Translating { from: String },
    /// Translated from the language `from` names (ISO 639-1).
    Translated { from: String, text: String },
    /// A model or the translation failed.
    Failed,
}

/// The English name of a language in [`LANGUAGES`], for the interface to
/// translate.
pub fn language_name(code: &str) -> &'static str {
    LANGUAGES
        .iter()
        .find(|(known, ..)| *known == code)
        .map_or("another language", |(.., name)| name)
}

/// Whether messages can be translated into `code`.
pub fn can_translate_into(code: &str) -> bool {
    code == "en" || model("en", code).is_some()
}

/// A hash of a message's text and what was asked of it ([`Want::key`])
/// that stays the same across builds, which the archive keeps beside a
/// translation to tell when an edit, or another choice of languages, made
/// it stale.
pub fn request_hash(text: &str, want: u64) -> u64 {
    fnv(want, text)
}

/// FNV-1a, from `hash`.
fn fnv(hash: u64, text: &str) -> u64 {
    text.bytes().fold(hash, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn model(source: &str, target: &str) -> Option<&'static Model> {
    MODELS
        .iter()
        .find(|model| model.source == source && model.target == target)
}

/// The models that take `from` into `into`, in order: the pair's own, or two
/// through English.
pub fn route(from: &str, into: &str) -> Option<Vec<&'static Model>> {
    if from == into {
        return None;
    }
    if let Some(direct) = model(from, into) {
        return Some(vec![direct]);
    }
    let first = match from {
        "en" => None,
        _ => Some(model(from, "en").or_else(|| model("mul", "en"))?),
    };
    let second = match into {
        "en" => None,
        _ => Some(model("en", into)?),
    };
    Some(first.into_iter().chain(second).collect())
}

/// The language `text` is written in, when lingua is sure enough.
pub fn detect(text: &str) -> Option<&'static str> {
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
    LANGUAGES
        .iter()
        .find(|(_, known, _)| *known == language)
        .map(|(code, ..)| *code)
}

/// The language `text` is in and the models that translate it, when it
/// is in a language `want` does not read.
fn plan(text: &str, want: &Want) -> Option<(&'static str, Vec<&'static Model>)> {
    let from = detect(text)?;
    if want.read.iter().any(|code| code == from) {
        return None;
    }
    Some((from, route(from, &want.into)?))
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
    DETECTOR.get_or_init(|| {
        let languages: Vec<Language> = LANGUAGES.iter().map(|(_, language, _)| *language).collect();
        LanguageDetectorBuilder::from_languages(&languages).build()
    })
}

static MODEL_DIR: OnceLock<PathBuf> = OnceLock::new();

/// Where models are kept. Set once at startup; without it nothing downloads
/// and every message to translate comes back [`Outcome::Failed`].
pub fn set_model_dir(dir: PathBuf) {
    let _ = MODEL_DIR.set(dir);
}

/// The models downloaded and checked, for Settings to list. Looked for once,
/// then kept up to date by the translation thread.
pub fn downloaded() -> Vec<&'static Model> {
    let mut known = DOWNLOADED.lock().unwrap_or_else(|e| e.into_inner());
    known
        .get_or_insert_with(|| {
            let Some(dir) = MODEL_DIR.get() else {
                return Vec::new();
            };
            (0..MODELS.len())
                .filter(|index| MODELS[*index].folder(dir).join(".verified").is_file())
                .collect()
        })
        .iter()
        .map(|index| &MODELS[*index])
        .collect()
}

static DOWNLOADED: Mutex<Option<Vec<usize>>> = Mutex::new(None);

type Report = Box<dyn FnMut(Outcome) + Send>;

struct Job {
    text: String,
    want: Want,
    report: Report,
}

/// Queues `text` for translation as `want` asks. `report` is called on the
/// translation thread: with [`Outcome::Translating`] once the language is
/// known, then with the outcome.
pub fn submit(text: String, want: Want, report: Report) {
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
    let job = Job { text, want, report };
    if let Err(mpsc::SendError(mut job)) = queue.lock().unwrap_or_else(|e| e.into_inner()).send(job)
    {
        (job.report)(Outcome::Failed);
    }
}

type Loaded = ct2rs::Translator<ct2rs::tokenizers::auto::Tokenizer>;

/// The models loaded, the most recently used last, and when each model
/// that failed may be tried again.
#[derive(Default)]
struct Translators {
    loaded: Vec<(&'static str, Loaded)>,
    unavailable: HashMap<&'static str, Instant>,
}

impl Translators {
    fn get(&mut self, model: &'static Model) -> Option<&Loaded> {
        if let Some(at) = self
            .loaded
            .iter()
            .position(|(name, _)| *name == model.repository)
        {
            let entry = self.loaded.remove(at);
            self.loaded.push(entry);
        } else {
            if self
                .unavailable
                .get(model.repository)
                .is_some_and(|until| Instant::now() < *until)
            {
                return None;
            }
            match load(model) {
                Ok(translator) => {
                    self.unavailable.remove(model.repository);
                    if self.loaded.len() >= LOADED {
                        self.loaded.remove(0);
                    }
                    self.loaded.push((model.repository, translator));
                }
                Err(error) => {
                    log::warn!(
                        "translation model {} unavailable: {error}",
                        model.repository
                    );
                    self.unavailable
                        .insert(model.repository, Instant::now() + RETRY_AFTER);
                    return None;
                }
            }
        }
        self.loaded.last().map(|(_, translator)| translator)
    }
}

fn run(jobs: mpsc::Receiver<Job>) {
    let mut translators = Translators::default();
    for mut job in jobs {
        let Some((from, models)) = plan(&job.text, &job.want) else {
            (job.report)(Outcome::Untranslated);
            continue;
        };
        (job.report)(Outcome::Translating {
            from: from.to_owned(),
        });
        let mut text = job.text;
        let mut failed = false;
        for model in models {
            let Some(translator) = translators.get(model) else {
                failed = true;
                break;
            };
            match translate(translator, model.target_token, &text) {
                Ok(translated) => text = translated,
                Err(error) => {
                    // The error names no text, only what went wrong.
                    log::warn!("translation failed: {error}");
                    failed = true;
                    break;
                }
            }
        }
        (job.report)(if failed {
            Outcome::Failed
        } else {
            Outcome::Translated {
                from: from.to_owned(),
                text,
            }
        });
    }
}

fn load(model: &'static Model) -> anyhow::Result<Loaded> {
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
/// `token`, for a model writing several languages, names the one to write.
fn translate(translator: &Loaded, token: Option<&str>, text: &str) -> anyhow::Result<String> {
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
    let translated = match token {
        Some(token) => {
            let prefixes = vec![vec![format!(">>{token}<<")]; sources.len()];
            translator.translate_batch_with_source_prefix(&sources, &prefixes, &options, None)?
        }
        None => translator.translate_batch(&sources, &options, None)?,
    };
    let mut translated = translated.into_iter().map(|(text, _)| text);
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
/// a marker records so a model's 100 MB or more are not hashed again at
/// every start.
fn ensure_model(dir: &Path, model: &'static Model) -> anyhow::Result<PathBuf> {
    let folder = model.folder(dir);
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
        log::info!(
            "downloading translation model file {}/{file}",
            model.repository
        );
        download(&url, &path, sha256)?;
    }
    std::fs::write(&marker, b"")?;
    // Settings looks again.
    *DOWNLOADED.lock().unwrap_or_else(|e| e.into_inner()) = None;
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

    fn reads(codes: &[&str]) -> Want {
        Want::new(
            &codes
                .iter()
                .map(|code| (*code).to_owned())
                .collect::<Vec<_>>(),
        )
        .unwrap()
    }

    #[test]
    fn catalan_and_valencian_are_told_from_spanish() {
        for text in [
            "Bon dia a tots! Com esteu?",
            "Xe, quina calor que fa hui, no vos pareix?",
            "Ací teniu les fotos de la festa de dissabte.",
            "Gràcies!",
            "Molt bé",
            "D'acord, jo porte les cadires i la taula gran.",
        ] {
            assert_eq!(detect(text), Some("ca"), "{text}");
        }
        for text in ["Mañana no puedo, tengo trabajo", "Hola, ¿qué tal estáis?"] {
            assert_eq!(detect(text), Some("es"), "{text}");
        }
    }

    #[test]
    fn other_languages_are_told_apart() {
        for (text, code) in [
            ("Guten Morgen zusammen, wie geht es euch?", "de"),
            ("See you all tomorrow at the station", "en"),
            ("Bonne soirée à tous et à demain", "fr"),
            ("Ci vediamo domani in piazza", "it"),
            ("Obrigado a todos, até amanhã", "pt"),
            ("Tot morgen allemaal, het was gezellig", "nl"),
            ("Do zobaczenia jutro wieczorem", "pl"),
            ("Увидимся завтра вечером", "ru"),
            ("Побачимося завтра ввечері", "uk"),
            ("Yarın akşam görüşürüz arkadaşlar", "tr"),
            ("نراكم غدا في المساء", "ar"),
            ("我们明天晚上见", "zh"),
            ("Bihar arte, lagunak", "eu"),
        ] {
            assert_eq!(detect(text), Some(code), "{text}");
        }
    }

    #[test]
    fn short_words_links_and_emoji_have_no_language() {
        for text in ["ok", "Hola", "👍👍", "https://example.com/a-very-long-path"] {
            assert_eq!(detect(text), None, "{text}");
        }
    }

    #[test]
    fn only_languages_not_read_are_translated() {
        let want = reads(&["es", "en"]);
        assert_eq!(want.into, "es");
        let (from, models) = plan("Bon dia a tots! Com esteu?", &want).unwrap();
        assert_eq!(from, "ca");
        assert_eq!(models.len(), 1);
        assert!(plan("Mañana no puedo, tengo trabajo", &want).is_none());
        assert!(plan("See you all tomorrow at the station", &want).is_none());
        assert!(plan("Guten Morgen zusammen, wie geht es euch?", &want).is_some());
    }

    #[test]
    fn translations_go_into_the_first_language_there_is_a_way_into() {
        // Polish has no model into it: the next language is the one.
        assert_eq!(reads(&["pl", "de"]).into, "de");
        assert_eq!(Want::new(&["pl".to_owned()]), None);
        assert_eq!(Want::new(&[]), None);
    }

    #[test]
    fn every_language_reaches_every_language_translations_can_go_into() {
        for (from, ..) in LANGUAGES {
            for (into, ..) in LANGUAGES {
                if from == into || !can_translate_into(into) {
                    continue;
                }
                let models = route(from, into).unwrap_or_else(|| panic!("{from} to {into}"));
                assert!((1..=2).contains(&models.len()));
                assert_eq!(models.last().unwrap().target, *into);
                assert!(models[0].source == *from || models[0].source == "mul");
            }
        }
    }

    #[test]
    fn every_model_is_pinned_and_complete() {
        for model in MODELS {
            assert_eq!(model.revision.len(), 40, "{}", model.repository);
            let names: Vec<&str> = model.files.iter().map(|(name, _)| *name).collect();
            for needed in [
                "config.json",
                "model.bin",
                "shared_vocabulary.json",
                "source.spm",
                "target.spm",
            ] {
                assert!(
                    names.contains(&needed),
                    "{} lacks {needed}",
                    model.repository
                );
            }
            for (_, sha256) in model.files {
                assert_eq!(sha256.len(), 64, "{}", model.repository);
            }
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
        let model = route("ca", "es").unwrap()[0];
        let folder = root.path().join("opus-mt-ca-es").join(model.revision);
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join(".verified"), b"").unwrap();
        assert_eq!(ensure_model(root.path(), model).unwrap(), folder);
    }

    #[test]
    fn the_request_hash_is_stable_and_names_the_languages() {
        assert_eq!(fnv(0xcbf2_9ce4_8422_2325, "a"), 0xaf63_dc4c_8601_ec8c);
        let spanish = reads(&["es"]).key();
        assert_ne!(
            request_hash("Bon dia", spanish),
            request_hash("Bon dia!", spanish)
        );
        assert_ne!(
            request_hash("Bon dia", spanish),
            request_hash("Bon dia", reads(&["en"]).key())
        );
        assert_ne!(
            request_hash("Bon dia", spanish),
            request_hash("Bon dia", reads(&["es", "ca"]).key())
        );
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
            None,
            "Bon dia a tots!\n\nAcí teniu les fotos de la festa de dissabte.",
        )
        .unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3, "{text}");
        assert!(lines[0].contains("Buenos días"), "{text}");
        assert!(lines[1].is_empty(), "{text}");
        assert!(lines[2].contains("fiesta"), "{text}");
    }

    /// `ZAPFAST_TRANSLATION_MODELS=<folder>` downloads into that folder
    /// the models these translations need (about 700 MB the first time)
    /// and runs them: through English, and into a language a model writing
    /// several wants named. Without it this passes untouched.
    #[test]
    fn downloaded_models_translate_through_english_and_into_named_languages() {
        let Some(folder) = std::env::var_os("ZAPFAST_TRANSLATION_MODELS") else {
            return;
        };
        set_model_dir(folder.into());
        let mut translators = Translators::default();
        let mut run = |text: &str, read: &[&str]| {
            let (from, models) = plan(text, &reads(read)).unwrap();
            let mut text = text.to_owned();
            for model in models {
                let translator = translators.get(model).unwrap();
                text = translate(translator, model.target_token, &text).unwrap();
            }
            (from, text)
        };
        let (from, text) = run("Obrigado a todos, até amanhã à noite.", &["es"]);
        assert_eq!(from, "pt");
        assert!(text.contains("mañana"), "{text}");
        let (from, text) = run("See you all tomorrow at the station.", &["ar"]);
        assert_eq!(from, "en");
        assert!(
            text.chars().any(|c| ('\u{0600}'..='\u{06ff}').contains(&c)),
            "{text}"
        );
    }

    #[test]
    fn hashes_are_lowercase_hex() {
        assert_eq!(
            hex(&Sha256::digest(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }
}

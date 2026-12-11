//! Replying in a chat's language (`crate::translate::submit_draft`): while
//! a chat's replies go out translated, the composer's draft is translated
//! once the reader stops typing, the composer shows the translation for them
//! to check or reword, and Send sends it, keeping what they wrote beside the
//! message on this computer.
//!
//! Which chats reply translated, and into what, is the account's
//! `reply_languages`. A chat whose others write in a language the reader
//! does not read offers it; any other chat, through the composer's menu.

use std::time::{Duration, Instant};

use super::App;
use crate::backend::Command;
use crate::model::{ChatId, Written};
use crate::translate::Outcome;

/// How long the draft stays as it is before it is translated: a word's
/// pause, not every keystroke.
pub(crate) const DRAFT_PAUSE: Duration = Duration::from_millis(400);
/// The received messages looked at, newest first, for a chat's language.
const LANGUAGE_LOOKBACK: usize = 30;

/// The composer's translation into its chat's language.
#[derive(Clone, Debug)]
pub struct DraftTranslation {
    pub chat: ChatId,
    /// The language the draft goes out in (ISO 639-1).
    pub into: String,
    /// The draft last seen, as `crate::translate::draft_hash`, and since
    /// when, to wait out the typing.
    seen: Option<(u64, Instant)>,
    /// The draft asked about and its translation, `None` while waiting.
    asked: Option<(u64, Option<Outcome>)>,
    /// The reader's own wording, which no longer follows the draft.
    pub edited: Option<String>,
}

/// What the composer has to send for its draft while replies go out
/// translated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DraftState {
    /// The translation of the draft as it stands, or the reader's wording.
    Ready(String),
    /// Still being made, or waiting for the reader to stop typing.
    Translating,
    /// The translation failed.
    Failed,
}

impl App {
    /// The language replies in `chat` go out in, while they go out
    /// translated and messages are translated at all.
    pub fn reply_language(&self, chat: &str) -> Option<&str> {
        self.settings.translation(self.locale)?;
        self.account()
            .settings
            .reply_languages
            .get(chat)
            .map(String::as_str)
    }

    /// The language the others in `chat` write in when the reader does not
    /// read it: that of its newest received message with a translation.
    pub fn chat_language(&self, chat: &str) -> Option<String> {
        self.settings.translation(self.locale)?;
        self.conversations
            .get(chat)?
            .messages
            .iter()
            .rev()
            .filter(|message| !message.from_me)
            .take(LANGUAGE_LOOKBACK)
            .find_map(|message| {
                match self
                    .translations
                    .get(&(message.chat.clone(), message.id.clone()))
                {
                    Some((
                        _,
                        Some(Outcome::Translated { from, .. } | Outcome::Translating { from }),
                    )) => Some(from.clone()),
                    _ => None,
                }
            })
    }

    /// The composer's translation, while the open chat's replies go out
    /// translated and the composer holds a text message: not an edit, a
    /// caption or a recording.
    pub fn draft_translation(&self) -> Option<&DraftTranslation> {
        let translation = self.draft_translation.as_ref()?;
        let chat = self.open_chat.as_deref()?;
        (translation.chat == chat
            && self.reply_language(chat) == Some(translation.into.as_str())
            && self.editing.is_none()
            && self.pending.is_empty()
            && self.recording.is_none())
        .then_some(translation)
    }

    /// What the composer's draft has to send while replies go out
    /// translated; `None` when they don't, or the composer is empty.
    pub fn draft_state(&self) -> Option<DraftState> {
        let translation = self.draft_translation()?;
        if let Some(edited) = &translation.edited {
            return Some(DraftState::Ready(edited.clone()));
        }
        let draft = self.composer.trim();
        if draft.is_empty() {
            return None;
        }
        let hash = crate::translate::draft_hash(draft, &translation.into);
        Some(match &translation.asked {
            Some((asked, Some(Outcome::Translated { text, .. }))) if *asked == hash => {
                DraftState::Ready(text.clone())
            }
            Some((asked, Some(Outcome::Failed | Outcome::Untranslated))) if *asked == hash => {
                DraftState::Failed
            }
            _ => DraftState::Translating,
        })
    }

    /// The composer's text to send and what the reader wrote, when the
    /// draft goes out translated: `None` sends the composer as it is.
    pub(crate) fn translated_send(&self) -> Option<(String, Written)> {
        let translation = self.draft_translation()?;
        let DraftState::Ready(text) = self.draft_state()? else {
            return None;
        };
        Some((
            text,
            Written {
                sent_in: translation.into.clone(),
                text: self.composer.trim().to_owned(),
            },
        ))
    }

    /// Follows the open chat's draft: a new chat or language starts afresh,
    /// and a draft left alone for [`DRAFT_PAUSE`] is translated.
    pub(super) fn pump_draft_translation(&mut self, ctx: &egui::Context, now: Instant) {
        let Some(chat) = self.open_chat.clone() else {
            return;
        };
        let Some(into) = self.reply_language(&chat).map(str::to_owned) else {
            return;
        };
        if self
            .draft_translation
            .as_ref()
            .is_none_or(|translation| translation.chat != chat || translation.into != into)
        {
            self.draft_translation = Some(DraftTranslation {
                chat,
                into: into.clone(),
                seen: None,
                asked: None,
                edited: None,
            });
        }
        if self.draft_translation().is_none() {
            return;
        }
        let draft = self.composer.trim().to_owned();
        let hash = crate::translate::draft_hash(&draft, &into);
        let read = self.settings.read_languages(self.locale);
        let Some(translation) = self.draft_translation.as_mut() else {
            return;
        };
        if draft.is_empty() || translation.edited.is_some() {
            translation.seen = None;
            return;
        }
        if translation
            .asked
            .as_ref()
            .is_some_and(|(asked, _)| *asked == hash)
        {
            return;
        }
        let since = match translation.seen {
            Some((seen, since)) if seen == hash => since,
            _ => {
                translation.seen = Some((hash, now));
                now
            }
        };
        let waited = now.duration_since(since);
        if waited < DRAFT_PAUSE {
            ctx.request_repaint_after(DRAFT_PAUSE - waited);
            return;
        }
        translation.asked = Some((hash, None));
        self.backend.send(Command::TranslateDraft {
            request: hash,
            text: draft,
            into,
            read,
        });
    }

    /// The translation thread's word on a draft: kept only while the
    /// composer still asks about it.
    pub(crate) fn draft_translated(&mut self, request: u64, outcome: Outcome) {
        if let Some(translation) = self.draft_translation.as_mut()
            && let Some((asked, answer)) = translation.asked.as_mut()
            && *asked == request
        {
            *answer = Some(outcome);
        }
    }

    /// Replies in `chat` go out in `language`, or as written for `None`.
    pub(super) fn set_reply_language(&mut self, chat: ChatId, language: Option<String>) {
        if self.reply_choosing.as_ref() == Some(&chat) {
            self.reply_choosing = None;
        }
        let account = &mut **self;
        let changed = match language {
            Some(language) => {
                account
                    .settings
                    .reply_languages
                    .insert(chat, language.clone())
                    != Some(language)
            }
            None => account.settings.reply_languages.remove(&chat).is_some(),
        };
        if changed {
            account.mark_settings_dirty();
        }
        self.focus_composer = true;
    }

    /// The reader's wording of the translation, or `None` for the
    /// translation again, made afresh (after a failure, too).
    pub(super) fn edit_draft_translation(&mut self, text: Option<String>) {
        if let Some(translation) = self.draft_translation.as_mut() {
            if text.is_none() {
                translation.asked = None;
            }
            translation.edited = text;
        }
    }

    /// Once a translated draft is sent, the next one starts afresh.
    pub(super) fn draft_sent(&mut self) {
        if let Some(translation) = self.draft_translation.as_mut() {
            translation.edited = None;
            translation.seen = None;
            translation.asked = None;
        }
    }

    /// Shows `translation` as the open chat's draft's, as if the
    /// translation thread had made it: for the demo and tests.
    #[cfg(any(test, feature = "demo"))]
    pub(crate) fn show_draft_translation(&mut self, translation: &str) {
        let Some(chat) = self.open_chat.clone() else {
            return;
        };
        let Some(into) = self.reply_language(&chat).map(str::to_owned) else {
            return;
        };
        let from = self
            .settings
            .read_languages(self.locale)
            .first()
            .cloned()
            .unwrap_or_default();
        let hash = crate::translate::draft_hash(self.composer.trim(), &into);
        self.draft_translation = Some(DraftTranslation {
            chat,
            into,
            seen: None,
            asked: Some((
                hash,
                Some(Outcome::Translated {
                    from,
                    text: translation.to_owned(),
                }),
            )),
            edited: None,
        });
    }
}

//! Translating received messages (`crate::translate`): a translation already
//! in the archive answers at once; otherwise the translation thread makes one,
//! which comes back as `Command::Translated` and is filed before the window
//! hears of it.
//!
//! The other way, the composer's draft is translated into the chat's
//! language, and a message sent translated keeps what the reader wrote in
//! the same table, under `crate::translate::written_hash`: it never leaves
//! this computer.

use super::{Command, Event, Worker};
use crate::archive::Translation;
use crate::model::ChatId;
use crate::translate::Outcome;

impl Worker {
    pub(super) fn translate(
        &mut self,
        chat: ChatId,
        id: String,
        text: String,
        want: crate::translate::Want,
        from_me: bool,
        from: Option<String>,
    ) {
        if from_me {
            let source = crate::translate::written_hash(&text);
            let outcome = match self.archive.translation(&chat, &id, source) {
                Ok(Some(written)) => Outcome::Written {
                    sent_in: written.language,
                    text: written.text,
                },
                Ok(None) => Outcome::Untranslated,
                Err(error) => {
                    log::warn!("what we wrote not read: {error}");
                    Outcome::Untranslated
                }
            };
            self.emit(Event::Translation {
                chat,
                id,
                source,
                outcome,
            });
            return;
        }
        let source = crate::translate::request_hash(&text, want.key());
        // The reader's word on the language replaces what is kept, under
        // the same hash, so it is what the message shows from now on.
        let kept = match from {
            Some(_) => Ok(None),
            None => self.archive.translation(&chat, &id, source),
        };
        match kept {
            Ok(Some(translation)) => {
                // An empty text is the reader having taken it away.
                let outcome = if translation.text.is_empty() {
                    Outcome::Hidden {
                        from: translation.language,
                    }
                } else {
                    Outcome::Translated {
                        from: translation.language,
                        text: translation.text,
                    }
                };
                self.emit(Event::Translation {
                    chat,
                    id,
                    source,
                    outcome,
                });
                return;
            }
            Ok(None) => {}
            Err(error) => log::warn!("translation not read: {error}"),
        }
        let commands = self.commands.clone();
        let waker = self.waker.clone();
        crate::translate::submit(
            text,
            want,
            from,
            Box::new(move |outcome| {
                let _ = commands.send(Command::Translated {
                    chat: chat.clone(),
                    id: id.clone(),
                    source,
                    outcome,
                });
                waker.wake();
            }),
        );
    }

    pub(super) fn translation_done(
        &mut self,
        chat: ChatId,
        id: String,
        source: u64,
        outcome: Outcome,
    ) {
        if let Outcome::Translated { from, text } = &outcome
            && !text.is_empty()
        {
            let translation = Translation {
                language: from.clone(),
                text: text.clone(),
            };
            if let Err(error) = self
                .archive
                .set_translation(&chat, &id, source, &translation)
            {
                log::warn!("translation not stored: {error}");
            }
        }
        self.emit(Event::Translation {
            chat,
            id,
            source,
            outcome,
        });
    }

    /// Keeps a received message untranslated, as a translation from `from`
    /// with no text, under `source`: an edit or a change of languages
    /// translates it again, and so does the reader picking a language.
    pub(super) fn hide_translation(&mut self, chat: ChatId, id: String, source: u64, from: String) {
        let hidden = Translation {
            language: from.clone(),
            text: String::new(),
        };
        if let Err(error) = self.archive.set_translation(&chat, &id, source, &hidden) {
            log::warn!("hidden translation not stored: {error}");
        }
        self.emit(Event::Translation {
            chat,
            id,
            source,
            outcome: Outcome::Hidden { from },
        });
    }

    /// Translates the composer's draft; the answer goes straight to the
    /// window, since a draft is not kept.
    pub(super) fn translate_draft(
        &mut self,
        request: u64,
        text: String,
        into: String,
        read: Vec<String>,
    ) {
        let events = self.events.clone();
        let waker = self.waker.clone();
        crate::translate::submit_draft(
            text,
            into,
            read,
            Box::new(move |outcome| {
                let _ = events.send(Event::DraftTranslation { request, outcome });
                waker.wake();
            }),
        );
    }

    /// Keeps what the reader wrote beside the message `id` that went out
    /// translated; `source` is the sent text's
    /// `crate::translate::written_hash`.
    pub(super) fn keep_written(
        &mut self,
        chat: &str,
        id: &str,
        source: u64,
        written: crate::model::Written,
    ) {
        let kept = Translation {
            language: written.sent_in,
            text: written.text,
        };
        if let Err(error) = self.archive.set_translation(chat, id, source, &kept) {
            log::warn!("what we wrote not stored: {error}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PEER: &str = "15550002222@s.whatsapp.net";

    /// What the reader wrote stays beside the message it went out as, and
    /// answers that message's own ask; an edit, a message sent as written,
    /// and a deleted message have none.
    #[tokio::test]
    async fn what_was_written_answers_for_the_message_it_went_out_as() {
        let (mut worker, events, _, _) = super::super::receipt_tests::worker();
        worker.archive.ensure_chat(PEER, "Fixture").unwrap();
        let sent = "Jo porto el pa";
        for id in ["out", "plain"] {
            let mut message = crate::archive::tests::message(PEER, id, 10, true);
            message.content = crate::model::Content::text(sent.to_owned());
            worker.archive.insert_message(&message, None).unwrap();
        }
        worker.keep_written(
            PEER,
            "out",
            crate::translate::written_hash(sent),
            crate::model::Written {
                sent_in: "ca".into(),
                text: "Yo llevo el pan".into(),
            },
        );
        let want = crate::translate::Want::new(&["es".to_owned()]).unwrap();
        let ask = |worker: &mut Worker, id: &str, text: &str| {
            worker.translate(
                PEER.into(),
                id.into(),
                text.into(),
                want.clone(),
                true,
                None,
            );
            events
                .try_iter()
                .find_map(|event| match event {
                    Event::Translation {
                        outcome, source, ..
                    } => Some((source, outcome)),
                    _ => None,
                })
                .expect("answered at once")
        };
        assert_eq!(
            ask(&mut worker, "out", sent),
            (
                crate::translate::written_hash(sent),
                Outcome::Written {
                    sent_in: "ca".into(),
                    text: "Yo llevo el pan".into(),
                }
            )
        );
        // Our own messages are never translated, only looked up.
        assert_eq!(ask(&mut worker, "plain", sent).1, Outcome::Untranslated);
        assert_eq!(
            ask(&mut worker, "out", "Jo porto el pa i el vi").1,
            Outcome::Untranslated,
            "an edit no longer matches"
        );
        worker.archive.delete_message(PEER, "out").unwrap();
        assert_eq!(ask(&mut worker, "out", sent).1, Outcome::Untranslated);
    }

    /// A translation the reader took away stays away for the same text and
    /// languages, without translating it again; an edit asks afresh.
    #[tokio::test]
    async fn a_hidden_translation_stays_hidden() {
        let (mut worker, events, _, _) = super::super::receipt_tests::worker();
        worker.archive.ensure_chat(PEER, "Fixture").unwrap();
        let text = "Bon dia a tots!";
        let mut message = crate::archive::tests::message(PEER, "in", 10, false);
        message.content = crate::model::Content::text(text.to_owned());
        worker.archive.insert_message(&message, None).unwrap();
        let want = crate::translate::Want::new(&["es".to_owned()]).unwrap();
        let source = crate::translate::request_hash(text, want.key());
        let answer = || {
            events.try_iter().find_map(|event| match event {
                Event::Translation { outcome, .. } => Some(outcome),
                _ => None,
            })
        };
        let hidden = Outcome::Hidden { from: "ca".into() };
        worker.hide_translation(PEER.into(), "in".into(), source, "ca".into());
        assert_eq!(answer(), Some(hidden.clone()));
        worker.translate(PEER.into(), "in".into(), text.into(), want, false, None);
        assert_eq!(answer(), Some(hidden));
        let edited = crate::translate::request_hash("Bon dia!", 0);
        assert_eq!(
            worker.archive.translation(PEER, "in", edited).unwrap(),
            None
        );
    }
}

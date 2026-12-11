//! Translating received messages (`crate::translate`): a translation already
//! in the archive answers at once; otherwise the translation thread makes one,
//! which comes back as `Command::Translated` and is filed before the window
//! hears of it.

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
    ) {
        let source = crate::translate::request_hash(&text, want.key());
        match self.archive.translation(&chat, &id, source) {
            Ok(Some(translation)) => {
                self.emit(Event::Translation {
                    chat,
                    id,
                    source,
                    outcome: Outcome::Translated {
                        from: translation.language,
                        text: translation.text,
                    },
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
        if let Outcome::Translated { from, text } = &outcome {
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
}

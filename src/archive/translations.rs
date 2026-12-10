//! Translations of received messages (`crate::translate`), kept so a message
//! is translated once rather than every time it comes into view.
//!
//! A translation is message content, so it lives in the encrypted archive and
//! goes with its message: a trigger drops it when the message is deleted or
//! moves to another chat. `source` is a hash of the text it was made from; an
//! edit changes the text, and the stale translation is made again.

use super::{Archive, OptionalExtension, Result, params};

pub const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS translations (
    chat TEXT NOT NULL,
    id TEXT NOT NULL,
    source INTEGER NOT NULL,
    language TEXT NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (chat, id)
);
CREATE TRIGGER IF NOT EXISTS delete_translations AFTER DELETE ON messages BEGIN
    DELETE FROM translations WHERE chat = OLD.chat AND id = OLD.id;
END;
CREATE TRIGGER IF NOT EXISTS move_translations AFTER UPDATE OF chat, id ON messages BEGIN
    DELETE FROM translations WHERE chat = OLD.chat AND id = OLD.id;
END;
";

/// A stored translation: the language it was made from (ISO 639-1) and its
/// text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Translation {
    pub language: String,
    pub text: String,
}

impl Archive {
    /// The translation of a message, when one was made from text hashing to
    /// `source`.
    pub fn translation(&self, chat: &str, id: &str, source: u64) -> Result<Option<Translation>> {
        self.connection
            .query_row(
                "SELECT language, text FROM translations
                 WHERE chat = ?1 AND id = ?2 AND source = ?3",
                // SQLite integers are signed; the bits are what matter.
                params![chat, id, source as i64],
                |row| {
                    Ok(Translation {
                        language: row.get(0)?,
                        text: row.get(1)?,
                    })
                },
            )
            .optional()
    }

    /// Stores a message's translation, replacing an older one. A message no
    /// longer in the archive gets none.
    pub fn set_translation(
        &self,
        chat: &str,
        id: &str,
        source: u64,
        translation: &Translation,
    ) -> Result<()> {
        self.connection.execute(
            "INSERT INTO translations (chat, id, source, language, text)
             SELECT ?1, ?2, ?3, ?4, ?5
             WHERE EXISTS (SELECT 1 FROM messages WHERE chat = ?1 AND id = ?2)
             ON CONFLICT(chat, id) DO UPDATE SET
                source = excluded.source,
                language = excluded.language,
                text = excluded.text",
            params![
                chat,
                id,
                source as i64,
                translation.language,
                translation.text
            ],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn translation(text: &str) -> Translation {
        Translation {
            language: "ca".into(),
            text: text.into(),
        }
    }

    #[test]
    fn a_translation_is_kept_for_its_text_and_goes_with_its_message() {
        let root = tempfile::tempdir().unwrap();
        let archive = Archive::open_with_key(&root.path().join("fixture.db"), &[3; 32]).unwrap();
        let chat = "1@g.us";
        archive.ensure_chat(chat, "Group").unwrap();
        archive
            .insert_message(&crate::archive::tests::message(chat, "A", 100, false), None)
            .unwrap();

        archive
            .set_translation(chat, "A", 7, &translation("Buenos días"))
            .unwrap();
        assert_eq!(
            archive.translation(chat, "A", 7).unwrap(),
            Some(translation("Buenos días"))
        );
        // An edited text hashes differently: the old translation is stale.
        assert_eq!(archive.translation(chat, "A", 8).unwrap(), None);

        archive
            .set_translation(chat, "A", 8, &translation("Hola"))
            .unwrap();
        assert_eq!(
            archive.translation(chat, "A", 8).unwrap(),
            Some(translation("Hola"))
        );

        archive.delete_message(chat, "A").unwrap();
        let rows: i64 = archive
            .connection
            .query_row("SELECT COUNT(*) FROM translations", [], |row| row.get(0))
            .unwrap();
        assert_eq!(rows, 0);
    }

    #[test]
    fn a_message_not_in_the_archive_gets_no_translation() {
        let root = tempfile::tempdir().unwrap();
        let archive = Archive::open_with_key(&root.path().join("fixture.db"), &[3; 32]).unwrap();
        archive
            .set_translation("1@g.us", "missing", 1, &translation("x"))
            .unwrap();
        assert_eq!(archive.translation("1@g.us", "missing", 1).unwrap(), None);
    }
}

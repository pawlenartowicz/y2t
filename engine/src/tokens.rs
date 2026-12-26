//! `tokenizer.json`: from token numbers to text, and the marks a prompt is made of. `alignment_tokenizer/tokenizer.json`: from words to the
//! pieces that the encoder hears.

use crate::error::{Error, Result, bad};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};

pub const LANGUAGES: [&str; 12] = ["ar", "de", "el", "en", "es", "fr", "it", "ko", "nl", "pl", "pt", "vi"];

pub struct Tokens {
    /// UTF-8 of each token, not always whole characters; marks are empty.
    pieces: Vec<Vec<u8>>,
    /// The numbers of all pieces and marks.
    numbers: HashMap<String, u32>,
}

#[derive(Deserialize)]
struct Raw {
    model: RawModel,
    added_tokens: Vec<Added>,
}

#[derive(Deserialize)]
struct RawModel {
    vocab: HashMap<String, u32>,
}

#[derive(Deserialize)]
struct Added {
    id: u32,
    special: bool,
}

/// Cuts words with byte pair encoding.
pub struct Pieces {
    numbers: HashMap<String, u32>,
    /// The number of the piece that two pieces make, after its rank: lower ranks are joined first.
    merges: HashMap<(u32, u32), (usize, u32)>,
    /// The pieces for single bytes, of which characters without a piece are made.
    bytes: Vec<u32>,
    /// `▁`, the start of a word, which no word keeps as a piece of its own: its number stands for no piece being heard.
    pub blank: u32,
}

#[derive(Deserialize)]
struct RawPieces {
    model: RawMerges,
}

#[derive(Deserialize)]
struct RawMerges {
    vocab: HashMap<String, u32>,
    merges: Vec<(String, String)>,
}

impl Pieces {
    pub fn parse(text: &[u8], count: usize) -> Result<Pieces> {
        let RawPieces { model } = serde_json::from_slice(text).map_err(|e| Error::Model(format!("alignment_tokenizer/tokenizer.json: {e}")))?;
        let number = |piece: &str| model.vocab.get(piece).copied();
        let merge = |(rank, (a, b)): (usize, &(String, String))| Some(((number(a)?, number(b)?), (rank, number(&format!("{a}{b}"))?)));
        let merges = model.merges.iter().enumerate().map(merge).collect::<Option<_>>();
        let bytes = (0..=255).map(|b| number(&format!("<0x{b:02X}>"))).collect::<Option<_>>();
        let (Some(merges), Some(bytes), Some(blank)) = (merges, bytes, number("▁")) else {
            return bad("alignment_tokenizer/tokenizer.json lacks a piece");
        };
        if model.vocab.values().any(|&id| id as usize >= count) {
            return bad("alignment_tokenizer/tokenizer.json has more pieces than the model");
        }
        Ok(Pieces { numbers: model.vocab, merges, bytes, blank })
    }

    /// The pieces of the word in lower case, without anything but letters, digits and points between two digits. Can be none.
    /// The model has no piece for ß and ς.
    pub fn cut(&self, word: &str) -> Vec<u32> {
        let word: Vec<char> = word.to_lowercase().replace('ß', "ss").replace('ς', "σ").chars().collect();
        let is_digit = |i: Option<usize>| i.and_then(|i| word.get(i)).is_some_and(|c| c.is_numeric());
        let mut pieces = vec![self.blank];
        for (i, &c) in word.iter().enumerate() {
            if c.is_alphanumeric() || c == '.' && is_digit(i.checked_sub(1)) && is_digit(Some(i + 1)) {
                let c = c.to_string();
                match self.numbers.get(&c) {
                    Some(&piece) => pieces.push(piece),
                    None => pieces.extend(c.bytes().map(|b| self.bytes[b as usize])),
                }
            }
        }
        let next = |pieces: &[u32]| {
            let pairs = pieces.windows(2).enumerate();
            pairs.filter_map(|(at, p)| self.merges.get(&(p[0], p[1])).map(|&(rank, new)| (rank, at, new))).min()
        };
        while let Some((_, at, new)) = next(&pieces) {
            pieces.splice(at..at + 2, [new]);
        }
        pieces.retain(|&p| p != self.blank);
        pieces
    }
}

impl Tokens {
    pub fn parse(text: &[u8], vocab: usize) -> Result<Tokens> {
        let raw: Raw = serde_json::from_slice(text).map_err(|e| Error::Model(format!("tokenizer.json: {e}")))?;
        let marks: HashSet<u32> = raw.added_tokens.iter().filter(|t| t.special).map(|t| t.id).collect();
        let mut pieces = vec![Vec::new(); vocab];
        for (piece, &id) in &raw.model.vocab {
            let Some(to) = pieces.get_mut(id as usize) else {
                return bad("tokenizer.json has more tokens than the model");
            };
            if marks.contains(&id) {
                continue;
            }
            let byte = piece.strip_prefix("<0x").and_then(|p| p.strip_suffix('>')).filter(|p| p.len() == 2);
            *to = match byte.and_then(|b| u8::from_str_radix(b, 16).ok()) {
                Some(b) => vec![b],
                None => piece.replace('▁', " ").into_bytes(),
            };
        }
        let tokens = Tokens { pieces, numbers: raw.model.vocab };
        if LANGUAGES.iter().any(|l| tokens.prompt(l).is_none()) {
            return bad("tokenizer.json lacks a mark of the prompt");
        }
        Ok(tokens)
    }

    /// What the decoder starts with, for one of [`LANGUAGES`]. `verbatim` keeps "um" and repeated words.
    pub fn prompt(&self, language: &str) -> Option<Vec<u32>> {
        if !LANGUAGES.contains(&language) {
            return None;
        }
        let language = format!("<|{language}|>");
        let words = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", &language];
        words.iter().map(|w| self.numbers.get(*w).copied()).collect()
    }

    pub fn text(&self, tokens: &[u32]) -> String {
        let bytes: Vec<u8> = tokens.iter().filter_map(|&t| self.pieces.get(t as usize)).flatten().copied().collect();
        String::from_utf8_lossy(&bytes).trim().to_owned()
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    const FILE: &str = r#"{"added_tokens": [{"id": 0, "special": true}, {"id": 1, "special": true}, {"id": 2, "special": true}, {"id": 3, "special": true}],
        "model": {"vocab": {"<|startofcontext|>": 0, "<|startoftranscript|>": 1, "<|pnc|>": 2, "<|verbatim|>": 3, "▁": 4, "▁caf": 5, "<0xC3>": 6, "<0xA9>": 7,
        "s": 8, "<|de|>": 9, "<|en|>": 10, "<|es|>": 11, "<|fr|>": 12, "<|it|>": 13, "<|nl|>": 14, "<|pl|>": 15, "<|pt|>": 16, "<|ja|>": 17,
        "<|ar|>": 18, "<|el|>": 19, "<|ko|>": 20, "<|vi|>": 21}}}"#;

    /// Letters, digits and bytes, and a few longer pieces. `▁` is the last one.
    pub fn alignment_file() -> (String, usize) {
        let merges = [["▁", "a"], ["s", "s"], ["a", "b"], ["ab", "a"], ["▁", "1"], ["▁1", "."]];
        let bytes = (0..=255).map(|b| format!("<0x{b:02X}>"));
        let all = bytes.chain(('a'..='z').chain('0'..='9').map(String::from)).chain([".".into()]).chain(merges.iter().map(|m| m.concat()));
        let vocab: HashMap<String, usize> = all.chain(["▁".into()]).enumerate().map(|(i, p)| (p, i)).collect();
        (serde_json::json!({"model": {"vocab": vocab, "merges": merges}}).to_string(), vocab.len())
    }

    pub fn pieces() -> Pieces {
        let (file, count) = alignment_file();
        Pieces::parse(file.as_bytes(), count).unwrap()
    }

    #[test]
    fn cuts_words() {
        let p = pieces();
        let cut = |word| p.cut(word).iter().map(|n| p.numbers.iter().find(|p| p.1 == n).unwrap().0.as_str()).collect::<Vec<_>>().join(" ");
        for (word, want) in [
            ("ababa", "▁a b aba"),
            ("«Straße!»", "s t r a ss e"),
            ("(1.000,5.)", "▁1. 0 0 0 5"),
            ("1.a.2", "▁1 a 2"),
            ("don't", "d o n t"),
            ("ΟΣ", "<0xCE> <0xBF> <0xCF> <0x83>"),
            ("É", "<0xC3> <0xA9>"),
            ("–", ""),
            (".", ""),
            ("▁", ""),
        ] {
            assert_eq!(cut(word), want, "{word}");
        }
    }

    #[test]
    fn refuses_other_pieces() {
        let (file, count) = alignment_file();
        assert!(matches!(Pieces::parse(file.as_bytes(), count - 1), Err(Error::Model(_))));
        for part in ["\"<0x7F>\"", "\"▁\":", "\"aba\""] {
            assert!(matches!(Pieces::parse(file.replace(part, &part.replacen('"', "\"x", 1)).as_bytes(), count), Err(Error::Model(_))), "{part}");
        }
        assert!(matches!(Pieces::parse(b"{}", count), Err(Error::Model(_))));
    }

    #[test]
    fn joins_pieces_and_bytes() {
        let t = Tokens::parse(FILE.as_bytes(), 22).unwrap();
        assert_eq!(t.prompt("pl").unwrap(), [4, 0, 1, 2, 3, 15]);
        assert_eq!((t.prompt("ja"), t.prompt("verbatim")), (None, None));
        assert_eq!(t.text(&[4, 3, 5, 6, 7, 8, 5, 2, 99]), "cafés caf");
        assert_eq!(t.text(&[5, 6]), "caf\u{fffd}");
    }

    #[test]
    fn refuses_other_files() {
        assert!(matches!(Tokens::parse(FILE.as_bytes(), 8), Err(Error::Model(_))));
        for mark in ["pnc", "|pl|"] {
            assert!(matches!(Tokens::parse(FILE.replace(mark, "xyz").as_bytes(), 22), Err(Error::Model(_))), "{mark}");
        }
        assert!(matches!(Tokens::parse(b"{}", 22), Err(Error::Model(_))));
    }
}

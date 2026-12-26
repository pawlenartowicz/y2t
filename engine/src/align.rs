//! When each word of a text was said: the most likely order of its pieces and of blanks over time (CTC forced alignment, found with the
//! Viterbi algorithm).

use crate::tokens::Pieces;
use serde::Serialize;

/// Hundredths of a second from one encoder frame to the next.
const FRAME: usize = 8;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Word {
    /// Begins with a space.
    pub text: String,
    /// Start and end in seconds.
    pub timestamp: [f64; 2],
}

/// Every word of `text`. `score` is how well a piece fits a frame, a log-probability up to a constant for each frame. No time is after
/// `end`, in seconds. A word that cannot be timed gets the end of the word before it.
pub fn words(text: &str, pieces: &Pieces, frames: usize, end: f64, score: impl Fn(usize, u32) -> f32) -> Vec<Word> {
    let words: Vec<(&str, Vec<u32>)> = text.split(' ').filter(|w| !w.is_empty()).map(|w| (w, pieces.cut(w))).collect();
    let all: Vec<u32> = words.iter().flat_map(|w| &w.1).copied().collect();
    // Equal pieces in a row need a blank between them.
    let least = all.len() + all.windows(2).filter(|w| w[0] == w[1]).count();
    // In fast speech every frame counts as two.
    let split = if frames >= least { 1 } else { 2 };
    let spans =
        if all.is_empty() || frames * split < least { Vec::new() } else { place(&all, pieces.blank, frames * split, |step, piece| score(step / split, piece)) };
    let time = |step: usize| ((step * FRAME / split) as f64 / 100.0).min(end);
    let (mut next, mut last) = (0, 0.0);
    let timed = words.into_iter().map(|(word, pieces)| {
        let heard = spans.get(next..next + pieces.len()).and_then(|s| Some([time(s.first()?.0), time(s.last()?.1)]));
        next += pieces.len();
        let timestamp = heard.unwrap_or([last; 2]);
        last = timestamp[1];
        Word { text: format!(" {word}"), timestamp }
    });
    timed.collect()
}

/// For each piece its first step and the one after its last. There must be a piece, and enough steps for all.
fn place(pieces: &[u32], blank: u32, steps: usize, score: impl Fn(usize, u32) -> f32) -> Vec<(usize, usize)> {
    // State `2 * i + 1` is piece `i`, the even ones are the blanks around the pieces.
    let states = 2 * pieces.len() + 1;
    // The best sum of scores that ends in each state.
    let mut best = vec![f64::NEG_INFINITY; states];
    best[0] = score(0, blank).into();
    best[1] = score(0, pieces[0]).into();
    // `[step][state]`: how many states the best way there moved on in this step.
    let mut moves = vec![0u8; steps * states];
    for step in 1..steps {
        let quiet = score(step, blank);
        // Downwards, so that the states below still have the sums of the step before.
        for state in (0..states).rev() {
            let may_skip_blank = state % 2 == 1 && state > 1 && pieces[state / 2] != pieces[state / 2 - 1];
            let mut by = 0;
            for more in 1..=state.min(1 + may_skip_blank as usize) {
                if best[state - more] > best[state - by] {
                    by = more;
                }
            }
            let fits = if state % 2 == 0 { quiet } else { score(step, pieces[state / 2]) };
            best[state] = best[state - by] + f64::from(fits);
            moves[step * states + state] = by as u8;
        }
    }
    let mut spans = vec![(0, 0); pieces.len()];
    let mut state = if best[states - 1] > best[states - 2] { states - 1 } else { states - 2 };
    for step in (0..steps).rev() {
        if state % 2 == 1 {
            let span = &mut spans[state / 2];
            *span = (step, span.1.max(step + 1));
        }
        state -= moves[step * states + state] as usize;
    }
    spans
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokens::tests::pieces;

    /// `heard` has a letter for each frame, `_` for the blank.
    fn times(text: &str, heard: &str, end: f64) -> Vec<(String, f64, f64)> {
        let pieces = pieces();
        let heard: Vec<u32> = heard.chars().map(|c| if c == '_' { pieces.blank } else { pieces.cut(&c.to_string())[0] }).collect();
        let score = |frame: usize, piece| if heard[frame] == piece { 0.0 } else { -5.0 };
        words(text, &pieces, heard.len(), end, score).into_iter().map(|w| (w.text, w.timestamp[0], w.timestamp[1])).collect()
    }

    fn word(text: &str, start: f64, end: f64) -> (String, f64, f64) {
        (text.into(), start, end)
    }

    #[test]
    fn a_word_lasts_from_its_first_piece_to_its_last() {
        assert_eq!(times("Cd, e.", "__cc_d__ee_", 9.0), [word(" Cd,", 0.16, 0.48), word(" e.", 0.64, 0.8)]);
        assert_eq!(times("c d", "cd", 9.0), [word(" c", 0.0, 0.08), word(" d", 0.08, 0.16)]);
    }

    #[test]
    fn repeated_pieces_have_a_blank_between_them() {
        assert_eq!(times("cc c", "cc_c__c", 9.0), [word(" cc", 0.0, 0.32), word(" c", 0.48, 0.56)]);
        // Nothing is heard between them, but there has to be something.
        let got = times("c c", "_ccccc_", 9.0);
        assert!(got[0].2 < got[1].1, "{got:?}");
    }

    #[test]
    fn more_pieces_than_frames() {
        assert_eq!(times("cd ef", "cef", 9.0), [word(" cd", 0.0, 0.08), word(" ef", 0.08, 0.24)]);
        // Three pieces and two blanks in six halves of frames.
        let got = times("ccc", "ccc", 9.0);
        assert_eq!((got[0].1, got[0].2 >= 0.2), (0.0, true), "{got:?}");
        // Seven steps are needed, and six are there.
        assert_eq!(times("cc cc", "ccc", 9.0), [word(" cc", 0.0, 0.0), word(" cc", 0.0, 0.0)]);
        assert_eq!(times("c", "", 9.0), [word(" c", 0.0, 0.0)]);
    }

    #[test]
    fn words_without_pieces() {
        let got = times("– c – ▁ d", "_cc_d", 9.0);
        assert_eq!(got, [word(" –", 0.0, 0.0), word(" c", 0.08, 0.24), word(" –", 0.24, 0.24), word(" ▁", 0.24, 0.24), word(" d", 0.32, 0.4)]);
        assert_eq!(times("– –", "__", 9.0), [word(" –", 0.0, 0.0), word(" –", 0.0, 0.0)]);
    }

    #[test]
    fn no_words() {
        assert_eq!(times("", "__c", 9.0), []);
    }

    #[test]
    fn no_word_ends_after_the_sound() {
        assert_eq!(times("c d", "_c_d", 0.29), [word(" c", 0.08, 0.16), word(" d", 0.24, 0.29)]);
    }
}

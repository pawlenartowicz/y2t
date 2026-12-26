//! The whole engine with a tiny model of random weights, so that these run without the real one.

use crate::*;
use std::path::PathBuf;

struct Folder(PathBuf);

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
        (self.0 >> 40) as f32 / (1 << 23) as f32 - 1.0
    }
}

const WIDTH: usize = 64;
const INNER: usize = 96;
const DECODER: usize = 32;
const VOCAB: usize = 64;

/// Names, shapes and factors of all tensors.
fn shapes() -> Vec<(String, Vec<usize>, f32)> {
    let mut out: Vec<(String, Vec<usize>, f32)> = Vec::new();
    let mut add = |name: String, shape: &[usize]| {
        // Random sums keep about their size.
        let factor = if name.contains("norm") { 1.0 } else { 1.5 / (shape[1..].iter().product::<usize>() as f32).sqrt() };
        out.push((name, shape.to_vec(), factor));
    };
    for (i, shape) in [(0, [256, 1, 3, 3]), (2, [256, 1, 3, 3]), (3, [256, 256, 1, 1]), (5, [256, 1, 3, 3]), (6, [256, 256, 1, 1])] {
        add(format!("encoder.pre_encode.conv.{i}.weight"), &shape);
        add(format!("encoder.pre_encode.conv.{i}.bias"), &[256]);
    }
    add("encoder.pre_encode.out.weight".into(), &[WIDTH, 4096]);
    add("encoder.pre_encode.out.bias".into(), &[WIDTH]);
    for l in 0..2 {
        let mut layer = |part: &str, shape: &[usize]| add(format!("encoder.layers.{l}.{part}"), shape);
        for f in ["feed_forward1", "feed_forward2"] {
            for (part, deep, cols) in [("gate", WIDTH, INNER), ("up", WIDTH, INNER), ("down", INNER, WIDTH)] {
                layer(&format!("{f}.{part}_proj.weight"), &[cols, deep]);
                layer(&format!("{f}.{part}_proj.bias"), &[cols]);
            }
        }
        for part in ["norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"] {
            layer(&format!("{part}.weight"), &[WIDTH]);
        }
        for part in ["q", "k", "v", "out"] {
            layer(&format!("self_attn.linear_{part}.weight"), &[WIDTH, WIDTH]);
        }
        layer("self_attn.linear_out.bias", &[WIDTH]);
        layer("self_attn.q_norm.weight", &[WIDTH / 2]);
        layer("self_attn.k_norm.weight", &[WIDTH / 2]);
        for part in ["weight", "bias", "running_mean", "running_var"] {
            layer(&format!("conv.batch_norm.{part}"), &[WIDTH]);
        }
        for (part, shape) in [("depthwise_conv", [WIDTH, 1, 9]), ("pointwise_conv1", [2 * WIDTH, WIDTH, 1]), ("pointwise_conv2", [WIDTH, WIDTH, 1])] {
            layer(&format!("conv.{part}.weight"), &shape);
            layer(&format!("conv.{part}.bias"), &shape[..1]);
        }
    }
    add("encoder.final_norm.weight".into(), &[WIDTH]);
    let pieces = tokens::tests::alignment_file().1;
    add("aux_ctc.heads.0.net.1.weight".into(), &[pieces, WIDTH, 1]);
    add("aux_ctc.heads.0.net.1.bias".into(), &[pieces]);
    let mut decoder = |part: String, shape: &[usize]| add(format!("transf_decoder._decoder.{part}"), shape);
    decoder("encoder_bridge.weight".into(), &[DECODER, WIDTH]);
    decoder("embedding.token_embedding.weight".into(), &[VOCAB, DECODER]);
    decoder("final_norm.weight".into(), &[DECODER]);
    for l in 0..2 {
        for (part, norm, keys) in [("self_attention", "self_norm", 32), ("cross_attention", "cross_norm", 64)] {
            decoder(format!("layers.{l}.{norm}.weight"), &[DECODER]);
            for (mat, shape) in [("q_proj", [64, DECODER]), ("k_proj", [keys, DECODER]), ("v_proj", [keys, DECODER]), ("o_proj", [DECODER, 64])] {
                decoder(format!("layers.{l}.{part}.{mat}.weight"), &shape);
            }
            decoder(format!("layers.{l}.{part}.q_norm.weight"), &[16]);
            decoder(format!("layers.{l}.{part}.k_norm.weight"), &[16]);
        }
        decoder(format!("layers.{l}.ffn_norm.weight"), &[DECODER]);
        for (mat, shape) in [("gate_proj", [INNER, DECODER]), ("up_proj", [INNER, DECODER]), ("down_proj", [DECODER, INNER])] {
            decoder(format!("layers.{l}.ffn.{mat}.weight"), &shape);
        }
    }
    out
}

fn weights(change: impl Fn(&str, &mut [f32])) -> Vec<u8> {
    let (mut list, mut data, mut random) = (serde_json::Map::new(), Vec::new(), Random(1));
    for (name, shape, factor) in shapes() {
        let mut x: Vec<f32> = (0..shape.iter().product()).map(|_| random.next() * factor).collect();
        if name.contains("norm") {
            x.iter_mut().for_each(|v| *v = 1.0 + 0.3 * *v);
        }
        change(&name, &mut x);
        let start = data.len();
        data.extend(x.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()));
        list.insert(name, serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()]}));
    }
    let list = serde_json::to_vec(&list).unwrap();
    [&(list.len() as u64).to_le_bytes()[..], &list, &data].concat()
}

fn small(name: &str) -> Folder {
    let dir = std::env::temp_dir().join(format!("engine-{name}-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("alignment_tokenizer")).unwrap();
    let mut config: serde_json::Value = serde_json::from_str(config::tests::SMALL).unwrap();
    let e = [("hidden_size", WIDTH), ("num_hidden_layers", 2), ("num_attention_heads", 2), ("intermediate_size", INNER)];
    let d = [("vocab_size", VOCAB), ("hidden_size", DECODER), ("num_hidden_layers", 2), ("num_attention_heads", 4), ("num_key_value_heads", 2)];
    let d = d.into_iter().chain([("head_dim", 16), ("intermediate_size", INNER), ("encoder_hidden_size", WIDTH)]);
    e.into_iter().for_each(|(k, v)| config["encoder_config"][k] = v.into());
    d.for_each(|(k, v)| config["decoder_config"][k] = v.into());
    let (alignment, pieces) = tokens::tests::alignment_file();
    config["alignment_head_config"]["word_timestamp_layer"] = 0.into();
    config["alignment_head_config"]["vocab_size"] = pieces.into();
    std::fs::write(dir.join("alignment_tokenizer/tokenizer.json"), alignment).unwrap();
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    // The end is number 3 in `config.json`.
    let marks = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|endoftext|>", "<|pnc|>", "<|verbatim|>"].map(String::from);
    let marks: Vec<String> = marks.into_iter().chain(tokens::LANGUAGES.map(|l| format!("<|{l}|>"))).collect();
    let mut vocab: serde_json::Map<_, _> = marks.iter().enumerate().map(|(i, m)| (m.clone(), i.into())).collect();
    let words = ('A'..='Z').map(String::from).chain(('A'..='Z').map(|c| format!("▁{c}")));
    words.take(VOCAB - marks.len()).enumerate().for_each(|(i, w)| drop(vocab.insert(w, (marks.len() + i).into())));
    let added: Vec<_> = (0..marks.len()).map(|id| serde_json::json!({"id": id, "special": true})).collect();
    std::fs::write(dir.join("tokenizer.json"), serde_json::json!({"added_tokens": added, "model": {"vocab": vocab}}).to_string()).unwrap();
    std::fs::write(dir.join("model.safetensors"), weights(|_, _| {})).unwrap();
    Folder(dir)
}

fn noise(n: usize, level: f32) -> Vec<f32> {
    let mut random = Random(9);
    (0..n).map(|i| (random.next() * 0.3 + (i as f32 * 0.05).sin() * (i as f32 * 0.0007).sin()) * level).collect()
}

fn packed(name: &str) -> &'static [u8] {
    pack::pack(&small(name).0).unwrap().leak()
}

fn say(engine: &Engine, x: &[f32]) -> String {
    let Transcript { text, words } = engine.transcribe(x, "pl").unwrap();
    let joined: String = words.iter().map(|w| w.text.as_str()).collect();
    assert_eq!(joined.split_whitespace().collect::<Vec<_>>(), text.split_whitespace().collect::<Vec<_>>());
    let times: Vec<f64> = words.iter().flat_map(|w| w.timestamp).collect();
    assert!(times.is_sorted() && times.last().is_none_or(|&t| t <= x.len() as f64 / 16000.0), "{times:?}");
    text
}

#[test]
fn every_thread_count_gives_the_same_bits() {
    let file = packed("levels");
    let samples = noise(30000, 0.5);
    let run = |threads| {
        let engine = Engine::new(file, threads).unwrap();
        let mut pool = engine.pool.lock().unwrap();
        let encoded = engine.encode(&mut pool, &samples).unwrap();
        let scores = decoder::scores(engine.isa, &mut pool, &engine.model, &encoded, 6);
        drop(pool);
        (engine.transcribe(&samples, "pl").unwrap(), scores)
    };
    let three = run(3);
    assert!(three.0.text.len() > 10, "{}", three.0.text);
    for threads in [1, 2, 7] {
        assert!(three == run(threads), "{threads} threads");
    }
}

#[test]
fn tokens_one_by_one_are_as_if_together() {
    let engine = Engine::new(packed("together"), 3).unwrap();
    let mut pool = engine.pool.lock().unwrap();
    let encoded = engine.encode(&mut pool, &noise(48000, 0.5)).unwrap();
    let mut scores = |together| decoder::scores(engine.isa, &mut pool, &engine.model, &encoded, together);
    let all = scores(20);
    assert!(all == scores(1) && all == scores(6));
}

#[test]
fn a_text_without_an_end_is_cut_off() {
    let engine = Engine::new(packed("endless"), 2).unwrap();
    let mut pool = engine.pool.lock().unwrap();
    let encoded = engine.encode(&mut pool, &noise(16000, 0.5)).unwrap();
    let prompt = engine.tokens.prompt("pl").unwrap();
    assert_eq!(decoder::write(engine.isa, &mut pool, &engine.model, &encoded, &prompt, 5).unwrap().len(), 5);
}

#[test]
fn words_are_timed_by_the_rows_after_the_layer_in_the_settings() {
    let text = "cd c ef";
    let dir = small("times");
    let time = |engine: &Engine| {
        let encoded = engine.encode(&mut engine.pool.lock().unwrap(), &noise(32000, 0.5)).unwrap();
        (engine.time(text, &encoded, 2.0), encoded)
    };
    let engine = Engine::new(pack::pack(&dir.0).unwrap().leak(), 2).unwrap();
    let (words, encoded) = time(&engine);

    let of = |part: &str| published().into_iter().find(|t| t.0 == format!("aux_ctc.heads.0.net.1.{part}")).unwrap().2;
    let (weight, bias) = (of("weight"), of("bias"));
    let score = |row: usize, piece: u32| {
        let (row, weight) = (&encoded.for_pieces[row * WIDTH..][..WIDTH], &weight[piece as usize * WIDTH..][..WIDTH]);
        row.iter().zip(weight).map(|(x, w)| x * w).sum::<f32>() + bias[piece as usize]
    };
    assert_eq!(words, align::words(text, &engine.pieces, encoded.rows, 2.0, score));
    assert!(words[0].timestamp[1] > 0.0);

    // The layer is number 0, so number 1 does not matter.
    for (layer, same) in [(0, false), (1, true)] {
        let other = weights(|name, x| {
            if name == format!("encoder.layers.{layer}.feed_forward2.down_proj.weight") {
                x.iter_mut().for_each(|v| *v *= -1.0);
            }
        });
        std::fs::write(dir.0.join("model.safetensors"), other).unwrap();
        let changed = time(&Engine::new(pack::pack(&dir.0).unwrap().leak(), 2).unwrap()).1;
        assert_eq!(changed.for_pieces[..] == encoded.for_pieces[..], same, "layer {layer}");
    }
}

#[test]
fn odd_audio() {
    let engine = Engine::new(packed("odd"), 3).unwrap();
    for n in [0, 1, 159, 799] {
        assert_eq!(say(&engine, &vec![0.1; n]), "");
    }
    for n in [800, 801, 1279, 1280, 1281, 2719, 16000, 30 * 16000] {
        say(&engine, &noise(n, 1.0));
    }
    assert_eq!(say(&engine, &vec![0.0; 16000]), "");
    let mut broken = noise(32000, 1.0);
    broken[100] = f32::NAN;
    broken[2000] = f32::INFINITY;
    broken[3000] = f32::NEG_INFINITY;
    broken[4000] = f32::MAX;
    say(&engine, &broken);
    for v in [f32::NAN, f32::INFINITY, 1.0, -1.0, f32::MIN_POSITIVE, 1e-45] {
        say(&engine, &vec![v; 20000]);
    }
    assert!(!say(&engine, &noise(16000, 0.5)).is_empty());
    // The loudest samples are at 0.0004 and 0.0013.
    assert_eq!(say(&engine, &noise(16000, 0.0003)), "");
    assert!(!say(&engine, &noise(16000, 0.001)).is_empty());
    let mut hole = noise(16000, 0.5);
    hole[5000] = 0.0;
    let without = say(&engine, &hole);
    hole[5000] = f32::NAN;
    assert_eq!(say(&engine, &hole), without);
    assert!(matches!(engine.transcribe(&noise(30 * 16000 + 1, 0.5), "pl"), Err(Error::Request(_))));
    assert!(matches!(engine.transcribe(&noise(16000, 0.5), "ja"), Err(Error::Request(_))));
}

/// The tensors of the tiny model as they were before `weights` cut them to brain floats.
fn published() -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let seen = std::cell::RefCell::new(Vec::new());
    weights(|name, x| seen.borrow_mut().push((name.to_owned(), x.iter().map(|v| f32::from_bits(v.to_bits() >> 16 << 16)).collect())));
    let seen: Vec<(String, Vec<f32>)> = seen.into_inner();
    seen.into_iter().zip(shapes()).map(|((name, x), (_, shape, _))| (name, shape, x)).collect()
}

#[test]
fn a_file_is_read_back_as_written() {
    let dir = small("back");
    let packed: &'static [u8] = pack::pack(&dir.0).unwrap().leak();
    let file = file::File::open(packed.into()).unwrap();
    for name in ["config.json", "tokenizer.json", "alignment_tokenizer/tokenizer.json"] {
        assert_eq!(file.text(name).unwrap(), std::fs::read(dir.0.join(name)).unwrap());
    }
    let (mut matrices, mut others) = (0, 0);
    for (name, mut shape, mut x) in published() {
        if name.starts_with("aux_ctc.") {
            // Padded with zeros to whole strips.
            let padded = shape[0].next_multiple_of(16);
            assert!(padded > shape[0]);
            x.resize(x.len() / shape[0] * padded, 0.0);
            shape[0] = padded;
        }
        if let [cols, deep] | [cols, deep, 1] = shape[..] {
            let m = model::mat(&file, name.strip_suffix(".weight").unwrap(), deep, cols, false).unwrap();
            assert_eq!((m.quads(0).as_ptr().addr() - packed.as_ptr().addr()) % 64, 0, "{name}");
            for (c, x) in x.chunks_exact(deep).enumerate() {
                let (quads, finish) = (m.quads(c / 16), m.finish(c / 16));
                let bytes: Vec<i8> = (0..deep).map(|k| quads[k / 4][c % 16 * 4 + k % 4]).collect();
                let step = finish.scale[c % 16];
                let mut one = vec![0.0; deep];
                one[c % deep] = 1.0;
                assert_eq!(m.output(c, &one), bytes[c % deep] as f32 * step, "{name}");
                assert!(bytes.iter().zip(x).all(|(&b, x)| (b as f32 * step - x).abs() <= 0.5001 * step), "{name}");
                let largest = if x.iter().all(|&x| x == 0.0) { 0 } else { 127 };
                assert_eq!(bytes.iter().map(|b| b.unsigned_abs()).max(), Some(largest), "{name}");
                assert_eq!(finish.sums[c % 16], bytes.iter().map(|&b| b as i32).sum::<i32>(), "{name}");
            }
            matrices += 1;
        } else if !name.contains("batch_norm") && !name.contains("depthwise") {
            assert_eq!(model::floats(&file, &name, &shape).unwrap(), x, "{name}");
            others += 1;
        }
    }
    assert_eq!((matrices, others), (2 * 12 + 2 * 11 + 4, 10 + 2 * 15 + 1 + 1 + 1 + 1 + 2 * 7));

    let of = |part: &str| published().into_iter().find(|t| t.0 == format!("encoder.layers.1.conv.{part}")).unwrap().2;
    let [scale, shift, mean, var] = ["weight", "bias", "running_mean", "running_var"].map(|part| of(&format!("batch_norm.{part}")));
    let (taps, bias) = (of("depthwise_conv.weight"), of("depthwise_conv.bias"));
    let model = model::Model::read(&file).unwrap();
    for c in 0..WIDTH {
        // The normalisation of what the convolution gives for a one at tap 2, and for silence.
        let normal = |y: f32| (y - mean[c]) / (var[c] + 1e-5).sqrt() * scale[c] + shift[c];
        let layer = &model.encoder[1];
        let (tap, silence) = (layer.depth[c / 16][2][c % 16], layer.depth_bias[c / 16][c % 16]);
        assert!((silence - normal(bias[c])).abs() < 1e-5, "{c}");
        assert!((tap + silence - normal(taps[c * 9 + 2] + bias[c])).abs() < 1e-5, "{c}");
    }

    let (_, _, embedding) = published().into_iter().find(|t| t.0.ends_with("token_embedding.weight")).unwrap();
    let mut row = [0.0; DECODER];
    for (token, x) in embedding.chunks_exact(DECODER).enumerate() {
        model.embed(token as u32, &mut row);
        assert_eq!(row, x);
    }
}

#[test]
fn damaged_files_are_errors() {
    let good = packed("damaged");
    let refused = |bytes: &[u8]| Engine::new(bytes.to_vec().leak(), 2).err().map(|e| e.to_string());
    assert_eq!(refused(good), None);
    let list = 8 + u32::from_le_bytes(good[4..8].try_into().unwrap()) as usize;
    for cut in [0, 3, 4, 7, 8, 100, list - 1, list, list + 1, list + 64, good.len() / 2, good.len() - 1] {
        assert!(matches!(Engine::new(&good[..cut], 1), Err(Error::Model(_))), "cut at {cut}");
    }
    let old = [&1u32.to_le_bytes(), &good[4..]].concat();
    assert!(refused(&old).unwrap().contains("format 1, not 2"));
    for (at, value) in [(0, 3), (3, 1), (4, good[4] ^ 1), (7, 0xff), (8, b'x')] {
        let mut b = good.to_vec();
        b[at] = value;
        assert!(refused(&b).is_some(), "byte {at}");
    }
    // The same length, so that the parts stay where they are.
    for (from, to) in [
        ("encoder_bridge", "encoder_brigde"),
        ("aux_ctc.heads.0", "aux_ctc.heads.1"),
        ("\"shape\":[64,4096]", "\"shape\":[4096,64]"),
        ("\"bytes\":262656", "\"bytes\":262655"),
        ("\"bytes\":262656", "\"bytes\":999999"),
    ] {
        let text = String::from_utf8(good[8..list].to_vec()).unwrap();
        assert!(text.contains(from), "{from}");
        let b = [&good[..8], text.replacen(from, to, 1).as_bytes(), &good[list..]].concat();
        assert!(refused(&b).is_some(), "{from} {to}");
    }
}

#[test]
fn a_place_beyond_all_numbers_is_an_error() {
    let list = format!(r#"{{"config.json":{{"start":{},"bytes":2,"shape":[]}}}}"#, usize::MAX);
    let file = [&2u32.to_le_bytes()[..], &(list.len() as u32).to_le_bytes(), list.as_bytes(), &[0; 200]].concat();
    assert!(Engine::new(file.leak(), 1).is_err_and(|e| e.to_string().contains("outside the file")));
}

#[test]
fn damaged_published_files_are_not_packed() {
    let dir = small("published");
    let file = dir.0.join("model.safetensors");
    let good = std::fs::read(&file).unwrap();
    let list = 8 + u64::from_le_bytes(*good.first_chunk().unwrap()) as usize;
    let refused = |bytes: &[u8]| {
        std::fs::write(&file, bytes).unwrap();
        let packed = pack::pack(&dir.0).and_then(|file| Ok(Engine::new(file.leak(), 1)?));
        packed.err().map(|e| e.to_string())
    };
    assert_eq!(refused(&good), None);
    for cut in [0, 7, 8, 100, list, list + 1, good.len() - 1] {
        assert!(refused(&good[..cut]).is_some(), "cut at {cut}");
    }
    for (from, to) in [("BF16", "FP16"), ("encoder_bridge", "encoder_brigde"), ("[64,4096]", "[4096,64]"), ("linear_out.bias", "linear_out.sabi")] {
        let text = String::from_utf8(good[8..list].to_vec()).unwrap();
        assert!(text.contains(from), "{from}");
        let b = [&good[..8], text.replacen(from, to, 1).as_bytes(), &good[list..]].concat();
        assert!(refused(&b).is_some(), "{from}");
    }
    for part in ["linear_q.weight", "batch_norm.running_var", "token_embedding"] {
        let nan = weights(|name, x| {
            if name.contains(part) {
                x[5] = f32::NAN;
            }
        });
        assert!(refused(&nan).unwrap().contains("not numbers"), "{part}");
    }
    std::fs::remove_file(&file).unwrap();
    assert!(pack::pack(&dir.0).is_err_and(|e| e.to_string().contains("cannot read")));
}

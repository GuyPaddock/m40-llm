use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use anyhow::{bail, ensure, Context, Result};

use super::config::{read_array, scalar_u32};
use crate::gguf::{GgufScalar, GgufValue};

const CONTROL: u32 = 3;
const USER_DEFINED: u32 = 4;
const UNUSED: u32 = 5;
const BYTE: u32 = 6;

/// The UTF-8 BPE vocabulary stored in a Gemma 4 GGUF.
pub struct Gemma4Tokenizer<'model> {
    tokens: Vec<&'model str>,
    ids: HashMap<&'model str, u32>,
    types: Vec<u32>,
    merges: HashMap<&'model str, HashMap<&'model str, usize>>,
    byte_ids: [Option<u32>; 256],
    bos: u32,
    unknown: u32,
    stops: Vec<u32>,
}

impl<'model> Gemma4Tokenizer<'model> {
    /// Load the text vocabulary, merge priorities, and special IDs from GGUF.
    pub fn from_metadata(metadata: &'model HashMap<String, GgufValue>) -> Result<Self> {
        ensure!(
            metadata
                .get("tokenizer.ggml.model")
                .and_then(GgufValue::as_str)
                == Some("gemma4"),
            "expected a Gemma 4 tokenizer"
        );
        let strings = |key| {
            read_array(metadata, key)?
                .iter()
                .map(|value| match value {
                    GgufScalar::Str(value) => Ok(value.as_str()),
                    _ => bail!("invalid string in {key}"),
                })
                .collect::<Result<Vec<_>>>()
        };
        let tokens = strings("tokenizer.ggml.tokens")?;
        let types = read_array(metadata, "tokenizer.ggml.token_type")?
            .iter()
            .map(|value| scalar_u32(value).context("invalid Gemma 4 token type"))
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            tokens.len() == types.len() && u32::try_from(tokens.len()).is_ok(),
            "invalid Gemma 4 vocabulary"
        );
        let mut ids = HashMap::with_capacity(tokens.len());
        let mut byte_ids = [None; 256];
        for (index, (&token, &kind)) in tokens.iter().zip(&types).enumerate() {
            let id = index as u32;
            ids.entry(token).or_insert(id);
            if kind == BYTE {
                let byte = parse_byte(token)
                    .with_context(|| format!("invalid Gemma 4 byte token {token}"))?;
                byte_ids[byte as usize] = Some(id);
            }
        }
        let token_id = |key| {
            let Some(GgufValue::Scalar(value)) = metadata.get(key) else {
                bail!("missing {key}");
            };
            let id = scalar_u32(value)
                .filter(|id| (*id as usize) < tokens.len())
                .with_context(|| format!("invalid {key}"))?;
            Ok(id)
        };
        let bos = token_id("tokenizer.ggml.bos_token_id")?;
        let eos = token_id("tokenizer.ggml.eos_token_id")?;
        let unknown = token_id("tokenizer.ggml.unknown_token_id")?;
        let mut stops = vec![eos];
        for marker in ["<eos>", "<turn|>", "<|tool_response>"] {
            stops.extend(ids.get(marker));
        }
        let mut merges: HashMap<&str, HashMap<&str, usize>> = HashMap::new();
        for (rank, merge) in strings("tokenizer.ggml.merges")?.into_iter().enumerate() {
            // The first code point may itself be a space in a merge token.
            let (start, _) = merge.char_indices().nth(1).context("empty Gemma 4 merge")?;
            let (separator, _) = merge[start..]
                .match_indices(' ')
                .next()
                .context("invalid Gemma 4 merge")?;
            let (left, right) = merge.split_at(start + separator);
            merges
                .entry(left)
                .or_default()
                .entry(&right[1..])
                .or_insert(rank);
        }
        Ok(Self {
            tokens,
            ids,
            types,
            merges,
            byte_ids,
            bos,
            unknown,
            stops,
        })
    }

    /// Encode the single-user text template, or an already formatted prompt.
    pub fn encode_prompt(&self, prompt: &str, is_raw: bool) -> Result<Vec<u32>> {
        let mut ids = vec![self.bos];
        if is_raw {
            let prompt = prompt
                .strip_prefix(self.tokens[self.bos as usize])
                .unwrap_or(prompt);
            self.encode_formatted(prompt, &mut ids);
        } else {
            self.encode_formatted("<|turn>user\n", &mut ids);
            self.encode_text(prompt.trim(), &mut ids);
            self.encode_formatted(
                "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
                &mut ids,
            );
        }
        if !is_raw {
            for marker in ["<|turn>", "<turn|>", "<|channel>", "<channel|>"] {
                ensure!(
                    self.ids.contains_key(marker),
                    "missing Gemma 4 chat marker {marker}"
                );
            }
        }
        Ok(ids)
    }

    pub fn is_stop(&self, id: u32) -> bool {
        self.stops.contains(&id)
    }

    /// Restore spaces and byte-fallback runs, excluding control tokens.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some((&token, &kind)) = self
                .tokens
                .get(id as usize)
                .zip(self.types.get(id as usize))
            {
                match kind {
                    CONTROL | UNUSED => {}
                    BYTE => bytes.extend(parse_byte(token)),
                    _ => bytes.extend_from_slice(token.as_bytes()),
                }
            }
        }
        String::from_utf8_lossy(&bytes).replace('▁', " ")
    }

    fn encode_formatted(&self, mut text: &str, ids: &mut Vec<u32>) {
        let mut start = 0;
        while let Some(relative) = text[start..].find('<') {
            let offset = start + relative;
            let candidate = &text[offset..];
            let special = candidate
                .char_indices()
                .skip(1)
                .take_while(|(end, _)| *end < 128)
                .filter(|(_, ch)| matches!(ch, '>' | '|'))
                .filter_map(|(end, _)| {
                    let end = end + 1;
                    self.ids.get(&candidate[..end]).copied().map(|id| (end, id))
                })
                .filter(|&(_, id)| matches!(self.types[id as usize], CONTROL | USER_DEFINED))
                .last();
            if let Some((end, id)) = special {
                self.encode_text(&text[..offset], ids);
                ids.push(id);
                text = &candidate[end..];
                start = 0;
            } else {
                start = offset + 1;
            }
        }
        self.encode_text(text, ids);
    }

    fn encode_text(&self, text: &str, ids: &mut Vec<u32>) {
        let text = text.replace(' ', "▁");
        let mut start = 0;
        let mut is_newline = text.starts_with('\n');
        for (offset, ch) in text.char_indices() {
            if (ch == '\n') != is_newline {
                self.encode_run(&text[start..offset], is_newline, ids);
                start = offset;
                is_newline = ch == '\n';
            }
        }
        self.encode_run(&text[start..], is_newline, ids);
    }

    fn encode_run(&self, text: &str, is_newline: bool, ids: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        if is_newline {
            if let Some(&id) = self.ids.get(text) {
                ids.push(id);
                return;
            }
        }

        let mut symbols: Vec<_> = text
            .char_indices()
            .enumerate()
            .map(|(index, (start, ch))| Symbol {
                start,
                end: start + ch.len_utf8(),
                previous: index.checked_sub(1),
                next: (start + ch.len_utf8() < text.len()).then_some(index + 1),
            })
            .collect();
        let mut queue = BinaryHeap::new();
        let schedule = |symbols: &[Symbol], queue: &mut BinaryHeap<_>, left: usize| {
            let Some(right) = symbols[left].next else {
                return;
            };
            let lhs = &symbols[left];
            let rhs = &symbols[right];
            if let Some(&rank) = self
                .merges
                .get(&text[lhs.start..lhs.end])
                .and_then(|ranks| ranks.get(&text[rhs.start..rhs.end]))
            {
                queue.push(Reverse((rank, left, right, lhs.end, rhs.end)));
            }
        };
        for index in 0..symbols.len() {
            schedule(&symbols, &mut queue, index);
        }
        while let Some(Reverse((_, left, right, left_end, right_end))) = queue.pop() {
            if symbols[left].next != Some(right)
                || symbols[left].end != left_end
                || symbols[right].end != right_end
            {
                continue;
            }
            let next = symbols[right].next;
            symbols[left].end = right_end;
            symbols[left].next = next;
            symbols[right].end = 0;
            symbols[right].next = None;
            if let Some(next) = next {
                symbols[next].previous = Some(left);
            }
            if let Some(previous) = symbols[left].previous {
                schedule(&symbols, &mut queue, previous);
            }
            schedule(&symbols, &mut queue, left);
        }
        for symbol in symbols.into_iter().filter(|symbol| symbol.end != 0) {
            let piece = &text[symbol.start..symbol.end];
            if let Some(&id) = self.ids.get(piece) {
                ids.push(id);
            } else {
                ids.extend(
                    piece
                        .bytes()
                        .map(|byte| self.byte_ids[byte as usize].unwrap_or(self.unknown)),
                );
            }
        }
    }
}

struct Symbol {
    start: usize,
    end: usize,
    previous: Option<usize>,
    next: Option<usize>,
}

fn parse_byte(text: &str) -> Option<u8> {
    let hex = text.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

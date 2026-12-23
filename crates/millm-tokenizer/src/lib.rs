use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

pub const SPECIAL_TOKENS: [&str; 7] = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
];

pub const BASE_VOCAB_SIZE: usize = SPECIAL_TOKENS.len() + 256;

#[derive(Debug)]
pub enum TokenizerError {
    Io(std::io::Error),
    Json(serde_json::Error),
    InvalidConfig(String),
    InvalidFormat(String),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "Error de E/S en tokenizador: {err}"),
            Self::Json(err) => write!(f, "Error JSON en tokenizador: {err}"),
            Self::InvalidConfig(msg) => write!(f, "Configuracion invalida en tokenizador: {msg}"),
            Self::InvalidFormat(msg) => write!(f, "Formato invalido de tokenizer.json: {msg}"),
        }
    }
}

impl std::error::Error for TokenizerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Json(err) => Some(err),
            Self::InvalidConfig(_) | Self::InvalidFormat(_) => None,
        }
    }
}

impl From<std::io::Error> for TokenizerError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<serde_json::Error> for TokenizerError {
    fn from(err: serde_json::Error) -> Self {
        Self::Json(err)
    }
}

/// Mapeo reversible Byte-Level estilo GPT-2 sobre los 256 bytes posibles.
pub fn bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut assigned = [false; 256];

    for b in 33u32..=126 {
        table[b as usize] = char::from_u32(b).unwrap_or('\u{FFFD}');
        assigned[b as usize] = true;
    }
    for b in 161u32..=172 {
        table[b as usize] = char::from_u32(b).unwrap_or('\u{FFFD}');
        assigned[b as usize] = true;
    }
    for b in 174u32..=255 {
        table[b as usize] = char::from_u32(b).unwrap_or('\u{FFFD}');
        assigned[b as usize] = true;
    }

    let mut next_cp: u32 = 256;
    for (idx, is_assigned) in assigned.iter().enumerate() {
        if !is_assigned {
            table[idx] = char::from_u32(next_cp).unwrap_or('\u{FFFD}');
            next_cp += 1;
        }
    }
    table
}

/// Mapeo inverso de caracteres Unicode Byte-Level a bytes originales `0..=255`.
pub fn unicode_to_bytes() -> HashMap<char, u8> {
    let b2u = bytes_to_unicode();
    let mut map = HashMap::with_capacity(256);
    for (idx, &ch) in b2u.iter().enumerate() {
        map.insert(ch, idx as u8);
    }
    map
}

/// Pre-tokenizador Byte-Level con la regex GPT-2 clasica usada por
/// `tokenizers.ByteLevel(add_prefix_space=False)`:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
/// La concatenacion de las piezas preserva exactamente todos los bytes.
pub fn pretokenize(text: &str) -> Vec<&str> {
    const CONTRACTIONS: [&str; 7] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < text.len() {
        let rest = &text[pos..];
        // 1. Contracciones inglesas (en el mismo orden que la regex GPT-2).
        let mut contraction: Option<usize> = None;
        if rest.starts_with('\'') {
            for c in CONTRACTIONS {
                if rest.starts_with(c) {
                    contraction = Some(pos + c.len());
                    break;
                }
            }
        }
        if let Some(end) = contraction {
            out.push(&text[pos..end]);
            pos = end;
            continue;
        }
        // 2. ` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`.
        let opt_space = rest.starts_with(' ');
        let cls_start = pos + usize::from(opt_space);
        if cls_start < text.len() {
            let first = text[cls_start..].chars().next().unwrap_or('\0');
            let class = if first.is_alphabetic() {
                Some(0u8)
            } else if first.is_numeric() {
                Some(1u8)
            } else if !first.is_whitespace() {
                Some(2u8)
            } else {
                None
            };
            if let Some(kind) = class {
                let mut end = cls_start + first.len_utf8();
                while let Some(c) = text[end..].chars().next() {
                    let belongs = match kind {
                        0 => c.is_alphabetic(),
                        1 => c.is_numeric(),
                        _ => !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric(),
                    };
                    if !belongs {
                        break;
                    }
                    end += c.len_utf8();
                }
                out.push(&text[pos..end]);
                pos = end;
                continue;
            }
        }
        // 3. `\s+(?!\S)` (bloque de espacios menos el ultimo si sigue un no-espacio)
        //    y `\s+` (bloque completo).
        let first = rest.chars().next().unwrap_or('\0');
        if first.is_whitespace() {
            let mut ws_end = pos + first.len_utf8();
            while let Some(c) = text[ws_end..].chars().next() {
                if !c.is_whitespace() {
                    break;
                }
                ws_end += c.len_utf8();
            }
            if ws_end == text.len() {
                out.push(&text[pos..ws_end]);
                pos = ws_end;
            } else {
                let last_start = text[pos..ws_end]
                    .char_indices()
                    .last()
                    .map(|(i, _)| pos + i)
                    .unwrap_or(pos);
                if last_start > pos {
                    out.push(&text[pos..last_start]);
                    pos = last_start;
                } else {
                    out.push(&text[pos..ws_end]);
                    pos = ws_end;
                }
            }
            continue;
        }
        // Fallback defensivo (no deberia alcanzarse: toda clase esta cubierta).
        let end = pos + first.len_utf8();
        out.push(&text[pos..end]);
        pos = end;
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddedTokenEntry {
    pub id: u32,
    pub content: String,
    #[serde(default)]
    pub single_word: bool,
    #[serde(default)]
    pub lstrip: bool,
    #[serde(default)]
    pub rstrip: bool,
    #[serde(default)]
    pub normalized: bool,
    #[serde(default)]
    pub special: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MergeEntry {
    Pair([String; 2]),
    Joined(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ByteLevelPreTokenizerConfig {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub add_prefix_space: bool,
    #[serde(default)]
    pub trim_offsets: bool,
    #[serde(default)]
    pub use_regex: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BpeModelSection {
    #[serde(rename = "type")]
    pub model_type: String,
    #[serde(default)]
    pub dropout: Option<f32>,
    #[serde(default)]
    pub unk_token: Option<String>,
    #[serde(default)]
    pub continuing_subword_prefix: Option<String>,
    #[serde(default)]
    pub end_of_word_suffix: Option<String>,
    #[serde(default)]
    pub fuse_unk: bool,
    #[serde(default)]
    pub byte_fallback: bool,
    #[serde(default)]
    pub ignore_merges: bool,
    pub vocab: BTreeMap<String, u32>,
    pub merges: Vec<MergeEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerJsonFile {
    pub version: String,
    #[serde(default)]
    pub truncation: Option<serde_json::Value>,
    #[serde(default)]
    pub padding: Option<serde_json::Value>,
    #[serde(default)]
    pub added_tokens: Vec<AddedTokenEntry>,
    #[serde(default)]
    pub normalizer: Option<serde_json::Value>,
    #[serde(default)]
    pub pre_tokenizer: Option<ByteLevelPreTokenizerConfig>,
    #[serde(default)]
    pub post_processor: Option<serde_json::Value>,
    #[serde(default)]
    pub decoder: Option<ByteLevelPreTokenizerConfig>,
    pub model: BpeModelSection,
}

#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<Option<String>>,
    merges: Vec<[String; 2]>,
    merge_ranks: HashMap<(u32, u32), (usize, u32)>,
    special_tokens: Vec<(String, u32)>,
    special_ids: HashSet<u32>,
    byte_to_id: [u32; 256],
    u2b: HashMap<char, u8>,
}

impl BpeTokenizer {
    /// Entrena un tokenizador Byte-Level BPE deterministico sobre textos UTF-8.
    pub fn train(
        texts: &[&str],
        vocab_size: usize,
        min_frequency: usize,
    ) -> Result<Self, TokenizerError> {
        if vocab_size < BASE_VOCAB_SIZE {
            return Err(TokenizerError::InvalidConfig(format!(
                "vocab_size ({vocab_size}) debe ser >= {BASE_VOCAB_SIZE} (7 especiales + 256 bytes)"
            )));
        }
        if min_frequency == 0 {
            return Err(TokenizerError::InvalidConfig(
                "min_frequency debe ser >= 1".to_string(),
            ));
        }
        if texts.iter().all(|t| t.is_empty()) {
            let msg = "Se requiere texto no vacio para entrenar el tokenizador".to_string();
            return Err(TokenizerError::InvalidConfig(msg));
        }

        let b2u = bytes_to_unicode();
        let u2b = unicode_to_bytes();

        let mut vocab: HashMap<String, u32> = HashMap::with_capacity(vocab_size);
        let mut id_to_token: Vec<Option<String>> = Vec::with_capacity(vocab_size);
        let mut special_tokens: Vec<(String, u32)> = Vec::with_capacity(SPECIAL_TOKENS.len());
        let mut special_ids: HashSet<u32> = HashSet::with_capacity(SPECIAL_TOKENS.len());

        for (idx, &sp) in SPECIAL_TOKENS.iter().enumerate() {
            let id = idx as u32;
            let tok = sp.to_string();
            vocab.insert(tok.clone(), id);
            id_to_token.push(Some(tok.clone()));
            special_tokens.push((tok, id));
            special_ids.insert(id);
        }

        let mut byte_chars: Vec<_> = b2u.iter().enumerate().map(|(b, &c)| (c, b)).collect();
        byte_chars.sort_by_key(|&(ch, _)| ch);

        let mut byte_to_id = [0u32; 256];
        for (ch, byte_val) in byte_chars {
            let id = id_to_token.len() as u32;
            let tok = ch.to_string();
            vocab.insert(tok.clone(), id);
            id_to_token.push(Some(tok));
            byte_to_id[byte_val] = id;
        }

        let mut word_counts: BTreeMap<Vec<u32>, usize> = BTreeMap::new();
        for &text in texts {
            for (is_special, seg) in split_special_segments(text, &special_tokens) {
                if is_special || seg.is_empty() {
                    continue;
                }
                for pre in pretokenize(seg) {
                    let bytes = pre.as_bytes();
                    let seq: Vec<u32> = bytes.iter().map(|&b| byte_to_id[b as usize]).collect();
                    if seq.len() >= 2 {
                        *word_counts.entry(seq).or_insert(0) += 1;
                    }
                }
            }
        }

        let mut words: Vec<(Vec<u32>, usize)> = word_counts.into_iter().collect();
        let mut merges: Vec<[String; 2]> = Vec::new();
        let mut merge_ranks: HashMap<(u32, u32), (usize, u32)> = HashMap::new();

        while id_to_token.len() < vocab_size {
            let mut pair_counts: HashMap<(u32, u32), usize> = HashMap::new();
            for (word, freq) in &words {
                if word.len() < 2 {
                    continue;
                }
                for win in word.windows(2) {
                    *pair_counts.entry((win[0], win[1])).or_insert(0) += *freq;
                }
            }

            let mut best: Option<(usize, (u32, u32))> = None;
            for (&pair, &cnt) in &pair_counts {
                if cnt < min_frequency {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some((bc, bp)) => cnt > bc || (cnt == bc && pair < bp),
                };
                if better {
                    best = Some((cnt, pair));
                }
            }

            let Some((_best_cnt, (left_id, right_id))) = best else {
                break;
            };

            let left_tok = id_to_token[left_id as usize]
                .clone()
                .ok_or_else(|| TokenizerError::InvalidFormat("Token izq faltante".into()))?;
            let right_tok = id_to_token[right_id as usize]
                .clone()
                .ok_or_else(|| TokenizerError::InvalidFormat("Token der faltante".into()))?;
            let merged_tok = format!("{left_tok}{right_tok}");

            let existing_id = vocab.get(&merged_tok).copied();
            let target_id = if let Some(id) = existing_id {
                id
            } else {
                let new_id = id_to_token.len() as u32;
                id_to_token.push(Some(merged_tok.clone()));
                vocab.insert(merged_tok, new_id);
                new_id
            };

            let rank = merges.len();
            merges.push([left_tok, right_tok]);
            merge_ranks.insert((left_id, right_id), (rank, target_id));

            for (word, _) in &mut words {
                if word.len() < 2 {
                    continue;
                }
                let mut next = Vec::with_capacity(word.len());
                let mut i = 0;
                while i < word.len() {
                    if i + 1 < word.len() && word[i] == left_id && word[i + 1] == right_id {
                        next.push(target_id);
                        i += 2;
                    } else {
                        next.push(word[i]);
                        i += 1;
                    }
                }
                *word = next;
            }
            words.retain(|(w, _)| w.len() >= 2);
        }

        Ok(Self {
            vocab,
            id_to_token,
            merges,
            merge_ranks,
            special_tokens,
            special_ids,
            byte_to_id,
            u2b,
        })
    }

    /// Entrena un tokenizador Byte-Level BPE leyendo archivos UTF-8 desde disco.
    pub fn train_from_files(
        paths: &[&Path],
        vocab_size: usize,
        min_frequency: usize,
    ) -> Result<Self, TokenizerError> {
        if paths.is_empty() {
            let msg = "Se necesita al menos un archivo de entrada".to_string();
            return Err(TokenizerError::InvalidConfig(msg));
        }
        let mut owned = Vec::with_capacity(paths.len());
        for p in paths {
            owned.push(fs::read_to_string(p)?);
        }
        let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
        Self::train(&refs, vocab_size, min_frequency)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn merges_len(&self) -> usize {
        self.merges.len()
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.id_to_token
            .get(id as usize)
            .and_then(|opt| opt.as_deref())
    }

    pub fn special_tokens(&self) -> &[(String, u32)] {
        &self.special_tokens
    }

    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        if allow_special {
            for (is_special, seg) in split_special_segments(text, &self.special_tokens) {
                if seg.is_empty() {
                    continue;
                }
                if is_special {
                    if let Some(id) = self.token_to_id(seg) {
                        out.push(id);
                    }
                } else {
                    self.encode_plain_segment(seg, &mut out);
                }
            }
        } else {
            self.encode_plain_segment(text, &mut out);
        }
        out
    }

    fn encode_plain_segment(&self, segment: &str, out: &mut Vec<u32>) {
        for pre in pretokenize(segment) {
            let bytes = pre.as_bytes();
            if bytes.is_empty() {
                continue;
            }
            let mut ids: Vec<u32> = bytes.iter().map(|&b| self.byte_to_id[b as usize]).collect();
            if ids.len() >= 2 && !self.merge_ranks.is_empty() {
                loop {
                    let mut best: Option<(usize, u32, u32, u32)> = None;
                    for win in ids.windows(2) {
                        let pair = (win[0], win[1]);
                        if let Some(&(rank, merged_id)) = self.merge_ranks.get(&pair) {
                            let take = match best {
                                None => true,
                                Some((best_rank, _, _, _)) => rank < best_rank,
                            };
                            if take {
                                best = Some((rank, pair.0, pair.1, merged_id));
                            }
                        }
                    }
                    let Some((_, left_id, right_id, merged_id)) = best else {
                        break;
                    };
                    let mut next = Vec::with_capacity(ids.len());
                    let mut i = 0;
                    while i < ids.len() {
                        if i + 1 < ids.len() && ids[i] == left_id && ids[i + 1] == right_id {
                            next.push(merged_id);
                            i += 2;
                        } else {
                            next.push(ids[i]);
                            i += 1;
                        }
                    }
                    ids = next;
                    if ids.len() < 2 {
                        break;
                    }
                }
            }
            out.extend_from_slice(&ids);
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut out = String::new();
        let mut byte_buf: Vec<u8> = Vec::new();

        for &id in ids {
            let Some(tok) = self.id_to_token(id) else {
                continue;
            };
            if self.special_ids.contains(&id) {
                if !skip_special_tokens {
                    if !byte_buf.is_empty() {
                        out.push_str(&String::from_utf8_lossy(&byte_buf));
                        byte_buf.clear();
                    }
                    out.push_str(tok);
                }
                continue;
            }
            for ch in tok.chars() {
                if let Some(&b) = self.u2b.get(&ch) {
                    byte_buf.push(b);
                } else {
                    if !byte_buf.is_empty() {
                        out.push_str(&String::from_utf8_lossy(&byte_buf));
                        byte_buf.clear();
                    }
                    out.push(ch);
                }
            }
        }
        if !byte_buf.is_empty() {
            out.push_str(&String::from_utf8_lossy(&byte_buf));
        }
        out
    }

    pub fn to_json_struct(&self) -> TokenizerJsonFile {
        let mut sorted_specials = self.special_tokens.clone();
        sorted_specials.sort_by_key(|&(_, id)| id);
        let added_tokens = sorted_specials
            .into_iter()
            .map(|(content, id)| AddedTokenEntry {
                id,
                content,
                single_word: false,
                lstrip: false,
                rstrip: false,
                normalized: false,
                special: true,
            })
            .collect();

        let mut vocab = BTreeMap::new();
        for (tok, &id) in &self.vocab {
            vocab.insert(tok.clone(), id);
        }
        let merges = self
            .merges
            .iter()
            .map(|pair| MergeEntry::Pair(pair.clone()))
            .collect();

        TokenizerJsonFile {
            version: "1.0".to_string(),
            truncation: None,
            padding: None,
            added_tokens,
            normalizer: None,
            pre_tokenizer: Some(ByteLevelPreTokenizerConfig {
                kind: "ByteLevel".to_string(),
                add_prefix_space: false,
                trim_offsets: true,
                use_regex: true,
            }),
            post_processor: None,
            decoder: Some(ByteLevelPreTokenizerConfig {
                kind: "ByteLevel".to_string(),
                add_prefix_space: true,
                trim_offsets: true,
                use_regex: true,
            }),
            model: BpeModelSection {
                model_type: "BPE".to_string(),
                dropout: None,
                unk_token: None,
                continuing_subword_prefix: None,
                end_of_word_suffix: None,
                fuse_unk: false,
                byte_fallback: false,
                ignore_merges: false,
                vocab,
                merges,
            },
        }
    }

    pub fn to_json_string(&self) -> Result<String, TokenizerError> {
        Ok(serde_json::to_string_pretty(&self.to_json_struct())?)
    }

    pub fn save(&self, path: &Path) -> Result<(), TokenizerError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let json = self.to_json_string()?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, json)?;
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn from_json_str(raw: &str) -> Result<Self, TokenizerError> {
        let parsed: TokenizerJsonFile = serde_json::from_str(raw)?;
        if parsed.model.model_type != "BPE" {
            let msg = format!("Tipo de modelo no soportado: '{}'", parsed.model.model_type);
            return Err(TokenizerError::InvalidFormat(msg));
        }

        let mut vocab: HashMap<String, u32> = HashMap::with_capacity(parsed.model.vocab.len());
        let mut max_id: usize = 0;
        for (tok, id) in parsed.model.vocab {
            max_id = max_id.max(id as usize);
            vocab.insert(tok, id);
        }

        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        let mut special_ids: HashSet<u32> = HashSet::new();
        let known_specials: HashSet<&str> = SPECIAL_TOKENS.iter().copied().collect();

        for entry in parsed.added_tokens {
            max_id = max_id.max(entry.id as usize);
            vocab.entry(entry.content.clone()).or_insert(entry.id);
            if entry.special || known_specials.contains(entry.content.as_str()) {
                special_tokens.push((entry.content, entry.id));
                special_ids.insert(entry.id);
            }
        }
        for &sp in &SPECIAL_TOKENS {
            if let Some(&id) = vocab.get(sp) {
                if special_ids.insert(id) {
                    special_tokens.push((sp.to_string(), id));
                }
            }
        }
        special_tokens.sort_by_key(|&(_, id)| id);

        let mut id_to_token: Vec<Option<String>> = vec![None; max_id + 1];
        for (tok, &id) in &vocab {
            id_to_token[id as usize] = Some(tok.clone());
        }

        let b2u = bytes_to_unicode();
        let u2b = unicode_to_bytes();
        let mut byte_to_id = [0u32; 256];
        let mut char_buf = [0u8; 4];
        for (byte_val, &ch) in b2u.iter().enumerate() {
            let key = ch.encode_utf8(&mut char_buf);
            let Some(&id) = vocab.get(key) else {
                let msg = format!("Falta simbolo Byte-Level '{key}' (byte {byte_val}) en vocab");
                return Err(TokenizerError::InvalidFormat(msg));
            };
            byte_to_id[byte_val] = id;
        }

        let mut merges: Vec<[String; 2]> = Vec::with_capacity(parsed.model.merges.len());
        let mut merge_ranks: HashMap<(u32, u32), (usize, u32)> =
            HashMap::with_capacity(parsed.model.merges.len());

        for (rank, entry) in parsed.model.merges.into_iter().enumerate() {
            let [left, right] = match entry {
                MergeEntry::Pair(pair) => pair,
                MergeEntry::Joined(line) => {
                    let Some((l, r)) = line.split_once(' ') else {
                        let msg = format!("Merge BPE invalido: '{line}'");
                        return Err(TokenizerError::InvalidFormat(msg));
                    };
                    [l.to_string(), r.to_string()]
                }
            };
            let left_id = vocab.get(&left).copied().ok_or_else(|| {
                TokenizerError::InvalidFormat(format!("Token de merge desconocido: '{left}'"))
            })?;
            let right_id = vocab.get(&right).copied().ok_or_else(|| {
                TokenizerError::InvalidFormat(format!("Token de merge desconocido: '{right}'"))
            })?;
            let merged_tok = format!("{left}{right}");
            let merged_id = vocab.get(&merged_tok).copied().ok_or_else(|| {
                let msg = format!("Token fusionado faltante en vocab: '{merged_tok}'");
                TokenizerError::InvalidFormat(msg)
            })?;
            merge_ranks.insert((left_id, right_id), (rank, merged_id));
            merges.push([left, right]);
        }

        Ok(Self {
            vocab,
            id_to_token,
            merges,
            merge_ranks,
            special_tokens,
            special_ids,
            byte_to_id,
            u2b,
        })
    }

    pub fn from_file(path: &Path) -> Result<Self, TokenizerError> {
        let raw = fs::read_to_string(path)?;
        Self::from_json_str(&raw)
    }

    /// Construye el tokenizador Byte-Level BPE a partir de los metadatos GGUF
    /// (`tokenizer.ggml.tokens`, `tokenizer.ggml.token_type`, `tokenizer.ggml.merges`).
    /// Los tokens con tipo 3 (control/especial) y los nombres de `SPECIAL_TOKENS`
    /// se tratan como especiales: no se parten durante el pre-tokenizado.
    pub fn from_gguf_parts(
        tokens: Vec<String>,
        token_types: &[i32],
        merges_raw: Vec<String>,
    ) -> Result<Self, TokenizerError> {
        if tokens.is_empty() {
            return Err(TokenizerError::InvalidFormat(
                "El vocabulario GGUF esta vacio".to_string(),
            ));
        }
        let mut vocab: HashMap<String, u32> = HashMap::with_capacity(tokens.len());
        let mut id_to_token: Vec<Option<String>> = Vec::with_capacity(tokens.len());
        for (id, tok) in tokens.into_iter().enumerate() {
            vocab.entry(tok.clone()).or_insert(id as u32);
            id_to_token.push(Some(tok));
        }

        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        let mut special_ids: HashSet<u32> = HashSet::new();
        for (id, tok_opt) in id_to_token.iter().enumerate() {
            let tok = tok_opt.as_deref().unwrap_or("");
            let is_special =
                token_types.get(id).copied().unwrap_or(1) == 3 || SPECIAL_TOKENS.contains(&tok);
            if !tok.is_empty() && is_special {
                special_tokens.push((tok.to_string(), id as u32));
                special_ids.insert(id as u32);
            }
        }

        let b2u = bytes_to_unicode();
        let u2b = unicode_to_bytes();
        let mut byte_to_id = [0u32; 256];
        let mut char_buf = [0u8; 4];
        for (byte_val, &ch) in b2u.iter().enumerate() {
            let key = ch.encode_utf8(&mut char_buf);
            let Some(&id) = vocab.get(key) else {
                return Err(TokenizerError::InvalidFormat(format!(
                    "Falta simbolo Byte-Level '{key}' (byte {byte_val}) en vocab GGUF"
                )));
            };
            byte_to_id[byte_val] = id;
        }

        let mut merges: Vec<[String; 2]> = Vec::with_capacity(merges_raw.len());
        let mut merge_ranks: HashMap<(u32, u32), (usize, u32)> =
            HashMap::with_capacity(merges_raw.len());
        for (rank, line) in merges_raw.into_iter().enumerate() {
            let Some((left, right)) = line.split_once(' ') else {
                return Err(TokenizerError::InvalidFormat(format!(
                    "Merge BPE invalido en GGUF: '{line}'"
                )));
            };
            let left_id = *vocab.get(left).ok_or_else(|| {
                TokenizerError::InvalidFormat(format!(
                    "Token de merge desconocido en GGUF: '{left}'"
                ))
            })?;
            let right_id = *vocab.get(right).ok_or_else(|| {
                TokenizerError::InvalidFormat(format!(
                    "Token de merge desconocido en GGUF: '{right}'"
                ))
            })?;
            let merged_tok = format!("{left}{right}");
            let merged_id = *vocab.get(&merged_tok).ok_or_else(|| {
                TokenizerError::InvalidFormat(format!(
                    "Token fusionado faltante en vocab GGUF: '{merged_tok}'"
                ))
            })?;
            merge_ranks.insert((left_id, right_id), (rank, merged_id));
            merges.push([left.to_string(), right.to_string()]);
        }

        Ok(Self {
            vocab,
            id_to_token,
            merges,
            merge_ranks,
            special_tokens,
            special_ids,
            byte_to_id,
            u2b,
        })
    }
}

fn split_special_segments<'a>(
    text: &'a str,
    special_tokens: &[(String, u32)],
) -> Vec<(bool, &'a str)> {
    if special_tokens.is_empty() || text.is_empty() {
        return vec![(false, text)];
    }
    let mut ordered: Vec<&str> = special_tokens
        .iter()
        .map(|(s, _)| s.as_str())
        .filter(|s| !s.is_empty())
        .collect();
    if ordered.is_empty() {
        return vec![(false, text)];
    }
    ordered.sort_by_key(|s| std::cmp::Reverse(s.len()));
    let mut first_bytes = [false; 256];
    for sp in &ordered {
        first_bytes[sp.as_bytes()[0] as usize] = true;
    }

    let mut out = Vec::new();
    let mut plain_start = 0;
    let mut pos = 0;
    while pos < text.len() {
        let rest = &text[pos..];
        let matched = if first_bytes[rest.as_bytes()[0] as usize] {
            ordered.iter().copied().find(|sp| rest.starts_with(sp))
        } else {
            None
        };
        if let Some(sp) = matched {
            if pos > plain_start {
                out.push((false, &text[plain_start..pos]));
            }
            out.push((true, &text[pos..pos + sp.len()]));
            pos += sp.len();
            plain_start = pos;
        } else if let Some(ch) = rest.chars().next() {
            pos += ch.len_utf8();
        } else {
            break;
        }
    }
    if plain_start < text.len() {
        out.push((false, &text[plain_start..]));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_json_path(tag: &str) -> std::path::PathBuf {
        let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("millm_tok_{tag}_{}_{n}.json", std::process::id()))
    }

    #[test]
    fn byte_level_mapping_is_bijective_over_256_bytes() {
        let b2u = bytes_to_unicode();
        let u2b = unicode_to_bytes();
        assert_eq!(u2b.len(), 256);
        let unique: HashSet<char> = b2u.iter().copied().collect();
        assert_eq!(unique.len(), 256);
        for (byte_idx, &ch) in b2u.iter().enumerate() {
            assert_eq!(u2b.get(&ch).copied(), Some(byte_idx as u8));
        }
    }

    #[test]
    fn pretokenize_preserves_exact_bytes() {
        let samples = [
            "",
            "Hola mundo en espanol: áéíóú ü ñ Ñ.",
            "def sumar(a, b):\n    return a + b\r\n",
            "   cuatro espacios  y  emojis 🚀💻🔥!",
        ];
        for s in samples {
            let joined: String = pretokenize(s).concat();
            assert_eq!(joined, s);
        }
    }

    #[test]
    fn train_encode_decode_roundtrip_utf8_code_and_specials() {
        let corpus = [
            "<|user|>\nHola! Mañana programaré en Python: áéíóú ü ñ Ñ 🚀\n<|assistant|>\n",
            "def fibonacci(n: int) -> int:\n    if n <= 1:\n        return n\n",
            "    return fibonacci(n - 1) + fibonacci(n - 2)\n",
            "El modelo propio MiLLM-ES entrena BPE deterministico en Rust.\n",
        ];
        let joined = corpus.join("\n").repeat(6);
        let tok = BpeTokenizer::train(&[joined.as_str()], 340, 2).expect("train");

        for (idx, sp) in SPECIAL_TOKENS.iter().enumerate() {
            assert_eq!(tok.token_to_id(sp), Some(idx as u32));
        }
        assert!(tok.vocab_size() > BASE_VOCAB_SIZE);
        assert!(tok.vocab_size() <= 340);
        assert!(tok.merges_len() > 0);

        let samples = [
            "¡Hola! Mañana áéíóú ü ñ Ñ ¿Cómo estás? 😀🚀💻",
            "def f(x):\n    # comentario con ñ\n    return x * 2 + 1\n",
            "<|system|>\nSos MiLLM-ES.\n<|user|>\nHola\n<|assistant|>\n¡Buenas!\n<|end|>",
        ];
        for sample in samples {
            let ids = tok.encode(sample, true);
            assert!(!ids.is_empty());
            assert_eq!(tok.decode(&ids, false), sample);
        }

        // Con skip_special_tokens=true se omiten los tokens de control
        let with_sp = "<|user|>Hola<|end|>";
        let sp_ids = tok.encode(with_sp, true);
        assert_eq!(sp_ids[0], 4);
        assert_eq!(*sp_ids.last().unwrap(), 6);
        assert_eq!(tok.decode(&sp_ids, true), "Hola");

        // Con allow_special=false los tokens especiales se codifican como texto plano
        let literal_ids = tok.encode("<|user|>", false);
        assert!(!literal_ids.contains(&4));
        assert_eq!(tok.decode(&literal_ids, true), "<|user|>");
    }

    #[test]
    fn training_is_deterministic_and_json_roundtrips_with_str_and_pair_merges() {
        let corpus = "hola mundo hola áéíóú ñ def f(x): return x + 1\n".repeat(10);
        let t1 = BpeTokenizer::train(&[corpus.as_str()], 300, 2).expect("t1");
        let t2 = BpeTokenizer::train(&[corpus.as_str()], 300, 2).expect("t2");
        assert_eq!(t1.to_json_string().unwrap(), t2.to_json_string().unwrap());

        let path = temp_json_path("roundtrip");
        t1.save(&path).expect("save");
        let loaded = BpeTokenizer::from_file(&path).expect("load");
        let _ = fs::remove_file(&path);

        let probe = "<|user|>\nHola áéíóú ñ 🚀\n<|assistant|>\ndef f(x): return x + 1";
        assert_eq!(t1.encode(probe, true), loaded.encode(probe, true));
        assert_eq!(loaded.decode(&loaded.encode(probe, true), false), probe);

        // Verificar estructura compatible con HuggingFace / export_gguf.py
        let json_str = t1.to_json_string().unwrap();
        let raw_json: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(raw_json["version"], "1.0");
        assert_eq!(raw_json["model"]["type"], "BPE");
        assert_eq!(raw_json["added_tokens"].as_array().unwrap().len(), 7);
        assert!(raw_json["model"]["vocab"].is_object());
        assert!(raw_json["model"]["merges"].is_array());

        // Tambien soporta merges como strings "a b" (formato legacy tokenizers)
        let mut legacy = raw_json;
        let pair_merges = legacy["model"]["merges"].as_array().unwrap().clone();
        let str_merges: Vec<serde_json::Value> = pair_merges
            .iter()
            .map(|m| {
                let arr = m.as_array().unwrap();
                let joined = format!("{} {}", arr[0].as_str().unwrap(), arr[1].as_str().unwrap());
                serde_json::Value::String(joined)
            })
            .collect();
        legacy["model"]["merges"] = serde_json::Value::Array(str_merges);
        let legacy_raw = serde_json::to_string(&legacy).unwrap();
        let from_legacy = BpeTokenizer::from_json_str(&legacy_raw).unwrap();
        assert_eq!(t1.encode(probe, true), from_legacy.encode(probe, true));
    }

    #[test]
    fn rejects_invalid_train_params() {
        assert!(BpeTokenizer::train(&["hola"], 100, 2).is_err());
        assert!(BpeTokenizer::train(&["hola"], 300, 0).is_err());
        assert!(BpeTokenizer::train(&[""], 300, 2).is_err());
    }

    #[test]
    fn pretokenize_follows_gpt2_regex_shapes() {
        let text = "Hola, ¿cómo estás? 1234 veces.\n";
        let pieces = pretokenize(text);
        assert_eq!(
            pieces,
            vec!["Hola", ",", " ¿", "cómo", " estás", "?", " 1234", " veces", ".", "\n"]
        );
        assert_eq!(pieces.concat(), text);

        // Contracciones y espacios multiples (indentacion de codigo).
        assert_eq!(
            pretokenize("it's   return"),
            vec!["it", "'s", "  ", " return"]
        );
        assert_eq!(pretokenize("  \r\n"), vec!["  \r\n"]);
        assert_eq!(pretokenize("a  b"), vec!["a", " ", " b"]);
        // La concatenacion siempre preserva todos los bytes.
        for sample in [
            "  hola  mundo\t\tfin",
            "<|user|>\nHola\n<|assistant|>\n",
            "def f(x):\n    return x + 1\n",
            "áéíóú ñandú 123 456.78 !?¡¿",
        ] {
            let p = pretokenize(sample);
            assert_eq!(p.concat(), sample, "no preserva bytes: {sample:?}");
        }
    }

    #[test]
    fn from_gguf_parts_builds_byte_level_tokenizer_with_merges() {
        let b2u = bytes_to_unicode();
        let byte_tok = |b: u8| b2u[b as usize].to_string();
        let ho_tok = format!("{}{}", byte_tok(b'h'), byte_tok(b'o'));
        let la_tok = format!("{}{}", byte_tok(b'l'), byte_tok(b'a'));
        let hola_tok = format!(
            "{}{}{}{}",
            byte_tok(b'h'),
            byte_tok(b'o'),
            byte_tok(b'l'),
            byte_tok(b'a')
        );
        let mut tokens: Vec<String> = SPECIAL_TOKENS.iter().map(|s| s.to_string()).collect();
        for b in 0..=255u8 {
            tokens.push(byte_tok(b));
        }
        let ho_id = tokens.len() as u32;
        tokens.push(ho_tok.clone());
        let la_id = tokens.len() as u32;
        tokens.push(la_tok.clone());
        let hola_id = tokens.len() as u32;
        tokens.push(hola_tok.clone());
        let mut types = vec![3i32; SPECIAL_TOKENS.len()];
        types.resize(SPECIAL_TOKENS.len() + 259, 1i32);
        let merges = vec![
            format!("{} {}", byte_tok(b'h'), byte_tok(b'o')),
            format!("{} {}", byte_tok(b'l'), byte_tok(b'a')),
            format!("{ho_tok} {la_tok}"),
        ];
        let tok = BpeTokenizer::from_gguf_parts(tokens, &types, merges).expect("gguf parts");
        assert_eq!(tok.vocab_size(), SPECIAL_TOKENS.len() + 259);
        assert_eq!(tok.token_to_id(&ho_tok), Some(ho_id));
        assert_eq!(tok.token_to_id(&la_tok), Some(la_id));
        assert_eq!(tok.token_to_id(&hola_tok), Some(hola_id));

        let ids = tok.encode("hola la", true);
        let space_id = tok.token_to_id(&byte_tok(b' ')).unwrap();
        assert_eq!(ids, vec![hola_id, space_id, la_id]);
        assert_eq!(tok.decode(&ids, true), "hola la");

        let user_sp = SPECIAL_TOKENS
            .iter()
            .position(|&s| s == "<|user|>")
            .unwrap() as u32;
        let with_special = tok.encode("<|user|>hola<|assistant|>", true);
        assert_eq!(with_special[0], user_sp);
        assert_eq!(
            with_special,
            vec![user_sp, hola_id, tok.token_to_id("<|assistant|>").unwrap()]
        );
    }
}

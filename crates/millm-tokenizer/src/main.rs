use std::io::{self, Read};
use std::path::PathBuf;

use clap::{Parser, Subcommand};
use millm_tokenizer::BpeTokenizer;

#[derive(Parser, Debug)]
#[command(
    name = "millm-tokenizer",
    version,
    about = "Tokenizador Byte-Level BPE 100% propio en Rust puro (MiLLM-Studio Fase 6)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Entrena un tokenizador Byte-Level BPE deterministico y guarda tokenizer.json
    Train {
        #[arg(long, required = true, num_args = 1..)]
        inputs: Vec<PathBuf>,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, visible_alias = "vocab_size", default_value_t = 16384)]
        vocab_size: usize,
        #[arg(long, visible_alias = "min_frequency", default_value_t = 2)]
        min_frequency: usize,
    },
    /// Codifica texto a IDs usando tokenizer.json
    Encode {
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        text: Option<String>,
        #[arg(long)]
        allow_special: bool,
        #[arg(long)]
        json: bool,
    },
    /// Decodifica IDs de tokens a texto UTF-8
    Decode {
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long, required = true, num_args = 1..)]
        ids: Vec<String>,
        #[arg(long)]
        keep_special: bool,
    },
    /// Muestra resumen del tokenizador guardado en tokenizer.json
    Info {
        #[arg(long)]
        tokenizer: PathBuf,
    },
}

fn parse_ids_args(raw: &[String]) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let mut parsed = Vec::new();
    for chunk in raw {
        for part in chunk.split([',', ' ', '\t', '\n', '\r']) {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let err = format!("ID de token invalido: '{trimmed}'");
            let id: u32 = trimmed.parse().map_err(|_| err)?;
            parsed.push(id);
        }
    }
    Ok(parsed)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Train {
            inputs,
            output,
            vocab_size,
            min_frequency,
        } => {
            let refs: Vec<&std::path::Path> = inputs.iter().map(PathBuf::as_path).collect();
            let tok = BpeTokenizer::train_from_files(&refs, vocab_size, min_frequency)?;
            tok.save(&output)?;
            println!(
                "Tokenizador guardado en {} ({} tokens, {} merges)",
                output.display(),
                tok.vocab_size(),
                tok.merges_len()
            );
        }
        Commands::Encode {
            tokenizer,
            text,
            allow_special,
            json,
        } => {
            let tok = BpeTokenizer::from_file(&tokenizer)?;
            let input_text = match text {
                Some(t) => t,
                None => {
                    let mut buf = String::new();
                    io::stdin().read_to_string(&mut buf)?;
                    buf
                }
            };
            let ids = tok.encode(&input_text, allow_special);
            if json {
                println!("{}", serde_json::json!({ "ids": ids, "count": ids.len() }));
            } else {
                let joined: Vec<String> = ids.iter().map(u32::to_string).collect();
                println!("{}", joined.join(" "));
            }
        }
        Commands::Decode {
            tokenizer,
            ids,
            keep_special,
        } => {
            let tok = BpeTokenizer::from_file(&tokenizer)?;
            let parsed_ids = parse_ids_args(&ids)?;
            let decoded = tok.decode(&parsed_ids, !keep_special);
            println!("{decoded}");
        }
        Commands::Info { tokenizer } => {
            let tok = BpeTokenizer::from_file(&tokenizer)?;
            println!("Tokenizador: {}", tokenizer.display());
            println!("Vocabulario: {} tokens", tok.vocab_size());
            println!("Merges BPE:  {}", tok.merges_len());
            let specials: Vec<String> = tok
                .special_tokens()
                .iter()
                .map(|(name, id)| format!("{name}={id}"))
                .collect();
            println!("Especiales:  {}", specials.join(", "));
        }
    }
    Ok(())
}

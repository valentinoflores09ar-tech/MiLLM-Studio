use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricPoint {
    pub event: String,
    pub step: u64,
    #[serde(default)]
    pub loss: Option<f64>,
    #[serde(default)]
    pub val_loss: Option<f64>,
    #[serde(default)]
    pub val_ppl: Option<f64>,
    #[serde(default)]
    pub val_bpb: Option<f64>,
    #[serde(default)]
    pub tok_s: Option<f64>,
    #[serde(default)]
    pub scale: Option<f64>,
    #[serde(default)]
    pub optimizer: Option<String>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct ColabSyncSummary {
    pub source_path: String,
    pub train_points: Vec<MetricPoint>,
    pub val_points: Vec<MetricPoint>,
    pub latest_step: u64,
    pub latest_loss: Option<f64>,
    pub best_val_bpb: Option<f64>,
    pub best_val_ppl: Option<f64>,
}

pub fn load_metrics_jsonl(path: &Path) -> Result<ColabSyncSummary, std::io::Error> {
    let mut summary = ColabSyncSummary {
        source_path: path.display().to_string(),
        ..Default::default()
    };
    if !path.is_file() {
        return Ok(summary);
    }

    let file = File::open(path)?;
    let reader = BufReader::new(file);
    for line in reader.lines() {
        let Ok(line_str) = line else {
            continue;
        };
        let trimmed = line_str.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(pt) = serde_json::from_str::<MetricPoint>(trimmed) else {
            continue;
        };
        if pt.step > summary.latest_step {
            summary.latest_step = pt.step;
        }
        match pt.event.as_str() {
            "train" => {
                if let Some(loss) = pt.loss {
                    summary.latest_loss = Some(loss);
                }
                summary.train_points.push(pt);
            }
            "val" => {
                if let Some(bpb) = pt.val_bpb {
                    summary.best_val_bpb = Some(match summary.best_val_bpb {
                        Some(prev) => prev.min(bpb),
                        None => bpb,
                    });
                }
                if let Some(ppl) = pt.val_ppl {
                    summary.best_val_ppl = Some(match summary.best_val_ppl {
                        Some(prev) => prev.min(ppl),
                        None => ppl,
                    });
                }
                summary.val_points.push(pt);
            }
            _ => {}
        }
    }
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn parses_train_and_val_events_safely() {
        let mut f = NamedTempFile::new().expect("tmp");
        writeln!(
            f,
            r#"{{"event":"train","step":100,"loss":5.1,"tok_s":18000}}"#
        )
        .unwrap();
        writeln!(
            f,
            r#"{{"event":"val","step":500,"val_loss":4.2,"val_ppl":66.7,"val_bpb":1.52}}"#
        )
        .unwrap();
        writeln!(f, "corrupted json line ignored").unwrap();

        let res = load_metrics_jsonl(f.path()).expect("load");
        assert_eq!(res.latest_step, 500);
        assert_eq!(res.train_points.len(), 1);
        assert_eq!(res.val_points.len(), 1);
        assert_eq!(res.latest_loss, Some(5.1));
        assert_eq!(res.best_val_bpb, Some(1.52));
    }
}

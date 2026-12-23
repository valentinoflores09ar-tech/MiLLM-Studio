//! Parser minimo y seguro de archivos GGUF v3 usando `memmap2`.
//!
//! Solo lee cabecera, metadatos KV (escalares, strings y arrays) y tabla de
//! tensores. Los bytes de los tensores se acceden por slice sobre el mmap, sin
//! copiar los pesos a memoria.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::path::Path;

use memmap2::Mmap;

use crate::engine::EngineError;
use crate::quant;

pub const GGUF_VERSION: u32 = 3;

const MAGIC: &[u8; 4] = b"GGUF";
const MAX_STRING_BYTES: u64 = 64 * 1024 * 1024;
const MAX_ARRAY_ELEMENTS: u64 = 4_000_000;
const MAX_KV_COUNT: u64 = 100_000;
const MAX_TENSOR_COUNT: u64 = 100_000;
const MAX_DIMS: u32 = 8;
const MAX_ARRAY_DEPTH: u32 = 2;

const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

/// Valor de metadato GGUF ya parseado.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array {
        elem_type: u32,
        values: Vec<GgufValue>,
    },
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            GgufValue::Uint8(v) => Some(*v as u64),
            GgufValue::Uint16(v) => Some(*v as u64),
            GgufValue::Uint32(v) => Some(*v as u64),
            GgufValue::Uint64(v) => Some(*v),
            GgufValue::Int8(v) if *v >= 0 => Some(*v as u64),
            GgufValue::Int16(v) if *v >= 0 => Some(*v as u64),
            GgufValue::Int32(v) if *v >= 0 => Some(*v as u64),
            GgufValue::Int64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            GgufValue::Uint8(v) => Some(*v as i64),
            GgufValue::Uint16(v) => Some(*v as i64),
            GgufValue::Uint32(v) => Some(*v as i64),
            GgufValue::Uint64(v) => i64::try_from(*v).ok(),
            GgufValue::Int8(v) => Some(*v as i64),
            GgufValue::Int16(v) => Some(*v as i64),
            GgufValue::Int32(v) => Some(*v as i64),
            GgufValue::Int64(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            GgufValue::Float32(v) => Some(*v),
            GgufValue::Float64(v) => Some(*v as f32),
            _ => self.as_i64().map(|v| v as f32),
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            GgufValue::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_str_slice(&self) -> Option<Vec<&str>> {
        match self {
            GgufValue::Array { values, .. } => {
                let mut out = Vec::with_capacity(values.len());
                for v in values {
                    out.push(v.as_str()?);
                }
                Some(out)
            }
            _ => None,
        }
    }

    pub fn as_i64_vec(&self) -> Option<Vec<i64>> {
        match self {
            GgufValue::Array { values, .. } => {
                let mut out = Vec::with_capacity(values.len());
                for v in values {
                    out.push(v.as_i64()?);
                }
                Some(out)
            }
            _ => None,
        }
    }
}

/// Descriptor de un tensor dentro del archivo GGUF.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensiones en orden GGUF: `dims[0]` es la dimension mas interna
    /// (equivalente a `in_features` en una matriz de pesos).
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// Offset relativo al inicio de la seccion de datos (`data_offset`).
    pub offset: u64,
    pub n_elements: u64,
    pub n_bytes: u64,
}

/// Archivo GGUF mapeado en memoria con su cabecera, metadatos y tabla de tensores.
pub struct GgufFile {
    mmap: Mmap,
    pub version: u32,
    pub alignment: u64,
    pub data_offset: usize,
    kv: HashMap<String, GgufValue>,
    kv_keys: Vec<String>,
    tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
}

impl std::fmt::Debug for GgufFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufFile")
            .field("len", &self.mmap.len())
            .field("version", &self.version)
            .field("alignment", &self.alignment)
            .field("data_offset", &self.data_offset)
            .field("kv_count", &self.kv.len())
            .field("tensor_count", &self.tensors.len())
            .finish()
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], EngineError> {
        if n > self.remaining() {
            return Err(EngineError::InvalidGguf(format!(
                "Archivo GGUF truncado: se esperaban {n} bytes en offset {} y quedan {}",
                self.pos,
                self.remaining()
            )));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, EngineError> {
        Ok(self.take(1)?[0])
    }

    fn i8(&mut self) -> Result<i8, EngineError> {
        Ok(self.u8()? as i8)
    }

    fn u16_le(&mut self) -> Result<u16, EngineError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn i16_le(&mut self) -> Result<i16, EngineError> {
        let b = self.take(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn u32_le(&mut self) -> Result<u32, EngineError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32_le(&mut self) -> Result<i32, EngineError> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64_le(&mut self) -> Result<u64, EngineError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn i64_le(&mut self) -> Result<i64, EngineError> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn f32_le(&mut self) -> Result<f32, EngineError> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f64_le(&mut self) -> Result<f64, EngineError> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn string(&mut self) -> Result<String, EngineError> {
        let len = self.u64_le()?;
        if len > MAX_STRING_BYTES {
            return Err(EngineError::InvalidGguf(format!(
                "Cadena GGUF demasiado larga: {len} bytes (maximo {MAX_STRING_BYTES})"
            )));
        }
        let len_usize = usize::try_from(len).map_err(|_| {
            EngineError::InvalidGguf(format!("Longitud de cadena GGUF fuera de rango: {len}"))
        })?;
        let start = self.pos;
        let raw = self.take(len_usize)?;
        std::str::from_utf8(raw)
            .map(|s| s.to_string())
            .map_err(|e| {
                EngineError::InvalidGguf(format!(
                    "Cadena GGUF con UTF-8 invalido en offset {start}: {e}"
                ))
            })
    }
}

fn min_elem_bytes(vtype: u32) -> usize {
    match vtype {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => 1,
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => 2,
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => 4,
        GGUF_TYPE_STRING | GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => 8,
        GGUF_TYPE_ARRAY => 12,
        _ => 0,
    }
}

fn read_value(cur: &mut Cursor<'_>, vtype: u32, depth: u32) -> Result<GgufValue, EngineError> {
    match vtype {
        GGUF_TYPE_UINT8 => Ok(GgufValue::Uint8(cur.u8()?)),
        GGUF_TYPE_INT8 => Ok(GgufValue::Int8(cur.i8()?)),
        GGUF_TYPE_UINT16 => Ok(GgufValue::Uint16(cur.u16_le()?)),
        GGUF_TYPE_INT16 => Ok(GgufValue::Int16(cur.i16_le()?)),
        GGUF_TYPE_UINT32 => Ok(GgufValue::Uint32(cur.u32_le()?)),
        GGUF_TYPE_INT32 => Ok(GgufValue::Int32(cur.i32_le()?)),
        GGUF_TYPE_FLOAT32 => Ok(GgufValue::Float32(cur.f32_le()?)),
        GGUF_TYPE_BOOL => Ok(GgufValue::Bool(cur.u8()? != 0)),
        GGUF_TYPE_STRING => Ok(GgufValue::String(cur.string()?)),
        GGUF_TYPE_UINT64 => Ok(GgufValue::Uint64(cur.u64_le()?)),
        GGUF_TYPE_INT64 => Ok(GgufValue::Int64(cur.i64_le()?)),
        GGUF_TYPE_FLOAT64 => Ok(GgufValue::Float64(cur.f64_le()?)),
        GGUF_TYPE_ARRAY => {
            if depth >= MAX_ARRAY_DEPTH {
                return Err(EngineError::InvalidGguf(
                    "Arrays GGUF anidados demasiado profundos".to_string(),
                ));
            }
            let elem_type = cur.u32_le()?;
            if elem_type > GGUF_TYPE_FLOAT64 {
                return Err(EngineError::InvalidGguf(format!(
                    "Tipo de elemento de array GGUF invalido: {elem_type}"
                )));
            }
            let count = cur.u64_le()?;
            if count > MAX_ARRAY_ELEMENTS {
                return Err(EngineError::InvalidGguf(format!(
                    "Arreglo GGUF demasiado grande: {count} elementos (maximo {MAX_ARRAY_ELEMENTS})"
                )));
            }
            let min_elem = min_elem_bytes(elem_type);
            if min_elem == 0 {
                return Err(EngineError::InvalidGguf(format!(
                    "Tipo de elemento de array GGUF invalido: {elem_type}"
                )));
            }
            let need = (count as u128).saturating_mul(min_elem as u128);
            if need > cur.remaining() as u128 {
                return Err(EngineError::InvalidGguf(format!(
                    "Arreglo GGUF truncado: declara {count} elementos de tipo {elem_type} en offset {} y quedan {} bytes",
                    cur.pos,
                    cur.remaining()
                )));
            }
            let count_usize = usize::try_from(count).map_err(|_| {
                EngineError::InvalidGguf(format!(
                    "Cantidad de elementos GGUF fuera de rango: {count}"
                ))
            })?;
            let mut values = Vec::with_capacity(count_usize);
            for _ in 0..count_usize {
                values.push(read_value(cur, elem_type, depth + 1)?);
            }
            Ok(GgufValue::Array { elem_type, values })
        }
        other => Err(EngineError::InvalidGguf(format!(
            "Tipo de valor GGUF invalido o no soportado: {other}"
        ))),
    }
}

fn align_up(value: u64, alignment: u64) -> Result<u64, EngineError> {
    let rem = value % alignment;
    if rem == 0 {
        Ok(value)
    } else {
        value.checked_add(alignment - rem).ok_or_else(|| {
            EngineError::InvalidGguf("Desbordamiento al alinear offset GGUF".to_string())
        })
    }
}

impl GgufFile {
    /// Abre y valida la estructura completa de un GGUF v3 (sin cargar los pesos a RAM).
    pub fn open(path: &Path) -> Result<Self, EngineError> {
        let file: File = OpenOptions::new().read(true).open(path).map_err(|e| {
            EngineError::Io(std::io::Error::new(
                e.kind(),
                format!("no se pudo abrir '{}': {e}", path.display()),
            ))
        })?;
        let file_len_check = file.metadata()?.len();
        if file_len_check < 24 {
            return Err(EngineError::InvalidGguf(format!(
                "Archivo GGUF demasiado corto ({} bytes; minimo 24)",
                file_len_check
            )));
        }
        // SAFETY: el archivo se abre en solo lectura y el mmap es de solo lectura;
        // no se modifica el archivo mientras vive el mapeo.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| {
            EngineError::Io(std::io::Error::new(
                e.kind(),
                format!("no se pudo mapear '{}' en memoria: {e}", path.display()),
            ))
        })?;
        let file_len = mmap.len() as u64;

        let mut cur = Cursor::new(&mmap);
        let magic = cur.take(4)?;
        if magic != MAGIC {
            return Err(EngineError::InvalidGguf(
                "Cabecera magic distinta de 'GGUF'".to_string(),
            ));
        }
        let version = cur.u32_le()?;
        if version != GGUF_VERSION {
            return Err(EngineError::InvalidGguf(format!(
                "Version GGUF no soportada: {version} (se espera {GGUF_VERSION})"
            )));
        }
        let n_tensors = cur.u64_le()?;
        let n_kv = cur.u64_le()?;
        if n_kv > MAX_KV_COUNT {
            return Err(EngineError::InvalidGguf(format!(
                "Cantidad de metadatos KV fuera de rango: {n_kv} (maximo {MAX_KV_COUNT})"
            )));
        }
        if n_tensors > MAX_TENSOR_COUNT {
            return Err(EngineError::InvalidGguf(format!(
                "Cantidad de tensores fuera de rango: {n_tensors} (maximo {MAX_TENSOR_COUNT})"
            )));
        }

        let mut kv = HashMap::with_capacity(n_kv as usize);
        let mut kv_keys = Vec::with_capacity(n_kv as usize);
        for _ in 0..n_kv {
            let key = cur.string()?;
            if key.is_empty() {
                return Err(EngineError::InvalidGguf(
                    "Clave de metadato GGUF vacia".to_string(),
                ));
            }
            let vtype = cur.u32_le()?;
            if vtype > GGUF_TYPE_FLOAT64 {
                return Err(EngineError::InvalidGguf(format!(
                    "Tipo de valor GGUF invalido o no soportado para '{key}': {vtype}"
                )));
            }
            let value = read_value(&mut cur, vtype, 0)?;
            if !kv.contains_key(&key) {
                kv_keys.push(key.clone());
            }
            kv.insert(key, value);
        }

        let mut alignment = kv
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32);
        if alignment == 0 {
            alignment = 32;
        }
        if alignment > (1u64 << 30) {
            return Err(EngineError::InvalidGguf(format!(
                "general.alignment invalido: {alignment}"
            )));
        }

        let mut tensors: Vec<TensorInfo> = Vec::with_capacity(n_tensors as usize);
        let mut tensor_index: HashMap<String, usize> = HashMap::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = cur.string()?;
            if name.is_empty() {
                return Err(EngineError::InvalidGguf(
                    "Tensor GGUF con nombre vacio".to_string(),
                ));
            }
            if tensor_index.contains_key(&name) {
                return Err(EngineError::InvalidGguf(format!(
                    "Tensor duplicado en GGUF: '{name}'"
                )));
            }
            let n_dims = cur.u32_le()?;
            if n_dims == 0 || n_dims > MAX_DIMS {
                return Err(EngineError::InvalidGguf(format!(
                    "n_dims invalido para '{name}': {n_dims} (se espera entre 1 y {MAX_DIMS})"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                let d = cur.u64_le()?;
                if d == 0 {
                    return Err(EngineError::InvalidGguf(format!(
                        "Tensor '{name}' con dimension 0"
                    )));
                }
                dims.push(d);
            }
            let ggml_type = cur.u32_le()?;
            let offset = cur.u64_le()?;
            let mut n_elements: u64 = 1;
            for &d in &dims {
                n_elements = n_elements.checked_mul(d).ok_or_else(|| {
                    EngineError::InvalidGguf(format!(
                        "Desbordamiento al calcular elementos del tensor '{name}'"
                    ))
                })?;
            }
            if !quant::is_supported(ggml_type) {
                return Err(EngineError::UnsupportedGguf(format!(
                    "El tensor '{name}' usa tipo GGML {ggml_type}, que el motor nativo no soporta (solo F32=0, F16=1, Q4_0=2, Q8_0=8)"
                )));
            }
            let n_bytes = quant::tensor_nbytes(ggml_type, n_elements)
                .map_err(|why| EngineError::InvalidGguf(format!("Tensor '{name}': {why}")))?;
            let idx = tensors.len();
            tensor_index.insert(name.clone(), idx);
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
                n_elements,
                n_bytes,
            });
        }

        let data_offset = align_up(cur.pos as u64, alignment)?;
        if data_offset > file_len {
            return Err(EngineError::InvalidGguf(format!(
                "data_offset ({data_offset}) fuera del archivo GGUF ({} bytes)",
                file_len
            )));
        }
        for t in &tensors {
            let start = data_offset.checked_add(t.offset).ok_or_else(|| {
                EngineError::InvalidGguf(format!("Offset desbordado para el tensor '{}'", t.name))
            })?;
            let end = start.checked_add(t.n_bytes).ok_or_else(|| {
                EngineError::InvalidGguf(format!("Tamano desbordado para el tensor '{}'", t.name))
            })?;
            if end > file_len {
                return Err(EngineError::InvalidGguf(format!(
                    "Tensor '{}' fuera de rango: requiere bytes [{start}, {end}) pero el archivo mide {file_len}",
                    t.name
                )));
            }
        }

        Ok(Self {
            mmap,
            version,
            alignment,
            data_offset: data_offset as usize,
            kv,
            kv_keys,
            tensors,
            tensor_index,
        })
    }

    pub fn kv_keys(&self) -> &[String] {
        &self.kv_keys
    }

    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.kv.get(key)
    }

    pub fn require(&self, key: &str) -> Result<&GgufValue, EngineError> {
        self.kv.get(key).ok_or_else(|| {
            EngineError::InvalidGguf(format!("Falta el metadato requerido '{key}' en el GGUF"))
        })
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn tensor_names(&self) -> Vec<&str> {
        self.tensors.iter().map(|t| t.name.as_str()).collect()
    }

    pub fn tensor_index(&self, name: &str) -> Option<usize> {
        self.tensor_index.get(name).copied()
    }

    pub fn tensor_info(&self, idx: usize) -> Option<&TensorInfo> {
        self.tensors.get(idx)
    }

    /// Bytes crudos del tensor `idx` (vista sobre el mmap, sin copia).
    pub fn tensor_bytes(&self, idx: usize) -> Option<&[u8]> {
        let t = self.tensors.get(idx)?;
        let offset = usize::try_from(t.offset).ok()?;
        let n_bytes = usize::try_from(t.n_bytes).ok()?;
        let start = self.data_offset.checked_add(offset)?;
        let end = start.checked_add(n_bytes)?;
        self.mmap.get(start..end)
    }

    pub fn tensor_bytes_by_name(&self, name: &str) -> Option<&[u8]> {
        let idx = self.tensor_index(name)?;
        self.tensor_bytes(idx)
    }
}

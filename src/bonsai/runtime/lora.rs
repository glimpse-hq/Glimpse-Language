//! LoRA adapters applied at load time next to the unchanged ternary base:
//! y = base(x) + (x @ A.T) @ B.T on each packed linear's ordinary (unrotated) input, fp16 A and B.
//! Accepts Glimpse-Lab's export (`model.layers.N.<mod>.lora_A` [r, in], `.lora_B` [out, r],
//! alpha / r already in B) and PEFT adapters (`...layers.N.<mod>.lora_A.weight`, alpha / r from the
//! adapter_config.json next to the file). A of linears that share an input are stacked into one matrix.

use super::gpu::{self, Buffer, Gpu};
use super::model::Text;
use half::f16;
use std::collections::HashMap;
use std::path::Path;

/// Linears sharing one input, all members present (a member the adapter lacks gets zero A and B).
/// Byte offsets into `Lora::buf`.
pub struct Group {
    /// Stacked A, fp16 [members * r, k].
    pub a: usize,
    pub r: usize,
    /// Per member: B fp16 [rows of that linear, r].
    pub b: Vec<usize>,
}

impl Group {
    pub fn rows(&self) -> usize {
        self.b.len() * self.r
    }
}

pub struct Lora {
    pub buf: Buffer,
    /// Per layer: mixer input, mixer output, MLP input, MLP down (Text::linears order).
    pub groups: Vec<[Option<Group>; 4]>,
    pub max_rows: usize,
}

/// One adapter tensor, still in the file's bytes.
struct T<'a> {
    shape: Vec<usize>,
    dtype: &'a str,
    raw: &'a [u8],
}

impl T<'_> {
    /// Bytes as fp16.
    fn len(&self) -> usize {
        self.shape.iter().product::<usize>() * 2
    }

    /// Writes the values times `scale` as fp16. fp16 values that need no scaling are copied as they are.
    fn write(&self, out: &mut [u8], scale: f32) {
        let mut out16 = out.chunks_exact_mut(2);
        let mut push = |x: f32| out16.next().unwrap().copy_from_slice(&f16::from_f32(x * scale).to_le_bytes());
        let u = |c: &[u8]| u16::from_le_bytes([c[0], c[1]]);
        match self.dtype {
            "F16" if scale == 1.0 => out.copy_from_slice(self.raw),
            "F16" => self.raw.chunks_exact(2).for_each(|c| push(f16::from_bits(u(c)).to_f32())),
            "BF16" => self.raw.chunks_exact(2).for_each(|c| push(f32::from_bits((u(c) as u32) << 16))),
            _ => self.raw.chunks_exact(4).for_each(|c| push(f32::from_le_bytes(c.try_into().unwrap()))),
        }
    }
}

fn parse_header(file: &[u8]) -> Result<(serde_json::Value, &[u8]), String> {
    let n = file.first_chunk().ok_or("lora: not a safetensors file")?;
    let (head, body) = file[8..].split_at_checked(u64::from_le_bytes(*n) as usize).ok_or("lora: bad header")?;
    Ok((serde_json::from_slice(head).map_err(|e| e.to_string())?, body))
}

fn tensors<'a>(header: &'a serde_json::Value, body: &'a [u8]) -> Result<HashMap<&'a str, T<'a>>, String> {
    let mut out = HashMap::new();
    for (k, v) in header.as_object().ok_or("lora: bad header")? {
        if k == "__metadata__" {
            continue;
        }
        let o = &v["data_offsets"];
        let (s, e) = (o[0].as_u64().unwrap_or(0) as usize, o[1].as_u64().unwrap_or(0) as usize);
        let raw = body.get(s..e).ok_or(format!("lora: {k} out of range"))?;
        let dtype = v["dtype"].as_str().unwrap_or("");
        let width = match dtype {
            "F32" => 4,
            "F16" | "BF16" => 2,
            d => return Err(format!("lora: {k}: unsupported dtype {d}")),
        };
        let shape: Vec<usize> = v["shape"].as_array().ok_or("lora: shape")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
        if raw.len() != shape.iter().product::<usize>() * width {
            return Err(format!("lora: {k}: size does not match its shape"));
        }
        out.insert(k.as_str(), T { shape, dtype, raw });
    }
    Ok(out)
}

/// alpha / r from a PEFT adapter_config.json.
fn peft_scaling(dir: &Path) -> Result<f32, String> {
    let p = dir.join("adapter_config.json");
    let j: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&p).map_err(|e| format!("lora: PEFT keys need {}: {e}", p.display()))?)
            .map_err(|e| e.to_string())?;
    for k in ["rank_pattern", "alpha_pattern"] {
        if j[k].as_object().is_some_and(|o| !o.is_empty()) {
            return Err(format!("lora: {k} is not supported"));
        }
    }
    let r = j["r"].as_f64().ok_or("lora: adapter_config r")?;
    let alpha = j["lora_alpha"].as_f64().ok_or("lora: adapter_config lora_alpha")?;
    Ok(if j["use_rslora"].as_bool() == Some(true) { alpha / r.sqrt() } else { alpha / r } as f32)
}

/// Loads the adapter `path`, whose bytes are `file`, for `text`'s layers.
pub fn load(path: &Path, file: &[u8], text: &Text, gpu: &Gpu) -> Result<Lora, String> {
    let (header, body) = parse_header(file)?;
    let tensors = tensors(&header, body)?;
    let peft = tensors.keys().any(|k| k.ends_with(".weight"));
    let fold = if peft { peft_scaling(path.parent().unwrap_or(Path::new(".")))? } else { 1.0 };
    // "layers.N.<mod>" -> (A, B)
    let mut ab: HashMap<String, [Option<&T>; 2]> = HashMap::new();
    for (k, t) in &tensors {
        let k2 = k.strip_suffix(".weight").unwrap_or(k);
        let (stem, which) = match (k2.strip_suffix(".lora_A"), k2.strip_suffix(".lora_B")) {
            (Some(s), _) => (s, 0),
            (_, Some(s)) => (s, 1),
            _ => return Err(format!("lora: unexpected tensor {k}")),
        };
        let i = stem.find("layers.").ok_or(format!("lora: {k} is not a layer linear"))?;
        ab.entry(stem[i..].to_string()).or_default()[which] = Some(t);
    }
    // where each tensor goes in the buffer, and its scale; every matrix starts at a multiple of 16 bytes
    let mut parts: Vec<(usize, &T, f32)> = Vec::new();
    let mut end = 0;
    let (mut used, mut rank, mut max_rows) = (0, 0, 0);
    let mut groups = Vec::new();
    for layer in 0..text.n_layers() {
        let lin = text.linears(layer);
        let mut gs: [Option<Group>; 4] = Default::default();
        for (gi, members) in lin.iter().enumerate() {
            let mut present = Vec::new();
            for (name, l) in members.iter() {
                let key = format!("layers.{layer}.{name}");
                let Some(e) = ab.get(&key) else {
                    present.push((None, l.o, l.k));
                    continue;
                };
                let (Some(a), Some(b)) = (e[0], e[1]) else { return Err(format!("lora: {key} needs lora_A and lora_B")) };
                let r = a.shape[0];
                if a.shape != [r, l.k] || b.shape != [l.o, r] {
                    return Err(format!("lora: {key}: A {:?} B {:?}, linear is {}x{}", a.shape, b.shape, l.o, l.k));
                }
                if rank != 0 && r != rank {
                    return Err("lora: mixed ranks are not supported".into());
                }
                rank = r;
                present.push((Some((a, b)), l.o, l.k));
                used += 1;
            }
            if present.iter().all(|p| p.0.is_none()) {
                continue;
            }
            let (r, k) = (rank, present[0].2);
            let a = end;
            for (i, p) in present.iter().enumerate() {
                parts.extend(p.0.map(|(t, _)| (a + i * r * k * 2, t, 1.0)));
            }
            end = (a + present.len() * r * k * 2).next_multiple_of(16);
            let mut b = Vec::with_capacity(present.len());
            for p in &present {
                parts.extend(p.0.map(|(_, t)| (end, t, fold)));
                b.push(end);
                end = (end + p.1 * r * 2).next_multiple_of(16);
            }
            let g = Group { a, r, b };
            max_rows = max_rows.max(g.rows());
            gs[gi] = Some(g);
        }
        groups.push(gs);
    }
    if used != ab.len() {
        let known: Vec<String> = (0..text.n_layers())
            .flat_map(|l| text.linears(l).into_iter().flatten().map(move |(n, _)| format!("layers.{l}.{n}")))
            .collect();
        let bad: Vec<_> = ab.keys().filter(|k| !known.contains(k)).take(3).collect();
        return Err(format!("lora: tensors for unsupported modules, e.g. {bad:?}"));
    }
    if used == 0 {
        return Err("lora: no adapted linears".into());
    }
    let buf = gpu.buffer(end);
    gpu::fill(&buf, end, |out| {
        for (at, t, scale) in parts {
            t.write(&mut out[at..at + t.len()], scale);
        }
    });
    Ok(Lora { buf, groups, max_rows })
}

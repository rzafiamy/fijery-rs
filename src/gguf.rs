//! Lecture d'un GGUF v3, gardé sur le disque (mmap) : seules les pages du modèle demandé montent en mémoire.
use std::collections::HashMap;
use std::fs::File;
use std::os::fd::AsRawFd;

pub type Res<T> = Result<T, String>;

#[derive(Debug, Clone)]
pub enum Val { Texte(String), Nombre(f64), Liste(Vec<Val>) }

struct Tenseur { dims: Vec<usize>, genre: u32, ou: usize }

pub struct Gguf { base: *const u8, taille: usize, pub meta: HashMap<String, Val>, tenseurs: HashMap<String, Tenseur> }
unsafe impl Send for Gguf {}
unsafe impl Sync for Gguf {}

struct Lecteur<'a> { b: &'a [u8], i: usize }
impl<'a> Lecteur<'a> {
    fn prend(&mut self, n: usize) -> Res<&'a [u8]> {
        let f = self.i.checked_add(n).filter(|&f| f <= self.b.len()).ok_or("GGUF tronqué")?;
        let r = &self.b[self.i..f];
        self.i = f;
        Ok(r)
    }
    fn u32(&mut self) -> Res<u32> { Ok(u32::from_le_bytes(self.prend(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Res<usize> { Ok(u64::from_le_bytes(self.prend(8)?.try_into().unwrap()) as usize) }
    fn texte(&mut self) -> Res<String> { let n = self.u64()?; String::from_utf8(self.prend(n)?.to_vec()).map_err(|_| "GGUF : texte illisible".into()) }
    fn val(&mut self, genre: u32, fond: u32) -> Res<Val> {
        Ok(match genre {
            4 => Val::Nombre(self.u32()? as f64),
            5 => Val::Nombre(self.u32()? as i32 as f64),
            6 => Val::Nombre(f32::from_bits(self.u32()?) as f64),
            7 => Val::Nombre(self.prend(1)?[0] as f64),
            8 => Val::Texte(self.texte()?),
            9 if fond == 0 => { let g = self.u32()?; let n = self.u64()?; Val::Liste((0..n).map(|_| self.val(g, 1)).collect::<Res<_>>()?) }
            10 => Val::Nombre(self.u64()? as f64),
            _ => return Err(format!("GGUF : genre {genre} inconnu")),
        })
    }
}

impl Gguf {
    pub fn ouvre(chemin: &str) -> Res<Gguf> {
        let f = File::open(chemin).map_err(|e| format!("{chemin} : {e}"))?;
        let taille = f.metadata().map_err(|e| e.to_string())?.len() as usize;
        if taille < 24 { return Err("GGUF tronqué".into()); }
        let base = unsafe { libc::mmap(std::ptr::null_mut(), taille, libc::PROT_READ, libc::MAP_PRIVATE, f.as_raw_fd(), 0) };
        if base == libc::MAP_FAILED { return Err("mmap refusé".into()); }
        let mut g = Gguf { base: base as *const u8, taille, meta: HashMap::new(), tenseurs: HashMap::new() };
        let mut l = Lecteur { b: unsafe { std::slice::from_raw_parts(g.base, taille) }, i: 0 };
        if l.prend(4)? != b"GGUF" || l.u32()? != 3 { return Err("pas un GGUF v3".into()); }
        let (nt, nm) = (l.u64()?, l.u64()?);
        for _ in 0..nm { let k = l.texte()?; let t = l.u32()?; let v = l.val(t, 0)?; g.meta.insert(k, v); }
        let mut liste = Vec::new();
        for _ in 0..nt {
            let nom = l.texte()?;
            let r = l.u32()? as usize;
            let dims = (0..r).map(|_| l.u64()).collect::<Res<Vec<_>>>()?;
            let (genre, ou) = (l.u32()?, l.u64()?);
            liste.push((nom, dims, genre, ou));
        }
        let debut = l.i.div_ceil(32) * 32;
        for (nom, dims, genre, ou) in liste {
            let octets = match genre { 0 => 4, 1 => 2, _ => return Err(format!("{nom} : seuls F32 et F16 sont lus")) };
            let n = dims.iter().try_fold(octets, |a: usize, &d| a.checked_mul(d)).ok_or("GGUF : dimensions")?;
            let ou = debut.checked_add(ou).ok_or("GGUF : position")?;
            if ou.checked_add(n).is_none_or(|f| f > taille) { return Err(format!("{nom} : GGUF tronqué")); }
            g.tenseurs.insert(nom, Tenseur { dims, genre, ou });
        }
        if g.texte("general.architecture") != Some("fijery") { return Err("ce GGUF n'est pas pour Fijery".into()); }
        Ok(g)
    }
    pub fn texte(&self, k: &str) -> Option<&str> { match self.meta.get(k) { Some(Val::Texte(s)) => Some(s), _ => None } }
    pub fn nombre(&self, k: &str) -> Option<f64> { match self.meta.get(k) { Some(Val::Nombre(s)) => Some(*s), _ => None } }
    pub fn textes(&self, k: &str) -> Vec<String> {
        match self.meta.get(k) { Some(Val::Liste(l)) => l.iter().filter_map(|v| if let Val::Texte(s) = v { Some(s.clone()) } else { None }).collect(), _ => vec![] }
    }
    pub fn nombres(&self, k: &str) -> Vec<f32> {
        match self.meta.get(k) { Some(Val::Liste(l)) => l.iter().filter_map(|v| if let Val::Nombre(s) = v { Some(*s as f32) } else { None }).collect(), _ => vec![] }
    }
    pub fn a(&self, nom: &str) -> bool { self.tenseurs.contains_key(nom) }
    /// En F32, et ses dimensions dans l'ordre de GGUF (la plus rapide d'abord).
    pub fn tenseur(&self, nom: &str) -> Res<(Vec<f32>, Vec<usize>)> {
        let t = self.tenseurs.get(nom).ok_or_else(|| format!("{nom} : absent du GGUF"))?;
        let n: usize = t.dims.iter().product();
        let b = unsafe { std::slice::from_raw_parts(self.base.add(t.ou), n * if t.genre == 0 { 4 } else { 2 }) };
        let v = if t.genre == 0 { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() }
        else { b.chunks_exact(2).map(|c| demi(u16::from_le_bytes([c[0], c[1]]))).collect() };
        Ok((v, t.dims.clone()))
    }
}
impl Drop for Gguf { fn drop(&mut self) { unsafe { libc::munmap(self.base as *mut _, self.taille); } } }

fn demi(h: u16) -> f32 {
    let (s, e, m) = ((h as u32 & 0x8000) << 16, (h >> 10) as u32 & 31, h as u32 & 1023);
    match e {
        0 => f32::from_bits(s | (m as f32 * 2f32.powi(-24)).to_bits()),
        31 => f32::from_bits(s | 0x7f80_0000 | m << 13),
        _ => f32::from_bits(s | (e + 112) << 23 | m << 13),
    }
}

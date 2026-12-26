//! Fijery : retirer le fond d'une photo et y trouver des objets, sans Internet, avec un seul GGUF.
//! Un modèle ne monte en mémoire qu'à sa première demande. Java garantit un seul appel à la fois (verrou de Fijery.java).
pub mod gguf;
mod jni;
mod noyaux;
mod reseau;

use gguf::{Gguf, Res};
use rayon::prelude::*;
use reseau::Reseau;
use std::collections::HashMap;

/// Une photo : pixels 0xAARRGGBB, comme Bitmap.getPixels.
#[derive(Clone, Copy)]
pub struct Photo<'a> { pub px: &'a [i32], pub l: usize, pub h: usize }
/// Coins en pixels de la photo, note de 0 à 1.
#[derive(Debug, Clone, PartialEq)]
pub struct Objet { pub x0: f32, pub y0: f32, pub x1: f32, pub y1: f32, pub classe: usize, pub note: f32 }
/// Le masque du modèle, à sa taille, avec la photo réduite qui sert à l'affiner. note : certitude la plus haute, de 0 à 1.
pub struct Masque { cote: usize, a: Vec<f32>, b: Vec<f32>, pub note: f32 }

pub struct Moteur { g: Gguf, reseaux: HashMap<String, Reseau>, fils: rayon::ThreadPool }

/// Les coeurs les plus rapides, s'ils ne le sont pas tous : avec les lents, chaque étape les attend.
fn rapides() -> Vec<usize> {
    let f: Vec<u64> = (0..64).map_while(|i| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{i}/cpufreq/cpuinfo_max_freq")).ok()).map(|s| s.trim().parse().unwrap_or(0)).collect();
    let max = f.iter().copied().max().unwrap_or(0);
    let bons: Vec<usize> = (0..f.len()).filter(|&i| f[i] == max).collect();
    if bons.len() < 2 || bons.len() == f.len() || cfg!(not(target_arch = "aarch64")) { vec![] } else { bons }
}

impl Moteur {
    /// fils : 0 = deux, sur les coeurs rapides.
    pub fn ouvre(chemin: &str, fils: usize) -> Res<Moteur> {
        let g = Gguf::ouvre(chemin)?;
        let bons = if fils == 0 { rapides() } else { vec![] };
        let fils = rayon::ThreadPoolBuilder::new().num_threads(if fils == 0 { 2 } else { fils }).thread_name(|i| format!("fijery-{i}")).start_handler(move |_| if !bons.is_empty() { unsafe {
            let mut m: libc::cpu_set_t = std::mem::zeroed();
            bons.iter().for_each(|&i| libc::CPU_SET(i, &mut m));
            libc::sched_setaffinity(0, std::mem::size_of_val(&m), &m); // Android peut refuser : sans gravité
        } }).build().map_err(|e| e.to_string())?;
        Ok(Moteur { g, reseaux: HashMap::new(), fils })
    }
    pub fn modeles(&self) -> Vec<String> { self.g.textes("fijery.modeles") }
    pub fn tache(&self, m: &str) -> &str { self.g.texte(&format!("fijery.{m}.tache")).unwrap_or("") }
    pub fn info(&self, m: &str, quoi: &str) -> &str { self.g.texte(&format!("fijery.{m}.{quoi}")).unwrap_or("") }
    fn pour(&self, tache: &str) -> Res<String> { self.modeles().into_iter().find(|m| self.tache(m) == tache).ok_or_else(|| format!("aucun modèle pour « {tache} »")) }
    pub fn noms(&self) -> Vec<String> { self.pour("objets").map(|m| self.g.textes(&format!("fijery.{m}.noms"))).unwrap_or_default() }
    pub fn assure(&mut self, m: &str) -> Res<&Reseau> {
        if !self.reseaux.contains_key(m) { let r = Reseau::charge(&self.g, m)?; self.reseaux.insert(m.into(), r); }
        Ok(&self.reseaux[m])
    }
    pub fn libere(&mut self) { self.reseaux.clear(); }

    /// Entrée brute, sorties brutes : pour l'essai.
    pub fn brut(&mut self, m: &str, x: Vec<f32>) -> Res<Vec<(Vec<f32>, [usize; 3])>> { self.assure(m)?; let r = &self.reseaux[m]; Ok(self.fils.install(|| r.passe(x))) }

    /// La photo, étirée au carré du modèle : 3 plans, 0 à 255.
    pub fn reduit(&mut self, m: &str, p: Photo) -> Res<Vec<f32>> {
        if p.l == 0 || p.h == 0 || p.px.len() != p.l * p.h { return Err("photo vide ou mal décrite".into()); }
        let c = self.assure(m)?.cote;
        Ok(self.fils.install(|| carre(p, c)))
    }
    fn norme(&self, m: &str, mut x: Vec<f32>) -> Res<Vec<f32>> {
        let (moy, ec) = (self.g.nombres(&format!("fijery.{m}.moyenne")), self.g.nombres(&format!("fijery.{m}.ecart")));
        if moy.len() != 3 || ec.len() != 3 { return Err(format!("{m} : réglages d'entrée absents")); }
        let n = x.len() / 3;
        for (i, p) in x.chunks_exact_mut(n).enumerate() { for v in p { *v = (*v - moy[i]) / ec[i]; } }
        Ok(x)
    }

    /// tache : « fond » (tout sujet), « portrait » (une personne, bords fins), « apercu » (une personne, très vite).
    pub fn masque(&mut self, tache: &str, petit: Vec<f32>) -> Res<Masque> {
        let m = self.pour(tache)?;
        let x = self.norme(&m, petit.clone())?;
        let (s, [c, h, l]) = self.brut(&m, x)?.swap_remove(0);
        let n = h * l;
        let mut a: Vec<f32> = match (self.info(&m, "fin"), c) {
            ("deux", 2) => (0..n).map(|i| noyaux::sigmoide(s[n + i] - s[i])).collect(),
            ("etale" | "alpha", 1) => s,
            (f, _) => return Err(format!("{m} : fin « {f} » inconnue")),
        };
        let max = a.iter().copied().fold(0f32, f32::max);
        if self.info(&m, "fin") == "etale" { // comme U²-Net : étalé de 0 à 1 ; pas s'il n'a rien vu, ce serait du bruit
            let min = a.iter().copied().fold(1f32, f32::min);
            if max > 0.3 { let k = 1. / (max - min).max(1e-6); for v in &mut a { *v = (*v - min) * k; } }
        }
        let y: Vec<f32> = (0..n).map(|i| gris(petit[i], petit[n + i], petit[2 * n + i])).collect();
        let (a, b) = self.fils.install(|| guide(&y, &a, h, l));
        Ok(Masque { cote: h, a, b, note: max })
    }
    /// Le masque à la taille de la photo, un octet par pixel : 255 = sujet. Les bords suivent ceux de la photo.
    pub fn affine(&self, m: &Masque, p: Photo) -> Vec<u8> {
        let mut r = vec![0u8; p.l * p.h];
        let c = m.cote;
        let ou = |i: usize, n: usize| { let q = ((i as f32 + 0.5) * c as f32 / n as f32 - 0.5).clamp(0., (c - 1) as f32); let a = q as usize; (a, (a + 1).min(c - 1), q - a as f32) };
        let cols: Vec<_> = (0..p.l).map(|i| ou(i, p.l)).collect();
        self.fils.install(|| r.par_chunks_mut(p.l).zip(p.px.par_chunks(p.l)).enumerate().with_min_len(16).for_each_init(|| (vec![0f32; c], vec![0f32; c]), |(la, lb), (y, (r, px))| {
            let (y0, y1, t) = ou(y, p.h);
            for i in 0..c { la[i] = m.a[y0 * c + i] * (1. - t) + m.a[y1 * c + i] * t; lb[i] = m.b[y0 * c + i] * (1. - t) + m.b[y1 * c + i] * t; }
            for ((r, &q), &(x0, x1, t)) in r.iter_mut().zip(px).zip(&cols) {
                let g = gris((q >> 16 & 255) as f32, (q >> 8 & 255) as f32, (q & 255) as f32);
                let v = (la[x0] + (la[x1] - la[x0]) * t) * g + lb[x0] + (lb[x1] - lb[x0]) * t;
                *r = (((v - 0.06) / 0.88).clamp(0., 1.) * 255. + 0.5) as u8; // un fond à 3 % ferait un voile
            }
        }));
        r
    }
    pub fn fond(&mut self, tache: &str, p: Photo) -> Res<(Vec<u8>, f32)> { let m = self.pour(tache)?; let x = self.reduit(&m, p)?; let m = self.masque(tache, x)?; Ok((self.affine(&m, p), m.note)) }

    pub fn objets(&mut self, p: Photo, seuil: f32) -> Res<Vec<Objet>> {
        let m = self.pour("objets")?;
        let x = self.reduit(&m, p)?;
        self.trouve(x, p.l, p.h, seuil)
    }
    pub fn modele(&self, tache: &str) -> Res<String> { self.pour(tache) }
    pub fn trouve(&mut self, petit: Vec<f32>, l: usize, h: usize, seuil: f32) -> Res<Vec<Objet>> {
        let m = self.pour("objets")?;
        let x = self.norme(&m, petit)?;
        let s = self.brut(&m, x)?;
        let cote = self.reseaux[&m].cote as f32;
        Ok(boites(&s, cote, seuil)?.into_iter().map(|o| { let (kx, ky) = (l as f32 / cote, h as f32 / cote); Objet { x0: o.x0 * kx, y0: o.y0 * ky, x1: o.x1 * kx, y1: o.y1 * ky, ..o } }).collect())
    }
}

fn gris(r: f32, v: f32, b: f32) -> f32 { (0.299 * r + 0.587 * v + 0.114 * b) / 255. }

/// Réduction par filtre triangulaire, à l'échelle : pas de crénelage, même depuis 12 Mpx.
fn carre(p: Photo, c: usize) -> Vec<f32> {
    let poids = |n: usize| -> Vec<(usize, Vec<f32>)> {
        let e = n as f32 / c as f32; let r = e.max(1.);
        (0..c).map(|i| {
            let m = (i as f32 + 0.5) * e; let a = ((m - r).max(0.)) as usize; let z = ((m + r).ceil() as usize).min(n).max(a + 1);
            let mut w: Vec<f32> = (a..z).map(|q| (1. - ((q as f32 + 0.5 - m) / r).abs()).max(0.)).collect();
            let s: f32 = w.iter().sum(); if s > 0. { w.iter_mut().for_each(|v| *v /= s) } else { w[0] = 1. } (a, w)
        }).collect()
    };
    let (cx, cy) = (poids(p.l), poids(p.h));
    let mut lignes = vec![0f32; p.h * c * 3];
    lignes.par_chunks_mut(c * 3).zip(p.px.par_chunks(p.l)).with_min_len(16).for_each(|(d, s)| for (d, (a, w)) in d.chunks_exact_mut(3).zip(&cx) {
        let (mut r, mut v, mut b) = (0f32, 0f32, 0f32);
        for (&q, &w) in s[*a..].iter().zip(w) { r += (q >> 16 & 255) as f32 * w; v += (q >> 8 & 255) as f32 * w; b += (q & 255) as f32 * w; }
        d.copy_from_slice(&[r, v, b]);
    });
    let mut y = vec![0f32; 3 * c * c];
    for (o, (a, w)) in cy.iter().enumerate() { for (i, &w) in w.iter().enumerate() { let s = &lignes[(a + i) * c * 3..][..c * 3]; for q in 0..3 { for x in 0..c { y[(q * c + o) * c + x] += s[x * 3 + q] * w; } } } }
    y
}

/// Filtre guidé rapide (He et Sun, 2015) : alpha = a × gris + b, a et b calculés petits puis appliqués à la photo entière.
fn guide(y: &[f32], p: &[f32], h: usize, l: usize) -> (Vec<f32>, Vec<f32>) {
    let r = (l / 80).max(2);
    let moy = |x: &[f32]| -> Vec<f32> { // moyenne sur un carré, par sommes glissantes
        let passe = |x: &[f32], h: usize, l: usize| { let mut o = vec![0f32; x.len()]; for q in 0..h { let e = &x[q * l..][..l]; let mut s = vec![0f64; l + 1]; for i in 0..l { s[i + 1] = s[i] + e[i] as f64; } for i in 0..l { let (a, z) = (i.saturating_sub(r), (i + r + 1).min(l)); o[i * h + q] = ((s[z] - s[a]) / (z - a) as f64) as f32; } } o };
        passe(&passe(x, h, l), l, h)
    };
    let fois = |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(a, b)| a * b).collect() };
    let (my, mp, yy, yp) = (moy(y), moy(p), moy(&fois(y, y)), moy(&fois(y, p)));
    let a: Vec<f32> = (0..h * l).map(|i| (yp[i] - my[i] * mp[i]) / (yy[i] - my[i] * my[i] + 1e-4)).collect();
    let b: Vec<f32> = (0..h * l).map(|i| mp[i] - a[i] * my[i]).collect();
    (moy(&a), moy(&b))
}

/// EfficientDet : cinq étages (pas 8 à 128), neuf boîtes de départ par case ; puis une seule boîte par objet.
fn boites(s: &[(Vec<f32>, [usize; 3])], cote: f32, seuil: f32) -> Res<Vec<Objet>> {
    if s.len() != 10 { return Err("sorties inattendues".into()); }
    let brut = { let q = seuil.clamp(0.01, 0.99); (q / (1. - q)).ln() };
    let mut v = Vec::new();
    for e in 0..5 {
        let ((c, [nc, h, l]), (b, [nb, ..])) = (&s[e], &s[e + 5]);
        let (h, l, n) = (*h, *l, h * l);
        if *nb != 36 || nc % 9 != 0 { return Err("sorties inattendues".into()); }
        let (nc, pas) = (nc / 9, cote / l as f32);
        for a in 0..9 {
            let (t, r) = (3. * pas * 2f32.powf((a / 3) as f32 / 3.), [1f32, 2., 0.5][a % 3].sqrt()); // largeur t×r, hauteur t/r
            for p in 0..n {
                let (classe, m) = (0..nc).map(|q| (q, c[(a * nc + q) * n + p])).fold((0, f32::NEG_INFINITY), |m, q| if q.1 > m.1 { q } else { m });
                if m < brut { continue; }
                let d = |q: usize| b[(a * 4 + q) * n + p];
                let (cy, cx) = (d(0) * t / r + ((p / l) as f32 + 0.5) * pas, d(1) * t * r + ((p % l) as f32 + 0.5) * pas);
                let (bh, bl) = (d(2).min(8.).exp() * t / r, d(3).min(8.).exp() * t * r);
                let k = |v: f32| v.clamp(0., cote);
                v.push(Objet { x0: k(cx - bl / 2.), y0: k(cy - bh / 2.), x1: k(cx + bl / 2.), y1: k(cy + bh / 2.), classe, note: noyaux::sigmoide(m) });
            }
        }
        let _ = h;
    }
    v.sort_by(|a, b| b.note.total_cmp(&a.note));
    let mut r: Vec<Objet> = Vec::new();
    for o in v {
        let aire = |o: &Objet| (o.x1 - o.x0) * (o.y1 - o.y0);
        if r.len() < 50 && r.iter().all(|q| { let i = (o.x1.min(q.x1) - o.x0.max(q.x0)).max(0.) * (o.y1.min(q.y1) - o.y0.max(q.y0)).max(0.); let u = aire(&o) + aire(q) - i; i <= if q.classe == o.classe { 0.5 } else { 0.85 } * u }) { r.push(o); }
    }
    Ok(r)
}

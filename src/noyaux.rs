//! Les calculs. Une convolution est un produit de matrices : poids rangés par MR sorties, pixels rangés par NR positions, pris
//! directement dans l'image (pas de copie « im2col » de toute la carte, qui demanderait des centaines de Mo).
use rayon::prelude::*;

const MR: usize = 8;
const NR: usize = 12;
const KC: usize = 384; // un bloc de poids (12 Ko) et un de pixels (18 Ko) tiennent dans le cache L1

/// Écrire à plusieurs fils dans des cases distinctes d'un même tableau.
#[derive(Clone, Copy)]
struct Vers(*mut f32);
unsafe impl Send for Vers {}
unsafe impl Sync for Vers {}
impl Vers { #[inline(always)] unsafe fn a(self, i: usize) -> *mut f32 { self.0.add(i) } }

pub struct Conv { pub ci: usize, pub co: usize, pub g: usize, pub kh: usize, pub kl: usize, pub pas: usize, pub d: usize, pub haut: usize, pub gauche: usize, pub borne: Option<(f32, f32)>, w: Vec<f32>, b: Vec<f32> }

impl Conv {
    #[allow(clippy::too_many_arguments)]
    pub fn neuf(ci: usize, co: usize, g: usize, kh: usize, kl: usize, pas: usize, d: usize, haut: usize, gauche: usize, borne: Option<(f32, f32)>, w: Vec<f32>, b: Vec<f32>) -> Conv {
        let w = if g == 1 { // rangés : [bloc de MR sorties][k][MR]
            let k = ci * kh * kl;
            let mut r = vec![0f32; co.div_ceil(MR) * MR * k];
            for o in 0..co { for i in 0..k { r[(o / MR) * MR * k + i * MR + o % MR] = w[o * k + i]; } }
            r
        } else { w };
        Conv { ci, co, g, kh, kl, pas, d, haut, gauche, borne, w, b }
    }

    pub fn calcule(&self, x: &[f32], h: usize, l: usize, y: &mut [f32], oh: usize, ol: usize) {
        assert!(x.len() == self.ci * h * l && y.len() == self.co * oh * ol);
        if self.g == 1 { self.pleine(x, h, l, y, oh, ol) } else { self.par_canal(x, h, l, y, oh, ol) }
    }

    fn pleine(&self, x: &[f32], h: usize, l: usize, y: &mut [f32], oh: usize, ol: usize) {
        let (n, k) = (oh * ol, self.ci * self.kh * self.kl);
        // des tuiles de quelques paquets de pixels : la tuile et ses sorties restent en cache L2
        let tuile = NR * (24usize).min(n.div_ceil(NR * 2)).max(1);
        let kk = self.kh * self.kl;
        // d'où vient chaque entrée k : canal, décalage en lignes, en colonnes
        let cles: Vec<(usize, isize, isize)> = (0..k).map(|q| (q / kk, (q % kk / self.kl * self.d) as isize - self.haut as isize, (q % kk % self.kl * self.d) as isize - self.gauche as isize)).collect();
        let sauts: Vec<isize> = cles.iter().map(|&(c, ky, kx)| (c * h * l) as isize + ky * l as isize + kx).collect();
        let v = Vers(y.as_mut_ptr());
        let (min, max) = self.borne.unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
        (0..n.div_ceil(tuile)).into_par_iter().for_each_init(|| vec![0f32; KC * tuile], |tampon, t| {
            let (p0, p1) = (t * tuile, ((t + 1) * tuile).min(n));
            let np = p1 - p0;
            let mut k0 = 0;
            while k0 < k {
                let kc = KC.min(k - k0);
                self.range(x, h, l, ol, p0, np, &cles[k0..k0 + kc], &sauts[k0..k0 + kc], tampon);
                for o0 in (0..self.co).step_by(MR) {
                    let mr = MR.min(self.co - o0);
                    let w = &self.w[(o0 / MR) * MR * k + k0 * MR..][..kc * MR];
                    for j in (0..np).step_by(NR) {
                        let nr = NR.min(np - j);
                        let mut c = [[0f32; NR]; MR];
                        // SAFETY : kc*MR poids, kc*NR pixels ; o0+m < co et p0+j+i < n, chaque tuile écrit ses propres pixels.
                        unsafe {
                            micro(kc, w.as_ptr(), tampon.as_ptr().add(j * kc), &mut c);
                            for (m, c) in c.iter().enumerate().take(mr) {
                                let s = std::slice::from_raw_parts_mut(v.a((o0 + m) * n + p0 + j), nr);
                                if k0 == 0 { let b = self.b[o0 + m]; for i in 0..nr { s[i] = c[i] + b; } } else { for i in 0..nr { s[i] += c[i]; } }
                                if k0 + kc == k && self.borne.is_some() { for q in s { *q = q.max(min).min(max); } }
                            }
                        }
                    }
                }
                k0 += kc;
            }
        });
    }

    /// Les entrées k0..k0+kc (canal, ligne, colonne du noyau) des pixels p0..p0+np, par paquets de NR.
    #[allow(clippy::too_many_arguments)]
    fn range(&self, x: &[f32], h: usize, l: usize, ol: usize, p0: usize, np: usize, cles: &[(usize, isize, isize)], sauts: &[isize], t: &mut [f32]) {
        let kc = cles.len();
        for j in (0..np).step_by(NR) {
            let nr = NR.min(np - j);
            let d = &mut t[j * kc..][..kc * NR];
            let (ly, lx) = ((p0 + j) / ol, (p0 + j) % ol);
            let suite = lx + nr <= ol; // tout le paquet sur une seule ligne
            let (y, xg) = (ly * self.pas, lx * self.pas);
            if suite && nr == NR && y >= self.haut && y + (self.kh - 1) * self.d - self.haut < h && xg >= self.gauche && xg + (NR - 1) * self.pas + (self.kl - 1) * self.d - self.gauche < l {
                // tout est dans l'image : le cas courant, sans rien vérifier d'autre
                let (ou, pas) = ((y * l + xg) as isize, self.pas);
                for (d, &s) in d.chunks_exact_mut(NR).zip(sauts) {
                    // SAFETY : lignes et colonnes extrêmes vérifiées juste au-dessus ; x fait ci × h × l (calcule).
                    unsafe {
                        let e = x.as_ptr().offset(ou + s);
                        if pas == 1 { std::ptr::copy_nonoverlapping(e, d.as_mut_ptr(), NR) } else { for (i, d) in d.iter_mut().enumerate() { *d = *e.add(i * pas); } }
                    }
                }
                continue;
            }
            for (d, &(c, ky, kx)) in d.chunks_exact_mut(NR).zip(cles) {
                let plan = &x[c * h * l..][..h * l];
                if suite {
                    let (yy, xx) = ((ly * self.pas) as isize + ky, (lx * self.pas) as isize + kx);
                    if yy < 0 || yy >= h as isize { d.fill(0.); continue; }
                    let ligne = &plan[yy as usize * l..][..l];
                    if nr == NR && xx >= 0 && xx as usize + (NR - 1) * self.pas < l {
                        let xx = xx as usize;
                        if self.pas == 1 { d.copy_from_slice(&ligne[xx..xx + NR]) } else { for i in 0..NR { d[i] = ligne[xx + i * self.pas]; } }
                        continue;
                    }
                    for (i, d) in d.iter_mut().enumerate() {
                        let xx = xx + (i * self.pas) as isize;
                        *d = if i < nr && xx >= 0 && xx < l as isize { ligne[xx as usize] } else { 0. };
                    }
                } else {
                    for (i, d) in d.iter_mut().enumerate() {
                        let p = p0 + j + i;
                        let (yy, xx) = ((p / ol * self.pas) as isize + ky, (p % ol * self.pas) as isize + kx);
                        *d = if i < nr && yy >= 0 && yy < h as isize && xx >= 0 && xx < l as isize { plan[yy as usize * l + xx as usize] } else { 0. };
                    }
                }
            }
        }
    }

    /// Un noyau par canal (groupes = canaux), une ou plusieurs sorties par entrée.
    fn par_canal(&self, x: &[f32], h: usize, l: usize, y: &mut [f32], oh: usize, ol: usize) {
        assert!(self.g == self.ci && self.co % self.ci == 0, "groupes : seulement un par canal");
        let kk = self.kh * self.kl;
        let (min, max) = self.borne.unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
        let borne = self.borne.is_some();
        y.par_chunks_mut(oh * ol).with_min_len(4).enumerate().for_each(|(o, y)| {
            let (x, w) = (&x[o / (self.co / self.ci) * h * l..][..h * l], &self.w[o * kk..][..kk]);
            for (ly, s) in y.chunks_exact_mut(ol).enumerate() {
                s.fill(self.b[o]);
                for ky in 0..self.kh {
                    let yy = (ly * self.pas + ky * self.d) as isize - self.haut as isize;
                    if yy < 0 || yy >= h as isize { continue; }
                    let e = &x[yy as usize * l..][..l];
                    for kx in 0..self.kl {
                        let (w, dx) = (w[ky * self.kl + kx], (kx * self.d) as isize - self.gauche as isize);
                        // colonnes de sortie dont l'entrée existe
                        let a = if dx < 0 { (-dx) as usize } else { 0 }.div_ceil(self.pas).min(ol);
                        let z = if l as isize > dx { ((l as isize - dx) as usize).div_ceil(self.pas).min(ol) } else { 0 };
                        if a >= z { continue; }
                        let e = &e[((a * self.pas) as isize + dx) as usize..];
                        if self.pas == 1 { for (s, e) in s[a..z].iter_mut().zip(e) { *s += w * e; } }
                        else { for (s, e) in s[a..z].iter_mut().zip(e.iter().step_by(self.pas)) { *s += w * e; } }
                    }
                }
                if borne { for q in s { *q = q.max(min).min(max); } }
            }
        });
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn micro(kc: usize, w: *const f32, x: *const f32, c: &mut [[f32; NR]; MR]) {
    use std::arch::aarch64::*;
    let mut s = [[vdupq_n_f32(0.); 3]; MR];
    for k in 0..kc {
        let (w0, w1) = (vld1q_f32(w.add(k * MR)), vld1q_f32(w.add(k * MR + 4)));
        let p = [vld1q_f32(x.add(k * NR)), vld1q_f32(x.add(k * NR + 4)), vld1q_f32(x.add(k * NR + 8))];
        for i in 0..3 {
            s[0][i] = vfmaq_laneq_f32::<0>(s[0][i], p[i], w0);
            s[1][i] = vfmaq_laneq_f32::<1>(s[1][i], p[i], w0);
            s[2][i] = vfmaq_laneq_f32::<2>(s[2][i], p[i], w0);
            s[3][i] = vfmaq_laneq_f32::<3>(s[3][i], p[i], w0);
            s[4][i] = vfmaq_laneq_f32::<0>(s[4][i], p[i], w1);
            s[5][i] = vfmaq_laneq_f32::<1>(s[5][i], p[i], w1);
            s[6][i] = vfmaq_laneq_f32::<2>(s[6][i], p[i], w1);
            s[7][i] = vfmaq_laneq_f32::<3>(s[7][i], p[i], w1);
        }
    }
    for m in 0..MR { for i in 0..3 { vst1q_f32(c[m].as_mut_ptr().add(4 * i), s[m][i]); } }
}
/// PC : pour les essais seulement.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
unsafe fn micro(kc: usize, w: *const f32, x: *const f32, c: &mut [[f32; NR]; MR]) {
    for k in 0..kc { for (m, c) in c.iter_mut().enumerate() { let a = *w.add(k * MR + m); for (i, c) in c.iter_mut().enumerate() { *c += a * *x.add(k * NR + i); } } }
}

pub fn reduit(x: &[f32], h: usize, l: usize, k: usize, pas: usize, avant: usize, y: &mut [f32], oh: usize, ol: usize, moyenne: bool) {
    y.par_chunks_mut(oh * ol).zip(x.par_chunks(h * l)).with_min_len(4).for_each(|(y, x)| for oy in 0..oh {
        let (y0, y1) = ((oy * pas).saturating_sub(avant), (oy * pas + k - avant).min(h));
        for ox in 0..ol {
            let (x0, x1) = ((ox * pas).saturating_sub(avant), (ox * pas + k - avant).min(l));
            let mut r = if moyenne { 0. } else { f32::NEG_INFINITY };
            for q in y0..y1 { for &v in &x[q * l + x0..q * l + x1] { if moyenne { r += v } else { r = r.max(v) } } }
            y[oy * ol + ox] = if moyenne { r / ((y1 - y0) * (x1 - x0)) as f32 } else { r };
        }
    });
}

/// « centres » : demi-pixel ; « coins » : coins alignés ; « proche… » : le plus proche voisin.
pub fn taille(x: &[f32], h: usize, l: usize, y: &mut [f32], oh: usize, ol: usize, mode: &str) {
    let coins = mode == "coins";
    if mode.starts_with("proche") {
        let c = if mode == "proche_c" { 0.5 } else { 0. };
        let ou = |i: usize, e: usize, s: usize| (((i as f32 + c) * (e as f32 / s as f32)).floor() as usize).min(e - 1);
        let cols: Vec<usize> = (0..ol).map(|i| ou(i, l, ol)).collect();
        y.par_chunks_mut(oh * ol).zip(x.par_chunks(h * l)).with_min_len(4).for_each(|(y, x)| for (oy, y) in y.chunks_exact_mut(ol).enumerate() {
            let e = &x[ou(oy, h, oh) * l..][..l]; for (y, &c) in y.iter_mut().zip(&cols) { *y = e[c]; }
        });
        return;
    }
    let ou = |i: usize, e: usize, s: usize| {
        let p = if coins { if s > 1 { i as f32 * (e - 1) as f32 / (s - 1) as f32 } else { 0. } } else { ((i as f32 + 0.5) * (e as f32 / s as f32) - 0.5).clamp(0., (e - 1) as f32) };
        let a = (p as usize).min(e - 1); (a, (a + 1).min(e - 1), p - a as f32)
    };
    let cols: Vec<_> = (0..ol).map(|i| ou(i, l, ol)).collect();
    y.par_chunks_mut(oh * ol).zip(x.par_chunks(h * l)).with_min_len(1).for_each(|(y, x)| {
        let (mut la, mut lb, mut pa, mut pb) = (vec![0f32; ol], vec![0f32; ol], usize::MAX, usize::MAX);
        let etire = |q: usize, d: &mut [f32]| { let e = &x[q * l..][..l]; for (d, &(a, b, t)) in d.iter_mut().zip(&cols) { *d = e[a] + (e[b] - e[a]) * t; } };
        for (oy, y) in y.chunks_exact_mut(ol).enumerate() {
            let (a, b, t) = ou(oy, h, oh);
            if a != pa { if a == pb { std::mem::swap(&mut la, &mut lb); pb = usize::MAX; } else { etire(a, &mut la); } pa = a; }
            if b != pb { etire(b, &mut lb); pb = b; }
            for ((y, a), b) in y.iter_mut().zip(&la).zip(&lb) { *y = a + (b - a) * t; }
        }
    });
}

pub fn sigmoide(x: f32) -> f32 { 1. / (1. + (-x).exp()) }

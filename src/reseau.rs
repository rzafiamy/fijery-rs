//! Un modèle du GGUF : son graphe, ses poids, et son exécution. Rien ici n'est propre à un modèle.
use crate::gguf::{Gguf, Res};
use crate::noyaux::{reduit, sigmoide, taille, Conv};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize)]
struct Graphe { ops: Vec<Op>, sorties: Vec<String> }
/// Une opération, telle qu'écrite par scripts/convert.py. f : forme de la sortie, canaux × hauteur × largeur.
#[derive(Deserialize)]
struct Op {
    o: String, e: Vec<String>, s: String, f: [usize; 3],
    w: Option<String>, b: Option<String>, g: Option<usize>, k: Option<serde_json::Value>, pas: Option<usize>, d: Option<usize>, p: Option<[usize; 4]>,
    a: Option<f32>, z: Option<f32>, eps: Option<f32>, mode: Option<String>, avant: Option<usize>,
}
enum Fait {
    Conv(Conv), Borne, Prelu(Vec<f32>), Sigmoide, Softmax, Echelle(Vec<f32>, Vec<f32>), Instance(Vec<f32>, Vec<f32>, f32), Deux(u8),
    Reduit { k: usize, pas: usize, avant: usize, moyenne: bool }, Moyenne, MaxCanal, Taille(String), Colle, Coupe(usize), Melange(usize),
}
struct Pas { fait: Fait, e: Vec<usize>, s: usize, f: [usize; 3], borne: Option<(f32, f32)>, libere: Vec<usize> }

pub struct Reseau { pas: Vec<Pas>, formes: Vec<[usize; 3]>, sorties: Vec<usize>, pub cote: usize }

fn borne(o: &Op) -> Option<(f32, f32)> { o.a.map(|a| (a, o.z.unwrap_or(f32::INFINITY))) }

/// Les poids d'une sortie sont rangés en F16, divisés par leur plus grand : le remettre.
fn pleins(mut w: Vec<f32>, e: Vec<f32>) -> Vec<f32> { let n = w.len() / e.len(); for (w, e) in w.chunks_exact_mut(n).zip(e) { w.iter_mut().for_each(|v| *v *= e); } w }

impl Reseau {
    pub fn charge(g: &Gguf, nom: &str) -> Res<Reseau> {
        let cote = g.nombre(&format!("fijery.{nom}.cote")).ok_or_else(|| format!("modèle inconnu : {nom}"))? as usize;
        let gr: Graphe = serde_json::from_str(g.texte(&format!("fijery.{nom}.graphe")).ok_or("graphe absent")?).map_err(|e| format!("graphe de {nom} : {e}"))?;
        let mut ids: HashMap<String, usize> = HashMap::from([("x".into(), 0)]);
        let mut formes = vec![[3, cote, cote]];
        let mut pas = Vec::with_capacity(gr.ops.len());
        for o in &gr.ops {
            let e: Vec<usize> = o.e.iter().map(|n| ids.get(n).copied().ok_or_else(|| format!("{nom} : {n} inconnu"))).collect::<Res<_>>()?;
            let fe = formes[*e.first().ok_or("opération sans entrée")?];
            let poids = |n: &Option<String>, veut: usize| -> Res<Vec<f32>> {
                let v = g.tenseur(&format!("{nom}.{}", n.as_ref().ok_or("poids absent")?))?.0;
                if v.len() == veut { Ok(v) } else { Err(format!("{nom} : {} valeurs au lieu de {veut}", v.len())) }
            };
            let k1 = || o.k.as_ref().and_then(|k| k.as_u64()).unwrap_or(2) as usize;
            let meme = |ok: bool| if ok { Ok(()) } else { Err(format!("{nom} : formes incohérentes pour {}", o.s)) };
            let memes = |f: [usize; 3]| f == o.f;
            let fait = match o.o.as_str() {
                "conv" => {
                    let k: [usize; 2] = serde_json::from_value(o.k.clone().ok_or("noyau absent")?).map_err(|e| e.to_string())?;
                    let (gr, p, st, d) = (o.g.unwrap_or(1), o.p.unwrap_or([0; 4]), o.pas.unwrap_or(1), o.d.unwrap_or(1));
                    meme(st > 0 && gr > 0 && (gr == 1 || (gr == fe[0] && o.f[0] % gr == 0)))?;
                    for (i, (n, (a, z))) in [(fe[1], (p[0], p[2])), (fe[2], (p[1], p[3]))].into_iter().enumerate() {
                        let plein = n + a + z; meme(plein > d * (k[i] - 1) && (plein - d * (k[i] - 1) - 1) / st + 1 == o.f[i + 1])?;
                    }
                    Fait::Conv(Conv::neuf(fe[0], o.f[0], gr, k[0], k[1], st, d, p[0], p[1], borne(o), {
                        let (w, e) = (poids(&o.w, o.f[0] * fe[0] / gr * k[0] * k[1])?, o.w.as_ref().map(|w| format!("{w}.e")));
                        if e.as_ref().is_some_and(|e| g.a(&format!("{nom}.{e}"))) { pleins(w, poids(&e, o.f[0])?) } else { w }
                    }, poids(&o.b, o.f[0])?))
                }
                "borne" => { meme(memes(fe))?; Fait::Borne }
                "prelu" => { meme(memes(fe))?; Fait::Prelu(poids(&o.w, fe[0])?) }
                "sigmoide" => { meme(memes(fe))?; Fait::Sigmoide }
                "softmax" => { meme(memes(fe))?; Fait::Softmax }
                "echelle" => { meme(memes(fe))?; Fait::Echelle(poids(&o.w, fe[0])?, poids(&o.b, fe[0])?) }
                "instance" => { meme(memes(fe))?; Fait::Instance(poids(&o.w, fe[0])?, poids(&o.b, fe[0])?, o.eps.unwrap_or(1e-5)) }
                "plus" | "fois" | "moins" | "div" => {
                    meme(e.len() == 2 && e.iter().all(|&i| (0..3).all(|q| formes[i][q] == o.f[q] || formes[i][q] == 1)))?;
                    Fait::Deux(match o.o.as_str() { "plus" => 0, "fois" => 1, "moins" => 2, _ => 3 })
                }
                "max" | "moy" => { let (k, p) = (k1(), o.pas.unwrap_or(1)); let a = o.avant.unwrap_or(0); meme(fe[0] == o.f[0] && a < k && (1..3).all(|q| o.f[q] > 0 && ((o.f[q] - 1) * p) < fe[q] + a))?; Fait::Reduit { k, pas: p, avant: a, moyenne: o.o == "moy" } }
                "moyenne" => { meme(o.f == [fe[0], 1, 1])?; Fait::Moyenne }
                "maxcanal" => { meme(o.f == [1, fe[1], fe[2]])?; Fait::MaxCanal }
                "taille" => { meme(fe[0] == o.f[0])?; Fait::Taille(o.mode.clone().unwrap_or_default()) }
                "colle" => { meme(e.iter().all(|&i| formes[i][1..] == o.f[1..]) && e.iter().map(|&i| formes[i][0]).sum::<usize>() == o.f[0])?; Fait::Colle }
                "coupe" => { let d = o.d.unwrap_or(0); meme(fe[1..] == o.f[1..] && d + o.f[0] <= fe[0])?; Fait::Coupe(d) }
                "melange" => { let g = o.g.unwrap_or(1); meme(memes(fe) && g > 0 && fe[0] % g == 0)?; Fait::Melange(g) }
                t => return Err(format!("{nom} : opération inconnue {t}")),
            };
            let s = formes.len();
            formes.push(o.f);
            ids.insert(o.s.clone(), s);
            pas.push(Pas { fait, e, s, f: o.f, borne: borne(o), libere: vec![] });
        }
        let sorties: Vec<usize> = gr.sorties.iter().map(|n| ids.get(n).copied().ok_or("sortie inconnue")).collect::<Result<_, _>>()?;
        // rendre chaque carte dès sa dernière lecture
        let mut vu: Vec<bool> = (0..formes.len()).map(|i| sorties.contains(&i)).collect();
        for p in pas.iter_mut().rev() { for &e in &p.e { if !vu[e] { vu[e] = true; p.libere.push(e); } } }
        Ok(Reseau { pas, formes, sorties, cote })
    }

    /// x : 3 × côté × côté. Rend les sorties, dans l'ordre du GGUF, et leurs formes.
    pub fn passe(&self, x: Vec<f32>) -> Vec<(Vec<f32>, [usize; 3])> {
        assert_eq!(x.len(), 3 * self.cote * self.cote);
        let mut v: Vec<Option<Vec<f32>>> = vec![None; self.formes.len()];
        v[0] = Some(x);
        let mut libres: Vec<Vec<f32>> = Vec::new();
        for p in &self.pas {
            let n = p.f.iter().product();
            // une carte rendue, assez grande et pas trop, plutôt qu'une neuve
            let mut y = match libres.iter().enumerate().filter(|(_, b)| b.capacity() >= n && b.capacity() <= 2 * n + 4096).min_by_key(|(_, b)| b.capacity()).map(|(i, _)| i) { Some(i) => libres.swap_remove(i), None => Vec::with_capacity(n) };
            y.resize(n, 0.);
            { let e: Vec<(&[f32], [usize; 3])> = p.e.iter().map(|&i| (v[i].as_deref().unwrap(), self.formes[i])).collect(); p.calcule(&e, &mut y); }
            for &i in &p.libere { if let Some(b) = v[i].take() { libres.push(b); } }
            if libres.len() > 6 { libres.sort_by_key(|b| b.capacity()); libres.remove(0); }
            v[p.s] = Some(y);
        }
        self.sorties.iter().map(|&i| (v[i].take().unwrap(), self.formes[i])).collect()
    }
}

impl Pas {
    fn calcule(&self, e: &[(&[f32], [usize; 3])], y: &mut [f32]) {
        let (x, fx) = e[0];
        let [c, h, l] = self.f;
        let n = h * l;
        // canal par canal, en parallèle s'il y a de quoi
        let canaux = |y: &mut [f32], f: &(dyn Fn(usize, &mut [f32]) + Sync)| if y.len() < 1 << 15 { y.chunks_mut(n).enumerate().for_each(|(i, y)| f(i, y)) } else { y.par_chunks_mut(n).enumerate().for_each(|(i, y)| f(i, y)) };
        match &self.fait {
            Fait::Conv(k) => return k.calcule(x, fx[1], fx[2], y, h, l),
            Fait::Borne => canaux(y, &|i, y| y.copy_from_slice(&x[i * n..][..n])),
            Fait::Prelu(w) => canaux(y, &|i, y| { let w = w[i]; for (y, &x) in y.iter_mut().zip(&x[i * n..]) { *y = if x < 0. { x * w } else { x }; } }),
            Fait::Sigmoide => canaux(y, &|i, y| for (y, &x) in y.iter_mut().zip(&x[i * n..]) { *y = sigmoide(x); }),
            Fait::Softmax => for p in 0..n {
                let m = (0..c).map(|i| x[i * n + p]).fold(f32::NEG_INFINITY, f32::max);
                let s: f32 = (0..c).map(|i| (x[i * n + p] - m).exp()).sum();
                for i in 0..c { y[i * n + p] = (x[i * n + p] - m).exp() / s; }
            },
            Fait::Echelle(w, b) => canaux(y, &|i, y| { let (w, b) = (w[i], b[i]); for (y, &x) in y.iter_mut().zip(&x[i * n..]) { *y = x * w + b; } }),
            Fait::Instance(w, b, eps) => canaux(y, &|i, y| {
                let x = &x[i * n..][..n];
                let m = x.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
                let var = x.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / n as f64;
                let k = w[i] / (var as f32 + eps).sqrt(); let b = b[i] - m as f32 * k;
                for (y, &x) in y.iter_mut().zip(x) { *y = x * k + b; }
            }),
            Fait::Deux(t) => {
                let calc = |a: f32, b: f32| match t { 0 => a + b, 1 => a * b, 2 => a - b, _ => a / b };
                let (a, b) = (e[0], e[1]);
                if a.1 == self.f && b.1 == self.f { canaux(y, &|i, y| for ((y, &a), &b) in y.iter_mut().zip(&a.0[i * n..]).zip(&b.0[i * n..]) { *y = calc(a, b); }) }
                else {
                    let ou = |f: [usize; 3], i: usize, p: usize| (if f[0] == 1 { 0 } else { i * f[1] * f[2] }) + (if f[1] == 1 { 0 } else { p / l * f[2] }) + (if f[2] == 1 { 0 } else { p % l });
                    canaux(y, &|i, y| for (p, y) in y.iter_mut().enumerate() { *y = calc(a.0[ou(a.1, i, p)], b.0[ou(b.1, i, p)]); })
                }
            }
            Fait::Reduit { k, pas, avant, moyenne } => reduit(x, fx[1], fx[2], *k, *pas, *avant, y, h, l, *moyenne),
            Fait::Moyenne => { let m = fx[1] * fx[2]; for (i, y) in y.iter_mut().enumerate() { *y = (x[i * m..][..m].iter().map(|&v| v as f64).sum::<f64>() / m as f64) as f32; } }
            Fait::MaxCanal => { y.copy_from_slice(&x[..n]); for i in 1..fx[0] { for (y, &x) in y.iter_mut().zip(&x[i * n..]) { *y = y.max(x); } } }
            Fait::Taille(m) => taille(x, fx[1], fx[2], y, h, l, m),
            Fait::Colle => { let mut i = 0; for (x, _) in e { y[i..i + x.len()].copy_from_slice(x); i += x.len(); } }
            Fait::Coupe(d) => y.copy_from_slice(&x[d * n..][..c * n]),
            Fait::Melange(g) => { let r = c / g; canaux(y, &|i, y| y.copy_from_slice(&x[(i % g * r + i / g) * n..][..n])) }
        }
        if let Some((a, z)) = self.borne { canaux(y, &|_, y| for v in y { *v = v.max(a).min(z); }) }
    }
}

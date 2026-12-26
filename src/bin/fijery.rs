//! Fijery en ligne de commande, sur le PC et par adb : essais et mesures. Images : PPM (P6) en entrée, PGM (P5) en sortie.
use fijery::{Moteur, Photo};
use std::time::Instant;

fn ppm(c: &str) -> Result<(Vec<i32>, usize, usize), String> {
    let d = std::fs::read(c).map_err(|e| format!("{c} : {e}"))?;
    let (mut i, mut n) = (0, vec![]);
    while n.len() < 4 { let a = i; while i < d.len() && !d[i].is_ascii_whitespace() { i += 1; } n.push(String::from_utf8_lossy(&d[a..i]).into_owned()); i += 1; }
    if n[0] != "P6" || n[3] != "255" { return Err(format!("{c} : PPM P6 attendu")); }
    let (l, h) = (n[1].parse::<usize>().map_err(|e| e.to_string())?, n[2].parse::<usize>().map_err(|e| e.to_string())?);
    let p: Vec<i32> = d[i..].chunks_exact(3).map(|c| (255 << 24 | (c[0] as u32) << 16 | (c[1] as u32) << 8 | c[2] as u32) as i32).collect();
    if p.len() != l * h { return Err(format!("{c} : taille")); }
    Ok((p, l, h))
}
fn f32s(c: &str) -> Result<Vec<f32>, String> { Ok(std::fs::read(c).map_err(|e| format!("{c} : {e}"))?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()) }
fn memoire() -> String { std::fs::read_to_string("/proc/self/status").unwrap_or_default().lines().find(|l| l.starts_with("VmHWM")).map(|l| format!("{} Mo", l.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0) / 1024)).unwrap_or_default() }

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let a: Vec<&str> = a.iter().map(|s| s.as_str()).collect();
    if a.len() < 2 { return Err("fijery <gguf> info | verifie <références> | mesure [n] [modèle] | fond <fond|portrait|apercu> <image.ppm> <masque.pgm> | objets <image.ppm> [seuil]     FILS=n".into()); }
    let mut m = Moteur::ouvre(a[0], std::env::var("FILS").ok().and_then(|v| v.parse().ok()).unwrap_or(0))?;
    match a[1] {
        "info" => for n in m.modeles() { println!("{n:13} {:9} {:11} {}", m.tache(&n), m.info(&n, "licence"), m.info(&n, "source")); },
        // l'écart avec ONNX Runtime ou LiteRT, sur la même entrée
        "verifie" => {
            let mut bien = true;
            for n in m.modeles() {
                let (x, r) = (f32s(&format!("{}/{n}.entree", a[2]))?, f32s(&format!("{}/{n}.sortie", a[2]))?);
                let s = m.brut(&n, x)?;
                // les boîtes : LiteRT range par case, nous par canal ; et ses notes passent par la sigmoïde
                let s: Vec<f32> = if s.len() == 1 { s.into_iter().next().unwrap().0 } else { let mut v = vec![]; for (i, (d, [c, h, l])) in s.iter().enumerate() { for p in 0..h * l { for q in 0..*c { let x = d[q * h * l + p]; v.push(if i < 5 { 1. / (1. + (-x).exp()) } else { x }); } } } v };
                if s.len() != r.len() { return Err(format!("{n} : {} valeurs au lieu de {}", s.len(), r.len())); }
                let (mut pire, mut som) = (0f32, 0f64); for (a, b) in s.iter().zip(&r) { let d = (a - b).abs(); pire = pire.max(if d.is_nan() { f32::INFINITY } else { d }); som += d as f64; }
                let ampli = r.iter().fold(0f32, |m, v| m.max(v.abs()));
                let ok = pire <= 0.02 * ampli.max(1.) && som / r.len() as f64 <= 0.003; bien &= ok;
                println!("{} {n:13} écart moyen {:.6}, pire {pire:.5} (valeurs jusqu'à {ampli:.2})", if ok { "✔" } else { "✘" }, som / r.len() as f64);
            }
            if !bien { return Err("trop loin de la référence".into()); }
        }
        "mesure" => {
            let n: usize = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(5);
            for k in m.modeles().into_iter().filter(|k| a.get(3).is_none_or(|v| v == k)) {
                let t = Instant::now(); let c = m.assure(&k)?.cote; let ch = t.elapsed();
                let mut v: Vec<f32> = (0..n + 1).map(|_| { let t = Instant::now(); m.brut(&k, vec![0.1; 3 * c * c]).unwrap(); t.elapsed().as_secs_f32() * 1e3 }).skip(1).collect();
                v.sort_by(f32::total_cmp);
                println!("{k:13} chargement {:4.0} ms   médiane {:6.1} ms   de {:.1} à {:.1}   pic mémoire {}", ch.as_secs_f32() * 1e3, v[n / 2], v[0], v[n - 1], memoire());
                m.libere();
            }
        }
        "fond" => {
            let (p, l, h) = ppm(a[3])?; m.fond(a[2], Photo { px: &p[..1], l: 1, h: 1 })?;   // chauffe
            let t = Instant::now(); let (r, note) = m.fond(a[2], Photo { px: &p, l, h })?;
            println!("{} {l}×{h} : {:.0} ms, certitude {note:.2}, sujet {:.0} %, pic mémoire {}", a[2], t.elapsed().as_secs_f32() * 1e3, r.iter().map(|&v| v as f64).sum::<f64>() / 2.55 / r.len() as f64, memoire());
            std::fs::write(a[4], [format!("P5\n{l} {h}\n255\n").as_bytes(), &r].concat()).map_err(|e| e.to_string())?;
        }
        "objets" => {
            let (p, l, h) = ppm(a[2])?; let s = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(0.4); let ph = Photo { px: &p, l, h }; m.objets(ph, s)?;
            let t = Instant::now(); let r = m.objets(ph, s)?; println!("{l}×{h} : {:.0} ms", t.elapsed().as_secs_f32() * 1e3);
            let noms = m.noms(); for o in r { println!("{:.2} {} [{:.0} {:.0} {:.0} {:.0}]", o.note, noms.get(o.classe).map_or("?", |s| s), o.x0, o.y0, o.x1, o.y1); }
        }
        x => return Err(format!("commande inconnue : {x}")),
    }
    Ok(())
}

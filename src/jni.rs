//! Le peu de JNI utile. Places dans la table : spécification JNI, chapitre 4.
use crate::{Moteur, Photo};
use std::ffi::c_void;
use std::mem::transmute;
use std::panic::{catch_unwind, AssertUnwindSafe};

type Env = *mut *const [*const c_void; 235];
type Objet = *mut c_void;
struct Tenu { m: Moteur, erreur: String }

thread_local!(static ERREUR: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) });

unsafe fn longueur(env: Env, o: Objet) -> usize { let f: extern "system" fn(Env, Objet) -> i32 = transmute((**env)[171]); f(env, o) as usize } // GetArrayLength
unsafe fn chaine(env: Env, o: Objet) -> String {
    let lire: extern "system" fn(Env, Objet, i32, i32, *mut u8) = transmute((**env)[200]); // GetByteArrayRegion
    let mut d = vec![0u8; longueur(env, o)];
    lire(env, o, 0, d.len() as i32, d.as_mut_ptr());
    String::from_utf8_lossy(&d).into_owned()
}
unsafe fn octets(env: Env, d: &[u8]) -> Objet {
    let neuf: extern "system" fn(Env, i32) -> Objet = transmute((**env)[176]); // NewByteArray
    let ecrire: extern "system" fn(Env, Objet, i32, i32, *const u8) = transmute((**env)[208]); // SetByteArrayRegion
    let o = neuf(env, d.len() as i32);
    if !o.is_null() { ecrire(env, o, 0, d.len() as i32, d.as_ptr()); }
    o
}
unsafe fn reels(env: Env, d: &[f32]) -> Objet {
    let neuf: extern "system" fn(Env, i32) -> Objet = transmute((**env)[181]); // NewFloatArray
    let ecrire: extern "system" fn(Env, Objet, i32, i32, *const f32) = transmute((**env)[213]); // SetFloatArrayRegion
    let o = neuf(env, d.len() as i32);
    if !o.is_null() { ecrire(env, o, 0, d.len() as i32, d.as_ptr()); }
    o
}
/// Les pixels sans copie (48 Mo pour 12 Mpx). Le ramasse-miettes attend : seulement pour réduire et affiner, jamais pendant le réseau.
unsafe fn photo<T>(env: Env, px: Objet, l: i32, h: i32, f: impl FnOnce(Photo) -> Result<T, String>) -> Result<T, String> {
    let (l, h) = (l.max(0) as usize, h.max(0) as usize);
    if l * h == 0 || longueur(env, px) != l * h { return Err("photo vide ou mal décrite".into()); }
    let prend: extern "system" fn(Env, Objet, *mut u8) -> *mut c_void = transmute((**env)[222]); // GetPrimitiveArrayCritical
    let rend: extern "system" fn(Env, Objet, *mut c_void, i32) = transmute((**env)[223]); // ReleasePrimitiveArrayCritical
    let p = prend(env, px, std::ptr::null_mut());
    if p.is_null() { return Err("mémoire".into()); }
    let r = garde(|| f(Photo { px: std::slice::from_raw_parts(p as *const i32, l * h), l, h }));
    rend(env, px, p, 2); // JNI_ABORT : rien n'a été écrit
    r
}
fn garde<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|e| Err(e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "panne du moteur".into())))
}

/// 0 si le fichier ne s'ouvre pas ; erreur(0), sur le même fil, dit pourquoi.
#[no_mangle]
pub unsafe extern "system" fn Java_com_ze_fijery_Fijery_ouvre(env: Env, _c: Objet, chemin: Objet) -> i64 {
    match garde(|| Moteur::ouvre(&chaine(env, chemin), 0)) {
        Ok(m) => Box::into_raw(Box::new(Tenu { m, erreur: String::new() })) as i64,
        Err(e) => { ERREUR.with(|c| *c.borrow_mut() = e); 0 }
    }
}
#[no_mangle]
pub unsafe extern "system" fn Java_com_ze_fijery_Fijery_erreur(env: Env, _c: Objet, h: i64) -> Objet {
    let e = if h == 0 { ERREUR.with(|c| c.borrow().clone()) } else { (*(h as *const Tenu)).erreur.clone() };
    octets(env, e.as_bytes())
}
#[no_mangle]
pub unsafe extern "system" fn Java_com_ze_fijery_Fijery_ferme(_env: Env, _c: Objet, h: i64) {
    if h != 0 { drop(Box::from_raw(h as *mut Tenu)); }
    // Sans cela, Android laisse à l'appli la mémoire libérée. M_PURGE = -101, bionic.
    #[cfg(target_os = "android")]
    { extern "C" { fn mallopt(quoi: i32, valeur: i32) -> i32; } mallopt(-101, 0); }
}
#[no_mangle]
pub unsafe extern "system" fn Java_com_ze_fijery_Fijery_noms(env: Env, _c: Objet, h: i64) -> Objet { octets(env, (*(h as *const Tenu)).m.noms().join("\n").as_bytes()) }

/// Un octet par pixel, 255 = sujet ; null : voir erreur().
#[no_mangle]
pub unsafe extern "system" fn Java_com_ze_fijery_Fijery_fond(env: Env, _c: Objet, t: i64, tache: Objet, px: Objet, l: i32, h: i32) -> Objet {
    let t = &mut *(t as *mut Tenu);
    let tache = chaine(env, tache);
    let m = &mut t.m;
    let r = garde(|| m.modele(&tache)).and_then(|nom| photo(env, px, l, h, |p| m.reduit(&nom, p))).and_then(|x| garde(|| m.masque(&tache, x))).and_then(|k| photo(env, px, l, h, |p| Ok(m.affine(&k, p))));
    match r { Ok(a) => octets(env, &a), Err(e) => { t.erreur = e; std::ptr::null_mut() } }
}
/// Six nombres par objet : x0 y0 x1 y1 classe note, le plus sûr d'abord ; null : voir erreur().
#[no_mangle]
pub unsafe extern "system" fn Java_com_ze_fijery_Fijery_objets(env: Env, _c: Objet, t: i64, px: Objet, l: i32, h: i32, seuil: f32) -> Objet {
    let t = &mut *(t as *mut Tenu);
    let m = &mut t.m;
    let r = garde(|| m.modele("objets")).and_then(|nom| photo(env, px, l, h, |p| m.reduit(&nom, p))).and_then(|x| garde(|| m.trouve(x, l as usize, h as usize, seuil)));
    match r { Ok(v) => reels(env, &v.iter().flat_map(|o| [o.x0, o.y0, o.x1, o.y1, o.classe as f32, o.note]).collect::<Vec<_>>()), Err(e) => { t.erreur = e; std::ptr::null_mut() } }
}

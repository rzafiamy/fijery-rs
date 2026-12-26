package com.ze.fijery;

import android.content.Context;
import android.graphics.Bitmap;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.SystemClock;
import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

/** Le regard des applis, sans Internet : retirer le fond d'une photo, y trouver des objets. Le modèle va dans files/fijery/ du
 *  dossier externe de l'appli, avec un fichier vide « complet » posé après lui. Les appels durent jusqu'à deux secondes : jamais sur le fil de l'écran. Mémoire rendue après deux minutes de repos. */
public final class Fijery {
    /** Tout sujet, 1 à 2 s ; une personne, bords fins, 1 à 2 s ; une personne, 0,1 à 0,2 s, bords moins sûrs. */
    public static final String FOND = "fond", PORTRAIT = "portrait", APERCU = "apercu";
    public static final class Objet {
        /** En pixels de la photo. */ public final float gauche, haut, droite, bas; public final int classe; /** De 0 à 1. */ public final float note;
        Objet(float[] v, int i) { gauche = v[i]; haut = v[i + 1]; droite = v[i + 2]; bas = v[i + 3]; classe = (int) v[i + 4]; note = v[i + 5]; }
        public String nom(boolean francais) { return Fijery.nom(classe, francais); }
    }

    static { System.loadLibrary("fijery"); }
    private static native long ouvre(byte[] fichier);
    private static native byte[] erreur(long h);
    private static native void ferme(long h);
    private static native byte[] noms(long h);
    private static native byte[] fond(long h, byte[] tache, int[] px, int largeur, int hauteur);
    private static native float[] objets(long h, int[] px, int largeur, int hauteur, float seuil);

    private static final long REPOS = 120_000;
    private static final Object VERROU = new Object();
    private static long moteur, dernier;
    private static String ouvert;
    private static Handler fil;
    private static volatile String[] noms = {};
    private Fijery() { }

    public static File modele(Context c) { return new File(c.getExternalFilesDir(null), "fijery/fijery.gguf"); }
    /** « complet » est posé en dernier : un envoi coupé ne sert pas. */
    public static boolean pose(Context c) { return new File(modele(c).getParentFile(), "complet").exists(); }
    private static File assure(Context c) throws IOException { if (!pose(c)) throw new IOException("modèle absent"); return modele(c); }

    /** La photo, fond transparent, à sa taille. */
    public static Bitmap detoure(Context c, Bitmap photo, String tache) throws IOException {
        int l = photo.getWidth(), h = photo.getHeight(); int[] px = pixels(photo);
        byte[] m = masque(assure(c), px, l, h, tache);
        for (int i = 0; i < px.length; i++) px[i] = px[i] & 0xFFFFFF | (m[i] & 255) << 24;
        return Bitmap.createBitmap(px, l, h, Bitmap.Config.ARGB_8888);
    }
    /** Les objets reconnus, le plus sûr d'abord. seuil : 0,4 convient. */
    public static List<Objet> objets(Context c, Bitmap photo, float seuil) throws IOException { return objets(assure(c), pixels(photo), photo.getWidth(), photo.getHeight(), seuil); }
    private static int[] pixels(Bitmap b) { int l = b.getWidth(), h = b.getHeight(); int[] px = new int[l * h]; b.getPixels(px, 0, l, 0, 0, l, h); return px; }

    /** Un octet par pixel (0xAARRGGBB), 255 = sujet. */
    public static byte[] masque(File modele, int[] px, int largeur, int hauteur, String tache) throws IOException {
        synchronized (VERROU) {
            ouvre(modele);
            try { byte[] r = fond(moteur, octets(tache), px, largeur, hauteur); if (r == null) throw panne(moteur); return r; } finally { veille(); }
        }
    }
    public static List<Objet> objets(File modele, int[] px, int largeur, int hauteur, float seuil) throws IOException {
        synchronized (VERROU) {
            ouvre(modele);
            try {
                float[] v = objets(moteur, px, largeur, hauteur, seuil); if (v == null) throw panne(moteur);
                List<Objet> r = new ArrayList<>(); for (int i = 0; i + 5 < v.length; i += 6) r.add(new Objet(v, i)); return r;
            } finally { veille(); }
        }
    }
    /** Rend la mémoire tout de suite, par exemple quand l'écran se ferme. */
    public static void repose() { synchronized (VERROU) { if (moteur != 0) ferme(moteur); moteur = 0; ouvert = null; } }

    private static void ouvre(File f) throws IOException {
        if (moteur != 0 && f.getPath().equals(ouvert)) return;
        repose(); moteur = ouvre(octets(f.getPath())); if (moteur == 0) throw panne(0);
        ouvert = f.getPath(); noms = new String(noms(moteur), StandardCharsets.UTF_8).split("\n");
    }
    private static IOException panne(long h) { return new IOException(new String(erreur(h), StandardCharsets.UTF_8)); }
    private static byte[] octets(String s) { return s.getBytes(StandardCharsets.UTF_8); }
    private static void veille() {
        dernier = SystemClock.elapsedRealtime();
        if (fil == null) { HandlerThread t = new HandlerThread("fijery-repos"); t.start(); fil = new Handler(t.getLooper()); }
        fil.removeCallbacksAndMessages(null); fil.postDelayed(Fijery::finRepos, REPOS);
    }
    private static void finRepos() { synchronized (VERROU) { if (SystemClock.elapsedRealtime() - dernier >= REPOS) repose(); } }

    /** Les noms anglais viennent du modèle ; les français d'ici, dans le même ordre (COCO, 90 places, « - » : place vide). */
    static String nom(int i, boolean francais) { String[] n = francais ? FR : noms; return i >= 0 && i < n.length ? n[i] : "?"; }
    private static final String[] FR = ("personne,vélo,voiture,moto,avion,bus,train,camion,bateau,feu tricolore,bouche d'incendie,-,panneau stop,parcmètre,banc,oiseau,chat,chien,cheval,mouton,vache,"
        + "éléphant,ours,zèbre,girafe,-,sac à dos,parapluie,-,-,sac à main,cravate,valise,frisbee,skis,snowboard,ballon,cerf-volant,batte de baseball,gant de baseball,skateboard,planche de surf,"
        + "raquette de tennis,bouteille,-,verre à vin,tasse,fourchette,couteau,cuillère,bol,banane,pomme,sandwich,orange,brocoli,carotte,hot-dog,pizza,donut,gâteau,chaise,canapé,plante en pot,lit,-,"
        + "table,-,-,toilettes,-,télévision,ordinateur portable,souris,télécommande,clavier,téléphone,micro-ondes,four,grille-pain,évier,réfrigérateur,-,livre,horloge,vase,ciseaux,ours en peluche,"
        + "sèche-cheveux,brosse à dents").split(",");
}

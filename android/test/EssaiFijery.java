import com.ze.fijery.Fijery;
import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.util.List;

/** Le vrai pont, sur le téléphone, sans appli : app_process. Arguments : gguf, photo.ppm (un chien au milieu). */
public class EssaiFijery {
    static void verifie(boolean b, String quoi) { if (!b) { System.out.println("RATÉ : " + quoi); System.exit(1); } System.out.println("  ✔ " + quoi); }
    public static void main(String[] a) throws Exception {
        byte[] d = Files.readAllBytes(new File(a[1]).toPath()); String[] t = new String(d, 0, 40, "ISO-8859-1").split("\\s+"); int l = Integer.parseInt(t[1]), h = Integer.parseInt(t[2]), o = d.length - 3 * l * h;
        int[] px = new int[l * h]; for (int i = 0; i < px.length; i++, o += 3) px[i] = 0xFF << 24 | (d[o] & 255) << 16 | (d[o + 1] & 255) << 8 | d[o + 2] & 255;
        File g = new File(a[0]);
        for (String tache : new String[]{Fijery.FOND, Fijery.PORTRAIT, Fijery.APERCU}) {
            long q = System.nanoTime(); byte[] m = Fijery.masque(g, px, l, h, tache); long ms = (System.nanoTime() - q) / 1_000_000;
            verifie(m.length == px.length, tache + " : un octet par pixel, " + ms + " ms");
            if (tache.equals(Fijery.FOND)) verifie((m[h / 2 * l + l / 2] & 255) > 200 && (m[l - 5] & 255) < 30, "le chien reste, le fond part");
        }
        long q = System.nanoTime(); List<Fijery.Objet> r = Fijery.objets(g, px, l, h, .4f); long ms = (System.nanoTime() - q) / 1_000_000;
        verifie(!r.isEmpty() && r.get(0).nom(true).equals("chien") && r.get(0).nom(false).equals("dog"), "chien trouvé, " + ms + " ms");
        try { Fijery.masque(g, px, l, h + 1, Fijery.FOND); verifie(false, "taille fausse refusée"); } catch (IOException e) { verifie(true, "taille fausse refusée : " + e.getMessage()); }
        try { Fijery.masque(g, px, l, h, "rien"); verifie(false, "tâche inconnue refusée"); } catch (IOException e) { verifie(true, "tâche inconnue refusée : " + e.getMessage()); }
        try { Fijery.masque(new File(a[1]), px, l, h, Fijery.FOND); verifie(false, "mauvais fichier refusé"); } catch (IOException e) { verifie(true, "mauvais fichier refusé : " + e.getMessage()); }
        for (int i = 0; i < 20; i++) { Fijery.objets(g, px, l, h, .4f); Fijery.repose(); }
        verifie(!Fijery.objets(g, px, l, h, .4f).isEmpty(), "vingt ouvertures et fermetures");
        System.out.println("ESSAI OK"); System.exit(0);
    }
}

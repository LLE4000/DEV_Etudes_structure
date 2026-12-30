# -*- coding: utf-8 -*-
"""Tests de l'export PDF v3.0 (mise en page ndc_pdf).

Quatre garanties, chacune rougit si on la retire :
  1. IDENTITÉ : la note de démonstration reconstruite est identique au
     rendu de référence livré (ndc_pdf/reference/NOTE_DE_CALCUL.pdf) —
     texte strictement égal, pixels quasi identiques (tolérance de
     rastérisation < 0,5 %).
  2. MOTEUR : la note du site sur 2 poutres × 2 sections produit
     1 garde portrait + 4 planches paysage, sans débordement, et la
     planche du cas de référence porte les six valeurs verrouillées
     (hu,min 67,2 · hmin 73,2 · 1 961 · 1 373 · τ 3,83 · τadm 2,26).
  3. MULTI-LITS : la coupe reçoit tous les lits avec leurs positions
     réelles, et un libellé par lit.
  4. DALLE : la note de la dalle se génère par le même kit.

(29/12/2026, migration, étape 5 — la suite SUIT.) Les garanties 2 à 4 passaient par l'ancien générateur
(modules/export_pdf.py et modules/export_pdf_dalle.py, sur les clés « b1_sec1_… » de l'ancien écran) : il est retiré,
les notes lisent le moteur du site. Les MÊMES cas sont saisis comme à l'écran du site (api_web/poutre.modifier,
api_web/dalle.modifier) et la note est celle du site (api_web/note_poutre, api_web/note_dalle). Les contrôles gardent
leurs noms. Trois attentes suivent la note du site, qui dessine les lits à leur position RÉELLE et les nomme
« L1 : 3Ø20 » (tests/test_note_poutre.py tient ces choix) : les libellés des lits (« Lit 1 : 3 Ø20 » avant), leurs
positions sur la coupe (48 et 76 mm, les axes réels ; 60 et 90 mm avant, les axes de calcul) et la latérale (301 mm,
celle du moteur du site ; 300 mm avant). Un contrôle perd son objet et part : « export_pdf_dalle importe toujours ses
primitives ».

Lancement : python tests/test_export_pdf_ndc.py (depuis la racine).
"""
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom
          + (f"   [{info}]" if info and not cond else ""))


SCRATCH = os.environ.get("TMPDIR", "/tmp")


def _tmp(nom):
    return os.path.join(SCRATCH, nom)


# ================================================================
print("=== 1. Identité au rendu de référence ===")
from ndc_pdf.styles import Encre  # noqa: E402
from outils_notes import etalon_kit as ETALON  # noqa: E402

demo = _tmp("ndc_demo_test.pdf")
d = Encre().build(demo, ETALON.SECTIONS, ETALON.DOC)
d.save()
chk("démonstration : aucun débordement", not d.warnings, str(d.warnings))

ref = os.path.join(RACINE, "ndc_pdf", "reference", "NOTE_DE_CALCUL.pdf")
da, db = pymupdf.open(ref), pymupdf.open(demo)
chk("même nombre de pages que la référence", da.page_count == db.page_count,
    f"{da.page_count} / {db.page_count}")
texte_egal = all(da[i].get_text() == db[i].get_text()
                 for i in range(min(da.page_count, db.page_count)))
chk("texte strictement identique à la référence", texte_egal)
pire = 0.0
for i in range(min(da.page_count, db.page_count)):
    pa = da[i].get_pixmap(dpi=100)
    pb = db[i].get_pixmap(dpi=100)
    if (pa.width, pa.height) != (pb.width, pb.height):
        pire = 100.0
        break
    ba, bb = pa.samples, pb.samples
    diff = sum(1 for x, y in zip(ba, bb) if x != y)
    pire = max(pire, 100.0 * diff / len(ba))
chk("pixels identiques (tolérance rastérisation 0,5 %)", pire < 0.5,
    f"pire page : {pire:.3f} %")

# ================================================================
print("\n=== 2. Génération depuis le moteur (2 poutres × 2 sections) ===")
from api_web import note_poutre as NP  # noqa: E402
from api_web import poutre as P  # noqa: E402


def saisir(module, etat, gestes):
    """Joue des saisies de l'écran ; une saisie refusée arrête la suite (le cas doit être celui qu'on décrit)."""
    for chemin, valeur in gestes:
        refus = module.modifier(etat, chemin, valeur)
        assert refus is None, (chemin, valeur, refus)


A, B = ["sections", 0], ["sections", 1]
# poutre 1 : 20 × 40 cm, C30/37, B500, enrobage 3 cm (la poutre neuve du site) ; jeu entre lits 1 cm, comme le cas d'avant
etat = P.nouvel_etat()
saisir(P, etat, [
    (["nom"], "Poutre 1"), (["jeu_entre_lits"], 1.0), (A + ["nom"], "Section A"),
    # cas de référence des tests de non-régression : 2Ø16 / 2Ø16, étrier Ø10 au pas de 30 cm (la section neuve)
    (A + ["M_inf"], 200), (A + ["M_sup"], 140), (A + ["V"], 230),
    (["sections", "+"], 1), (B + ["nom"], "Section B"),
    (B + ["M_inf"], 120), (B + ["M_sup"], 60), (B + ["V"], 150),
    (B + ["inf", 0, "n"], 3), (B + ["sup", 0, "d"], 12), (B + ["etriers", 0, "d"], 8), (B + ["pas"], 15)])
P.gerer_elements(etat, "ajouter")            # (elle reprend les options de la poutre ouverte : le jeu entre lits de 1 cm)
saisir(P, etat, [
    (["nom"], "Poutre 2"), (["b"], 30), (["h"], 60), (["beton"], "C25/30"), (A + ["nom"], "Section A"),
    # DEUX lits inférieurs -> extension multi-lits de la coupe
    (A + ["M_inf"], 320), (A + ["M_sup"], 110), (A + ["V"], 380),
    (A + ["inf", 0, "n"], 3), (A + ["inf", 0, "d"], 20), (A + ["inf", "+"], 1), (A + ["inf", 1, "n"], 2), (A + ["inf", 1, "d"], 16),
    # trois groupes positionnés : étrier périmétrique + étrier partiel
    # (barres 1→2) + épingle (barre 3) — et h=60 déclenche la peau
    (A + ["etriers", 0, "d"], 8), (A + ["etriers", "+"], "etrier"), (A + ["etriers", 1, "d"], 8), (A + ["etriers", 1, "plage"], "1-2"),
    (A + ["etriers", "+"], "epingle"), (A + ["etriers", 2, "d"], 8), (A + ["etriers", 2, "plage"], "3"), (A + ["pas"], 20),
    (["sections", "+"], 1), (B + ["nom"], "Section B"),
    (B + ["M_inf"], 80), (B + ["M_sup"], 40), (B + ["V"], 90),
    (B + ["inf", 0, "n"], 3), (B + ["inf", 0, "d"], 16), (B + ["sup", 0, "n"], 2), (B + ["sup", 0, "d"], 16),
    (B + ["etriers", 0, "d"], 8), (B + ["pas"], 15)])

sortie = _tmp("ndc_moteur_test.pdf")
d_site = NP.document(etat, {"nom_projet": "", "partie": "", "date": "25/08/2026", "indice": "0"}, sortie)
d_site.save()
p = sortie
chk("génération sans exception", os.path.exists(p))
chk("aucun débordement signalé", not d_site.warnings, str(d_site.warnings))
doc = pymupdf.open(p)
chk("5 pages (garde + 4 planches)", doc.page_count == 5, str(doc.page_count))
chk("page 1 en portrait", doc[0].rect.height > doc[0].rect.width)
chk("planches en paysage", all(doc[i].rect.width > doc[i].rect.height
                               for i in range(1, doc.page_count)))
t1 = doc[0].get_text()
chk("sommaire : 4 entrées et numéros de page",
    all(s in t1 for s in ("Poutre 1 — Section A", "Poutre 1 — Section B",
                          "Poutre 2 — Section A", "Poutre 2 — Section B",
                          "page 2", "page 5")))
# les libellés de la garde sont composés avec interlettrage -> extraits
# « P R O J E T » ; vides = aucune ligne de valeur entre les deux libellés
chk("PROJET / PARTIE vides restent vides",
    "P R O J E T\nP A R T I E\n" in t1 and "D A T E\n25/08/2026" in t1, repr(t1[:120]))
t2 = doc[1].get_text()
# (lot DH, étape 5, S3 point 10 — décision du bureau du 23/12/2026, le test SUIT : les milliers à l'espace fine, « 1961 » → « 1 961 »)
for att in ("67,2", "73,2", "1\u202f961", "1\u202f373", "3,83", "2,26"):
    chk(f"valeur de référence {att} sur la planche A", att in t2)
chk("radical présent dans la formule (texte √ extrait)", "√" in t2 or "67,2" in t2)
chk("« d₁ » remplace « CDG armatures » dans la note", "CDG" not in t2)
chk("cote d₁ sur la coupe", "d₁ =" in t2)
t4 = doc[3].get_text()
chk("multi-lits : les deux lits sont annotés",
    "L1 : 3Ø20" in t4 and "L2 : 2Ø16" in t4, t4[:200])
chk("multi-lits : c.d.g. de 2 lits affiché", "c.d.g. de 2 lits" in t4)
chk("armatures de peau annotées sur la coupe", "Armature de peau : 2×1 Ø10" in t4)
chk("légende : groupes identiques regroupés (« 2× »)",
    "2× Étrier : Ø8 — 20 cm" in t4 and "Épingle : Ø8" in t4)
chk("récap étriers : les trois groupes dans « On prend »",
    "Étrier Ø8 + Étrier Ø8 + Épingle Ø8" in t4)
# Les LITS multi-positions sont en couleur PAR DIAMÈTRE : le violet Ø16 et
# le rouge Ø20 de PALETTE_DIA doivent exister en pixels sur la coupe —
# rougit si bars_face (section.py) redevient monochrome (st.bar).
from ndc_pdf.section import PALETTE_DIA  # noqa: E402
pix4 = doc[3].get_pixmap(dpi=100)


def _couleur_presente(coul, tol=12):
    cible = tuple(int(round(v * 255)) for v in (coul.red, coul.green, coul.blue))
    for yy in range(0, pix4.height, 2):
        for xx in range(0, pix4.width, 2):
            px = pix4.pixel(xx, yy)
            if all(abs(px[k] - cible[k]) <= tol for k in range(3)):
                return True
    return False


chk("coupe : lits en couleur par diamètre (violet Ø16 et rouge Ø20)",
    _couleur_presente(PALETTE_DIA[16]) and _couleur_presente(PALETTE_DIA[20]))
t5 = doc[4].get_text()
chk("section vérifiée : pastille VÉRIFIÉ", "VÉRIFIÉ" in t5 and "NON VÉRIFIÉ" not in t5)

# ================================================================
print("\n=== 3. La construction refuse de recalculer ===")
from ndc_pdf import data as ndc_data  # noqa: E402

chk("fn : virgule décimale française", ndc_data.fn(3.833, 2) == "3,83")
chk("fnt : pas affiché TRONQUÉ vers le bas (28,95 -> 28,9)",
    ndc_data.fnt(28.95) == "28,9" and ndc_data.fnt(7.7397) == "7,7"
    and ndc_data.fnt(25.5) == "25,5")
chk("unités insécables dans les conclusions",
    ndc_data._unites_insecables("40 cm et 402 mm²") == "40 cm et 402 mm²")
chk("sci : paliers identiques à sci_tokens",
    ndc_data.sci(200e6) == r"200 \cdot 10^{6}"
    and ndc_data.sci(230e3) == r"230 \cdot 10^{3}"
    and ndc_data.sci(0) == "0" and ndc_data.sci(120) == "120")
res = NP.resultats(etat)
chk("un payload par section, dans l'ordre des planches",
    len(res) == 4 and res[0]["poutre"] == "Poutre 1" and res[3]["section"] == "Section B")
secs = ndc_data.construire_sections(res)
c4 = secs[2]["coupe"]
chk("coupe : positions d'axe réelles transmises (mm)",
    len(c4["lits_inf"]) == 2 and abs(c4["lits_inf"][0]["e"] - 48.0) < 1e-6
    and abs(c4["lits_inf"][1]["e"] - 76.0) < 1e-6, str(c4["lits_inf"]))
chk("coupe : un libellé par lit", len(c4["labs_inf"]) == 2)
chk("coupe : trois groupes d'étriers avec positions",
    len(c4["cadres"]) == 3 and c4["cadres"][1]["de"] == 1 and c4["cadres"][1]["a"] == 2
    and c4["cadres"][2]["brins"] == 1, str(c4["cadres"]))
chk("coupe : peau aux positions du moteur (mm)",
    "peau" in c4 and [round(y, 1) for y in c4["peau"]["ys"]] == [301.0]
    == [round(y * 10.0, 1) for y in res[2]["site"]["geometrie"]["laterales"]["ys"]], str(c4.get("peau")))
etats = [v["etat"] for s in secs for verif in s["verifs"] for v in verif["verdicts"]]
chk("verdicts : uniquement ok/att/ko", set(etats) <= {"ok", "att", "ko"}, str(set(etats)))

# ================================================================
print("\n=== 4. L'export Dalle est intact ===")
from api_web import dalle as PD  # noqa: E402
from api_web import note_dalle as ND  # noqa: E402

# (le cas d'avant : 100 × 20 cm, C30/37, enrobage 3 cm, M_inf = 25 kN·m, V = 40 kN — la dalle neuve du site, sollicitée)
e_dalle = PD.nouvel_etat()
saisir(PD, e_dalle, [(["nom"], "Dalle 1"), (A + ["nom"], "Section A"), (A + ["My_inf"], 25), (A + ["V"], 40)])
try:
    pd_ = ND.pdf(e_dalle, {"date": "25/08/2026", "indice": "0"})
    okd = pd_[:5] == b"%PDF-" and pymupdf.open(stream=pd_, filetype="pdf").page_count >= 2
except Exception as e:  # noqa: BLE001
    okd = False
    print("   exception dalle :", e)
chk("le PDF Dalle se génère toujours", okd)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)

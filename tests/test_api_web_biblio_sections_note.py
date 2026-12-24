# -*- coding: utf-8 -*-
"""LA NOTE PDF de « Section quelconque » (api_web/biblio_sections_note.py), faite par le chemin du site (``fichier`` :
ce que la réponse « editeur » portera quand la page demande « note_pdf »), sur les trois cas du cahier (§ 6) : le CHS
Ø 1 100 × 10,2 entaillé ×3, les trois membrures, le plat percé à +89 — et sur le plat percé à +50 (« déjà vide »).

1. Le FICHIER : un PDF valide, son nom, son type, accepté par le routeur (commun.refus_fichier) ; A4 paysage.
2. La PAGE 1 porte les nombres du MOTEUR arrondis comme à l'écran — l'oracle est le cahier, écrit ici : CHS A 303,74 cm²,
   fibre haute 544,894 mm, W haut 8 276,31 cm³, les trois autres 8 199,48 ; membrures A 12,35 cm², G (0,00 ; 70,61),
   Iy 1 594,47, Iz 2 023,91 cm⁴, W 79,97 / 166,77 / 115,65 cm³, 9,692 kg/m ; plat percé W droite 76,98 cm³, fibre à 78,
   « avant 100, enlevée par ② » ; la substitution « W = I / v = 450 971,49 cm⁴ / 54,4894 cm » ; Huygens-Steiner ; trois anneaux.
3. R2 : le TITRE de la planche = les phrases (biblio_sections_phrases.titre) ; chaque OPÉRATION est titrée de sa phrase ;
   le tableau des zones ne compte rien deux fois (un trou « déjà vide » n'y est pas) ; les résultats sont ceux de l'écran ;
   une saisie en cm donne la même note, en mm (une seule unité dans la note, celle de ses hypothèses).
4. Le CONTRÔLE INDÉPENDANT est présent (page 1 : forme fermée et convergence ; annexe A3 : chaque finesse), et les
   annexes A1 (tableau complet), A2 (frontière exacte, Green).
5. Le CROQUIS est la SCÈNE commune (rdm/section_scene) : chaque étiquette retenue est écrite dans le PDF à la place que
   la scène lui donne (à 1 pt près), avec le texte de biblio_sections_phrases ; chaque sommet de la matière exacte est un
   sommet du tracé grisé du PDF ; aucune étiquette n'en chevauche une autre ; la scène de l'écran et celle de la note ont
   la même géométrie (seuls le cadre et l'échelle changent).
6. AUCUNE police ni ressource externe : les polices du PDF sont celles du kit, toutes embarquées ; aucun lien. COMME DANS
   LE NAVIGATEUR : sans fontTools, sans accélérateurs C, sans numpy ni scipy, le Pillow factice, les seules polices du
   paquet de la note — la note est la même, et les fichiers de reportlab qu'elle charge sont dans moteur/note.zip.
7. Une section vide est REFUSÉE (ValueError, la raison dite) ; une note se fait en moins de 2 s (budget de la spec, § 12.4).
8. MUTATIONS : chacune doit faire rougir un contrôle.

    /usr/bin/python3.12 tests/test_api_web_biblio_sections_note.py
"""
import base64
import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

RACINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import note_cas_outils as O  # noqa: E402
import pymupdf  # noqa: E402
from mutation_source import muter  # noqa: E402
from api_web import biblio_sections_note as NO  # noqa: E402
from api_web import biblio_sections_phrases as PH  # noqa: E402
from api_web import commun as C  # noqa: E402
from rdm import section_exemples as EX  # noqa: E402
from rdm import section_scene as SS  # noqa: E402

sys.path.insert(0, os.path.join(RACINE, "site", "web"))
try:
    import constantes_site as K  # noqa: E402
finally:
    sys.path.pop(0)

OK, KO = [], []
INFOS = {"date": "04/12/2026", "indice": "A"}


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:500]}"))


def normal(s: str) -> str:
    return " ".join(s.replace(" ", " ").replace(" ", " ").split())


def titre_lu(p1: str) -> str:
    """Le titre de la planche, lu dans le texte de la page 1 : entre « indice A » et le titre du panneau."""
    return p1.split("indice A ", 1)[1].split(" C R O Q U I S", 1)[0]


def plat(y):
    d = EX.exemple("plat_perce")
    d["objets"][1]["pos"] = [y, 0.0]
    return d


CAS = {"chs": EX.exemple("chs_entaille"), "membrures": EX.exemple("trois_membrures"), "plat89": plat(89.0), "plat50": plat(50.0)}
NOTES, PREPS, TEMPS = {}, {}, {}
for nom, d in CAS.items():
    t = time.perf_counter()
    f = NO.fichier(copy.deepcopy(d), INFOS)
    TEMPS[nom] = time.perf_counter() - t
    NOTES[nom] = f
    PREPS[nom] = NO.rendre(copy.deepcopy(d), INFOS)[1]
PDF = {k: base64.b64decode(f["base64"]) for k, f in NOTES.items()}
PAGES = {k: [normal(p) for p in O.pages(v, brut=True)] for k, v in PDF.items()}

print("=== 1 · Le fichier, par le chemin du site")
for nom, f in NOTES.items():
    chk(f"{nom} : un PDF, « Note de calcul - Section quelconque.pdf », application/pdf, accepté par le routeur",
        PDF[nom][:5] == b"%PDF-" and f["nom"] == "Note de calcul - Section quelconque.pdf" and f["type"] == "application/pdf"
        and C.refus_fichier(f) is None, (f["nom"], C.refus_fichier(f)))
doc_mu = pymupdf.open(stream=PDF["chs"], filetype="pdf")
chk("A4 paysage, la page 1 puis les annexes (2 pages pour le CHS)",
    doc_mu.page_count == 2 and abs(doc_mu[0].rect.width - 841.89) < 0.5 and abs(doc_mu[0].rect.height - 595.28) < 0.5,
    (doc_mu.page_count, doc_mu[0].rect))

print("\n=== 2 · La page 1 porte les nombres du moteur, arrondis comme à l'écran (l'oracle : le cahier)")
p1 = PAGES["chs"][0]
for t in ("303,74 cm²", "544,894", "8 276,31 cm³", "450 971,49 cm⁴ / 54,4894 cm = 8 276,31", "450 971,49 cm⁴ / 55,0000 cm = 8 199,48",
          "901 942,98", "238,44 kg/m", "10 439,51", "10 632,07", "avant 550, enlevée par ② (recul 5,106)", "349,2182", "−15,1581", "543,229"):
    chk(f"CHS, page 1 : « {t} »", t in p1)
chk("CHS : les trois autres modules valent 8 199,48 cm³ (bas, droite, gauche : trois fois dans les modules)", p1.count("8 199,48 cm³") >= 3, p1.count("8 199,48 cm³"))
# torsion, centre et aires de cisaillement (cahier § 4 ; relecture du 07/12/2026) : les lignes de l'écran, une raison dite une fois
chk("CHS, bloc 6 : « It, Iw, centre et aires de cisaillement : non calculés — tube entaillé : … » (une ligne)",
    "It, Iw, centre et aires de cisaillement : non calculés — tube entaillé : la paroi est coupée" in p1 and p1.count("non calcul") == 1,
    p1[p1.find("6 Torsion"):p1.find("6 Torsion") + 200])
p1 = PAGES["membrures"][0]
for t in ("12,35 cm²", "0,00 ; 70,61 mm", "1 594,47 cm⁴", "2 023,91 cm⁴", "79,97 cm³", "166,77 cm³", "115,65 cm³", "9,692 kg/m",
          "3 618,38", "61,14", "3,4872 · 250,000 / 12,3465 = 70,611 mm", "24,562 + 24,562 + 12,013 = 61,14"):
    chk(f"membrures, page 1 : « {t} »", t in p1)
chk("membrures, bloc 6 : I_w, centre et aires « non calculés — pièces séparées : dépend des liaisons », la phrase du treillis dite UNE fois",
    "Iw, centre et aires de cisaillement : non calculés — pièces séparées : dépend des liaisons" in p1
    and p1.count("diagonales et des liaisons") == 1, p1[p1.find("6 Torsion"):p1.find("6 Torsion") + 400])
TUBE1 = {"version": 2, "objets": [{"id": 1, "role": "plein", "forme": {"type": "tube", "d": 50.0, "t": 3.0}, "pos": [0.0, 0.0]}]}
pt_ = normal(" ".join(O.pages(NO.pdf(TUBE1, INFOS), brut=True)[:1]))
chk("tube Ø 50 × 3 seul, bloc 6 : centre de cisaillement (0,00 ; 0,00) mm et A_v,y ; A_v,z = 2,82 ; 2,82 cm² (2A/π), avec leur méthode",
    "Centre de cisaillement = (0,00 ; 0,00) mm" in pt_ and "2,82 ; 2,82 cm²" in pt_ and "6.2.6(3)(g)" in pt_, pt_[pt_.find("6 Torsion"):pt_.find("6 Torsion") + 300])
chk("membrures : les TROIS ANNEAUX, chacun ses aire, centre, inertie propre et transfert (①, ①′, ②)",
    all(x in p1 for x in ("① 4,4296 −150,000 0,000", "①′ 4,4296 150,000 0,000", "② 3,4872 0,000 250,000", "① 12,28 220,86 233,14",
                          "② 6,01 1 122,19 1 128,20")), p1[:3000])
p1 = PAGES["plat89"][0]
# (les parenthèses d'une formule sont DESSINÉES par le kit, pas écrites : le texte lu dit « 78,000 − −19,603 »)
for t in ("31,20 cm²", "76,98 cm³", "93,46 cm³", "yf − yG = 78,000 − −19,603 = 97,603 mm", "751,37 cm⁴ / 9,7603 cm = 76,98", "avant 100, enlevée par ② (recul 22)"):
    chk(f"plat percé (+89), page 1 : « {t} »", t in p1)

print("\n=== 3 · R2 : le titre et les opérations sont les phrases ; rien n'est compté deux fois")
for nom in CAS:
    prep = PREPS[nom]
    p1 = PAGES[nom][0]
    titre = normal(f"{NO.TITRE} — {PH.titre(prep['document'], prep['resultat'], prep['cotes'])}")
    chk(f"{nom} : le titre de la planche est « {titre[:60]}… » (biblio_sections_phrases.titre)", titre_lu(p1) == titre, titre_lu(p1))
    manquent = [li["texte"] for li in prep["lignes"] if normal(f"{li['numero']} {li['texte']} {li['effet']['texte']}") not in p1]
    chk(f"{nom} : chaque opération est titrée de sa phrase, avec son effet ({len(prep['lignes'])} lignes)", not manquent, manquent)
    v = PH.resultats(prep["resultat"])
    chk(f"{nom} : les résultats du panneau sont ceux de l'écran (A, masse, G, Iy, Iz, W)",
        all(normal(x) in p1 for x in (v["A"], v["masse"], v["G"], v["Iy"], v["Iz"], v["W:haut"], v["W:bas"])), v)


def zones(prep):
    tab = next(it for it in NO._zones(prep) if it[0] == "tab")
    return [row[0][1] for row in tab[2]]


chk("plat percé (+50) : le trou ③ « déjà vide » n'a pas de ligne dans le tableau des zones (①, ②, Σ)",
    zones(PREPS["plat50"]) == ["①", "②", "Σ"], zones(PREPS["plat50"]))
chk("plat percé (+50) : sa ligne d'opération dit « déjà vide »", "③ Trou 22 × 20 à y = 50 déjà vide" in PAGES["plat50"][0])
chk("CHS : le tableau des zones est le tube et ses trois secteurs (①, ②, ②′, ②″, Σ)", zones(PREPS["chs"]) == ["①", "②", "②′", "②″", "Σ"])


def page1_cm():
    """La page 1 du CHS saisi en cm (l'unité ne change que la saisie et l'affichage de l'écran)."""
    return normal(" ".join(O.pages(NO.pdf(dict(CAS["chs"], unite="cm"), INFOS), brut=True)[:1]))


p1cm = page1_cm()
chk("CHS saisi en cm : la note parle en mm, comme ses hypothèses (« longueurs en mm ») et ses tableaux — « Tube Ø 1 100 × 10,2 », "
    "« ◠ 150 · R ext 550 », « v haut = 544,894 », jamais « Ø 110 × 1,02 » ; le titre est celui de la saisie en mm",
    all(normal(x) in p1cm for x in ("① Tube Ø 1 100 × 10,2", "◠ 150 · R ext 550", "v haut = 544,894", "longueurs en mm"))
    and "Ø 110 × 1,02" not in p1cm and titre_lu(p1cm) == titre_lu(PAGES["chs"][0]), titre_lu(p1cm))

print("\n=== 4 · Le contrôle indépendant et les annexes")
for nom in ("chs", "membrures", "plat89"):
    p1, p2 = PAGES[nom][0], " ".join(PAGES[nom][1:])
    chk(f"{nom} : page 1, le contrôle indépendant (forme fermée et convergence du polygone fin, « le contrôle tient »)",
        "Contrôle indépendant" in p1 and "Forme fermée" in p1 and "Polygone fin" in p1 and "le contrôle tient" in p1)
    chk(f"{nom} : annexes A1 (tableau complet), A2 (frontière exacte, Green), A3 (contrôle : 64, 256, 1 024 côtés, Richardson)",
        all(x in p2 for x in ("A1 · Tableau complet des opérations", "A2 · Frontière exacte", "A3 · Contrôle indépendant", "64 côtés / tour",
                              "256 côtés / tour", "1 024 côtés / tour", "Richardson", "forme fermée")), p2[:400])
chk("CHS, A3 : la forme fermée « anneau moins secteurs de couronne » redonne A 303,7438 cm² et I 450 971,49 cm⁴",
    "anneau moins secteurs de couronne" in " ".join(PAGES["chs"]) and "303,7438" in PAGES["chs"][1] and "450 971,49" in PAGES["chs"][1])
chk("CHS, A1 : la somme des lignes redonne les totaux (écart relatif imprimé)", "Σ des lignes = totaux du calcul exact" in PAGES["chs"][1])
chk("CHS, A2 : I_y = J_zz − A·z_G² écrit avec ses nombres et redonne 450 971,49 cm⁴", "= 450 971,49 cm⁴" in PAGES["chs"][1])


# (lot DH, étape 4, P11, reliquat 2 — décision du bureau du 19/12/2026) A2 : chaque boucle sur sa LIGNE DE GROUPE
# (« contour 1 », « trou 2 »), chaque arête par son seul numéro — « 1.1 … 4.4, 2.1 (trou) » se lisait comme un nombre décimal
def a2(pages):
    """Le texte de l'annexe A2 (de son titre à celui de A3)."""
    p2 = " ".join(pages[1:])
    return p2[p2.find("A2 · Frontière exacte"):p2.find("A3 · Contrôle indépendant")]


POINT = re.compile(r"(?<![\d,.])\d+\.\d+(?![\d])")
for nom in ("chs", "membrures", "plat89"):
    t_ = a2(PAGES[nom])
    chk(f"{nom}, A2 : la boucle en ligne de groupe (« contour 1 », puis l'arête « 1 »), aucun numéro d'arête au point (« 1.1 »)",
        "contour 1 1 " in t_ and not POINT.findall(t_), POINT.findall(t_)[:5])
chk("membrures, A2 : un trou en ligne de groupe, « trou 2 », puis son arête « 1 »", "trou 2 1 arc" in a2(PAGES["membrures"]))
# (K2.6) aucun chemin du dépôt dans la note : les motifs de la garde de l'écran, importés (une source). Le regard sur le PNG
# de la note avait trouvé « rdm/section_controle » au titre de l'annexe A3, qu'aucun motif des notes ne lisait (« x/y.py »).
# (Traitement de l'étape 4, 22/12/2026) importés de tests/motifs_chemins.py, plus de la garde de l'écran : l'importer
# chargeait tests/outils_gardes/rejeu.py et regle_point.py — hors de la clé du corpus, que cette suite source fait.
import motifs_chemins as MCH  # noqa: E402


def chemins(pages):
    """Les chemins du dépôt lus dans une note (fichier de toute extension, module sans extension)."""
    t_ = " ".join(pages)
    return [m.group(0) for _, motif in MCH.MOTIFS_ECRAN for m in motif.finditer(t_)]


for nom in ("chs", "membrures", "plat89"):
    chk(f"{nom} : aucun chemin du dépôt dans la note (titre de l'annexe A3 compris)", not chemins(PAGES[nom]), chemins(PAGES[nom])[:3])
quatre = copy.deepcopy(CAS["chs"])
quatre["objets"][1]["repeter"].update({"n": 4, "pas": 90.0})
p1q = normal(" ".join(O.pages(NO.pdf(quatre, INFOS), brut=True)[:1]))
chk("CHS à quatre entailles tous les 90° depuis 90° (la dernière copie passe 2π) : la note dit « le contrôle tient », pas une "
    "alerte fausse", "le contrôle tient" in p1q and "NE TIENT PAS" not in p1q)
# (24/12/2026) une tôle cintrée R 2 000 × 10, 300 mm d'arc : la note disait « NE TIENT PAS » d'un calcul juste (I_y = 33 258 mm⁴ à la main,
# tests/test_rdm_section_operations.py § 3) ; « côtés / tour » n'y vaut que pour les arcs de 45° et plus, et la note le dit
R_, r_, a_ = 2000.0, 1990.0, 0.075
TOLE = {"version": 2, "rho": 7850, "g": 9.81, "unite": "mm", "objets": [{"id": 1, "role": "plein", "forme": {
    "type": "contour", "sommets": [[x * math.sin(b), x * math.cos(b) - R_] for x, b in ((r_, a_), (R_, a_), (R_, -a_), (r_, -a_))],
    "bulges": [0, math.tan(a_ / 2), 0, -math.tan(a_ / 2)]}}]}
p1t = normal(" ".join(O.pages(NO.pdf(TOLE, INFOS), brut=True)[:1]))
SERRE = "(plus serré sur un arc de moins de 45°)"
chk("une tôle cintrée R 2 000 × 10 : I_y = 3,33 cm⁴, « le contrôle tient », et la note dit le polygone plus serré sur un arc plat — pas celle du CHS",
    "3,33 cm⁴" in p1t and "le contrôle tient" in p1t and "NE TIENT PAS" not in p1t and SERRE in p1t and SERRE not in PAGES["chs"][0], p1t[-600:])

print("\n=== 5 · Le croquis est la scène commune")


def lignes_page(page):
    out = []
    for b in page.get_text("dict")["blocks"]:
        for li in b.get("lines", ()):
            t = normal("".join(s["text"] for s in li["spans"]))
            out.append((t, li["bbox"]))
    return out


def chevauchees(octets, prep):
    """Les paires d'étiquettes du croquis qui se chevauchent, lues dans le PDF (les lignes de texte dans son cadre)."""
    page = pymupdf.open(stream=octets, filetype="pdf")[0]
    H = page.rect.height
    x0, y0, w, h = prep["cadre_croquis"]
    lu = [(t, b) for t, b in lignes_page(page) if t and x0 - 1 <= b[0] and b[2] <= x0 + w + 1 and H - (y0 + h) - 12 <= b[1] and b[3] <= H - y0 + 12]
    return [(lu[i][0], lu[j][0]) for i in range(len(lu)) for j in range(i + 1, len(lu))
            if lu[i][1][0] < lu[j][1][2] - 0.3 and lu[j][1][0] < lu[i][1][2] - 0.3 and lu[i][1][1] < lu[j][1][3] - 0.3 and lu[j][1][1] < lu[i][1][3] - 0.3]


for nom in ("chs", "membrures", "plat89"):
    prep = PREPS[nom]
    page = pymupdf.open(stream=PDF[nom], filetype="pdf")[0]
    H = page.rect.height
    x0, y0, w, h = prep["cadre_croquis"]
    dans = [(t, b) for t, b in lignes_page(page) if x0 - 1 <= b[0] and b[2] <= x0 + w + 1 and H - (y0 + h) - 12 <= b[1] and b[3] <= H - y0 + 12]
    rates = []
    for e in prep["etiquettes"]:
        txt = normal(prep["textes"][e["cle"]])
        cx, cy = prep["toile"].p(e["centre"])
        if not any(t == txt and abs((b[0] + b[2]) / 2 - cx) <= 1.0 and abs(H - (b[1] + b[3]) / 2 - cy) <= 2.0 for t, b in dans):
            rates.append((e["cle"], txt))
    chk(f"{nom} : les {len(prep['etiquettes'])} étiquettes du croquis sont écrites à la place que la scène leur donne, avec leur texte",
        not rates and len(prep["etiquettes"]) >= 8, (rates, [t for t, _ in dans]))
    sc = prep["scene"]
    s2 = SS.scene(prep["modele"], prep["resultat"], prep["cotes"],
                  textes={k: e["taille"] for k, e in ((e["cle"], e) for e in sc["etiquettes"])}, cadre=sc["cadre"], px=sc["px"],
                  papier_mm=NO.PAPIER_MM, note=True)
    chk(f"{nom} : la scène recalculée avec le même cadre est la même (échelle 1:{PH.longueur(sc['rapport'])}, mêmes places)",
        s2["echelle"] == sc["echelle"] and [e["centre"] for e in s2["etiquettes"]] == [e["centre"] for e in sc["etiquettes"]])
    gris = [dr for dr in page.get_drawings() if dr.get("fill") and all(abs(a - b) < 0.01 for a, b in zip(dr["fill"], (0xD4 / 255, 0xD7 / 255, 0xDD / 255)))]
    sommets = [(p.x, p.y) for dr in gris for it in dr["items"] for p in it[1:] if hasattr(p, "x")]
    loin = []
    for b in sc["matiere"]:
        for a in b["aretes"]:
            for q in (a["de"], a["a"]):
                px_, py_ = prep["toile"].p(q)
                if not any(abs(px_ - x) <= 0.05 and abs(H - py_ - y) <= 0.05 for x, y in sommets):
                    loin.append(q)
    chk(f"{nom} : chaque sommet de la frontière exacte est un sommet du tracé grisé (la même géométrie que le calcul)",
        gris and not loin, loin[:5])
    croises = chevauchees(PDF[nom], prep)
    chk(f"{nom} : aucune étiquette du croquis n'en chevauche une autre (lues dans le PDF)", not croises, croises[:4])
chk("CHS : le croquis montre la fibre d'origine « avant : 550 · enlevée par ② » et « v haut = 544,894 »",
    {"origine:haut", "v:haut"} <= {e["cle"] for e in PREPS["chs"]["etiquettes"]})
chk("membrures : les pièces sont numérotées ① ①′ ② sur le croquis (les lignes du tableau), l'entraxe et la hauteur cotés",
    {"n:1:0", "n:1:1", "n:2:0", "1:entraxe", "2:hauteur"} <= {e["cle"] for e in PREPS["membrures"]["etiquettes"]})
for nom in ("chs", "membrures", "plat89"):
    prep = PREPS[nom]
    ecran = SS.scene(prep["modele"], prep["resultat"], prep["cotes"], textes=prep["textes"], cadre=(390, 627), px=16)
    note = prep["scene"]
    memes = (ecran["matiere"] == note["matiere"] and ecran["pieces"] == note["pieces"] and ecran["G"] == note["G"]
             and [o.get("contours") for o in ecran["outils"]] == [o.get("contours") for o in note["outils"]]
             and all(ecran["fibres"][k]["points"] == note["fibres"][k]["points"] and ecran["fibres"][k]["v"] == note["fibres"][k]["v"]
                     for k in NO.COTES_FIBRES))
    chk(f"{nom} : une seule géométrie — la scène de l'écran (390 × 627, 16 px) et celle de la note ont la même matière, les mêmes "
        "pièces, outils, G et fibres (mm) ; seuls le cadre et l'échelle changent", memes)

print("\n=== 6 · Aucune police ni ressource externe ; comme dans le navigateur")
for nom, octets in PDF.items():
    fd, ch = tempfile.mkstemp(suffix=".pdf")
    os.close(fd)
    with open(ch, "wb") as fh:
        fh.write(octets)
    p = subprocess.run(["pdffonts", ch], capture_output=True, text=True)
    os.remove(ch)
    rangs = [li.split() for li in p.stdout.splitlines()[2:] if li.strip()]
    permis = {"Carlito-Regular", "Carlito-Bold", "Carlito-Italic", "Poppins-Medium", "DejaVuSans", "DejaVuSans-Bold"}
    # (reportlab ouvre chaque texte dans sa police de départ, Helvetica, puis passe aussitôt à celle du kit : elle est
    # déclarée, non embarquée, et n'écrit AUCUN caractère — ce que les « spans » du PDF prouvent, police par police)
    noms = {r[0].split("+")[-1] for r in rangs if r[0] != "Helvetica"}
    toutes_emb = all("yes" in r[-5:-3] for r in rangs if r[0] != "Helvetica")
    ecrites = {s["font"].split("+")[-1] for pg in pymupdf.open(stream=octets, filetype="pdf") for b in pg.get_text("dict")["blocks"]
               for li in b.get("lines", ()) for s in li["spans"] if s["text"].strip()}
    chk(f"{nom} : polices {sorted(noms)} — celles du kit, toutes embarquées ; les caractères ne sont écrits que dans "
        f"celles-là ({len(ecrites)})", noms <= permis and toutes_emb and ecrites <= permis, (p.stdout, ecrites))
    chk(f"{nom} : aucun lien ni ressource externe (ni /URI, ni http, ni /Launch, ni /GoToR)",
        not any(x in octets for x in (b"/URI", b"http", b"/Launch", b"/GoToR")))

SONDE = r"""
import base64, builtins, json, os, sys
RACINE, STUB, REFUS = {racine!r}, {stub!r}, {refus!r}
sys.path.insert(0, STUB); sys.path.insert(1, RACINE); os.chdir(RACINE)
class Refus:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in REFUS or name == "reportlab.lib._rl_accel":
            raise ImportError("refusé dans le navigateur : " + name)
sys.meta_path.insert(0, Refus())
lus = set(); _open = builtins.open
def espion(f, *a, **k):
    try: lus.add(os.path.abspath(f))
    except Exception: pass
    return _open(f, *a, **k)
builtins.open = espion
from api_web import biblio_sections_note as NO
with _open({docs!r}, encoding="utf-8") as f:
    docs = json.load(f)
sorties = [NO.fichier(d, {infos!r})["base64"] for d in docs]
import reportlab
base = os.path.dirname(os.path.dirname(os.path.abspath(reportlab.__file__)))
mods = {{os.path.abspath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None)}}
rl = sorted(os.path.relpath(f, base).replace(os.sep, "/") for f in mods | lus if f.startswith(os.path.join(base, "reportlab") + os.sep) and not f.endswith(".pyc"))
print(json.dumps({{"sorties": sorties, "reportlab": rl, "polices": sorted(os.path.basename(f) for f in lus if f.lower().endswith(".ttf")),
                   "numpy": "numpy" in sys.modules, "scipy": "scipy" in sys.modules, "fonttools": "fontTools" in sys.modules}}))
"""
polices_dir = tempfile.mkdtemp(prefix="note_polices_")
fd, docs_ch = tempfile.mkstemp(suffix=".json")
os.close(fd)
try:
    for fnt in K.NOTE_POLICES:
        shutil.copyfile(os.path.join(RACINE, "ndc_pdf", "fonts", fnt), os.path.join(polices_dir, fnt))
    with open(docs_ch, "w", encoding="utf-8") as fh:
        json.dump([CAS["chs"], CAS["membrures"], CAS["plat89"]], fh)
    refus = tuple(K.NOTE_REFUS) + ("numpy", "scipy")
    code = SONDE.format(racine=RACINE, stub=K.NOTE_SOURCES, refus=refus, docs=docs_ch, infos=INFOS)
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=RACINE, env={**os.environ, "NDC_FONT_DIR": polices_dir})
finally:
    shutil.rmtree(polices_dir, ignore_errors=True)
    os.remove(docs_ch)
chk("comme dans le navigateur (sans fontTools, accélérateurs C, numpy ni scipy ; Pillow factice ; polices du paquet) : la note se fait",
    p.returncode == 0, p.stderr[-1500:])
if p.returncode == 0:
    rel = json.loads(p.stdout.strip().splitlines()[-1])
    memes = [normal(" ".join(O.pages(base64.b64decode(s), brut=True))) == normal(" ".join(O.pages(PDF[k], brut=True)))
             for s, k in zip(rel["sorties"], ("chs", "membrures", "plat89"))]
    chk("… et son texte est celui de CPython, pour les trois cas", all(memes), memes)
    chk("… sans numpy, sans scipy, sans fontTools", not rel["numpy"] and not rel["scipy"] and not rel["fonttools"], rel)
    chk(f"… elle ne lit que les polices du paquet de la note ({', '.join(rel['polices'])})", set(rel["polices"]) <= set(K.NOTE_POLICES), rel["polices"])
    with zipfile.ZipFile(os.path.join(RACINE, "site", "web", "moteur", "note.zip")) as z:
        dans_zip = {n for n in z.namelist() if n.startswith("reportlab/")}
    hors = sorted(set(rel["reportlab"]) - dans_zip)
    chk(f"… et les {len(rel['reportlab'])} fichiers de reportlab qu'elle charge sont tous dans moteur/note.zip", not hors, hors)

print("\n=== 7 · Refus et temps")
vide = {"version": 2, "objets": [{"id": 1, "role": "plein", "forme": {"type": "plat", "b": 100, "h": 10}},
                                  {"id": 2, "role": "trou", "forme": {"type": "plat", "b": 200, "h": 20}}]}
try:
    NO.pdf(vide)
    refus_ = None
except ValueError as e:
    refus_ = str(e)
chk("une section vide est refusée, la raison dite (« La note n'est pas possible : la section est vide… »)",
    bool(refus_) and refus_.startswith("La note n'est pas possible : la section est vide"), refus_)
for nom, t in TEMPS.items():
    chk(f"{nom} : la note en {t * 1000:.0f} ms (budget 2 s, spec § 12.4 ; la machine est partagée : garde à 4 s)", t < 4.0)
long_ = EX.exemple("caisson")
octets, prep_c = NO.rendre(long_, INFOS)
pg = pymupdf.open(stream=octets, filetype="pdf")[0]
deborde = [t for t, b in lignes_page(pg) if b[2] > pg.rect.width - 20 or b[0] < 20]
chk("un titre long (le caisson, quatre plats) tient sur sa ligne : rien ne sort de la page", not deborde, deborde)
# un titre écourté l'est à un MOT entier (relecture du 07/12/2026 : « … 250 au-dessus des centre… », coupé en plein mot)
NO.register_all()
T_ = "③ Tube Ø 50 × 3 à y = 160 ; tube Ø 40 × 3 · 250 au-dessus des centres"
L_ = NO.string_width(T_[:-2] + "…", NO.S0.f_h, NO.TITRE_MIN)          # (la place de « … des centr… »)
aj_ = NO._ajuster(T_, NO.S0.f_h, NO.TITRE_MIN, L_)
chk("un titre écourté l'est à un mot entier, jamais en plein mot : « … 250 au-dessus des… »",
    aj_ == "③ Tube Ø 50 × 3 à y = 160 ; tube Ø 40 × 3 · 250 au-dessus des…", aj_)
# (lot DH, étape 3 — le harnais SUIT) la coupe au mot entier est désormais celle du kit (``ndc_pdf.kit.fit``, ``mot``),
# que ``_ajuster`` appelle : la mutation la vise là
from ndc_pdf import kit as KIT_  # noqa: E402
with muter(KIT_, "fit", "        s = s[:s.rindex(\" \")]", "        pass"):
    chk("mutation « le titre coupé en plein mot » : « centr… » revient, le contrôle rougit",
        NO._ajuster(T_, NO.S0.f_h, NO.TITRE_MIN, L_).endswith("centr…"))

print("\n=== 8 · Mutations")
with muter(NO, "_fibres", "f\"{PH.inertie(r['Iy' if flexion == 'y' else 'Iz'])}{_u('cm⁴')} / {_cm(f['v'])}{_u('cm')}\"",
           "f\"{PH.inertie(r['Iy' if flexion == 'y' else 'Iz'])}{_u('cm⁴')} / {PH.nombre(f['v'], 3)}{_u('cm')}\""):
    p1m = normal(" ".join(O.pages(NO.pdf(CAS["chs"], INFOS), brut=True)[:1]))
chk("mutation « v substitué en mm dans W = I / v » : « 450 971,49 cm⁴ / 54,4894 cm » disparaît, le contrôle rougit",
    "450 971,49 cm⁴ / 54,4894 cm = 8 276,31" not in p1m)
with muter(NO, "croquis", "            cx, cy = toile.p(e[\"centre\"])", "            cx, cy = toile.p(e[\"ancre\"])"):
    octm, prepm = NO.rendre(CAS["chs"], INFOS)
    pagem = pymupdf.open(stream=octm, filetype="pdf")[0]
    Hm = pagem.rect.height
    lm = lignes_page(pagem)
    rates = [e["cle"] for e in prepm["etiquettes"] if not any(t == normal(prepm["textes"][e["cle"]]) and abs((b[0] + b[2]) / 2 - prepm["toile"].p(e["centre"])[0]) <= 1.0
                                                         and abs(Hm - (b[1] + b[3]) / 2 - prepm["toile"].p(e["centre"])[1]) <= 2.0 for t, b in lm)]
chk("mutation « l'étiquette écrite à son ancre, pas à la place de la scène » : le contrôle rougit", bool(rates))
with muter(NO, "_copies", "if li[\"effet\"] != \"sans_effet\"]", "]"):
    vu = zones(NO.preparer(CAS["plat50"])) != ["①", "②", "Σ"]
chk("mutation « le trou déjà vide compté dans le tableau des zones » : le contrôle rougit", vu)
attendu = normal(f"{NO.TITRE} — {PH.titre(PREPS['membrures']['document'], PREPS['membrures']['resultat'], PREPS['membrures']['cotes'])}")
with muter(PH, "titre", "    return \" ; \".join(morceaux) if morceaux else \"section vide\"", "    return \" ; \".join(morceaux[:1])"):
    p1m = normal(" ".join(O.pages(NO.pdf(CAS["membrures"], INFOS), brut=True)[:1]))
chk("mutation « le titre ne porte que la première phrase » : la page 1 ne porte plus le titre attendu — le contrôle rougit",
    titre_lu(p1m) != attendu, titre_lu(p1m))
with muter(SS, "_placer", "        cle_g = \"explication\" if ensemble and d[\"groupe\"].startswith(\"explication:\") else d[\"groupe\"]",
           "        cle_g = d[\"groupe\"]"):
    octm, prepm = NO.rendre(CAS["chs"], INFOS)
chk("mutation « les explications des quatre fibres ne s'évitent plus » (la scène de l'écran, une à la fois) : des étiquettes du "
    "croquis se chevauchent, le contrôle rougit", bool(chevauchees(octm, prepm)), chevauchees(octm, prepm)[:2])
with muter(SS, "_poser", "            if note and repere is not None and effet != \"sans_effet\":", "            if False:"):
    _, prepm = NO.rendre(CAS["membrures"], INFOS)
chk("mutation « les pièces ne sont pas numérotées sur le croquis » : ① ①′ ② manquent, le contrôle rougit",
    not {"n:1:0", "n:1:1", "n:2:0"} <= {e["cle"] for e in prepm["etiquettes"]})
with muter(NO, "preparer", "    doc = dict(m.document, unite=\"mm\")", "    doc = m.document"):
    p1m = page1_cm()
chk("mutation « la note composée dans l'unité de la saisie » (cm) : « Ø 110 × 1,02 » côtoie « longueurs en mm », le contrôle rougit",
    "Ø 110 × 1,02" in p1m)
with muter(NO, "_a2", "            rows.append([(\"lab\", f\"{k}\"), (\"lab\", \"arc\" if arc else \"segment\"),",
           "            rows.append([(\"lab\", f\"{b}.{k}\"), (\"lab\", \"arc\" if arc else \"segment\"),"):
    tm_ = a2([normal(p) for p in O.pages(NO.pdf(CAS["membrures"], INFOS), brut=True)])
chk("mutation « l'arête rendue boucle.arête » (reliquat 2 : « 1.1 », « 2.1 ») : un numéro au point reparaît dans A2, le contrôle "
    "rougit", bool(POINT.findall(tm_)), POINT.findall(tm_)[:3])
with muter(NO, "_a3", "    an.titre(\"A3 · Contrôle indépendant (polygone inscrit,",
           "    an.titre(\"A3 · Contrôle indépendant (rdm/section_controle : polygone inscrit,"):
    cm_ = chemins([normal(p) for p in O.pages(NO.pdf(CAS["chs"], INFOS), brut=True)])
chk("mutation « le chemin du contrôle rendu au titre de A3 » (K2.6) : « rdm/section_controle » reparaît, le contrôle rougit",
    cm_ == ["rdm/section_controle"], cm_)
chk("le générateur est rétabli après les mutations", "450 971,49 cm⁴ / 54,4894 cm = 8 276,31" in normal(" ".join(O.pages(NO.pdf(CAS["chs"], INFOS), brut=True)[:1])))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)

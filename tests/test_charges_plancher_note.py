# -*- coding: utf-8 -*-
"""La PAGE A3 « Charges sur plancher » (plancher/charges/note.py, note_a3_textes.py, note_a3_vues.py), phrase par phrase et à la mesure,
et le peintre de ses dessins (plancher/charges/peintre.py) :

  1. LA FORME : la couverture, puis une page A3 — une seconde quand les charges sont nombreuses — ; rien ne déborde, aucun texte de dessin
     sous 6,9 pt, rien de l'interface d'imprimé (« clic », poignées ±, invite du bord libre) ;
  2. LES PHRASES de huit planchers : bandeau, hypothèses, charges, matériel et sources, chapitres, récapitulatif, conclusion et réserves ;
  3. LES LIGNES RÉUNIES : les empreintes d'une charge, les éléments sous une filière, en une ligne, la pire ; les appuis où tout est pareil ;
  4. les fiches d'acier enregistrées avant la lecture de f_y selon l'épaisseur (S2), ou illisibles (E1) ;
  5. LE PEINTRE : composition translate · rotate · matrix, rectangle et texte tournés, hachures, balise inconnue, opacité nulle.

La parité avec l'écran, la couverture, l'identification et les fichiers du navigateur : tests/test_note_plancher.py.

(01/01/2027 — la suite SUIT le propriétaire : « passer la note en A3, le texte est trop petit », « retirer les explications de méthode » ;
elle remplace celle des deux petites pages A4, dont la seconde de méthode — plancher/charges/methode.py se lit à l'écran.)

Lancement : python3 tests/test_charges_plancher_note.py (depuis la racine)."""
import copy
import io
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path[:0] = [RACINE, os.path.join(RACINE, "tests")]

import pymupdf  # noqa: E402
from reportlab.pdfgen import canvas as rl_canvas  # noqa: E402

import note_cas_outils as O  # noqa: E402
from api_web import plancher as WP  # noqa: E402
from outils_notes import juge_dessins as JD  # noqa: E402
from plancher.charges import etat as ET  # noqa: E402
from plancher.charges import note as NT  # noqa: E402
from plancher.charges import note_a3_textes as TX  # noqa: E402
from plancher.charges import peintre as PE  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + (f"  | {str(info)[:900]}" if info and not cond else ""))


INFOS = {"nom_projet": "Halle d'essai", "partie": "Plancher R+1", "date": "02/11/2026", "indice": "0"}
serre = lambda t: re.sub(r"\s", "", O.norm(t))  # noqa: E731 — les phrases se comparent sans leurs blancs : une fin de ligne n'en est pas un


def cas(type_="hourdis", resistances=True, **plancher):
    """(l'état, son cas) sur la fiche générique d'un hourdis : la suite saisit ses résistances d'essai."""
    e = ET.nouvel_etat()
    c = ET.cas_actif(e)
    ET.appliquer_type_hourdis(c, ET.types_hourdis(e)[ET.TYPE_HOURDIS_GENERIQUE])
    c["plancher"].update(type=type_, **plancher)
    if resistances:
        c["plancher"]["hourdis"].update(M_Rd=60.0, V_Rd=80.0, source="valeurs d'essai")
    return e, c


def complet():
    """Un engin sur ses quatre appuis, un plateau, une filière sous deux appuis, un étançon."""
    e, c = cas()
    ET.ajouter_engin(e, c, next(n for n in ET.gabarits(e) if "MRT 2150" in n))
    c["charges"][0]["P"] = {"P1": 95.0, "P2": 95.0, "P3": 60.0, "P4": 60.0}
    ET.regler_repartiteur(e, c, "E1.P2", "type", "plateau")
    ET.ajouter_charge(e, c, "ponctuel")
    ET.ajouter_filiere(e, c, ["E1.P1", "E1.P3"], longueur=5.6)
    c["selection"] = "rep:E1.P2"
    return e, c


def dalle():
    e, c = cas("dalle")
    ET.ajouter_charge(e, c, "ponctuel")
    ET.ajouter_charge(e, c, "surfacique")
    return e, c


def predalle():
    """Une filière posée hors de la charge qu'elle porte : le moteur refuse ; les appuis en haut et en bas."""
    e, c = cas("predalle", sens=2)
    ET.ajouter_charge(e, c, "lineaire")
    ET.ajouter_engin(e, c, next(n for n in ET.gabarits(e) if "Grue araignée" in n))
    c["charges"][-1]["P"] = {"P1": 40.0, "P2": 40.0, "P3": 40.0, "P4": 40.0}
    ET.ajouter_filiere(e, c, ["E1.P1", "E1.P2"], longueur=4.8)
    return e, c


def porte(charge: bool, plateau: bool):
    """Un hourdis qui porte : seul, sous un petit étançon, sous le même et son plateau (la pression locale admissible est donnée)."""
    e, c = cas()
    c["plancher"]["hourdis"]["p_loc_adm"] = 5.0
    if charge:
        ET.ajouter_charge(e, c, "ponctuel")
        c["charges"][0]["P"] = 5.0
    if plateau:
        ET.regler_repartiteur(e, c, c["charges"][0]["ref"], "type", "plateau")
    return e, c


def nombreux():
    """Vingt éléments, l'engin du cas complet et dix-sept étançons : la page de suite."""
    e, c = complet()
    c["plancher"]["hourdis"]["n_elements"] = 20
    for k in range(16):
        ET.ajouter_charge(e, c, "ponctuel")
        c["charges"][-1].update(x=0.4 + 0.4 * k, y=0.6 + 1.2 * k, P=4.0 + k)
    return e, c


CAS = {"complet": complet(), "dalle": dalle(), "hors périmètre": predalle(), "données manquantes": cas(resistances=False), "seul": porte(False, False),
       "étançon": porte(True, False), "étançon sur plateau": porte(True, True), "vingt éléments, dix-huit charges": nombreux()}


def rendre(e, c):
    """(le texte des pages du cas, les fautes de forme, le nombre de pages) de la note, sans sa couverture."""
    doc = pymupdf.open(stream=NT.generer_note(e, c, INFOS), filetype="pdf")
    pages, texte = list(doc)[1:], " ".join(p.get_text() for p in list(doc)[1:])
    fautes = [("format", p.rect) for p in pages if abs(p.rect.width - 1190.6) > 1 or abs(p.rect.height - 841.9) > 1]
    fautes += [("déborde", w) for w in NT.derniers_avertissements]
    fautes += [("hors de la page", sp["text"]) for p in pages for b in p.get_text("dict")["blocks"] for l in b.get("lines", []) for sp in l["spans"]
               if sp["text"].strip() and (sp["bbox"][0] < 10 or sp["bbox"][2] > p.rect.width - 10)][:3]
    petit = min(x["texte"] for x in NT.derniers_rendus[0].note.dessins_poses)
    fautes += [("texte de dessin", petit)] if petit < JD.PLUS_PETIT["plancher"] else []
    fautes += [("interface", x) for x in ("clic", "bord libre", "glisser", "\n−\n", "\n±\n") if x in texte]
    fautes += [("pluriel", x) for x in re.findall(r"\w+\((?:s|x)\)", texte)] + [("indice", x) for x in re.findall(r"[A-Za-zφγα]_\S+", texte)[:3]]
    return serre(texte), fautes, len(pages)


print("=== 1. La forme ===")
RENDUS = {nom: rendre(*x) for nom, x in CAS.items()}
mauvais = {nom: r[1] for nom, r in RENDUS.items() if r[1]}
chk(f"{len(CAS)} planchers : une page A3 après la couverture, deux quand les charges sont nombreuses ; rien ne déborde, aucun petit texte, rien de "
    "l'interface, aucun « (s) »", not mauvais and [r[2] for r in RENDUS.values()] == [1] * 7 + [2], (mauvais, [r[2] for r in RENDUS.values()]))

print("\n=== 2. Les phrases de la page ===")
DIT = {
    "complet": (
        # le bandeau : le plancher, son verdict, ses résistances
        "C1 — Hourdis générique 200 · L 7,20 m · 8 × 1,20 m · Clavetés", "NON CONFORME η max 281,8 % — dimensionnant : flexion · H7", "Résistances de calcul (ELU)",
        "h = 200 mm · par élément : MRd = 60,0 kNm, VRd = 80,0 kN · poids propre 2,90 kN/m², charges présentes 1,00 kN/m²",
        # les dessins : le plan, la coupe sous l'appui choisi, le balayage
        "L = 7,20 m", "P2 · 95 kN", "E1 · Télescopique rotatif", "plateau 600 × 20", "aire efficace 600 mm · diffusion à 45° jusqu'au plan moyen",
        "8 Balayage de l'engin E1", "position actuelle x = 3,60 m", "Aucune position admissible : répartiteur exigé.",
        # les charges et le matériel
        "E1 Télescopique rotatif (type MRT 2150), à 0° 3,60 · 4,80 310 E1.P1 semelle 300 × 300 mm, φ = 1 1,25 · 7,32 95 filière F1",
        "T1 étançon, semelle 150 × 150 mm, φ = 1 3,60 · 4,80 30 —", "Charges par pied : tableau de stabilité du constructeur, à saisir.",
        "Tôle acier S235 · 600 × 600 × 20 f = 225 N/mm², 56,5 kg.",
        "F1 : HEB 140 5,60 m, S235, f = 235 N/mm², E = 210 000 N/mm², 33,7 kg/m. Catalogue des profilés du site.",
        # les éléments, puis ce qui est sous les charges ; une fois chaque règle
        "MEd = γG·MG + γQ·MQ ≤ MRd, γG = 1,35 sur les poids propres, γQ = 1,5 sur les charges de chantier (ELU)",
        "H4 à H5 82,6 60,0 137,7 % 34,6 80,0 43,3 % NON OK", "H7 169,1 60,0 281,8 % 125,8 80,0 157,3 % NON OK",
        "4 Tranchant en zone fissurée non vérifié Non vérifié : H2 (93,5 kN) ; H3 (40,0 kN) ; H6 (60,9 kN) ; H7 (117,7 kN).",
        "Membrure sous T1 1,33 N/mm² répartiteur exigé NON OK", "membrure sous F1 · HEB 140 (la pire de 4) (1,22 N/mm²).",
        "Tôle acier S235 · 600 × 600 × 20 sous E1.P2 : c = 150 mm, la charge s'étale sur 600 × 600 mm.", "Non vérifié : F1 · HEB 140, un ressort tire.",
        # le récapitulatif, la conclusion et ses réserves
        "3 Flexion · H7 169,1 kNm 60,0 kNm 281,8 % NON OK 3 Tranchant · H7 125,8 kN 80,0 kN 157,3 % NON OK",
        "4 Tranchant en zone fissurée · H2, H3, H6, H7 117,7 kN — non vérifié", "7 Filières · F1 · HEB 140 20,5 kNm 50,7 kNm 40,6 % OK",
        "NON CONFORME — le plancher ne porte pas les charges posées en l'état : répartiteur, filière, déplacement de l'engin ou réduction de charge à étudier.",
        "À vérifier : H2, H3, H6, H7 : tranchant en zone fissurée non vérifié, VRd,c à demander au fabricant.",
        "F1 · HEB 140 : un ressort tire (élément soulevé)", TX.NON_COUVERTS),
    "dalle": (
        "Dalle BA · L 7,20 m · largeur 9,60 m · h 200 mm · C30/37", "Contraintes admissibles, en service",
        "d = 170 mm · As = 524 mm²/m, fyk = 500 N/mm², γs = 1,5 (fyd = 333,3 N/mm²)", "S1 stock, 15,0 kN/m² sur 2,40 × 1,20 m 2,40 · 4,20 43 —",
        "Bande de 1 m M (kNm/m) Madm taux V (kN/m) Vadm taux B1 à B2 38,9 26,7 145,5 %", "B5 258,0 26,7 965,3 % 38,5 84,6 45,5 % NON OK",
        "Les plus chargés — flexion : bande gouvernante y = 4,70 m ; tranchant : appui A, y = 4,36 m.",
        # (un stock de trente-deux empreintes tient en une ligne, la pire)
        "Pression localisée sous S1 (la pire de 32) 2,02 kN 3 000,0 kN 0,1 % OK", "Poinçonnement au nu sous T1 0,44 N/mm² 4,22 N/mm² 10,4 % OK",
        "3 Effets locaux · poinçonnement sous T1"),
    "hors périmètre": (
        "Prédalle · L 7,20 m", "HORS PÉRIMÈTRE — Charge « E1.P1 » hors de la filière « F2 · HEB 140 »", "prédalle 2,40 m, joints armés", "largeur 9,60 m",
        "F1 file d'étais, 10,0 kN/m sur 2,40 m, en travers 3,60 · 4,80 24 —"),
    "données manquantes": ("DONNÉES MANQUANTES — Hourdis : résistances MRd et VRd du catalogue à renseigner", "1 Charges valeurs de service Aucune charge posée.",
                           "Valeurs saisies, sans fiche de fabricant."),
    # la conclusion ne nomme que ce que le cas porte
    "seul": ("CONFORME — le plancher porte son poids propre et les charges présentes.",),
    "étançon": ("le plancher porte les charges posées",),
    "étançon sur plateau": ("porte les charges posées, avec les répartiteurs décrits",),
    "vingt éléments, dix-huit charges": ("20 × 1,20 m", "T17 étançon", "éléments non montrés, au plus à"),
}
NE_DIT_PAS = {**dict.fromkeys(CAS, ("MÉTHODE ET DÉTAIL", "à transcrire", "P-2", "P-3", "f à renseigner")), "seul": ("répartiteurs décrits", "charges posées,"),
              "étançon": ("répartiteurs décrits",), "données manquantes": ("Récapitulatif", "Balayage"), "hors périmètre": ("Balayage", "η max")}


def manquent(nom, texte):
    return [x for x in DIT[nom] if serre(x) not in texte] + ["EN TROP : " + x for x in NE_DIT_PAS[nom] if serre(x) in texte]


absents = {nom: manquent(nom, RENDUS[nom][0]) for nom in CAS}
chk(f"les {sum(map(len, DIT.values()))} phrases attendues sont écrites ; ni la méthode de l'ancienne note, ni un repère interne, ni une charge ou un "
    "répartiteur absents", not any(absents.values()), {k: v for k, v in absents.items() if v})
bandes = NT.Calcul(*CAS["dalle"]).res
chk("les taux des bandes d'une dalle restent à l'échelle du taux global (une bande sans charge écrivait plus de 10⁹ %, défaut du 02/11/2026)",
    max(b["taux"] for b in bandes["elements"]) <= bandes["taux_max"] * 1.0001 and all(b["taux"] < 100 for b in bandes["elements"]))

print("\n=== 3. Les lignes réunies ===")


def ligne(objet, taux, statut="ok"):
    return {"famille": "local", "objet": objet, "E": 1.0, "R": 2.0, "taux": taux, "statut": statut, "methode": "", "unite": "kN"}


def reunies(*lignes):
    return [(objet, v["taux"]) for v, objet in TX.reunir(lignes)]


chk("trois empreintes d'une file d'étais : une ligne, la pire ; deux appuis d'un engin restent distincts, réunis quand tout y est pareil ; les éléments "
    "sous une filière : une ligne",
    reunies(ligne("pression localisée sous S1.1", 0.2), ligne("pression localisée sous S1.2", 0.9, "attention"), ligne("pression localisée sous S1.3", 0.5),
            ligne("pression localisée sous E1.P1", 0.3), ligne("pression localisée sous E1.P2", 0.4), ligne("pression localisée sous E1.P3", 0.4))
    == [("pression localisée sous S1 (la pire de\xa03)", 0.9), ("pression localisée sous E1.P1", 0.3), ("pression localisée sous E1.P2, E1.P3", 0.4)]
    and [o for o, _t in reunies(ligne("membrure sous F1 · HEB 140→H2", None, "non_verifie"), ligne("membrure sous F1 · HEB 140→H3", None, "non_verifie"))]
    == ["membrure sous F1 · HEB 140 (la pire de\xa02)"])

print("\n=== 4. Les fiches d'acier (S2, E1) ===")
AVIS = "« HEB 300 ancienne » : f = 235 N/mm² enregistré ; pour 19 mm, la table donne 225"


def fiche_ancienne():
    """Une filière enregistrée avant la lecture de f_y selon l'épaisseur : f = 235 où la table donne 225 (t_f = 19 mm)."""
    e, c = cas()
    ET.ajouter_charge(e, c, "ponctuel")
    e["fiches"]["repartiteurs"].append({"nom": "HEB 300 ancienne", "type": "filiere", "materiau": "S235", "f": 235.0, "E": 210000.0, "masse": 0.0,
                                        "source": "", "section": {"profil": "HEB 300"}})
    ET.ajouter_filiere(e, c, [c["charges"][0]["ref"]], nom="HEB 300 ancienne", longueur=3.6)
    return e, c


def fiche_illisible():
    """Un plateau au f illisible (un fichier modifié à la main), qu'aucune charge n'emploie : le calcul aboutit, la note aussi."""
    e = WP.exemple("hourdis")
    c = ET.cas_actif(e)
    e["fiches"]["repartiteurs"].append({"nom": "Tôle abc", "type": "plateau", "materiau": "S235", "f": "abc", "E": 210000.0, "masse": 0.0, "source": "",
                                        "t": 25.0, "A": 600.0, "Bp": 600.0})
    c["repartiteurs"]["ZZ.P9"] = {"type": "plateau", "nom": "Tôle abc", "dx": 0.0, "dy": 0.0}
    return e, c


ancienne, illisible = rendre(*fiche_ancienne()), fiche_illisible()
chk("une fiche enregistrée à f = 235 pour 19 mm : la réserve le dit, une fois ; une fiche au f illisible, hors de toute charge, n'arrête pas la note "
    "et ne donne pas d'avis", ancienne[0].count(serre(AVIS)) == 1 and not ancienne[1] and serre("enregistré ; pour") not in RENDUS["complet"][0]
    and not rendre(*illisible)[1] and NT.Calcul(*illisible).avis == [], ancienne[1])
VOLONTAIRES = (
    ("aucun avis dans la note", ET, "avis", lambda *a: [], lambda: serre(AVIS) in rendre(*fiche_ancienne())[0]),
    ("la note ne dit plus ce qu'elle ne couvre pas", TX, "NON_COUVERTS", "", lambda: not manquent("complet", rendre(*CAS["complet"])[0])),
    ("la conclusion nomme toujours des répartiteurs", TX, "conclusion", lambda C, vraie=TX.conclusion: (C.cas.update(repartiteurs={"x": {}}), vraie(C))[1],
     lambda: not manquent("seul", rendre(*copy.deepcopy(CAS["seul"]))[0])))
survivantes = []
for nom, objet, attribut, valeur, tient in VOLONTAIRES:
    with O.mutant(objet, attribut, valeur):
        survivantes += [nom] if tient() else []
chk(f"{len(VOLONTAIRES)} erreurs volontaires dans la note : toutes vues", not survivantes, survivantes)

print("\n=== 5. Le peintre des dessins ===")
pres = lambda a, b: all(abs(x - y) < 1e-6 for x, y in zip(a, b))  # noqa: E731
chk("composition des transformations : translate · rotate, matrix, puis les trois ; échelle et angle d'une matrice",
    pres(PE.transformation("translate(10 20) rotate(90)").pt(1.0, 0.0), (10.0, 21.0)) and pres(PE.transformation("matrix(0 1 1 0 0 0)").pt(2.0, 3.0), (3.0, 2.0))
    and pres(PE.transformation("translate(5 5) matrix(0 1 1 0 0 0) rotate(90)").pt(1.0, 0.0), (6.0, 5.0))
    and pres((PE.transformation("scale(2)").echelle(), PE.transformation("rotate(90)").angle()), (2.0, 90.0)))
svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 500"><style>.x{}</style><defs><pattern id="p"/></defs>'
       '<rect x="100" y="100" width="300" height="100" fill="url(#chp_hc)" stroke="#111827" stroke-width="1"/>'
       '<g transform="translate(600 300) rotate(90)"><rect x="-50" y="-20" width="100" height="40" fill="#fee2e2"/>'
       '<text x="0" y="0" font-size="40" text-anchor="middle">Horizontal</text></g>'
       '<text transform="translate(80 400) rotate(-90)" font-size="40" fill="#374151" text-anchor="middle">Vertical</text>'
       '<circle cx="800" cy="100" r="30" fill="white" stroke="#111827"/><line x1="0" y1="480" x2="1000" y2="480" stroke="#000" stroke-dasharray="20 10"/>'
       '<foo x="1"/><rect x="0" y="0" width="10" height="10" fill="white" opacity="0"/><text x="900" y="450" font-size="30" font-weight="700">Gras</text></svg>')
sortie = io.BytesIO()
toile = rl_canvas.Canvas(sortie, pagesize=(300, 200))
echelle = PE.peindre_svg(toile, svg, 10, 10, 280, 180)
toile.showPage()
toile.save()
feuille = pymupdf.open(stream=sortie.getvalue(), filetype="pdf")[0]
traces = feuille.get_drawings()
chk("un dessin complet : à l'échelle de sa place, ses textes droits, tournés et gras, son rectangle, son cercle, sa ligne pointillée ; une balise inconnue "
    "et une opacité nulle ignorées", 0.25 < echelle < 0.29 and all(t in feuille.get_text() for t in ("Horizontal", "Vertical", "Gras")) and len(traces) >= 4
    and any(d.get("dashes") not in (None, "[] 0") for d in traces), (echelle, len(traces)))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:900])
sys.exit(1 if KO else 0)

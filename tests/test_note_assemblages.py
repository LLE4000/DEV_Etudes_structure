# -*- coding: utf-8 -*-
"""La NOTE PDF du module « Assemblages métalliques » sur le site (api_web/note_assemblages.py, api_web/pdf_reunion.py),
vérifiée en Python ordinaire. Chaque contrôle rougit si l'on retire ce qu'il protège.

  1. La RÉUNION des PDF (pdf_reunion) : les pages recopiées telles quelles — texte (pdftotext) et rendu (pymupdf, au
     pixel près) de chaque note seule = ceux de ses pages dans le document réuni ; signets, titre, auteur ; même
     entrée → mêmes octets ; une référence dans une chaîne n'est pas renumérotée ; un PDF illisible est refusé.
  2. Les HUIT configurations (les sept du catalogue, le pied de poteau dans ses deux modes, et le joint par éclisses
     que seul le site propose), deux états au moins chacune, dont un non conforme : la note se fait par le routeur
     (« telecharger », « note_pdf ») ; ses pages sont celles du générateur validé seul (texte identique) ; ses
     CHIFFRES CLÉS sont ceux de l'écran du site (taux de tête, verdict, taux de chaque pièce, efforts, profilés,
     boulons ; le récapitulatif : le taux de la tête et l'état). Le joint par éclisses porte ses efforts dans un
     TABLEAU de combinaisons : chaque ligne de la note (N, V, M, taux) est lue à sa position et comparée à l'écran.
  3. La géométrie qui gouverne (pince non conforme) : le récapitulatif dit le taux et la cause de l'écran.
  4. PARITÉ GELÉE avec Streamlit : le PDF du site avait, pour une même note, le texte page à page, les signets, le
     titre et l'auteur du rapport de projet de l'écran Streamlit (acier/rapport_projet.generer_rapport, pymupdf). Les
     écrans Streamlit sont retirés (27/12/2026, migration vers le seul site, étape 3) : le site est comparé à
     l'EMPREINTE de ce qu'il donnait sur ces notes quand la comparaison était verte (``tests/parite_gelee``, commit
     a5c3cf62). Les sept configurations du catalogue seulement : Streamlit ne calculait pas le joint par éclisses.
  5. Les REFUS : un assemblage à compléter, à corriger ou dont le calcul est impossible ne part pas dans une note ; le
     message nomme l'assemblage ; une pièce au-delà du tableau de l'ANB se dit par la phrase de l'écran, sans nom de
     classe Python. Un autre fichier que la note est refusé.
  6. La page de garde : les informations de la note du site (nom, chantier, indice, date) → celles du projet.
  7. Les conditions du NAVIGATEUR : un sous-processus où fontTools, les accélérateurs C, streamlit, numpy,
     matplotlib, pymupdf/fitz, pandas, scipy sont refusés, avec le Pillow factice et les seules polices du paquet de
     la note, fait la note de ``etat_releve`` (tous les générateurs) ; il dit ce qu'elle charge (fichiers du dépôt,
     polices) ; rapport_projet n'importe plus pymupdf en tête.
  8. MUTATIONS : sans le masque des chaînes, sans la renumérotation, sans le taux de l'écran au récapitulatif, avec
     l'erreur brute du refus hors tableau, sans les refus — les contrôles qui les gardent rougissent.
  9. La note SANS LES TAUX (option « Afficher les taux (%) dans la note de calcul » décochée, 25/11/2026) : plus un
     pourcentage de résultat — ni au bandeau, ni dans les tableaux, ni dans les formules, ni au récapitulatif ; E_d,
     R_d, les verdicts (« OK » / « NON OK ») et l'état restent ; un SEUIL (« au-delà de 100 % ») n'est pas un taux ;
     la note par défaut est inchangée, à l'octet ; mutations.

  (10/12/2026, le harnais SUIT la note A3 — acier/assemblages/note_a3.py, tests/test_note_a3.py) : une note dont
  tous les assemblages sont convertis (doubles cornières, plat d'âme, poutre–poutre et poutre–poteau) est ENTIÈRE en A3
  paysage ; ses pages sont celles du générateur A3 seul (``module_note(clé)``), ses taux par élément ont une
  décimale (comparés à l'écran, sans décimale, à l'arrondi près), sans les taux elle nomme les mêmes E_d / R_d et
  garde les mêmes verdicts (OK / NON OK y sont toujours écrits). (12/12/2026, lot NA3, le harnais SUIT) les HUIT
  types sont convertis : toute note est en A3 — le joint par éclisses écrit ses taux à une décimale (pièces et
  combinaisons), le pied de poteau ceux de ses éléments (l'écran en montre davantage, chacun se retrouve) ; le relevé
  de la construction (``etat_releve``) passe par les huit générateurs A3.

    /usr/bin/python3.12 tests/test_note_assemblages.py        (pdftotext et pymupdf requis)
"""
import ast
import base64
import copy
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402

from acier import rapport_projet as RP  # noqa: E402
from acier.bibliotheques import PERSO  # noqa: E402
from api_web import registre  # noqa: E402
from api_web import routeur as RT  # noqa: E402

registre.module("assemblages")
from api_web import assemblages as A  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import note_assemblages as NA  # noqa: E402
from api_web import pdf_reunion as PR  # noqa: E402
from acier.note_a3 import recapitulatif as RC  # noqa: E402
# (13/12/2026, le harnais SUIT la décision du propriétaire : un récapitulatif seulement à plusieurs éléments) la première page
# de la note d'un document d'UN assemblage : la 2 (la garde, puis la note) ; avant, la 3 (la garde, le récapitulatif)
P1 = 2 + RC.pages(1)
from acier.note_a3 import mise_en_page as MEP  # noqa: E402
from parite_gelee import Gel, conclure  # noqa: E402

GEL = Gel("note_assemblages")

OK, KO = [], []
TMP = tempfile.mkdtemp(prefix="note_assemblages_")
INFOS = {"nom": "Halle A", "chantier": "", "indice": "B", "date": "09/11/2026"}


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:300]}"))
    return bool(cond)


def texte(pdf: bytes, f=None, l=None, layout=False) -> str:
    """Le texte pdftotext de ``pdf`` (pages f à l)."""
    fd, p = tempfile.mkstemp(suffix=".pdf", dir=TMP)
    os.close(fd)
    with open(p, "wb") as fh:
        fh.write(pdf)
    a = ["pdftotext"] + (["-layout"] if layout else []) + (["-f", str(f), "-l", str(l)] if f else []) + [p, "-"]
    r = subprocess.run(a, capture_output=True, text=True)
    os.remove(p)
    return r.stdout + (("\n[stderr] " + r.stderr) if r.stderr.strip() else "")


def asm(cle, rep, *saisies):
    """Un assemblage de la configuration ``cle``, saisi comme à l'écran (``modifier``)."""
    el = A.nouvel_assemblage(cle, rep)
    e = {"version": 1, "assemblages": [el], "actif": 0}
    for ch, v in saisies:
        msg = A.modifier(e, ch, v)
        assert msg is None, (cle, ch, v, msg)
    return e["assemblages"][0]


def note(*els, infos=None, taux=None):
    """La note par le routeur (comme le navigateur) : (réponse, octets ou None). ``taux`` : l'option « Afficher les
    taux (%) dans la note de calcul » de la note (None : la note ne la porte pas — une note d'avant l'option)."""
    etat = {"version": 1, "assemblages": [copy.deepcopy(e) for e in els], "actif": 0}
    if taux is not None:
        etat["note_taux"] = taux
    r = json.loads(RT.traiter(json.dumps({"module": "assemblages", "action": "telecharger", "etat": etat,
                                          "quoi": "note_pdf", "infos": infos if infos is not None else INFOS})))
    return r, (base64.b64decode(r["fichier"]["base64"]) if r.get("ok") else None)


def ecran(el):
    """Ce que l'écran du site affiche pour cet assemblage (le routeur, action « calculer »)."""
    etat = {"version": 1, "assemblages": [copy.deepcopy(el)], "actif": 0}
    return json.loads(RT.traiter(json.dumps({"module": "assemblages", "action": "calculer", "etat": etat})))


# ===================================================================== 1. la réunion des PDF
print("— 1. la réunion des PDF")
el1, el2 = asm("plat_ame", "R1"), asm("platine_beton", "R2")
# (29/12/2026, migration, étape 5 — la suite SUIT : la note A4 des assemblages est retirée, les deux notes réunies sont
#  celles que le site imprime, en A3. Leurs pages ne sont plus « 2 et 2 » : elles se COMPTENT, par pymupdf — un autre
#  lecteur que celui de la réunion —, et le second signet tombe sur la première page de la seconde note)
n1 = NA.module_note("plat_ame").generer_note(A._bilan(A._cfg(el1), el1)["R"], {"nom_projet": "Essai", "date": "09/11/2026"})
n2 = NA.module_note("platine_beton").generer_note(A._bilan(A._cfg(el2), el2)["R"], {"nom_projet": "Essai", "date": "09/11/2026"})
P_N1, P_N2 = (pymupdf.open(stream=n_, filetype="pdf").page_count for n_ in (n1, n2))
reuni = PR.reunir([n1, n2], signets=[("Plat d'âme — A1", 1), ("Pied de poteau — « A2 »", P_N1 + 1)],
                  titre="Note de calcul — essai", auteur="Bureau d'Études Valens")


def controle_reunion(reuni, n1, n2):
    """Les pages réunies = les notes seules : texte et rendu, page à page."""
    d = pymupdf.open(stream=reuni, filetype="pdf")
    ecarts = []
    for (src, debut) in ((n1, 1), (n2, P_N1 + 1)):
        s = pymupdf.open(stream=src, filetype="pdf")
        if texte(src) != texte(reuni, debut, debut + s.page_count - 1):
            ecarts.append(("texte", debut))
        for j in range(s.page_count):
            if s[j].get_pixmap(dpi=36).samples != d[debut - 1 + j].get_pixmap(dpi=36).samples:
                ecarts.append(("rendu", debut + j))
    return d, ecarts


d, ecarts = controle_reunion(reuni, n1, n2)
chk(f"réunion : {P_N1 + P_N2} pages, texte (pdftotext) et rendu (pixels) de chaque note seule identiques à ses pages "
    "réunies",
    d.page_count == P_N1 + P_N2 and P_N1 >= 2 and P_N2 >= 2 and not ecarts and not d.is_repaired,
    (d.page_count, P_N1, P_N2, ecarts, d.is_repaired))
chk("réunion : les signets (titres accentués, guillemets) pointent sur la première page de chaque note",
    d.get_toc() == [[1, "Plat d'âme — A1", 1], [1, "Pied de poteau — « A2 »", P_N1 + 1]], d.get_toc())
chk("réunion : le titre et l'auteur du document", d.metadata["title"] == "Note de calcul — essai" and d.metadata["author"] == "Bureau d'Études Valens",
    d.metadata)
chk("réunion : pdfinfo lit le document sans erreur",
    f"Pages:           {P_N1 + P_N2}" in subprocess.run(["pdfinfo", "-"], input=reuni, capture_output=True).stdout.decode()
    and not subprocess.run(["pdfinfo", "-"], input=reuni, capture_output=True).stderr.strip())
chk("réunion : reproductible (mêmes notes, mêmes signets → mêmes octets)",
    PR.reunir([n1, n2], signets=[("Plat d'âme — A1", 1), ("Pied de poteau — « A2 »", P_N1 + 1)],
              titre="Note de calcul — essai", auteur="Bureau d'Études Valens") == reuni)
chk(f"réunion : nombre_de_pages lit chaque note ({P_N1} et {P_N2} pages, celles que compte pymupdf)",
    PR.nombre_de_pages(n1) == P_N1 and PR.nombre_de_pages(n2) == P_N2)


def controle_chaines():
    return PR._renumeroter(b"<< /T (a 3 0 R \\) 4 0 R) /U <3320302052> /P 3 0 R /K [ 4 0 R ] >>", {3: 9, 4: 10}) \
        == b"<< /T (a 3 0 R \\) 4 0 R) /U <3320302052> /P 9 0 R /K [ 10 0 R ] >>"


chk("réunion : une référence écrite dans une chaîne (« a 3 0 R ») n'est pas renumérotée, les vraies le sont", controle_chaines())
chk("réunion : « /F2 8 0 R » : la référence est 8 (le chiffre d'un nom n'en fait pas partie)",
    PR._renumeroter(b"<< /F2 8 0 R /F3+0 12 0 R >>", {8: 1, 12: 2}) == b"<< /F2 1 0 R /F3+0 2 0 R >>")
refus = []
for nom, octets in (("pas un PDF", b"bonjour"),
                    ("renvois compressés", b"%PDF-1.5\n1 0 obj\n<< /Type /XRef >>\nendobj\nstartxref\n9\n%%EOF\n"),
                    ("tronqué", n1[: len(n1) // 2])):
    try:
        PR.reunir([octets])
        refus.append((nom, "accepté"))
    except PR.PdfIllisible:
        pass
chk("réunion : un PDF illisible (pas un PDF, renvois compressés, tronqué) est refusé avec PdfIllisible", not refus, refus)

# ===================================================================== 2. les sept configurations, l'écran et la note
print("— 2. les configurations : la note = le générateur validé, ses chiffres = ceux de l'écran")
CAS = [
    ("doubles cornières · défaut", asm("doubles_cornieres", "A1")),
    ("doubles cornières · V = 300 kN (non conforme)", asm("doubles_cornieres", "A1", (["v", "V_Ed"], 300))),
    ("plat d'âme · défaut", asm("plat_ame", "A2")),
    ("plat d'âme · V = 260 kN, N = 20 kN (non conforme)", asm("plat_ame", "A2", (["v", "V_Ed"], 260), (["v", "N_Ed"], 20))),
    ("platine d'about · défaut", asm("platine_about", "A3")),
    ("platine d'about · V = 400 kN (non conforme)", asm("platine_about", "A3", (["v", "V_Ed"], 400))),
    ("plat d'âme sur poteau · défaut", asm("plat_ame_poteau", "A4")),
    ("plat d'âme sur poteau · V = 600 kN (non conforme)", asm("plat_ame_poteau", "A4", (["v", "V_Ed"], 600))),
    ("doubles cornières sur poteau · défaut", asm("doubles_cornieres_poteau", "A5")),
    ("doubles cornières sur poteau · V = 600 kN (non conforme)", asm("doubles_cornieres_poteau", "A5", (["v", "V_Ed"], 600))),
    ("platine d'about sur poteau · défaut", asm("platine_about_poteau", "A6")),
    ("platine d'about sur poteau · V = 600 kN (non conforme)", asm("platine_about_poteau", "A6", (["v", "V_Ed"], 600))),
    ("pied de poteau à la main · défaut", asm("platine_beton", "A7")),
    ("pied de poteau à la main · N = 2 500 kN (non conforme)", asm("platine_beton", "A7", (["v", "N_Ed"], 2500))),
    ("pied de poteau complet · VAL-A", asm("platine_beton", "A8", (["exemple"], "VAL-A"))),
    ("pied de poteau complet · N = 3 000 kN (aucune épaisseur ne suffit)", asm("platine_beton", "A8", (["exemple"], "VAL-A"), (["v", "N_Ed"], 3000))),
    # (03/12/2026, le harnais SUIT) la huitième configuration : le joint de continuité par éclisses, du site seul. EN
    # FIN de liste — les contrôles plus bas désignent les autres cas par leur rang
    ("joint par éclisses · défaut", asm("eclisses", "A9")),
    ("joint par éclisses · M = 120 kNm (non conforme)", asm("eclisses", "A9", (["v", "combis", 0, "M"], 120))),
]
SITE_SEUL = ("eclisses",)          # les configurations que Streamlit ne propose pas (acier/registre.SITE)
EFFORTS = (("V_Ed", "VEd", "kN"), ("N_Ed", "NEd", "kN"), ("M_Ed", "MEd", "kNm"), ("Mx_Ed", "Mx,Ed", "kNm"),
           ("My_Ed", "My,Ed", "kNm"), ("Vx_Ed", "Vx,Ed", "kN"), ("Vy_Ed", "Vy,Ed", "kN"))
_ETA_PDF = re.compile(r"η max (> 999|[\d  ]+,\d) %")
_PIECES_PDF = re.compile(r"([A-ZÉÈ][\wéèêàç']+) (> 999|\d+(?:,\d)?) %")      # (la note A3 : une décimale)
# le joint par éclisses nomme ses pièces en deux mots, avec un point ou un trait d'union (« Boul. semelle 24 % »,
# « Couvre-joints 13 % », « Âme 48 % ») : ses taux se lisent sur la LIGNE des pièces, un par pièce
_TAUX_PDF = re.compile(r"(> 999|\d+(?:,\d)?) %")                 # (12/12/2026, A3 : une décimale)
_NOMBRE_PDF = re.compile(r"^-?\d+,\d+$")


def ligne_combinaison(pdf, page, nom):
    """La ligne « nom » du tableau des combinaisons de la note des éclisses : les mots posés sur la même ligne de base,
    à droite du nom, jusqu'au taux (« 50 % ») ou au verdict (« OK », « NON OK » sans les taux) — lus à leur POSITION
    (pymupdf), parce que pdftotext entrelace ce tableau avec son voisin. Le nom s'écrit aussi dans l'en-tête de la note
    (« … | ELU 1 · gravitaire — la plus chargée de 2 combinaisons ») : la ligne du tableau est celle qui commence par
    un nombre. None si elle manque."""
    mots = pymupdf.open(stream=pdf, filetype="pdf")[page - 1].get_text("words")
    cible = nom.split()
    for i in range(len(mots) - len(cible) + 1):
        ici = mots[i:i + len(cible)]
        if [m[4] for m in ici] != cible or max(m[1] for m in ici) - min(m[1] for m in ici) > 2.0:
            continue
        suite = sorted((m for m in mots if abs(m[1] - ici[0][1]) < 2.0 and m[0] > ici[-1][2]), key=lambda m: m[0])
        if not suite or not _NOMBRE_PDF.match(suite[0][4]):
            continue
        out = []
        for m in suite:
            out.append(m[4])
            if m[4] in ("%", "OK"):
                break
        return out
    return None


def nombre(t):
    """« -12,00 » → -12.0"""
    return float(t.replace(",", ".").replace("−", "-"))      # (13/12/2026 : le tableau écrit le signe moins « − »)


def controle_eclisses(nom, el, r, pdf, p1, e):
    """Ce que le joint par éclisses a de propre : ses PIÈCES (une ligne de taux, six pièces), ses COMBINAISONS (un
    tableau : N, V, M saisis et le taux de chacune, que l'écran affiche en une ligne par combinaison), l'en-tête (les
    efforts de la combinaison la plus chargée). [écarts]"""
    ecarts = []
    combis = el["values"]["combis"]
    noms = [c["nom"] for c in combis]
    lignes = [ln for ln in p1.split("η max", 1)[1].split("\n\n", 2)[1].splitlines() if _TAUX_PDF.search(ln)]
    pdf_pieces = sorted(pourcent(t + " %") for t in _TAUX_PDF.findall(lignes[-1])) if lignes else []
    ecr_pieces = sorted(pourcent(t) for n_, t in e["pieces"] if n_ not in noms)
    # (12/12/2026, le harnais SUIT : la note A3 écrit les taux à une décimale, l'écran sans — à l'arrondi près)
    if len(pdf_pieces) != 6 or len(ecr_pieces) != 6 or not all(
            x == y or abs(x - y) <= 0.55 for x, y in zip(pdf_pieces, ecr_pieces)):
        ecarts.append((nom, "pièces", pdf_pieces, e["pieces"]))
    ecr_combis = {n_: pourcent(t) for n_, t in e["pieces"] if n_ in noms}
    if len(combis) > 1 and sorted(ecr_combis) != sorted(noms):
        ecarts.append((nom, "combinaison", "l'écran ne donne pas une ligne par combinaison", sorted(ecr_combis)))
    for c in combis:
        # (12/12/2026, le harnais SUIT) le chapitre « Combinaisons » de la note A3 : N, V, M, F sup., F inf. et le taux
        # (le boulon d'âme le plus chargé est dans les chapitres de l'âme)
        ln = ligne_combinaison(pdf, P1, c["nom"])
        if not ln or len(ln) != 7 or ln[-1] != "%":
            ecarts.append((nom, "combinaison", c["nom"], ln))
            continue
        if any(abs(nombre(ln[i]) - float(c[k])) > 0.051 for i, k in enumerate(("N", "V", "M"))):
            ecarts.append((nom, "effort", c["nom"], [c[k] for k in ("N", "V", "M")], ln[:3]))
        if c["nom"] in ecr_combis and abs(pourcent(ln[5] + " %") - ecr_combis[c["nom"]]) > 0.55:
            ecarts.append((nom, "combinaison", c["nom"], ln[5], ecr_combis[c["nom"]]))
    # l'en-tête : « NEd 0,0 kN | VEd 88,0 kN | MEd 22,88 kNm | ELU 1 · gravitaire — la plus chargée de 2 combinaisons »
    tete = re.search(r"NEd (-?[\d  ]+,\d+) kN \| VEd (-?[\d  ]+,\d+) kN \| MEd (-?[\d  ]+,\d+) kNm \| (.+?)(?: — |\n)", p1)
    c = next((c for c in combis if tete and c["nom"] == tete.group(4).strip()), None)
    if not c or any(abs(nombre(tete.group(i + 1).replace(" ", "").replace(" ", "")) - float(c[k])) > 0.051
                    for i, k in enumerate(("N", "V", "M"))):
        ecarts.append((nom, "effort", "en-tête", tete and tete.groups()))
    elif len(combis) > 1 and ecr_combis and ecr_combis[c["nom"]] != max(ecr_combis.values()):
        ecarts.append((nom, "combinaison", "l'en-tête ne nomme pas la plus chargée", c["nom"], ecr_combis))
    return ecarts


def chiffres_ecran(r):
    """Les chiffres de l'écran : le taux de la tête et son niveau (le MOT du verdict, à droite du repère : « Non conforme », son taux
    « 131 % » au survol — 25/12/2026, lot 3, la suite SUIT : la bande du bloc « Vérifications » ne les redit plus), les taux des pièces."""
    tete = re.search(r'<span class="vd \w" title="([^"]*)"><i>.*?</i>([^<]+)</span>', r["resultat"], re.S)
    niveau = {v[1]: k for k, v in C.STATUTS.items() if k in "pfrv"}[tete.group(2)]
    # (établi compact : le taux est au bout de la première ligne ; une ligne sans taux — « hors verdict » — n'en est pas une)
    pieces = [(n_, niv_, t_) for n_, sorte_, niv_, t_ in re.findall(
        r'<div class="el vc[^"]*"[^>]*><div class="l1"><b>([^<]+)</b>(?:(?!</div>).)*?<span class="(pct|et-mot) (\w)"[^>]*>([^<]+)</span></div>',
        r["resultat"]) if sorte_ == "pct"]
    # une ligne d'INFORMATION (pied de poteau, béton d'ancrage au périmètre « EC3 seul ») ne porte plus de taux mais
    # « hors verdict » (A.SANS_TAUX_INFORMATION, petits chantiers du 10/11/2026) : ce n'est pas un taux de pièce
    return {"niveau": niveau, "taux": tete.group(1).replace(C.NBSP, " ").replace("&gt;", ">"),
            "pieces": [(n, t.replace(C.NBSP, " ").replace("&gt;", ">")) for n, _niv, t in pieces
                       if n not in ("Géométrie", "Proposition") and t.strip() != A.SANS_TAUX_INFORMATION]}


def pourcent(t):
    """« 74 % » → 74.0 ; hors échelle (« > 999 % » de la note, « 999 % » plafonné de l'écran) → inf."""
    t = t.replace(" ", " ").strip().rstrip("%").strip()
    x = float("inf") if t.startswith(">") else float(t.replace(" ", "").replace(",", "."))
    return float("inf") if x >= 999 else x


PAGES = {}                          # nom du cas → pages de sa note seule (rempli par controle_cas)
PAGES_A3 = {}                       # nom du cas → pages de sa note A3 : calcul + plan, sur sa page ou partagée


def controle_cas(liste):
    """Pour chaque (nom, assemblage) : la note par le routeur, comparée au générateur seul et à l'écran. [écarts], n"""
    ecarts, n_cas = [], 0
    PAGES.clear()
    for nom, el in liste:
        r = ecran(el)
        rep, pdf = note(el)
        if not rep.get("ok"):
            ecarts.append((nom, "note refusée", rep.get("erreur")))
            continue
        n_cas += 1
        b = A._bilan(A._cfg(el), el)
        R, u = b["R"], el["values"]
        # (10/12/2026, le harnais SUIT) une note est en A3 : son générateur est le note_a3 de son type
        # (29/12/2026, migration, étape 5 : la branche A4 de ce contrôle est partie avec la note A4)
        gen = NA.module_note(el["type"])
        seule = gen.generer_note(R, RP.infos_note(NA.infos_projet(INFOS), el))
        PAGES_A3[nom] = gen.dernier_rendu.note.pages + 1            # les pages de calcul, puis le plan (sa page)
        p1 = texte(pdf, P1, P1)
        e = chiffres_ecran(r)
        # 2a. les pages de l'assemblage sont celles de son générateur seul (après la garde et le récapitulatif) — leur
        # NOMBRE est relevé pour le contrôle qui suit : 2 par assemblage, davantage pour le joint par éclisses
        PAGES[nom] = n_seule = PR.nombre_de_pages(seule)
        if PR.nombre_de_pages(pdf) != P1 - 1 + n_seule or texte(pdf, P1, P1 - 1 + n_seule) != texte(seule):
            ecarts.append((nom, "pages ≠ note seule"))
        # 2b. le taux de tête et le verdict
        m = _ETA_PDF.search(p1)
        eta_pdf = pourcent(m.group(1)) if m else None
        eta_ecran = pourcent(e["taux"])
        if eta_pdf is None or not (abs(eta_pdf - eta_ecran) < 1.0 or (eta_ecran >= 999 and eta_pdf >= 999)):
            ecarts.append((nom, "η", eta_pdf, e["taux"]))
        # lot B (brief v12 § 19.1 point 4) : « À VÉRIFIER » (ocre) quand l'écran dit « À vérifier » (niveau « v ») —
        # un contrôle hors périmètre au-delà de 100 % ; le harnais suit (il ne connaissait que VÉRIFIÉ / NON VÉRIFIÉ)
        verdict_pdf = re.search(r"^(NON VÉRIFIÉ|À VÉRIFIER|VÉRIFIÉ)$", p1, re.M)
        if not verdict_pdf or (verdict_pdf.group(1) == "NON VÉRIFIÉ") != (e["niveau"] == "r") \
                or (verdict_pdf.group(1) == "À VÉRIFIER") != (e["niveau"] == "v"):
            ecarts.append((nom, "verdict", verdict_pdf and verdict_pdf.group(1), e["niveau"]))
        # 2c. les taux des pièces de la note (sa ligne « Boulons 71 % Plat 55 % … ») sont tous affichés par l'écran
        # (multiensemble des pourcentages entiers ; l'écran en montre davantage : les critères de la platine du pied de
        # poteau, les lignes « information » — égalité stricte pour les attaches poutre–poutre et poutre–poteau)
        if el["type"] == "eclisses":                # (ses pièces et ses combinaisons : le contrôle qui lui est propre)
            ecarts += controle_eclisses(nom, el, r, pdf, p1, e)
        else:
            pdf_pieces = sorted(pourcent(t + " %") for _n, t in _PIECES_PDF.findall(p1.split("η max", 1)[1].split("\n\n", 2)[1]))
            ecr_pieces = sorted(pourcent(t) for _n, t in e["pieces"])
            if el["type"] == "platine_beton":
                # (12/12/2026, le harnais SUIT) l'écran du pied montre davantage (les critères de la platine, les
                # lignes « information ») : chaque taux de la note, à une décimale, est l'un des siens à l'arrondi près
                proches = all(any(x == y or abs(x - y) <= 0.55 for y in ecr_pieces) for x in pdf_pieces)
                if not pdf_pieces or not proches:
                    ecarts.append((nom, "pièces", pdf_pieces, e["pieces"]))
            else:                                # une décimale dans la note A3, aucune à l'écran : à l'arrondi près
                proches = len(pdf_pieces) == len(ecr_pieces) and all(
                    x == y or abs(x - y) <= 0.55 for x, y in zip(pdf_pieces, ecr_pieces))
                if not pdf_pieces or not proches:
                    ecarts.append((nom, "pièces", pdf_pieces, e["pieces"]))
        # 2d. les efforts saisis (les champs de l'écran), les profilés et les boulons
        for k, lab, unite in EFFORTS:
            m = re.search(re.escape(lab) + r" (-?[\d  ]+,\d+) " + unite + r"\b", p1)
            if k in u and f"{lab} " in p1 and (not m or abs(float(m.group(1).replace(" ", "").replace(" ", "").replace(",", "."))
                                                            - float(u[k] or 0)) > 1e-9):
                ecarts.append((nom, "effort", k, u[k], m and m.group(0)))
        profils = [u[k] for k in ("profil_S", "profil_P", "profil_c") if u.get(k) and u[k] != PERSO]
        profils += [x.get("profil") for x in (u.get("elems") or []) if isinstance(x, dict) and x.get("profil")]
        for p in profils:
            # (la tête des résultats : l'ancienne phrase. 25/12/2026, lot 3 — la suite SUIT : la tête porte le MOT du verdict à droite du
            #  repère ; les profilés se lisent dans sa ligne de dimensions)
            tete_r = re.search(r'<div class="et-rp mot[^"]*"><div class="l">.*?</div><span[^>]*>(.*?)</span></div>', r["resultat"], re.S).group(1)
            if p not in p1 or p not in tete_r:
                ecarts.append((nom, "profilé", p, p in p1, p in tete_r))
        boulon = u.get("boulon_u") or u.get("tige_u") or ""
        if boulon and (boulon not in p1 or boulon not in r["resultat"]):
            ecarts.append((nom, "boulon", boulon))
        # 2e. (13/12/2026) un assemblage seul n'a pas de récapitulatif : son bandeau (2b) porte le taux de la tête de l'écran
        # et l'état du moteur — ni page « Récapitulatif », ni ligne au sommaire ; à plusieurs : la ligne de l'assemblage
        if not RC.pages(1):
            if RP.TITRE_RECAP in texte(pdf, 1, P1):          # (« Récapitulatif des assemblages » : la page du document)
                ecarts.append((nom, "un récapitulatif pour un assemblage seul"))
            continue
        recap = [ln for ln in texte(pdf, 2, 2, layout=True).splitlines() if re.match(r"\s*01\s", ln)]
        attendu = "> 999 %" if eta_ecran >= 999 else e["taux"]          # hors échelle : comme la note de l'assemblage
        # (NA2, 10/12/2026 — le harnais SUIT : une note dont tous les assemblages sont convertis est en A3 et son
        #  récapitulatif écrit le taux de la tête à UNE décimale, par la même règle d'écran : « 80 % » → « 80,3 % »)
        m_r = re.search(r"(?:> )?\d+(?:,\d)? %", recap[0].replace(" ", " ")) if recap else None
        if (not recap or m_r is None or abs(pourcent(m_r.group(0)) - pourcent(attendu)) > 0.5
                or (not re.search(r"\d,\d %", m_r.group(0)) and eta_ecran < 999)
                or RP.ETATS[RP.etat_de(R)].upper() not in recap[0]):
            ecarts.append((nom, "récapitulatif", recap[:1], attendu))
    return ecarts, n_cas


ecarts, n_cas = controle_cas(CAS)
chk(f"{n_cas} cas (huit configurations, pied de poteau dans ses deux modes, la moitié non conformes) : la note se fait, "
    "ses pages sont celles du générateur seul, et ses chiffres clés (η de tête, verdict, taux des pièces, efforts, profilés, "
    "boulons, récapitulatif ; joint par éclisses : chaque ligne du tableau des combinaisons) sont ceux de l'écran",
    not ecarts and n_cas == len(CAS), ecarts[:4])
PAGES_CAS = dict(PAGES)
_p_ecl = [PAGES_CAS.get(n_) for n_, el in CAS if el["type"] == "eclisses"]
# (12/12/2026, lot NA3, le harnais SUIT) les huit types sont en A3 : la note d'un assemblage, ses pages de calcul puis le
# plan de principe sur sa page (le joint par éclisses n'a plus de page « efforts dans les boulons et formules » : ses
# formules sont dans ses chapitres)
chk("la note A3 d'un assemblage : ses pages de calcul, puis le plan de principe sur sa page — les huit types",
    all(PAGES_CAS.get(n_) == PAGES_A3.get(n_) for n_, el in CAS) and len(PAGES_A3) == len(CAS)
    and {el["type"] for _n, el in CAS} == set(A.ordre()) and len(A.ordre()) == 8 and len(_p_ecl) == 2,
    ({k: v for k, v in PAGES_CAS.items() if v != PAGES_A3.get(k)}, PAGES_A3))
chk("au moins deux états par configuration, dont un non conforme",
    all(sum(1 for _n, el in CAS if el["type"] == cle) >= 2 for cle in A.ordre())
    and all(any(re.search(r'<span class="vd r"[^>]*><i>.*?</i>Non conforme</span>', ecran(el)["resultat"], re.S) for _n, el in CAS if el["type"] == cle)
            for cle in A.ordre()))

# ===================================================================== 3. la géométrie qui gouverne
print("— 3. la géométrie qui gouverne la tête")
GEO = None
# lot A (16/11/2026) : le harnais suit — f_u = 470 (tableau 3.3 ANB) relève le taux de pression diamétrale de 8,5 % ;
# les pinces seules ne font plus gouverner la géométrie au V_Ed par défaut : les deux derniers essais le baissent
for saisies in (((["v", "e2b_u"], 22),), ((["v", "e2b_u"], 24),), ((["v", "e1_u"], 24),), ((["v", "e1_u"], 25),),
                ((["v", "e2b_u"], 24), (["v", "V_Ed"], 110)), ((["v", "e1_u"], 25), (["v", "V_Ed"], 110))):
    el = asm("plat_ame", "G1", *saisies)
    R = A._bilan(A._cfg(el), el)["R"]
    if A._cause_geometrie(R) is not None:
        GEO = el
        break


# (13/12/2026) le récapitulatif n'existe qu'à plusieurs éléments : la géométrie y est lue dans un document de DEUX
# assemblages (celui où elle gouverne, en tête, puis un plat d'âme par défaut)
SECOND = asm("plat_ame", "A2")


def controle_geometrie(el):
    R = A._bilan(A._cfg(el), el)["R"]
    r = ecran(el)
    e = chiffres_ecran(r)
    _rep, pdf = note(el, SECOND)
    ligne = [ln for ln in texte(pdf, 2, 2, layout=True).splitlines() if re.match(r"\s*01\s", ln)]
    suite = texte(pdf, 2, 2)
    # (NA2, relecture du 10/12/2026 — le harnais SUIT : une note dont tous les assemblages sont convertis est en A3,
    #  et son récapitulatif écrit le taux de la tête à UNE décimale, par la même règle d'écran : « 110 % » → « 110,0 % »)
    m = re.search(r"(\d+(?:,\d)?) %", ligne[0]) if ligne else None
    return (pdf is not None and ligne and m is not None and abs(pourcent(m.group(0)) - pourcent(e["taux"])) <= 0.5
            and "Géométrie" in suite and e["niveau"] == "r" and "NON VÉRIFIÉ" in ligne[0]), (e["taux"], ligne[:1], R.eta_max)


if chk("un état où la géométrie gouverne la tête de l'écran (pince non conforme au-delà du η du moteur)", GEO is not None):
    ok_geo, info_geo = controle_geometrie(GEO)
    chk("géométrie : le récapitulatif dit le taux de la tête de l'écran (pas le η du moteur seul) et nomme la géométrie",
        ok_geo, info_geo)
    # (relecture du 09/11/2026) la page de l'assemblage gardait le η max du MOTEUR quand la géométrie gouverne, le
    # récapitulatif le taux de l'écran. (13/12/2026, relecture NA3 — le harnais SUIT : une seule règle, celle de
    # l'écran, pour le bandeau de la note, la fin de son récapitulatif, le récapitulatif du site et celui de Streamlit
    # — acier/assemblages/taux_assemblage.py ; l'écrit, MODULES_SITE.md, le dit, et ce contrôle le lie à la mesure)
    p_geo = texte(note(GEO)[1], P1, P1)
    m_geo = _ETA_PDF.search(p_geo)
    eta_page, eta_tete = (pourcent(m_geo.group(1)) if m_geo else None), pourcent(chiffres_ecran(ecran(GEO))["taux"])
    with open(os.path.join(RACINE, "docs", "site", "MODULES_SITE.md"), encoding="utf-8") as fh:
        doc_site = fh.read()
    chk("géométrie : la page de l'assemblage écrit le taux de l'écran (la pince qui gouverne) avec « NON VÉRIFIÉ » — "
        "règle écrite dans MODULES_SITE.md",
        eta_page is not None and abs(eta_page - eta_tete) <= 0.5 and "NON VÉRIFIÉ" in p_geo
        and "même quand la GÉOMÉTRIE gouverne" in doc_site, (eta_page, eta_tete))

# ===================================================================== 4. la parité avec le rapport de projet Streamlit
print("— 4. parité gelée avec le rapport de projet de l'écran Streamlit")
# (27/12/2026, migration vers le seul site, étape 3) ``rapport_projet.generer_rapport`` — le rapport de la page projet de
# Streamlit — est retiré avec ses écrans. Les trois comparaisons « PDF du site = rapport de Streamlit » sont GELÉES : le
# site est comparé à l'empreinte de ce qu'il donnait quand elles étaient vertes (``tests/parite_gelee``).
# (03/12/2026, le harnais SUIT) le joint par éclisses n'est pas dans cette parité : il n'existe que sur le site —
# Streamlit ne le propose pas et son rapport de projet ne le calcule pas (une page « calcul impossible »). Le contrôle
# qui suit lie cette exclusion au registre : le jour où Streamlit le reçoit, il rougit et la parité s'étend
from acier import registre as RG_ACIER  # noqa: E402

chk("le joint par éclisses n'existe que sur le site : le registre le range hors du catalogue de Streamlit (état « site », "
    "non disponible pour lui) — la parité avec Streamlit porte sur les sept configurations du catalogue",
    all((RG_ACIER.trouver(k) or (None, None))[1] is not None and not RG_ACIER.trouver(k)[1].disponible for k in SITE_SEUL)
    and sorted(k for k in A.ordre() if not RG_ACIER.trouver(k)[1].disponible) == sorted(SITE_SEUL))
els = [el for _n, el in CAS if el["type"] not in SITE_SEUL]
_rep, pdf_site = note(*els)
# (écart NOMMÉ, 31/12/2026) dans un tableau, un texte calé à gauche s'écarte du nombre qui le précède (``ECART_COL``) : le texte
# de cinq pages se met en page autrement. La note faite SANS cet espace a l'empreinte gelée, page à page ; avec lui, chaque
# page a les mêmes lettres.
vrai_ecart, MEP.ECART_COL = MEP.ECART_COL, 0.0
_rep, pdf_sans = note(*els)
MEP.ECART_COL = vrai_ecart
ds = pymupdf.open(stream=pdf_site, filetype="pdf")
ecarts = [k + 1 for k in range(ds.page_count) if not GEL.tenir(f"rapport/texte/page {k + 1}", texte(pdf_sans, k + 1, k + 1, True))]
lettres = [sorted("".join(texte(p, k + 1, k + 1).split())) for p in (pdf_site, pdf_sans) for k in range(ds.page_count)]
chk("… l'espace d'un tableau (le texte à gauche s'écarte du nombre qui le précède) ne change pas une lettre, page à page",
    vrai_ecart > 0 and pdf_site != pdf_sans and lettres[:ds.page_count] == lettres[ds.page_count:])
chk(f"le PDF du site et le rapport de projet Streamlit ({ds.page_count} pages, {len(els)} assemblages) : même texte page à page",
    GEL.tenir("rapport/pages", ds.page_count) and not ecarts, (ds.page_count, ecarts[:5]))
chk("… mêmes signets", GEL.tenir("rapport/signets", ds.get_toc()), ds.get_toc()[:3])
chk("… même titre et même auteur", GEL.tenir("rapport/titre et auteur", [ds.metadata["title"], ds.metadata["author"]]), ds.metadata)
if GEO is not None:
    si_ = texte(note(GEO, SECOND)[1], 2, 2)
    # (13/12/2026, relecture NA3 — le harnais SUIT : le rapport de Streamlit écrit la même ligne que le site,
    # note_a3.ligne_recap ; seule différait la ligne du récapitulatif, le taux et la cause de l'écran)
    chk("géométrie : le récapitulatif de Streamlit est celui du site, ligne pour ligne (le taux et la cause de l'écran)",
        GEL.tenir("rapport/géométrie/récapitulatif", si_) and "Géométrie" in si_)

# ===================================================================== 5. les refus
print("— 5. les refus")
vide = asm("plat_ame", "V1", (["v", "profil_S"], PERSO))
vide["values"]["hS_u"] = None                               # une dimension du profilé personnalisé restée vide
corriger = asm("platine_about", "V2")
corriger["values"]["V_Ed"] = None                           # V_Ed vide (une note relue) : l'écran le refuse
impossible = asm("plat_ame_poteau", "V3")
impossible["values"]["n1_u"] = 80.0                         # au-delà de COMPTES_MAXI : le calcul n'est pas lancé


def controle_refus():
    out = []
    for nom, el, mot in (("à compléter", vide, "à compléter"), ("à corriger", corriger, "à corriger"),
                         ("calcul impossible", impossible, "calcul impossible")):
        r, pdf = note(asm("doubles_cornieres", "OK"), el)
        rep = el["values"]["id_rep"]
        if r.get("ok") or pdf is not None or rep not in r.get("erreur", "") or mot not in r.get("erreur", ""):
            out.append((nom, r.get("ok"), r.get("erreur")))
    return out


refuses = controle_refus()
chk("un assemblage à compléter, à corriger ou dont le calcul est impossible : la note est refusée, le message le nomme",
    not refuses, refuses)
r = json.loads(RT.traiter(json.dumps({"module": "assemblages", "action": "telecharger", "etat": None, "quoi": "autre"})))
chk("un autre fichier que la note est refusé avec un message", not r["ok"] and "inconnu" in r["erreur"], r)


# 3e passe (D2, reste de A9) : une pièce au-delà du tableau de l'ANB — la note la refuse avec la MÊME phrase que l'écran
# écrit sous « Calcul impossible », sans nom de classe Python (« HorsTable : »)
hors_table = asm("plat_ame", "V4", (["v", "tp_u"], "300"))


def controle_hors_table():
    """(phrase de la note, phrase de l'écran, message) — la note refusée, sa phrase entre « calcul impossible ( » et
    « ). », celle du verdict de l'écran (routeur, action « calculer »)."""
    r, pdf = note(asm("doubles_cornieres", "OK"), hors_table)
    msg = "" if r.get("ok") or pdf is not None else r.get("erreur", "")
    m = re.search(r"V4 \(Plat d'âme\) : calcul impossible \((.*)\)\. Corriger", msg)
    # (25/12/2026, lot 3 — la suite SUIT : « Calcul impossible » est le MOT de la tête ; sa raison se lit sur UNE ligne dessous, plus dans un cadre)
    res = ecran(hors_table).get("resultat", "")
    v = re.search(r'<div class="et-avis grave"><i>.*?</i><span>(.*?)</span></div>', res, re.S)
    mot = re.search(r'<span class="vd r"><i>.*?</i>Calcul impossible</span>', res, re.S)
    return (m.group(1) if m else None), (html.unescape(v.group(1)) if v and mot else None), msg


ph_note, ph_ecran, msg_ht = controle_hors_table()
chk("plat d'âme tp = 300 mm : la note est refusée par la phrase de l'écran — « V4 (Plat d'âme) : calcul impossible "
    "(plat : S355 laminé de 300 mm, au-delà du tableau 3.3 ANB (250 mm)) », sans « HorsTable »",
    ph_note == ph_ecran == "plat : S355 laminé de 300 mm, au-delà du tableau 3.3 ANB (250 mm)"
    and "HorsTable" not in msg_ht,
    (ph_note, ph_ecran, msg_ht))

# ===================================================================== 6. la garde
print("— 6. la page de garde")
r, pdf = note(asm("plat_ame", "A1"), infos={"nom": "Note <b>/RDC", "chantier": "Halle A", "indice": "C", "date": "01/12/2026"})
g = texte(pdf, 1, 1, layout=True)
chk("garde : chantier → PROJET, nom de la note → PARTIE, indice, date ; le nom du fichier dit la note entière",
    re.search(r"PROJET\s+Halle A", g) and re.search(r"PARTIE\s+Note <b>/RDC", g) and re.search(r"DATE\s+01/12/2026", g)
    and re.search(r"INDICE\s+C", g) and r["fichier"]["nom"] == C.nom_fichier("Note de calcul - Note <b>/RDC", "pdf")
    == "Note de calcul - Note -b-RDC.pdf"
    and r["fichier"]["type"] == "application/pdf", (g[:400], r["fichier"]["nom"]))
r, pdf = note(asm("plat_ame", "A1"), infos={"nom": "Halle B"})
g = texte(pdf, 1, 1, layout=True)
chk("garde : sans chantier, le nom de la note est le PROJET ; l'assemblage porte son repère (« A1 » en tête de sa note)",
    re.search(r"PROJET\s+Halle B", g) and "Halle B · A1" not in g and "A1" in texte(pdf, P1, P1), g[:300])
# (09/11/2026) TOUJOURS la note du site : sans nom ni chantier, le projet est « Assemblages » (le nom du fichier), jamais
# le « Projet » saisi dans un assemblage ; sans indice, celui d'une note neuve du site (« A »), comme les cinq autres modules
chk("infos_projet : la correspondance site → projet Streamlit (la note du site seule)",
    NA.infos_projet({"nom": "N", "chantier": "C", "indice": "B", "date": "02/02/2026"})
    == {"nom_projet": "C", "partie": "N", "date": "02/02/2026", "indice": "B"}
    and NA.infos_projet({"nom": "N"})["nom_projet"] == "N" and NA.infos_projet({})["indice"] == "A"
    and NA.infos_projet({})["nom_projet"] == "Assemblages")

# ===================================================================== 7. les conditions du navigateur
print("— 7. les conditions du navigateur")
SONDE = r"""
import builtins, json, os, sys
sys.path.insert(0, {stub!r}); sys.path.insert(1, {racine!r}); os.chdir({racine!r})
class Refus:
    def find_spec(self, nom, chemin=None, cible=None):
        r = nom.split(".")[0]
        if r in ("fontTools", "_rl_accel", "rl_accel", "streamlit", "numpy", "matplotlib", "pymupdf", "fitz", "pandas", "scipy") \
                or nom == "reportlab.lib._rl_accel":
            raise ImportError("refusé dans le navigateur : " + nom)
sys.meta_path.insert(0, Refus())
lus = set(); _open = builtins.open
def espion(f, *a, **k):
    try: lus.add(os.path.abspath(f))
    except Exception: pass
    return _open(f, *a, **k)
builtins.open = espion
from api_web import registre
registre.module("assemblages")
avant = {{os.path.abspath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None)}}
lus.clear()
from api_web import note_assemblages as NA, pdf_reunion as PR
import base64
f = NA.fichier(NA.etat_releve(), {{"nom": "relevé"}})
o = base64.b64decode(f["base64"])
mods = {{os.path.abspath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None)}}
racine = {racine!r} + os.sep
depot = sorted(os.path.relpath(x, {racine!r}) for x in (mods - avant) | lus if x.startswith(racine) and not x.endswith(".pyc"))
import PIL
print(json.dumps({{"pdf": o[:5].decode(), "pages": PR.nombre_de_pages(o), "depot": depot,
                  "polices": sorted(os.path.basename(x) for x in lus if x.endswith(".ttf")),
                  "pil": PIL.__file__, "numpy": "numpy" in sys.modules, "pymupdf": "pymupdf" in sys.modules,
                  "fonttools": "fontTools" in sys.modules}}))
"""
sys.path.insert(0, os.path.join(RACINE, "site", "web"))
import constantes_site as K  # noqa: E402  (les listes du générateur, site/web/constantes_site.py : sans charger construire.py, qui lit tous les modules)
polices = os.path.join(TMP, "polices")
os.makedirs(polices)
for f_ in K.NOTE_POLICES:
    shutil.copy(os.path.join(RACINE, "ndc_pdf", "fonts", f_), polices)
stub = os.path.join(RACINE, "site", "note_pdf")
p_ = subprocess.run([sys.executable, "-c", SONDE.format(stub=stub, racine=RACINE)], capture_output=True, text=True,
                    env={**os.environ, "NDC_FONT_DIR": polices})
try:
    S_ = json.loads(p_.stdout.strip().splitlines()[-1])
except Exception:  # noqa: BLE001
    S_ = {"erreur": p_.stderr[-800:]}
# la garde, le récapitulatif, puis les pages de CHAQUE note seule — (12/12/2026, lot NA3, le harnais SUIT) toutes en
# A3 : les pages de calcul puis le plan de principe ; comptées ici par les générateurs A3, hors du sous-processus
_releve = NA.etat_releve()["assemblages"]
n_attendu = 1 + 1 + sum(PR.nombre_de_pages(NA.module_note(el["type"]).generer_note(
    A._bilan(A._cfg(el), el)["R"], RP.infos_note(NA.infos_projet({"nom": "relevé"}), el))) for el in _releve)
chk(f"navigateur : sans fontTools, streamlit, numpy, pymupdf…, avec le Pillow factice et les six polices du paquet, la note A3 "
    f"de etat_releve ({len(_releve)} assemblages, les huit générateurs A3, le pied dans ses deux modes) se fait "
    f"({n_attendu} pages)",
    S_.get("pdf") == "%PDF-" and S_.get("pages") == n_attendu and len(_releve) == len(A.ordre()) + 1
    and S_.get("pil", "").startswith(stub)
    and S_.get("numpy") is False and S_.get("pymupdf") is False and S_.get("fonttools") is False, S_)
chk("navigateur : les polices lues sont celles du paquet de la note (construire.NOTE_POLICES)",
    S_.get("polices") and set(S_["polices"]) <= set(K.NOTE_POLICES), S_.get("polices"))
NOTES = sorted(os.path.relpath(os.path.join(d_, f_), RACINE) for d_, _s, fs in os.walk(os.path.join(RACINE, "acier", "assemblages"))
               for f_ in fs if f_ == "note.py")
# (10/12/2026) … et les générateurs A3 : le document, ses textes, sa mise en page, les développements que le moteur écrit —
# (12/12/2026, lot NA3) ceux des huit types (les classes des notes A4 restent lues par la note A3 : leur ``note.py`` aussi)
NOTES += sorted(os.path.relpath(os.path.join(d_, f_), RACINE) for d_, _s, fs in os.walk(os.path.join(RACINE, "acier", "assemblages"))
                if "__pycache__" not in d_ for f_ in fs if f_.startswith(("note_a3", "developpement")) and f_.endswith(".py"))
# (12/12/2026, le harnais SUIT) … et le gabarit A3 partagé des notes acier, dont les assemblages sont un client
NOTES += sorted(os.path.relpath(os.path.join(RACINE, "acier", "note_a3", f_), RACINE)
                for f_ in os.listdir(os.path.join(RACINE, "acier", "note_a3")) if f_.endswith(".py"))
chk(f"navigateur : la note charge les {len(NOTES)} générateurs (A4 et A3, et les développements), leur kit, le rapport de projet et la réunion (à mettre dans le paquet de la note)",
    set(NOTES + ["acier/assemblages/note_kit.py", "acier/rapport_projet.py", "acier/assemblages/schemas_peintre.py",
                 "api_web/note_assemblages.py", "api_web/pdf_reunion.py"]) <= set(S_.get("depot") or []),
    sorted(set(NOTES) - set(S_.get("depot") or [])))
print("     fichiers du dépôt chargés par la note (hors site/note_pdf) :",
      ", ".join(x for x in (S_.get("depot") or []) if not x.startswith("site/")))
arbre = ast.parse(open(os.path.join(RACINE, "acier", "rapport_projet.py"), encoding="utf-8").read())
en_tete = [n for n in arbre.body if isinstance(n, (ast.Import, ast.ImportFrom))
           and any((a.name or "").split(".")[0] in ("pymupdf", "fitz") for a in n.names)]
chk("rapport_projet n'importe pas pymupdf en tête de module (le navigateur charge sa garde et son récapitulatif)", not en_tete)

# ===================================================================== 8. mutations
print("— 8. mutations")
garde_hc = PR._hors_chaines
PR._hors_chaines = lambda corps: corps
try:
    chk("mutation : sans le masque des chaînes, la référence écrite dans un titre est renumérotée (le contrôle rougit)",
        not controle_chaines())
finally:
    PR._hors_chaines = garde_hc
garde_rn = PR._renumeroter
PR._renumeroter = lambda corps, table: corps
try:
    try:
        mut = PR.reunir([n1, n2])
        _d, ec = controle_reunion(mut, n1, n2)
        rougit = bool(ec)
    except Exception:  # noqa: BLE001 — un document illisible rougit aussi
        rougit = True
    chk("mutation : sans la renumérotation, les pages réunies ne sont plus les notes (le contrôle rougit)", rougit)
finally:
    PR._renumeroter = garde_rn
if GEO is not None:
    garde_ir = NA.info_recap
    # (NA2 : info_recap reçoit aussi le type de la note A3 — le harnais SUIT la signature)
    NA.info_recap = lambda R, T=None: {"etat": RP.etat_de(R), "eta": float(R.eta_max or 0.0), "gov": R.gov.label if R.gov else ""}
    try:
        chk("mutation : le récapitulatif de Streamlit (η du moteur seul) au lieu du taux de l'écran rougit le contrôle de la géométrie",
            not controle_geometrie(GEO)[0])
    finally:
        NA.info_recap = garde_ir


class _AutreCalcul:
    """L'aiguillage du site, sauf que la note est calculée sur des efforts majorés de 25 % : une note qui ne dirait plus
    les chiffres de l'écran."""
    def __getattr__(self, nom):
        return getattr(A, nom)

    @staticmethod
    def _bilan(cfg, el):
        el = copy.deepcopy(el)
        for k in ("V_Ed", "N_Ed"):
            if isinstance(el["values"].get(k), (int, float)):
                el["values"][k] *= 1.25
        for c in el["values"].get("combis") or []:          # (joint par éclisses : ses efforts sont ses combinaisons)
            for k in ("N", "V", "M"):
                c[k] = float(c[k]) * 1.25
        return A._bilan(cfg, el)


NA.A = _AutreCalcul()
try:
    ec, _n = controle_cas([c for c in CAS if c[1]["type"] in ("plat_ame", "platine_beton")])
    chk("mutation : une note calculée sur d'autres efforts que l'écran rougit la parité des chiffres clés (η, pièces, efforts)",
        len(ec) >= 4 and {x[1] for x in ec} >= {"η", "effort"}, ec[:3])
    ec, _n = controle_cas([c for c in CAS if c[1]["type"] == "eclisses"])
    chk("mutation : le joint par éclisses calculé sur d'autres combinaisons que l'écran rougit ses contrôles propres (η, "
        "taux des six pièces, efforts du tableau des combinaisons, taux de chaque combinaison)",
        {x[1] for x in ec} >= {"η", "pièces", "effort", "combinaison"}, ec[:4])
finally:
    NA.A = A
garde_m = NA._motif
# le _motif d'avant la 3e passe : l'erreur brute
NA._motif = lambda cfg, b: (f"calcul impossible ({b['erreur']})" if b["erreur"] else garde_m(cfg, b))
try:
    ph_n, ph_e, msg_m = controle_hors_table()
    chk("mutation : la note écrit l'erreur brute (« calcul impossible (HorsTable : plat : … ») — le contrôle du refus "
        "hors tableau rougit", not (ph_n == ph_e and "HorsTable" not in msg_m), (ph_n, ph_e))
finally:
    NA._motif = garde_m
NA._motif = lambda cfg, b: None
try:
    chk("mutation : sans les refus, une note part avec un assemblage à compléter ou à corriger (le contrôle rougit)",
        bool(controle_refus()))
finally:
    NA._motif = garde_m

# ===================================================================== 9. la note sans les taux
print("— 9. la note sans les taux (l'option de la rubrique « Options »)")
from acier.assemblages import note_kit as NK  # noqa: E402

_POURCENT = re.compile(r"\d\s?%")
_SEUIL = re.compile(r"au-(?:delà|dessus) de 100\s?%")           # un SEUIL dit en mots n'est pas un taux
# le sous-titre que la garde A4 écrivait sous « Récapitulatif des assemblages » dans une note sans les taux (retirée
# le 29/12/2026 avec la garde A4 : ces mots ne vivent plus qu'ici, pour qu'ils ne reviennent pas)
SOUS_TITRE_RECAP_A4_SANS_TAUX = "État et vérification dimensionnante de chaque assemblage"
_GRANDEUR = re.compile(r"\d+,\d+ (?:kNm/m|kNm|kN|MPa)(?![\w/])")          # une valeur et son unité (E_d, R_d, σ)
_VERDICT = re.compile(r"NON VÉRIFIÉ|À VÉRIFIER|VÉRIFIÉ")                    # chaque verdict écrit, dans l'ordre


def _plat(t):
    return re.sub(r"\s+", " ", t)


# (lot DH, étape 4, K2.5) la dernière ligne d'une interaction dans la note A3 sans les taux : « Σ ≤ 1 : OK »
_FIN_INTERACTION = re.compile(r"(?<![\w,])(?:Σ\w*|β\w+) [≤>] 1 : (NON OK|OK)\b")


def fautes_sans_taux(liste):
    """Pour chaque (nom, assemblage) : la note AVEC ses taux (par défaut) et SANS — ce qui cloche dans la seconde."""
    fautes, n = [], 0
    for nom, el in liste:
        _r0, avec = note(el)
        r1, sans = note(el, taux=False)
        if not (r1.get("ok") and avec):
            fautes.append((nom, "note refusée", r1.get("erreur")))
            continue
        n += 1
        ta, ts = _plat(texte(avec)), _plat(texte(sans))
        if len(_POURCENT.findall(ta)) < 10:
            fautes.append((nom, "la note par défaut n'a plus ses taux", len(_POURCENT.findall(ta))))
        reste = _POURCENT.findall(_SEUIL.sub("", ts))
        if reste:
            i = _POURCENT.search(_SEUIL.sub("", ts)).start()
            fautes.append((nom, "un pourcentage reste", len(reste), _SEUIL.sub("", ts)[max(0, i - 60):i + 12]))
        # (12/12/2026, le harnais SUIT) le sommaire de la garde d'un document A3 ne donne que le titre et la page :
        # le sous-titre de la ligne « Récapitulatif » n'y est plus (une information à un seul endroit). (29/12/2026,
        # étape 5 : ce sous-titre est parti du site avec la garde A4 — la suite garde ses mots, il ne doit pas revenir)
        if "η max" in ts or "η MAX" in ts or "Taux de travail" in ts or SOUS_TITRE_RECAP_A4_SANS_TAUX in ts:
            fautes.append((nom, "bandeau ou récapitulatif"))
        # (10/12/2026, le harnais SUIT) la note A3 : sa dernière ligne « η = FEd/FRd = 66,7/188,2 = 35,4 % » devient
        # « sollicitant : FEd = 66,7 kN · résistant : FRd = 188,2 kN » — les MÊMES grandeurs, plus souvent écrites avec
        # leur unité : l'ensemble est comparé, pas le nombre d'occurrences
        ga, gs = _GRANDEUR.findall(ta), _GRANDEUR.findall(ts)
        if set(ga) != set(gs):
            fautes.append((nom, "E_d / R_d", sorted(set(ga) ^ set(gs))[:4]))
        va, vs = _VERDICT.findall(ta), _VERDICT.findall(ts)
        if not va or va != vs:
            fautes.append((nom, "verdict", va[:3], vs[:3]))
        # la colonne η des tableaux de vérification dit « OK » ou « NON OK » à la place du taux (la note par défaut n'écrit
        # ces mots que dans son tableau des pinces, qui reste) : des verdicts en PLUS, et un « NON OK » sous « NON VÉRIFIÉ »
        d_mots = len(re.findall(r"\bOK\b", ts)) - len(re.findall(r"\bOK\b", ta))           # (« NON OK » compris)
        d_non = len(re.findall(r"\bNON OK\b", ts)) - len(re.findall(r"\bNON OK\b", ta))
        # la note A3 écrit OK / NON OK à droite de CHAQUE titre, avec ou sans les taux
        # (lot DH, étape 4, K2.5 — le contrôle SUIT) sans les taux, une INTERACTION finit par « Σ ≤ 1 : OK » (« Σ > 1 :
        # NON OK ») : un verdict de plus par interaction, à la place de sa valeur
        fins_ = _FIN_INTERACTION.findall(ts)
        if d_mots != len(fins_) or d_non != fins_.count("NON OK") or not re.search(r"\bOK\b", ts):
            fautes.append((nom, "verdicts A3", d_mots, d_non, len(fins_), va[:1]))
        if PR.nombre_de_pages(sans) != PR.nombre_de_pages(avec):
            fautes.append((nom, "pages", PR.nombre_de_pages(sans), PR.nombre_de_pages(avec)))
    return fautes, n


f9, n9 = fautes_sans_taux(CAS)
chk(f"sans les taux : {n9} notes (les huit configurations, conformes et non conformes) — plus un pourcentage de résultat "
    "(bandeau, tableaux, formules, calcul à la main, récapitulatif) ; E_d, R_d et leurs unités inchangés ; le verdict de tête "
    "inchangé ; la colonne η dit « OK » / « NON OK » ; même nombre de pages", n9 == len(CAS) and not f9, f9[:4])
_e9 = CAS[0][1]
chk("sans les taux : l'option cochée (« note_taux » vrai) ou absente (une note d'avant l'option) rend la MÊME note, à "
    "l'octet — la note par défaut est inchangée", note(_e9)[1] == note(_e9, taux=True)[1] != note(_e9, taux=False)[1])
_t9 = _plat(texte(note(*[c[1] for c in CAS[:3]], taux=False)[1], 2, 2))
# (NA4 7/7, suit le kit : le récapitulatif des assemblages et celui des barres ont un seul dessin, ses mots ceux des
# décisions — « TAUX », « dimensionnant : » — acier/note_a3/recapitulatif)
chk("sans les taux : le récapitulatif garde l'état et la vérification dimensionnante de chaque assemblage, sans la colonne "
    "« TAUX » (la page de garde l'annonce : « État et vérification dimensionnante de chaque assemblage »)",
    "η" not in _t9 and "TAUX" not in _t9 and not _POURCENT.search(_t9) and "NON VÉRIFIÉ" in _t9
    and "VÉRIFIÉ" in _t9.replace("NON VÉRIFIÉ", "") and _t9.count("dimensionnant : ") == 3 and "ÉTAT" in _t9, _t9[:300])
chk("sans les taux : la comparaison reste lisible — « η = 66,70 kN / 83,07 kN = 80,3 % ≤ 100 % » devient « 66,70 kN ≤ "
    "83,07 kN » ; un taux au-delà de 100 % garde son sens (« > ») ; « → 47 % », « (79 %) », « à 107,7 % » partent ; un "
    "seuil reste",
    NK.masquer_taux("η = 66,70 kN / 83,07 kN = 80,3 % ≤ 100 %") == "66,70 kN ≤ 83,07 kN"
    and NK.masquer_taux("η = 300,00 kN / 220,60 kN = 136,0 % > 100 %") == "300,00 kN > 220,60 kN"
    and NK.masquer_taux("σvm = 162 MPa ≤ 345 MPa → 47 % ; Mpl = 5,17 kNm") == "σvm = 162 MPa ≤ 345 MPa ; Mpl = 5,17 kNm"
    and NK.masquer_taux("19,8 mm pour tp = 25 mm (79 %) — conforme") == "19,8 mm pour tp = 25 mm — conforme"
    and NK.masquer_taux("béton d'ancrage à 107,7 %, hors périmètre EC3") == "béton d'ancrage, hors périmètre EC3"
    and NK.masquer_taux("Béton d'ancrage au-delà de 100 % — hors périmètre") == "Béton d'ancrage au-delà de 100 % — hors périmètre"
    and NK.verdict(True) == "OK" and NK.verdict(False) == "NON OK")
# mutations : le masque retiré des notes ; l'option qui n'atteint plus la note
# (29/12/2026, migration, étape 5 — la suite SUIT : des quatre ``note.py`` dont le masque était retiré ici, trois ne le
#  lisaient que dans leur mise en page A4, partie ; reste celui du plat d'âme, dont le bandeau est lu par la note A3)
_MODS9 = [sys.modules["acier.assemblages.poutre_poutre.plat_ame.note"]]
_garde9 = [m.masquer_taux for m in _MODS9]
for m in _MODS9:
    m.masquer_taux = lambda t: t
# (10/12/2026, le harnais SUIT) les notes A3 (doubles cornières, plat d'âme) taisent les taux par leur COMPOSITION
# (taux vide, dernière ligne « sollicitant / résistant ») : leur masque est l'option lue par le gabarit A3 partagé
# (12/12/2026 : acier/note_a3/sans_taux.py) — la retirer y ramène les pourcentages
import acier.note_a3.sans_taux as _TX9  # noqa: E402
_garde9_tx = (_TX9.masquer_taux, _TX9.sans_taux)
_TX9.masquer_taux, _TX9.sans_taux = (lambda t: t), (lambda doc: False)
try:
    fm, _n = fautes_sans_taux([CAS[0], CAS[2], CAS[12], CAS[16]])
    chk("mutation : sans le masque des textes (« = 80,3 % », « → 47 % »), des pourcentages restent dans les quatre notes "
        "(doubles cornières, plat d'âme, pied de poteau, joint par éclisses — qui hérite du gabarit du plat d'âme) — le "
        "contrôle rougit",
        {x[0] for x in fm if x[1] == "un pourcentage reste"} == {CAS[0][0], CAS[2][0], CAS[12][0], CAS[16][0]}
        and CAS[16][1]["type"] == "eclisses", fm[:3])
finally:
    for m, f in zip(_MODS9, _garde9):
        m.masquer_taux = f
    _TX9.masquer_taux, _TX9.sans_taux = _garde9_tx
_garde_st = NA.sans_taux
NA.sans_taux = lambda etat: False
try:
    fm, _n = fautes_sans_taux([CAS[0], CAS[14]])
    chk("mutation : l'option qui n'atteint plus la note (elle resterait « avec taux ») — le contrôle rougit", len(fm) >= 2, fm[:2])
finally:
    NA.sans_taux = _garde_st
chk("… et sans les mutations, il reste vert", not fautes_sans_taux([CAS[0], CAS[12]])[0])


# ---------------------------------------------------------------- la bande 95–100 % sans les taux (étape 5, S3 point 11)
import note_cas_outils as OB  # noqa: E402


def _note_a(v_kn):
    """Les doubles cornières sous V_Ed = ``v_kn`` : (leur taux en %, leur note sans les taux)."""
    el_ = asm("doubles_cornieres", "A1", (["v", "V_Ed"], v_kn))
    return ecran(el_)["resume"]["taux"], note(el_, taux=False)[1]


(t_bande, o_bande), (t_bas, o_bas) = _note_a(152), _note_a(86)
chk(f"S3 point 11 : sans les taux, un assemblage à {t_bande} % se dit et se colore comme à {t_bas} % — ni « attention », ni une autre "
    "couleur de la pastille", 95 <= t_bande <= 100 and t_bas < 95 and not OB.ecarts_bande(o_bande, o_bas), OB.ecarts_bande(o_bande, o_bas))

# ===================================================================== la parité gelée : le bilan
conclure(chk, GEL, 6)

shutil.rmtree(TMP, ignore_errors=True)
print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)

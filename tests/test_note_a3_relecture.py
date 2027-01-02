# -*- coding: utf-8 -*-
"""Relecture NA3 (13/12/2026) des notes A3 des assemblages : chaque constat corrigé a son contrôle, et chaque contrôle
ROUGIT quand on lui remet le défaut (une mutation, défaite ensuite).

    /usr/bin/python3.12 tests/test_note_a3_relecture.py

 1. Le TAUX d'un assemblage est le même partout — l'écran du site (``eta_R``), le bandeau de sa note, la vérification qui
    décide (02/01/2027 : en grand, page 1), le récapitulatif du document du site (``info_recap``) et celui du rapport de Streamlit
    (``note_a3.ligne_recap``) —, même quand une pince du Tableau 3.3 le gouverne (p1 = 150 mm > 14·t ; éclisses BM1).
 2. Toute ligne dont la formule porte un opérateur a ses valeurs remplacées (J = Σx² + Σy², Wnet = Inet/(hp/2) des
    éclisses), sauf une liste NOMMÉE et justifiée.
 3. La conclusion : le verdict et TOUTES les réserves ouvertes — chaque alerte du moteur est nommée dans la note ;
    plus de « + n autre(s) point(s) », plus d'hypothèse (« ANB belge »).
 4. La ligne « où / quoi » garde la casse d'un symbole (« mEd », « βN », « hp < 1,36·p3 »).
 5. Aucun texte n'en chevauche un autre, au caractère, hors des cas de référence : pied de poteau à la main sous un
    soulèvement (« C = 0 kN » n'est plus étiqueté, le numéro d'une tige est un obstacle) et des tirages à graine fixe
    de géométries valides.
 6. Le plan de principe n'imprime aucun texte de dessin sous 6 pt (les numéros des tiges du pied de poteau).
 7. Aucune « MPa » dans une note A3 : N/mm² partout.
 8. La page 1 dit ce qui décide : le bandeau (« η max … — dimensionnant : … ») puis la vérification, en grand (02/01/2027 : la
    dernière ligne du récapitulatif, « Taux maximal … — dimensionnant : … », la redisait).
 9. Rien de répété ni d'inutile : hypothèses sans les γ des limites ni les valeurs du calcul ; éclisses sans « Σ/limite »
    ni « fy/γM0 = 235/1 » ; aucune ligne « sans objet » ; un renvoi par numéro (« § 4 ») ; le signe moins ; pas de
    « −0 ».
10. Un vocabulaire : la poutre portée, la poutre porteuse (aucune « secondaire » ni « principale »), le groupe « Platine
    d'about » ; le sommaire de la garde nomme le mode du pied de poteau.
11. Le kit ne dépend d'aucun module client : ses seuils de couleur sont une copie NOMMÉE de ceux du site, liée ici.
12. La règle « un terme négatif élevé à une puissance s'écrit entre parenthèses » a UNE écriture
    (``acier.substitution.parentheses``, NA4 4/7 : la copie des soudures y est fondue) : la forme numérique de chaque
    substitution et les chaînes écrites à la main la suivent ; une version cassée exprès rougit.
13. NA4 (13/12/2026) : aucune ligne imprimée ne porte une valeur nue, sans formule, sans valeurs remplacées ni source
    (« limite = 48 », « ρ = 1 » seul, « Domaine : Valide », « βLf = 1 ») — sauf les grandeurs d'algorithme NOMMÉES,
    chacune avec sa phrase dans son chapitre ; défauts, exemples publiés et cas gelés des neuf variantes.
14.–16. NA4 2/7 à 4/7 : les mêmes règles sur les notes A3 des cornières d'appui, du choix de profilé et des soudures
    (aucune formule sans valeurs, aucune valeur nue, N/mm², le signe moins, les renvois numérotés, des hypothèses qui
    ne répètent pas les limites) ; les soudures : chaque réserve ouverte nommée dans la conclusion, aucun « % » sans les
    taux — croquis compris.
17. NA4 7/7 (la relecture du lot) : σ⊥, τ⊥, τ∥ écrits depuis q et le repère (n, t, e) du cordon (jamais « q·n = σ⊥·a ») ;
    la pleine pénétration d'un bout à bout « partielle » dite ; la correspondance des efforts d'un profilé avec le repère
    du joint ; un point « À VÉRIFIER » est une réserve de la conclusion, pas une hypothèse ; aucun mot du code (« (lot 8) »,
    « décision n° », « sans objet », « DEVERSEMENTCAD », « (auto) »), un article cité avec sa norme, un titre sans
    l'article de sa référence ; sous Mcr, d'où vient λcr ; chaque chapitre bloqué de l'âme dit ce qui manque ; la
    cornière sans le taux de l'autre mode, un seul symbole du jeu, |M| sans signe ; la note sans taux des cornières par
    le site ; « dimensionnant : » écrit pareil ; FEd des lieux écrit comme les chapitres ; la colonne grise des soudures
    (le plan de gorge) et d'une barre en efforts imposés (la barre et ses efforts) ; un seul récapitulatif de document."""
import importlib
import copy
import os
import random
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
os.chdir(RACINE)

import pymupdf  # noqa: E402

from acier.formats import F  # noqa: E402

from acier import registre as RG, rapport_projet as RP  # noqa: E402
from acier.assemblages import note_a3 as A3, note_a3_mots as MOTS, note_a3_plan as PL, note_a3_verdict as VD  # noqa: E402
from acier.assemblages import taux_assemblage as TAS  # noqa: E402
from acier.note_a3 import composer as CO, developpement as D, sans_taux as ST, taux as KT  # noqa: E402
from api_web import registre as REG_SITE  # noqa: E402
REG_SITE.module("assemblages")
from api_web import assemblages as A, note_assemblages as NA  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:400]}]" if info and not cond else ""))


def asm(cle, exemple=None, valeurs=None):
    el = A.nouvel_assemblage(cle, "A1")
    e = {"version": 1, "assemblages": [el], "actif": 0}
    if exemple:
        assert A.modifier(e, ["exemple"], exemple) is None, (cle, exemple)
    el = e["assemblages"][0]
    if valeurs:
        el["values"].update(valeurs)
    return el


def R_de(el):
    return A.calculer(A._cfg(el), el)[0]


def module(cle):
    return importlib.import_module(RG.trouver(cle)[1].paquet + ".note_a3")


def note(cle, R, sans=False):
    """(pdf ouvert, rendu) de la note A3 de ``R``."""
    m = module(cle)
    pdf = m.generer_note(R, {"nom_projet": "Essai", "partie": "A1", "sans_taux": sans})
    return pymupdf.open(stream=pdf, filetype="pdf"), m.dernier_rendu


def texte_calcul(d):
    """Le texte des pages de CALCUL (le plan, la dernière page, à part), espaces réduits."""
    return re.sub(r"\s+", " ", " ".join(p.get_text() for p in d[:-1]))


def sans_espaces(t):
    return re.sub(r"\s+", "", t)


class Muter:
    """Une mutation le temps d'un bloc : ``with Muter(objet, "nom", valeur): …`` — l'attribut est rétabli ensuite."""

    def __init__(self, *triplets):
        self.t = [triplets[i:i + 3] for i in range(0, len(triplets), 3)]

    def __enter__(self):
        self.avant = [(o, n, getattr(o, n)) for o, n, _v in self.t]
        for o, n, v in self.t:
            setattr(o, n, v)

    def __exit__(self, *_x):
        for o, n, v in self.avant:
            setattr(o, n, v)


# les cas de la relecture : défauts, exemples publiés à alertes, géométries hors des cas testés
DEFAUTS = [(k, None) for k in A.ordre()]
LOURDS = [("platine_beton", "BM2"), ("plat_ame_poteau", "BM3'"), ("doubles_cornieres", "BM2"), ("eclisses", "BM1"),
          ("platine_about_poteau", "BM4"), ("doubles_cornieres_poteau", "BM1'")]
NOTES = {}
for k, ex in DEFAUTS + LOURDS:
    el = asm(k, ex)
    R = R_de(el)
    for sans in (False, True):
        NOTES[(k, ex, sans)] = (R,) + note(k, R, sans)

# ===================================================================== 1. le taux d'un assemblage
print("— 1. Le taux d'un assemblage : le même à l'écran, dans la note, dans les deux récapitulatifs")
PINCE_KO = [("doubles_cornieres · p1 = 150 mm", asm("doubles_cornieres", None, {"profil_S": "HEA 450", "p1S_u": 150,
                                                                                 "LC_u": 370})),
            ("éclisses · BM1", asm("eclisses", "BM1"))]


def taux_partout(el):
    """(écran, bandeau, « Ce qui décide », site, Streamlit) — les taux, en nombres ; et les dimensionnantes. (02/01/2027, la suite SUIT :
    la vérification qui décide ouvre la note, à la place de la dernière ligne du récapitulatif ; une pince qui gouverne, le bandeau seul
    la nomme — None ici.)"""
    cle = el["type"]
    R = R_de(el)
    T = module(cle).TYPE
    ecran = A.taux(A.eta_R(R), 1)                          # (le taux de l'écran, une décimale : api_web.commun.pct)
    d, _r = note(cle, R)
    t = texte_calcul(d)
    nombre = lambda s: float(s.replace(",", "."))  # noqa: E731
    m = re.search(r"η max (\d+,\d) % — dimensionnant : (.+?) \((?:Tab|§|MSB|EC3|EN)", t)
    tete = re.search(r"Ce qui décide · .+? \d+ (.+?) (?:NON )?OK (\d+,\d) %", t)
    site, st_ = NA.info_recap(R, T), A3.ligne_recap(T, R)
    return ((ecran, nombre(m.group(1)), nombre(tete.group(2)) if tete else None, nombre(site["taux"][:-2]), nombre(st_["taux"][:-2])),
            (m.group(2), tete.group(1) if tete else None, site["gov"], st_["gov"]))


for nom_, el in PINCE_KO:
    R = R_de(el)
    (ecran, bandeau, tete, site, st_), (gov_n, gov_t, gov_s, gov_st) = taux_partout(el)
    chk(f"{nom_} : une pince NON conforme gouverne ({TAS.pince_gouverne(R).lab}) — le taux est le même à l'écran "
        f"({ecran} %), dans le bandeau, au récapitulatif du site et à celui de Streamlit ; aucune vérification ne « décide »",
        TAS.pince_gouverne(R) is not None and tete is gov_t is None and ecran == bandeau == site == st_ > round(R.eta_max * 100, 1),
        (ecran, bandeau, tete, site, st_, round(R.eta_max * 100, 1)))
    chk(f"{nom_} : … et la dimensionnante aussi (« {gov_n} »)", gov_n == gov_s == gov_st and gov_n.startswith("Géométrie"),
        (gov_n, gov_s, gov_st))
# sans pince en cause : le taux de toujours (les huit défauts)
ecarts = []
for k, _ex in DEFAUTS:
    el = asm(k)
    (ecran, bandeau, tete, site, st_), gov = taux_partout(el)
    if not (ecran == bandeau == tete == site == st_) or len(set(gov)) != 1:
        ecarts.append((k, ecran, bandeau, tete, site, st_, gov))
chk("les huit types par défaut : un seul taux et une seule dimensionnante, partout", not ecarts, ecarts[:2])
# mutation : l'ancienne règle de la note (l'η max des seules vérifications)
with Muter(VD, "taux_max", lambda R: KT.pct_vu(R.eta_max, bool(R.gov.ok) if R.gov else bool(R.verified), 1)):
    (ecran, bandeau, *_x), _g = taux_partout(PINCE_KO[0][1])
chk(f"mutation — la note reprend l'η max des seules vérifications : le bandeau écrit {bandeau} %, l'écran {ecran} % : "
    "le contrôle rougit", bandeau != ecran, (bandeau, ecran))

# ===================================================================== 2. valeurs remplacées sous chaque formule
print("— 2. Chaque formule à opérateur a ses valeurs remplacées")
# les exceptions NOMMÉES : une ligne qui ne fait que REPRENDRE une grandeur déjà substituée plus haut
SANS_VALEURS = {"FT,3 = ΣFt,Rd": "la somme des Ft,Rd de la ligne qui précède (platines d'about, tronçon en T mode 3)"}
OPERATEUR = re.compile(r"[+\-−×·/()²³√Σ]")
RENVOI = re.compile(r"\s*\(§⟨[^⟩]+⟩\)")
VARIANTES = {"doubles_cornieres": "acier.assemblages.poutre_poutre.doubles_cornieres",
             "plat_ame": "acier.assemblages.poutre_poutre.plat_ame",
             "platine_about": "acier.assemblages.poutre_poutre.platine_about",
             "eclisses": "acier.assemblages.poutre_poutre.eclisses",
             "plat_ame_poteau": "acier.assemblages.poutre_poteau.plat_ame_poteau",
             "doubles_cornieres_poteau": "acier.assemblages.poutre_poteau.doubles_cornieres_poteau",
             "platine_about_poteau": "acier.assemblages.poutre_poteau.platine_about_poteau",
             "platine_beton": "acier.assemblages.pied_poteau.platine_beton",
             "platine_beton_manuel": "acier.assemblages.pied_poteau.platine_beton.manuel"}


def vides(variantes=VARIANTES):
    """Les lignes à opérateur sans valeurs remplacées, sur le défaut et les exemples publiés de chaque variante."""
    out = []
    for v, p in variantes.items():
        M = importlib.import_module(p + ".moteur")
        DV = importlib.import_module(p + ".developpement")
        cle = v.replace("_manuel", "")
        saisies = [None]
        if not v.endswith("_manuel"):
            saisies += [{**dict(d)} for _i, _l, d in A.exemples(A.CONFIGS[cle])]
        for u in saisies:
            try:
                R = M.compute(u)
            except Exception:                               # noqa: BLE001 (un exemple d'un autre mode)
                continue
            for c, dev in D.developpements(R, DV.developpement):
                for s in D.substitutions(dev):
                    g, m, _r = D.colonnes(s)
                    g = RENVOI.sub("", g)                   # un renvoi « (§ 9) » n'est pas un opérateur (NA4)
                    if not m and " = " in g and OPERATEUR.search(g.split(" = ", 1)[1]) and g not in SANS_VALEURS:
                        out.append((v, c.key, g))
    return out


v_ = vides()
chk(f"aucune ligne à opérateur sans valeurs remplacées (défauts et exemples publiés des neuf variantes ; "
    f"exception nommée : {', '.join(SANS_VALEURS)})", not v_, sorted(set(v_))[:4])
R_EC = R_de(asm("eclisses"))
DV_EC = importlib.import_module("acier.assemblages.poutre_poutre.eclisses.developpement")
lignes_ec = {D.colonnes(s)[0]: D.colonnes(s) for c, dev in D.developpements(R_EC, DV_EC.developpement)
             for s in D.substitutions(dev)}
# (lot DH, étape 5, S3 point 10 — le harnais SUIT : « 22 300 », les milliers à l'espace fine)
chk("éclisses par défaut : « J = Σx² + Σy² = 6 × 30² + 4 × 65² = 22 300 mm² » (la note du bureau) et Wnet = Inet/(hp/2) "
    "avec Inet écrit", lignes_ec.get("J = Σx² + Σy²", ("", "", ""))[1:] == ("= 6 × 30² + 4 × 65²", "= 22\u202f300 mm²")
    and lignes_ec.get("Wnet = Inet/(hp/2)", ("", ""))[1].startswith("= ") and any(g.startswith("Inet = ") for g in lignes_ec),
    [x for x in lignes_ec.values() if x[0].startswith(("J", "Wnet", "Inet"))])
VERIFS_EC = importlib.import_module("acier.assemblages.poutre_poutre.eclisses.verifs")
M_EC = importlib.import_module("acier.assemblages.poutre_poutre.eclisses.moteur")
with Muter(VERIFS_EC, "_ligne_J", lambda w, J: VERIFS_EC.S("J = Σ(x² + y²)", "", J, "mm²", 0)):
    v_m = vides({"eclisses": VARIANTES["eclisses"]})
chk("mutation — J écrit sans valeurs (le moteur d'avant) : le contrôle rougit", bool(v_m), v_m[:1])

# ===================================================================== 3. la conclusion
print("— 3. La conclusion : le verdict et toutes les réserves ouvertes, nommées")


def alertes_absentes(k, ex, sans=False, notes=NOTES):
    R, d, rendu = notes[(k, ex, sans)]
    a4 = module(k).type_de(R).note(R, {}, "toutes") if k == "platine_beton" else module(k).TYPE.note(R, {}, "toutes")
    t = sans_espaces(texte_calcul(d))
    return [a4.alerte(a, R)[0] for a in a4.alertes_bandeau(R)
            if sans_espaces(ST.masquer(MOTS.vocabulaire(a4.alerte(a, R)[0]), sans)) not in t]


manquent, autres, hypo = [], [], []
n_alertes = 0
for (k, ex, sans), (R, d, rendu) in NOTES.items():
    n_alertes += len(R.alerts)
    manquent += [(k, ex, x) for x in alertes_absentes(k, ex, sans)]
    t = texte_calcul(d)
    if "autre(s) point(s)" in t or "points signalés" in t:
        autres.append((k, ex))
    if "ANB belge" in t or "αcc = 0,85)" in t:
        hypo.append((k, ex))
chk(f"{len(NOTES)} notes ({n_alertes} alertes du moteur) : chaque alerte est NOMMÉE dans la note (sa conclusion)",
    not manquent and n_alertes >= 20, manquent[:3])
chk("… plus de « + n autre(s) point(s) signalé(s) » ni de « sous réserve des points signalés »", not autres, autres[:3])
chk("… la conclusion ne porte plus d'hypothèse (« γM1 : ANB belge », « αcc = 0,85 »)", not hypo, hypo[:3])
R_BM2, d_bm2, rendu_bm2 = NOTES[("platine_beton", "BM2", False)]
t_bm2 = texte_calcul(d_bm2)
chk("pied de poteau BM2 : le fendage (EN 1992-4 §7.2.1.7) et la rigidité Sj,ini sont nommés — le bandeau les taisait "
    "(« + 3 autre(s) ») ; la conclusion est posée au pied de la page 1",
    "fendage" in t_bm2 and "Sj,ini" in t_bm2 and rendu_bm2.note.conclusion_posee == (1, 2), t_bm2[-400:])
with Muter(VD, "reserves", lambda a4, R: []):
    el = asm("platine_beton", "BM2")
    R = R_de(el)
    mut = {("platine_beton", "BM2", False): (R,) + note("platine_beton", R)}
    m_ = alertes_absentes("platine_beton", "BM2", notes=mut)
chk(f"mutation — une conclusion sans ses réserves : {len(m_)} alertes ne sont plus nommées, le contrôle rougit",
    len(m_) >= 3, m_)

# ===================================================================== 4. la casse d'un symbole
print("— 4. La ligne « où / quoi » garde la casse d'un symbole")
CASSE = {"mEd = ∫p·t dt": "mEd = ∫p·t dt", "βN : le cône": "βN : le cône", "hp < 1,36·p3 : k = 1": "hp < 1,36·p3 : k = 1",
         "trou de la semelle": "Trou de la semelle", "à la première colonne": "À la première colonne",
         "l'âme du poteau": "L'âme du poteau", "e1 ≥ 2d": "e1 ≥ 2d"}
chk("composer.majuscule : un mot prend sa capitale, un symbole garde sa casse (" + " ; ".join(CASSE.values()) + ")",
    all(CO.majuscule(a) == b for a, b in CASSE.items()), {a: CO.majuscule(a) for a in CASSE})
t_pb = texte_calcul(NOTES[("platine_beton", None, False)][1])
R_cpl = R_de(asm("platine_beton", "BM2"))
chk("dans les PDF : « mEd = ∫p·t dt » (pied de poteau à la main), jamais « MEd = ∫p », ni « ΒN » (bêta capitale)",
    "mEd = ∫p" in t_pb and "MEd = ∫p" not in t_pb and "ΒN" not in t_bm2, re.findall(r".{10}= ∫p.{10}", t_pb))
with Muter(CO, "majuscule", lambda t: t[:1].upper() + t[1:]):
    d_m, _r = note("platine_beton", NOTES[("platine_beton", None, False)][0])
chk("mutation — la capitale d'avant : « MEd = ∫p » revient, le contrôle rougit", "MEd = ∫p" in texte_calcul(d_m))

# ===================================================================== 5. aucun chevauchement, au caractère
print("— 5. Aucun texte n'en chevauche un autre (au caractère), hors des cas de référence")


def caracteres(page):
    out = []
    for b in page.get_text("rawdict")["blocks"]:
        for ln in b.get("lines", []):
            horiz = abs(ln["dir"][0] - 1) < 1e-3
            for s in ln["spans"]:
                sz = s["size"]
                txt = "".join(c["c"] for c in s["chars"])
                for ch in s["chars"]:
                    if not ch["c"].strip():
                        continue
                    x0, y0, x1, y1 = ch["bbox"]
                    if horiz:
                        oy, w = ch["origin"][1], x1 - x0
                        r = (x0 + 0.12 * w, oy - 0.62 * sz, x1 - 0.12 * w, oy - 0.04 * sz)
                    else:
                        w, h = x1 - x0, y1 - y0
                        r = (x0 + 0.2 * w, y0 + 0.12 * h, x1 - 0.2 * w, y1 - 0.12 * h)
                    out.append((r, id(s), txt))
    return out


def chevauchements(page):
    cs = caracteres(page)
    grille = {}
    for i, (r, _s, _t) in enumerate(cs):
        for gx in range(int(r[0] // 20), int(r[2] // 20) + 1):
            for gy in range(int(r[1] // 20), int(r[3] // 20) + 1):
                grille.setdefault((gx, gy), []).append(i)
    vus, out = set(), []
    for cell in grille.values():
        for a in range(len(cell)):
            for b in range(a + 1, len(cell)):
                i, j = cell[a], cell[b]
                if (i, j) in vus or cs[i][1] == cs[j][1]:
                    continue
                vus.add((i, j))
                ri, rj = cs[i][0], cs[j][0]
                if min(ri[2], rj[2]) - max(ri[0], rj[0]) > 0.5 and min(ri[3], rj[3]) - max(ri[1], rj[1]) > 0.5:
                    out.append((cs[i][2][:20], cs[j][2][:20]))
    return out


R_SOUL = R_de(asm("platine_beton", None, {"N_Ed": -400}))
d_soul, _r = note("platine_beton", R_SOUL)
ch_soul = chevauchements(d_soul[0]) + chevauchements(d_soul[-1])
chk("pied de poteau à la main sous un soulèvement (NEd = −400 kN) : aucun chevauchement en page 1 ni sur le plan, et "
    "pas d'étiquette « C = 0,0 kN »", not ch_soul and "C = 0,0 kN" not in d_soul[0].get_text(), ch_soul[:3])
SCH_PB = importlib.import_module("acier.assemblages.pied_poteau.platine_beton.manuel.schemas")
SCH_SC = importlib.import_module("acier.assemblages.pied_poteau.platine_beton.schemas")
numero0 = SCH_PB._numero
# (réunion de l'étape 5, 26/12/2026 — deux corrections se croisent ici. Le second audit, 24/12/2026 : avec la raideur juste d'une tige,
#  la résultante du soulèvement a bougé et son étiquette ne tombait plus sur le numéro « 4 » — le numéro d'une tige se juge désormais sur
#  une résultante de 12 kN posée à côté du numéro « 2 ». L'étape 5 du lot DH : la note range ses étiquettes ensemble (la passe commune),
#  et un effort s'y écrit au dixième.)
with Muter(SCH_SC, "compression_etiquetee", lambda R: R.C > 1e-6):
    d_m, _r = note("platine_beton", R_SOUL)
chk("mutation — « C = 0,0 kN » posée comme avant : elle se lit sur la page, le contrôle rougit", "C = 0,0 kN" in d_m[0].get_text())
R_NUM = copy.copy(R_SOUL)
R_NUM.C, R_NUM.xC, R_NUM.yC = 12.0, 225, -215
d_n, _r = note("platine_beton", R_NUM)
chk("une résultante à côté du numéro d'une tige : « C = 12,0 kN » se lit et ne le couvre pas", "C = 12,0 kN" in d_n[0].get_text() and not chevauchements(d_n[0]),
    chevauchements(d_n[0])[:2])
AVANT = (SCH_PB, "_numero", lambda t, rw, fs: (1e9, 1e9, numero0(t, rw, fs)[2]))
with Muter(*AVANT):                                     # (lot DH, étape 5 : la note range ses étiquettes ensemble)
    d_r, _r = note("platine_beton", R_NUM)
    ch_r = chevauchements(d_r[0])
with Muter(*AVANT, PL, "ranger", lambda dessin, *_a, **_k: dessin):
    d_m, _r = note("platine_beton", R_NUM)
    ch_m = chevauchements(d_m[0])
chk("le numéro d'une tige qui n'est pas un obstacle : la passe commune écarte l'étiquette — « C = 12,0 kN » ne couvre rien",
    not ch_r and "C = 12,0 kN" in d_r[0].get_text(), ch_r[:2])
chk("mutation — le même, sans la passe commune : « C = 12,0 kN » couvre le numéro « 2 », le contrôle rougit",
    bool(ch_m) and "C = 12,0 kN" in d_m[0].get_text(), ch_m[:2])
# des tirages à graine fixe, géométries que le moteur accepte (une géométrie refusée — « Configuration impossible » —
# se dessine telle quelle, NON VÉRIFIÉE : ses pièces sortent de la poutre)
TIRES = {"doubles_cornieres": dict(V_Ed=(40, 400), p1S_u=(55, 90)), "plat_ame": dict(V_Ed=(40, 400), p1_u=(55, 90)),
         "platine_about": dict(V_Ed=(40, 400)), "eclisses": dict(),
         "plat_ame_poteau": dict(V_Ed=(40, 400)), "doubles_cornieres_poteau": dict(V_Ed=(40, 400)),
         "platine_about_poteau": dict(V_Ed=(40, 400)), "platine_beton": dict(N_Ed=(-300, 1500))}
rnd = random.Random(20261213)
tirages, ch_t = 0, []
for k, champs in TIRES.items():
    for _i in range(3):
        v = {c: round(rnd.uniform(a, b), 0) for c, (a, b) in champs.items()}
        el = asm(k, None, v)
        R = R_de(el)
        if R is None or not R.get("geo_ok", True):
            continue
        tirages += 1
        d, _r = note(k, R)
        for i_ in (0, d.page_count - 1):
            c_ = chevauchements(d[i_])
            if c_:
                ch_t.append((k, v, i_ + 1, c_[:2]))
chk(f"{tirages} tirages à graine fixe (géométries valides, huit types) : aucun chevauchement en page 1 ni sur le plan",
    tirages >= 18 and not ch_t, ch_t[:2])

# ===================================================================== 6. le plan : aucun texte de dessin sous 6 pt
print("— 6. Le plan de principe : aucun texte de dessin sous 6 pt")
from acier.assemblages.poutre_poutre.doubles_cornieres.note import CART_H, M as M_PLAN  # noqa: E402
CART = M_PLAN + CART_H + 8    # le cartouche du plan (tests/test_note_a3.py, BAS_CARTOUCHE) : son texte reste en petit


def petits_plan(d):
    pg = d[-1]
    H = pg.rect.height
    return [(round(x["size"], 2), x["text"].strip()[:12]) for b in pg.get_text("dict")["blocks"]
            for ln in b.get("lines", []) for x in ln["spans"]
            if x["text"].strip() and x["size"] < 5.95 and x["bbox"][1] < H - CART]


p6 = [(k, ex, petits_plan(d)) for (k, ex, sans), (_R, d, _r) in NOTES.items() if not sans and petits_plan(d)]
chk(f"{sum(1 for k in NOTES if not k[2])} plans de principe (dont le pied de poteau, ses deux modes) : aucun texte de "
    "dessin sous 6 pt hors du cartouche", not p6, p6[:2])
with Muter(PL, "TEXTE_MIN_PT", 0.0):
    d_m, _r = note("platine_beton", NOTES[("platine_beton", None, False)][0])
chk(f"mutation — sans le plancher de 6 pt : les numéros des tiges reviennent à {petits_plan(d_m)[:1]} — le contrôle "
    "rougit", bool(petits_plan(d_m)))

# ===================================================================== 7. N/mm², jamais MPa
print("— 7. Les contraintes en N/mm², jamais en MPa")
mpa = [(k, ex, sans) for (k, ex, sans), (_R, d, _r) in NOTES.items() if "MPa" in texte_calcul(d)]
chk(f"{len(NOTES)} notes : aucune « MPa » (éclisses, pied de poteau : N/mm², comme le chapitre des limites)", not mpa,
    mpa[:3])
with Muter(D, "UNITES_A3", {}):
    d_m, _r = note("eclisses", NOTES[("eclisses", None, False)][0])
chk("mutation — l'unité du moteur imprimée telle quelle : « MPa » revient, le contrôle rougit", "MPa" in texte_calcul(d_m))

# ===================================================================== 8. ce qui décide, page 1
print("— 8. « η max … — dimensionnant : … », puis la vérification qui décide, en grand, page 1")


def sans_decision(notes):
    """Les notes dont la page 1 ne dit pas ce qui décide : le bandeau (sans pourcentage, sans les taux), puis la vérification en grand —
    sauf une pince ou une géométrie qui gouverne, que le bandeau seul nomme."""
    out = []
    for (k, ex, sans), (R, d, _r) in notes.items():
        t = re.sub(r"\s+", " ", d[0].get_text())
        if "dimensionnant : " not in t or ("η max " in t) == sans or (sans and "%" in t) or "Taux maximal" in texte_calcul(d) or \
                ("Ce qui décide · " in t) != (not TAS.pince_gouverne(R) and not TAS.alerte_gouverne(R)):
            out.append((k, ex, sans))
    return out


sans_ligne = sans_decision(NOTES)
chk(f"{len(NOTES)} notes : la page 1 dit ce qui décide — le bandeau, puis la vérification en grand (sans pourcentage, sans les taux) ; la "
    "ligne « Taux maximal … », qui le redisait, n'est plus", not sans_ligne, sans_ligne[:3])
_vrai_bloc = CO.bloc
with Muter(CO, "bloc", lambda *a, **k: _vrai_bloc(*a, **dict(k, gouverne=False))):
    _R8 = NOTES[("doubles_cornieres", None, False)][0]
    m_ = sans_decision({("doubles_cornieres", None, False): (_R8,) + note("doubles_cornieres", _R8)})
chk("mutation — aucune vérification en grand (la note d'avant) : le contrôle rougit", len(m_) == 1)

# ===================================================================== 9. rien de répété, rien d'inutile
print("— 9. Rien de répété ni d'inutile")
REPETE = (r"γM0 1,00", r"γM2 1,25", r"MS = VEd·z \+ \|MEd\| = \d", r"Iw/I = 0,\d+\)", r"Aeff = \d", r"ΣT = \d")


def repetitions_hypotheses():
    out = []
    for (k, ex, sans), (R, _d, _r) in NOTES.items():
        T = module(k).type_de(R) if k == "platine_beton" else module(k).TYPE
        for h in T.hypotheses(R):
            out += [(k, ex, x) for x in REPETE if re.search(x, h)]
    return out


r9 = repetitions_hypotheses()
chk("hypothèses : ni les γM0 / γM2 que le chapitre des limites imprime, ni une valeur que le calcul imprime (« MS = … = "
    "6,25 kNm », « Iw/I = 0,071 », « Aeff », « ΣT »)", not r9, r9[:3])
with Muter(MOTS, "segments_sobres", lambda segs: list(segs)):
    r9m = repetitions_hypotheses()
chk("mutation — les hypothèses de la note A4, telles quelles : le contrôle rougit", bool(r9m), r9m[:2])
t_ec = texte_calcul(NOTES[("eclisses", None, False)][1])
chk("éclisses : plus de « η = Σ/limite = 0,2434/1 » ni de « fy/γM0 = 235/1 » réécrit (la limite est au chapitre 1) ; "
    "la dernière ligne d'une interaction est son taux (« η = |VEd|/Veff,Rd »)",
    "Σ/limite" not in t_ec and "fy/γM0 = 235/1 " not in t_ec + " " and "η = |VEd|/Veff,Rd" in t_ec,
    re.findall(r"η = [^=]{0,30}=", t_ec)[:6])
sans_objet, renvois, moins = [], [], []
for (k, ex, sans), (_R, d, _r) in NOTES.items():
    t = texte_calcul(d)
    if "sans objet" in t.lower():
        sans_objet.append((k, ex))
    if "chapitre «" in t or "§⟨" in t:
        renvois.append((k, ex))
    m_ = re.findall(r"(?<![\w,.])-\d|\|−0\||= −0(?![,\d])", t)
    if m_:
        moins.append((k, ex, m_[:3]))
chk("aucune ligne « … sans objet » (doubles cornières et plat d'âme sur poteau, poutre non grugée)", not sans_objet,
    sans_objet)
chk("un renvoi à un autre chapitre se lit par son NUMÉRO (« (§ 4) »), plus par un titre que plusieurs chapitres "
    "portent", not renvois and "(§ " in t_ec, renvois)
chk("le signe moins partout (« −89,0 », pas « -89,0 ») et jamais « −0 »", not moins, moins[:3])

# ===================================================================== 10. un vocabulaire
print("— 10. Un vocabulaire : la poutre portée, la poutre porteuse")
mots = []
for (k, ex, sans), (_R, d, _r) in NOTES.items():
    z = sans_espaces(texte_calcul(d)).lower()
    if "secondaire" in z or "principale" in z:
        mots.append((k, ex, sans))
chk(f"{len(NOTES)} notes : ni « secondaire » ni « principale » (titres de groupe, limites, en-tête, lignes « où / "
    "quoi », dessins, réserves) — « portée » et « porteuse »", not mots, mots[:3])
t_pl = sans_espaces(texte_calcul(NOTES[("platine_about", None, False)][1]))
chk("la platine d'about poutre–poutre : son groupe s'appelle « PLATINE D'ABOUT », comme sur poteau",
    "PLATINED'ABOUT" in t_pl, re.findall(r"PLATINE\w{0,12}", t_pl)[:3])
with Muter(MOTS, "VOCABULAIRE", ()):
    d_m, _r = note("doubles_cornieres", NOTES[("doubles_cornieres", None, False)][0])
chk("mutation — sans le vocabulaire de la note : « secondaire » revient, le contrôle rougit",
    "secondaire" in sans_espaces(texte_calcul(d_m)).lower())
el_m, el_c = asm("platine_beton"), asm("platine_beton", None, {"mode": "Vérification complète EN 1993-1-8 + EN 1992-4 "
                                                                       "(grille régulière)"})
titres = [x["titre"] for x in RP.lignes_sommaire([(el_m, {}, None, 1), (el_c, {}, None, 1)])]
chk(f"le sommaire de la garde nomme le mode du pied de poteau ({' | '.join(titres)})",
    len(set(titres)) == 2 and titres[0].endswith("calcul manuel") and titres[1].endswith("vérification complète"), titres)

# ===================================================================== 11. le kit : ses seuils, une copie nommée
print("— 11. Le kit ne dépend d'aucun module client ; ses seuils de couleur sont liés à ceux du site")
from acier.garde_corps import membres as ME  # noqa: E402
grille = [x / 10000 for x in range(0, 12001, 7)] + [0.95, 1.0, 0.9499999, 1.0000001]
chk("taux.statut (copie nommée) = membres.statut (la source du site) : mêmes seuils, même bande pour chaque taux de 0 "
    "à 120 %", (KT.SEUIL_ATTENTION, KT.SEUIL_NOK) == (ME.SEUIL_ATTENTION, ME.SEUIL_NOK)
    and all(KT.statut(x) == ME.statut(x) for x in grille))
with open(os.path.join(RACINE, "acier", "note_a3", "taux.py"), encoding="utf-8") as fh:
    src = fh.read()
chk("le kit n'importe plus le paquet du garde-corps (tests/test_note_a3.py § 7 : acier.garde_corps est un client)",
    "garde_corps import" not in src and "import acier.garde_corps" not in src)
with Muter(KT, "SEUIL_ATTENTION", 0.9):
    lie = all(KT.statut(x) == ME.statut(x) for x in grille)
chk("mutation — un seuil de la copie qui dérive (0,90) : le contrôle rougit", not lie)

# ===================================================================== 12. la règle des parenthèses, UNE écriture
print("— 12. Un terme négatif élevé à une puissance : une écriture de la règle (acier.substitution.parentheses)")
from acier import substitution as SUB  # noqa: E402
from acier.soudures import formules as FS  # noqa: E402
ECHANTILLON = [(-2.377, 125.4, "**2"), (-157.9, 747.9, "**2"), (-12.5, 3.0, "**3"), (0.0, -4.25, "**2"), (-3.5, 2.0, "**1.5"),
               (-2.0, 1.0, "**4")]
EXPOSANT = {"**2": "²", "**3": "³", "**4": "⁴", "**1.5": "^1,5"}


def ecritures():
    """(forme numérique d'une substitution, la même somme écrite à la main puis passée par la règle) ; et une chaîne de
    l'écran des soudures, ses milliers séparés par une espace fine."""
    out = []
    for a, b, p in ECHANTILLON:
        s_ = SUB.Sub("x", "a" + p + " + b" + p, dict(a=("a", a), b=("b", b)), 0.0)
        main = SUB.parentheses(SUB.fmt(a) + EXPOSANT[p] + " + " + SUB.fmt(b) + EXPOSANT[p])
        out.append((SUB.numerique(s_), main))
    return out


e12 = ecritures()
attendu12 = ["(−2,377)² + 125,4²", "(−157,9)² + 747,9²", "(−12,5)³ + 3³", "0² + (−4,25)²", "(−3,5)^1,5 + 2^1,5", "(−2)⁴ + 1⁴"]
chk("la forme numérique d'une substitution et une chaîne écrite à la main suivent la même règle : "
    + " ; ".join(a for a, _b in e12), [a for a, _b in e12] == attendu12 and all(a == b for a, b in e12), e12)
chk("une chaîne de l'écran, milliers à l'espace fine : « √((−1\u202f234,56)² + 747,9²) »",
    SUB.parentheses("√(−1\u202f234,56² + 747,9²)") == "√((−1\u202f234,56)² + 747,9²)",
    SUB.parentheses("√(−1\u202f234,56² + 747,9²)"))
chk("une soustraction n'est pas un terme négatif : « 75 − 10² », « x−3² », « (a)−3² » restent tels quels",
    all(SUB.parentheses(t) == t for t in ("75 − 10²", "x−3²", "(a)−3²", "2,−3²")))
copies = []
for racine in ("acier", "api_web"):
    for d, _, fs in os.walk(racine):
        for f in fs:
            p = os.path.join(d, f)
            if f.endswith(".py") and "__pycache__" not in d and p != os.path.join("acier", "substitution.py"):
                with open(p, encoding="utf-8") as fh:
                    if re.search(r"re\.compile\([^\n]*−[^\n]*\[²³", fh.read()):
                        copies.append(p)
chk("la règle n'a pas de copie : ni « formules.parentheses » des soudures, ni une autre expression des puissances "
    "négatives dans acier/ et api_web/", not hasattr(FS, "parentheses") and not copies, copies)
with Muter(SUB, "parentheses", lambda t: t):
    e12m = ecritures()
chk("mutation — la règle cassée (sans parenthèses) : « −2,377² » revient dans les substitutions ET dans les chaînes "
    "écrites à la main, le contrôle rougit", [a for a, _b in e12m] != attendu12 and "−2,377² + 125,4²" in e12m[0], e12m[:2])
with Muter(SUB, "_PUISSANCE_NEGATIVE", re.compile(r"(?<![\w,)])(−\d[\d]*(?:,\d+)?)(?=[²³])")):
    e12m2 = ecritures()
chk("mutation — la copie des soudures d'avant le lot (² et ³ seulement) : « (−3,5)^1,5 » et « (−2)⁴ » perdent leurs "
    "parenthèses, le contrôle rougit", [a for a, _b in e12m2] != attendu12, e12m2[-2:])

# ===================================================================== 13. aucune valeur nue (NA4, 13/12/2026)
print("— 13. Aucune ligne imprimée ne porte une valeur nue, sans formule, sans valeurs remplacées ni source")
# NA4 : « limite = 48 », « ρ » seul sur sa ligne avec « = 1 », « Domaine : Valide », « βLf = 1 » — chacune a pris sa
# source (« h/tw,lim (P358, S355) »), la condition qui la donne (« VEd = 125 kN ≤ 0,5·Vpl,N,Rd : ρ = 1 »), un renvoi
# au chapitre qui la calcule (« (§ 9) »), sa formule (Ecm, zt, Aw, Iw,p, Iw,net, Φ et χ), ou a disparu. Les EXCEPTIONS
# NOMMÉES : les grandeurs sorties d'un ALGORITHME (NA3), chacune avec sa phrase, imprimée dans le même chapitre — la
# ligne « où / quoi » ou une ligne de texte — et que ce contrôle exige.
from acier.assemblages import developpement_briques as BR  # noqa: E402
from acier.note_a3.developpement import Sub as SubD, Texte as TexteD  # noqa: E402
EXCEPTIONS = {
    r"FC,Rd,[xy]|zC,[xy]": ("au centre de la bande de la paroi comprimée (FC,Rd = fjd·Ac)",),
    r"ΣFt,[xy]|ΣFt·zt,[xy]": ("Tiges réparties linéairement depuis zC", "Tiges tendues sur plusieurs rangées"),
    r"Aeff": ("Aeff : parois élargies de c, découpées par la platine",),
    r"Σleff,[12]|Mpl,[12]|FT,[12]": ("m ≤ 0 : les boulons sont sur le cordon ou le congé",),
    r"treq": ("∞ : aucune épaisseur ne suffit",),
}
# une valeur nommée qui dit d'où elle vient : une source normative ou un renvoi, ou la condition qui la donne
SOURCE = re.compile(r"\((?:[^()]*(?:P358|P398|MSB|ECCS|SCI|EN |ETA|ANB|§|Tab\.|Tableau|≤|≥|<|>)[^()]*)\)")
STATUT = re.compile(r"^[^:=<>≤≥()§\d]+ : [^\s:=<>≤≥()§\d]+$")      # « Domaine : Valide »
VALEUR_SEULE = re.compile(r"^\S+ = [−\d\s,∞]+(?: \S+)?$")         # « treq = ∞ », « βLf = 1 »
FICHIERS_GELES = {"plat_ame": "tests/ref_plat_ame.json", "plat_ame_poteau": "tests/ref_fpc.json",
                  "doubles_cornieres": "tests/ref_doubles_cornieres.json", "doubles_cornieres_poteau": "tests/ref_dcc.json",
                  "platine_about": "tests/ref_platine_about.json", "platine_about_poteau": "tests/ref_pac.json"}


def cas_imprimes(variantes=VARIANTES):
    """(variante, cas, R) : le défaut et chaque exemple publié des neuf variantes, et les cas gelés des suites du
    moteur (tests/ref_*.json)."""
    import json as _json
    for v, p in variantes.items():
        M = importlib.import_module(p + ".moteur")
        cle = v.replace("_manuel", "")
        saisies = [("défaut", None)]
        if not v.endswith("_manuel"):
            saisies += [(i, {**dict(d)}) for i, _l, d in A.exemples(A.CONFIGS[cle])]
        if v in FICHIERS_GELES:
            with open(FICHIERS_GELES[v], encoding="utf-8") as fh:
                saisies += [("gelé " + n, c["inp"]) for n, c in _json.load(fh).items()]
        for nom, u in saisies:
            try:
                R = M.compute(u)
            except Exception:                               # noqa: BLE001 (un exemple d'un autre mode)
                continue
            yield v, nom, R


def valeurs_nues(variantes=VARIANTES):
    """Les lignes de calcul imprimées qui portent une valeur nue (voir l'en-tête du §), hors exceptions nommées."""
    out, n = [], 0
    for v, nom, R in cas_imprimes(variantes):
        DV = importlib.import_module(variantes[v] + ".developpement")
        for c, dev in D.developpements(R, DV.developpement):
            textes = [dev.ou] + [x.texte for x in dev.lignes if isinstance(x, TexteD)]
            for x in dev.lignes:
                n += 1
                if isinstance(x, SubD) and not x.template:
                    sym = x.nom
                    if SOURCE.search(sym):
                        continue
                elif isinstance(x, TexteD) and (STATUT.match(x.texte) or VALEUR_SEULE.match(x.texte)):
                    sym = x.texte.split(" ", 1)[0]
                else:
                    continue
                phrases = next((ph for rx, ph in EXCEPTIONS.items() if re.fullmatch(rx, sym)), ())
                if any(ph in t for ph in phrases for t in textes):
                    continue
                out.append((v, nom, c.key, D.colonnes(x)[0] if isinstance(x, SubD) else x.texte))
    return out, n


nues, n13 = valeurs_nues()
chk(f"{n13} lignes de calcul (défauts, exemples publiés, cas gelés des neuf variantes) : aucune valeur nue — chacune a sa "
    f"formule, sa source, sa condition ou son renvoi ; exceptions nommées : {len(EXCEPTIONS)} familles de grandeurs "
    "d'algorithme, chacune avec sa phrase dans son chapitre", not nues, sorted(set(nues))[:6])
TXT13 = " | ".join(x.texte for v, _n, R in cas_imprimes({"plat_ame": VARIANTES["plat_ame"]}) if _n == "défaut"
                   for _c, dev in D.developpements(R, importlib.import_module(VARIANTES["plat_ame"] + ".developpement")
                                                    .developpement) for x in dev.lignes if isinstance(x, TexteD))
chk("plat d'âme par défaut : « VEd = 125 kN ≤ 0,5·Vpl,N,Rd : ρ = 1 », « Lj = (n1 − 1)·p1 = (3 − 1) × 55 = 110 mm ≤ "
    "15·d = 300 mm : βLf = 1 », « h/tw ≤ h/tw,lim : c ≤ h » ; plus de « Domaine : Valide »",
    all(x in TXT13 for x in ("VEd = 125 kN ≤ 0,5·Vpl,N,Rd : ρ = 1", "Lj = (n1 − 1)·p1 = (3 − 1) × 55 = 110 mm ≤ 15·d = 300 mm : "
                                                                      "βLf = 1", "h/tw ≤ h/tw,lim : c ≤ h"))
    and "Domaine" not in TXT13, TXT13[:300])
# la ligne de Lj écrite dans une ligne de texte (une ligne, comme celle qu'elle remplace) : ses valeurs remplacées,
# évaluées par l'évaluateur indépendant des tests, redonnent la longueur imprimée
sys.path.insert(0, os.path.join(RACINE, "tests"))
import note_a3_evaluateur as EV13  # noqa: E402
LJ = re.compile(r"^Lj = \(n1 − 1\)·p1 = (.+?) = ([\d ,]+) mm [≤>] 15·d = ([\d ,]+) mm : βLf = 1")
lj_faux, lj_n = [], 0
for v, nom, R in cas_imprimes({k: VARIANTES[k] for k in ("plat_ame", "doubles_cornieres", "doubles_cornieres_poteau",
                                                         "plat_ame_poteau", "platine_about", "platine_about_poteau")}):
    DV = importlib.import_module(VARIANTES[v] + ".developpement")
    for c, dev in D.developpements(R, DV.developpement):
        for x in dev.lignes:
            m = LJ.match(x.texte) if isinstance(x, TexteD) else None
            if m:
                lj_n += 1
                if abs(EV13.Expression("= " + m.group(1)).valeur() - float(m.group(2).replace(" ", "").replace(",", "."))) > 0.5:
                    lj_faux.append((v, nom, x.texte))
chk(f"les {lj_n} lignes « Lj = (n1 − 1)·p1 = … : βLf = 1 » : leurs valeurs remplacées redonnent Lj", lj_n > 0 and not lj_faux,
    lj_faux[:2])


STABILITE, REDUCTION = BR.stabilite_longueur, BR.reduction


def stabilite_na3(R, c, fyn):
    """La stabilité du grugeage telle que NA3 l'écrivait : « limite = 48 », « Domaine : Valide »."""
    out = STABILITE(R, c, fyn)
    out[1] = BR.valeur("limite", R.lim_N, "", 1)
    return out + ([TexteD("Domaine : " + R.val_N)] if R.val_N == BR.DOMAINE_VALIDE else [])


def reduction_na3(V, vpl_sym, vpl, rho, nom="ρ", saisie=None):
    """La réduction telle que NA3 l'écrivait : « ρ » seul sur sa ligne avec « = 1 ». (Lot DH, étape 4, R10 : la brique
    reçoit l'effort saisi, ``saisie``, pour écrire VEd tel que saisi — la mutation le lui passe.)"""
    out = REDUCTION(V, vpl_sym, vpl, rho, nom, saisie=saisie)
    if len(out) == 2:
        out[1] = TexteD(out[1].texte.split(" : ")[0] + " : pas de réduction")
        out.append(BR.valeur(nom, rho, "", 0))
    return out


with Muter(BR, "stabilite_longueur", stabilite_na3, BR, "reduction", reduction_na3):
    nues_m, _n = valeurs_nues({"plat_ame": VARIANTES["plat_ame"]})
formes_m = sorted({x[3] for x in nues_m})
chk(f"mutation — les lignes de NA3 rendues (« limite = 48 », « ρ = 1 » seul, « Domaine : Valide ») : {len(nues_m)} "
    f"valeurs nues ({', '.join(formes_m)}), le contrôle rougit",
    {"limite", "ρ", "Domaine : Valide"} <= set(formes_m), formes_m)

# ===================================================================== 14. les cornières d'appui (NA4 2/7)
print("— 14. Les cornières d'appui : les règles de la relecture sur leur note A3 (aucune formule sans valeurs, aucune valeur "
      "nue, N/mm², le signe moins, les renvois numérotés, des hypothèses qui ne répètent rien)")
from acier.corniere import moteur as M_CO, developpement as DV_CO, note_a3 as N3_CO, note_a3_textes as TX_CO  # noqa: E402
from acier.corniere import developpement_sections as DS_CO  # noqa: E402


def _co(**kw):
    c = M_CO.nouvelle_corniere()
    c.update(kw)
    return c


CAS_CO = [("défaut", _co()), ("équilibre", _co(mode="equilibre")), ("B", _co(configuration="B")),
          ("pivot haut", _co(mode="equilibre", yc=40)), ("ELU", _co(etat_limite="ELU", R=60)), ("a = 100", _co(a=100)),
          ("poutre B", _co(configuration="B", support="poutre", support_haut=160, support_bas=150, Y=45, dy=0)),
          ("garde", _co(Y=40, dy=0, dx=0, R=42.76, R_ELU=68.9)),
          ("grosse", _co(profil="L 250x250x35", X=150, dx=30, Y=180, dy=15, d=24, R=200, L=600, n=4, mode="equilibre"))]


def chapitres_co(R):
    """[(clé, lignes, développement)] : ce que la note imprime — les deux tableaux des ailes (NA5 : la chaîne commune, chaque
    case avec la formule de son en-tête — s, t et b, les lieux de la coupe, que la ligne sous le tableau définit —, le taux
    de chaque ligne, les lignes propres), la largeur efficace, les efforts par ancrage."""
    out = []
    for a in DS_CO.ailes(R):
        ls = []
        for g in a.groupes:
            ls += list(g.communes)
            for ln in g.lignes:
                ls += [ln.cellules[k] for k in g.colonnes if k not in DS_CO.LIEUX] + [ln.fin.eta] + list(ln.propres)
        out.append((a.cle, ls, None))
    return out + [(DV_CO.CLE_LARGEUR, DV_CO.lignes_largeur(R), None), (DV_CO.CLE_ANCRAGES, DV_CO.lignes_ancrages(R), None)]


def fautes_co(cas):
    """(lignes à opérateur sans valeurs, valeurs nues) des développements des cornières (voir les §§ 2 et 13)."""
    vides_, nues_, n_ = [], [], 0
    for nom_, c in cas:
        R = DV_CO.resultat(M_CO.verifier(c))
        for cle_, lignes_, dev_ in chapitres_co(R):
            subs_ = [x for x in lignes_ if isinstance(x, SubD)] + ([dev_.fin.eta] if dev_ else [])
            for s_ in subs_:
                g_, m_, _r = D.colonnes(s_)
                g_ = RENVOI.sub("", g_)
                if not m_ and " = " in g_ and OPERATEUR.search(g_.split(" = ", 1)[1]):
                    vides_.append((nom_, cle_, g_))
            for x in lignes_:
                n_ += 1
                if isinstance(x, SubD) and not x.template and not SOURCE.search(x.nom):
                    nues_.append((nom_, cle_, D.colonnes(x)[0]))
                elif isinstance(x, TexteD) and (STATUT.match(x.texte) or VALEUR_SEULE.match(x.texte)):
                    nues_.append((nom_, cle_, x.texte))
    return vides_, nues_, n_


vides_co, nues_co, n14 = fautes_co(CAS_CO)
chk(f"cornières ({len(CAS_CO)} cas, {n14} lignes) : aucune ligne à opérateur sans valeurs remplacées ; aucune valeur nue — "
    "une ligne reprise d'un autre chapitre dit sa valeur et le numéro du chapitre qui la calcule", not vides_co and not nues_co,
    (vides_co[:3], nues_co[:3]))
# mutation : le module W écrit sans sa formule (une valeur seule), comme une note qui recopierait le résultat
_vrai_sub = DV_CO._sub
DV_CO._sub = lambda s_, nom=None, termes=None: (SubD(s_.nom, None, {}, s_.res, s_.unit, s_.nd) if s_.nom == "W"
                                                 else _vrai_sub(s_, nom, termes))
try:
    _v, nues_m, _n = fautes_co(CAS_CO[:1])
finally:
    DV_CO._sub = _vrai_sub
chk(f"mutation — le module W écrit par sa seule valeur : {len(nues_m)} valeurs nues, le contrôle rougit",
    len(nues_m) >= 4 and all(x[2] == "W" for x in nues_m), nues_m[:3])
# les PDF : N/mm² (jamais MPa), le signe moins, jamais « −0 », chaque renvoi numéroté ; des hypothèses qui ne répètent ni
# une limite ni le coefficient de l'état limite
f14 = []
for nom_, c in CAS_CO:
    pdf_ = N3_CO.generer_note({"version": 2, "cornieres": [copy.deepcopy(c)]}, {"nom_projet": "Essai"})
    with pymupdf.open(stream=pdf_, filetype="pdf") as dd:
        t_ = " ".join(pg.get_text() for pg in dd)
    if "MPa" in t_ or re.search(r"(?<![\w,])-\d", t_) or re.search(r"−0(?![\d,])|−0,0+(?!\d)", t_) or "§?" in t_ or "§⟨" in t_:
        f14.append((nom_, re.findall(r".{20}(?:MPa|§\?|§⟨|−0(?![\d,])).{10}", t_)[:3]))
    res_ = M_CO.verifier(c)
    mat_ = res_["materiau"]
    rep_ = [h for h in TX_CO.hypotheses(res_) for v_ in (F(mat_["sigma_adm"], 1), F(mat_["tau_adm"], 1), "fy/coef", "γM0 =")
            if v_ in h]
    if rep_:
        f14.append((nom_, "hypothèse qui répète une limite", rep_[:2]))
chk(f"cornières ({len(CAS_CO)} notes) : contraintes en N/mm² (jamais MPa), le signe moins « − », jamais « −0 », chaque renvoi "
    "numéroté (« § 3 ») ; les hypothèses ne répètent ni une limite ni le coefficient de l'état limite", not f14, f14[:3])

# ===================================================================== 15. le choix de profilé (NA4 3/7)
print("— 15. Le choix de profilé : les règles de la relecture sur sa note A3 (aucune formule sans valeurs, aucune valeur nue, "
      "N/mm², le signe moins, les renvois numérotés, chaque alerte nommée, des hypothèses qui ne répètent pas les limites)")
from api_web import note_profil_a3 as N3_PR, note_profil_page as PG_PR, profil as P_PR  # noqa: E402
from acier.barre import developpement as DV_PR  # noqa: E402


def _pr(*saisies, impression="deux"):
    e_ = P_PR.etat_de([P_PR.barre_neuve()], impression=impression)
    for chemin_, valeur_ in saisies:
        if chemin_ == "profil":
            P_PR.choisir_section(e_, "profil", valeur_)
        else:
            assert P_PR.modifier(e_, chemin_.split("/"), valeur_) is None, (chemin_, valeur_)
    return e_


EFF_PR = (("mode", "efforts"), ("efforts/elu/N", "400"), ("efforts/elu/My", "45"), ("efforts/elu/Vz", "30"), ("efforts/service/N", "290"),
          ("efforts/service/My", "32"), ("efforts/service/Vz", "21"))
CAS_PR = [("défaut", _pr()), ("ELS seule", _pr(impression="historique")), ("poteau", _pr(("profil", "HEB 200"), *EFF_PR)),
          ("γM0 ≠ γM1", _pr(("profil", "HEB 200"), *EFF_PR, ("parametres/gamma_M0", "1.05"))),
          ("continue", _pr(("modele", "continue"), ("travees/+", 1))),
          ("charge au droit d'un appui", _pr(("profil", "HEA 200"), ("modele", "continue"), ("travees/0", "5"), ("travees/1", "5"),
                                             ("appuis/ss", "80"), ("appuis/c", "20"), ("cas/0/charges/+", "P"), ("cas/0/charges/1/a", "5"),
                                             ("cas/0/charges/1/v", "20"), ("cas/0/charges/1/ss", "100"))),
          ("console comprimée", _pr(("modele", "console"), ("travees/0", "3"), ("maintiens/0/-", "1"), ("cas/0/N", "50"))),
          ("S460", _pr(("nuance", "S460")))]


# les EXCEPTIONS NOMMÉES du choix de profilé : un message du moteur qui dit pourquoi une grandeur vient d'où elle vient
# (Mcr du solveur : la formule (E.1) hors de son domaine) ; une ligne de reprise dit sa valeur ET le chapitre qui la
# calcule (« λE = 93,91 (§ 6) ») — un renvoi est une source
MESSAGES_PR = ("Formule hors domaine : solveur.",)
# … et la dernière ligne d'une interaction à limite 1 : « η = Σ » — η EST la somme Σ, imprimée dans le même chapitre
# avec sa formule et ses valeurs (sans les taux, la ligne de η disparaît et Σ reste). L'exception est TENUE : la ligne Σ
# doit y être, au résultat du sollicitant de la dernière ligne.
SANS_VALEURS_PR = {"η = Σ": "une interaction à limite 1 : la somme Σ du même chapitre, au résultat du sollicitant"}


def somme_tenue(dev_, s_):
    """« η = Σ » d'une interaction : la ligne Σ est dans le chapitre, au résultat du sollicitant de la dernière ligne."""
    return (s_ is dev_.fin.eta and D.colonnes(s_)[0] in SANS_VALEURS_PR
            and any(isinstance(x, SubD) and x.nom == "Σ" and x.res == dev_.fin.ed.res for x in dev_.lignes))


def fautes_pr(cas):
    """(lignes à opérateur sans valeurs, valeurs nues) des développements du choix de profilé (voir les §§ 2 et 13)."""
    vides_, nues_, n_ = [], [], 0
    for nom_, e_ in cas:
        e_ = P_PR.normaliser(copy.deepcopy(e_))
        for el in e_["elements"]:
            R = PG_PR.resultat_note(el, P_PR.calculer(el), e_["impression"])
            for c in R.checks:
                if not c.active:
                    continue
                dev_ = DV_PR.developpement(R, c)
                for s_ in [x for x in dev_.lignes if isinstance(x, SubD)] + [dev_.fin.eta]:
                    g_, m_, _r = D.colonnes(s_)
                    g_ = RENVOI.sub("", g_)
                    if not m_ and " = " in g_ and OPERATEUR.search(g_.split(" = ", 1)[1]) and not somme_tenue(dev_, s_):
                        vides_.append((nom_, c.key, g_))
                for x in dev_.lignes:
                    n_ += 1
                    if isinstance(x, SubD) and not x.template and not SOURCE.search(x.nom):
                        nues_.append((nom_, c.key, D.colonnes(x)[0]))
                    elif (isinstance(x, TexteD) and x.texte not in MESSAGES_PR and "§⟨" not in x.texte
                          and (STATUT.match(x.texte) or VALEUR_SEULE.match(x.texte))):
                        nues_.append((nom_, c.key, x.texte))
    return vides_, nues_, n_


vides_pr, nues_pr, n15 = fautes_pr(CAS_PR)
chk(f"choix de profilé ({len(CAS_PR)} cas, {n15} lignes) : aucune ligne à opérateur sans valeurs remplacées ; aucune valeur nue "
    "— une ligne reprise d'un autre chapitre dit sa valeur et le numéro du chapitre qui la calcule ; exception nommée et tenue : "
    + ", ".join(f"« {k} » ({v})" for k, v in SANS_VALEURS_PR.items()), not vides_pr and not nues_pr,
    (vides_pr[:3], nues_pr[:3]))
_vrai_dev_pr = DV_PR.developpement
DV_PR.developpement = lambda R_, c_: (lambda d_: D.Developpement(d_.cle, d_.ou, [x for x in d_.lignes if not (
    isinstance(x, SubD) and x.nom == "Σ")], d_.fin))(_vrai_dev_pr(R_, c_))
try:
    vides_m, _n, _n2 = fautes_pr(CAS_PR[:1])
finally:
    DV_PR.developpement = _vrai_dev_pr
chk(f"mutation — la ligne Σ retirée des interactions : {len(vides_m)} ligne(s) « η = Σ » sans leur somme, le contrôle rougit",
    len(vides_m) >= 1 and all(x[2] == "η = Σ" for x in vides_m), vides_m[:3])
_vrai_sub_pr = DV_PR.sub
DV_PR.sub = lambda f_, nom=None: (SubD(DV_PR.notation(f_["symbole"]), None, {}, f_["resultat"], "")
                                  if f_["gabarit"] == "lambda_E" else _vrai_sub_pr(f_, nom))
try:
    _v, nues_m, _n = fautes_pr(CAS_PR[:1])
finally:
    DV_PR.sub = _vrai_sub_pr
chk(f"mutation — λE écrit par sa seule valeur : {len(nues_m)} valeur(s) nue(s), le contrôle rougit",
    len(nues_m) >= 1 and all(x[2] == "λE" for x in nues_m), nues_m[:3])
f15 = []
for nom_, e_ in CAS_PR:
    pdf_ = N3_PR.generer_note(copy.deepcopy(e_), {"nom_projet": "Essai"})
    with pymupdf.open(stream=pdf_, filetype="pdf") as dd:
        t_ = re.sub(r"\s+", " ", " ".join(pg.get_text() for pg in dd))
    if "MPa" in t_ or re.search(r"(?<![\w,])-\d", t_) or re.search(r"−0(?![\d,])|−0,0+(?!\d)", t_) or "§?" in t_ or "§⟨" in t_:
        f15.append((nom_, re.findall(r".{20}(?:MPa|§\?|§⟨|−0(?![\d,])|(?<![\w,])-\d).{10}", t_)[:3]))
    for rd in N3_PR.derniers_rendus:
        rv_ = P_PR.vue(rd.res, e_["impression"])
        for k_, x_ in list(rv_["methodes"].items()) + [("ame", rv_["ame"])]:
            for a_ in x_.get("alertes") or ():
                if re.sub(r"\s+", " ", DV_PR.notation(a_["message"])) not in t_:
                    f15.append((nom_, "alerte non nommée", a_["message"][:60]))
        rep_ = [h for h in rd.page.hypotheses if h.startswith(("σadm = fy", "Efforts de calcul (ELU) ; γM0")) or "γM0 = 1" in h]
        if rep_:
            f15.append((nom_, "hypothèse qui répète une limite", rep_[:2]))
chk(f"choix de profilé ({len(CAS_PR)} notes) : contraintes en N/mm² (jamais MPa), le signe moins « − », jamais « −0 », chaque "
    "renvoi numéroté (« § 3 ») ; chaque alerte du moteur nommée dans la conclusion ; les hypothèses ne répètent ni σadm ni γM0 "
    "(le chapitre 1)", not f15, f15[:3])

# ===================================================================== 16. les soudures (NA4 4/7)
print("— 16. Les soudures : les règles de la relecture sur leur note A3 (aucune formule sans valeurs, aucune valeur nue, "
      "N/mm², le signe moins, les renvois numérotés, chaque réserve nommée, aucun « % » sans les taux, des hypothèses qui ne "
      "répètent pas les limites)")
from acier.soudures import controles as CT_SO, developpement as DV_SO, etat as ET_SO, note as N3_SO  # noqa: E402
from acier.soudures import note_calcul as NC_SO, note_a3_textes as TX_SO  # noqa: E402
from api_web import commun as C_SO, soudures as S_SO  # noqa: E402


def _so_ecran(*saisies, base=None):
    e_ = base() if base else S_SO.etat_bureau()
    for ch_, v_ in saisies:
        m_ = S_SO.modifier(e_, ch_.split("/"), v_)
        assert not m_ or isinstance(m_, C_SO.Info), (ch_, v_, m_)
    return e_


def _so_gabarit(cfg, params=None, efforts=None, methode=None):
    e_ = ET_SO.nouvel_etat()
    c_ = ET_SO.nouveau_cas(cfg)
    c_["params"].update(params or {})
    c_["efforts"].update(efforts or {})
    c_["methode"].update(methode or {})
    e_["cas"] = [c_]
    return e_


_e_dbl = _so_ecran(("prereglage", "perso"))
ET_SO.cas_actif(_e_dbl)["params"]["elements"].append(copy.deepcopy(ET_SO.cas_actif(_e_dbl)["params"]["elements"][0]))
CAS_SO = [
    ("C du bureau", _so_ecran()), ("deux plats", _so_ecran(("deux_plats/mode", "symetrie"), ("efforts/Vy", "-65"))),
    ("montant CHS", _so_ecran(base=S_SO.etat_montant)), ("règle du bureau", _so_ecran(("methode/mode", "els"))),
    ("méthode simplifiée", _so_ecran(("methode/ec", "simplifiee"))),
    ("joint long", _so_gabarit("C1", {"L_rec": 1200.0, "a": 4.0, "frontaux": 0}, {"N": 600})),
    ("torseur saisi en G", _so_gabarit("C6", {"efforts_en": "G"}, {"N": 30, "Vz": 10, "T": 1})),
    ("groupe en ligne", _so_gabarit("C8", {"elements": ET_SO.nouveau_cas("C8")["params"]["elements"][:1]},
                                    {"Vy": -20, "Mx": 3, "My": 0})),
    ("cercle et segment", _so_gabarit("C8", {"elements": [{"type": "arc", "xc": 0, "yc": 0, "r": 60, "ang1": 0, "ang2": 360, "a": 4,
                                                           "cote": 1, "troncons": {"n": 3, "l": 50}},
                                                          {"type": "segment", "x1": -120, "y1": -80, "x2": 120, "y2": -80, "a": 5,
                                                           "cote": 1}]}, {"N": 20, "Vx": 10, "Vy": -30, "Mx": 2, "Mz": 1})),
    ("profilé, six efforts", _so_gabarit("C5", {"profil": "HEA 200"}, {"N": -40, "Vz": 60, "Vy": 10, "My": -25, "Mz": 3, "T": 2})),
    ("pleine pénétration", _so_gabarit("C7", {"penetration": "partielle", "p": 6})),
    ("σ⊥ plafonné en compression", _so_gabarit("C3", None, {"V": 60}, {"plafond_compression": True})),
    ("doublon", S_SO.normaliser(_e_dbl)), ("sans charge", _so_ecran(("prereglage", "c_gauche"), base=S_SO.nouvel_etat))]

# les EXCEPTIONS NOMMÉES des soudures : une grandeur sortie d'un ALGORITHME du moteur, imprimée par sa valeur AVEC sa phrase,
# dans son chapitre — et que ce contrôle exige dans la note du cas qui l'ouvre
EXCEPTIONS_SO = {DV_SO.PHRASE_ARCS: ("cercle et segment", "les inerties d'un groupe qui porte un arc : les intégrales exactes "
                                     "du moteur"),
                 "torseur saisi en G": ("torseur saisi en G", "le moment en G est celui qui est saisi : aucun transport"),
                 "(groupe.flexion)": ("groupe en ligne", "un groupe en ligne : sa direction et I0, de groupe.flexion"),
                 # (NA4 7/7) le repère du cordon au point qui gouverne : les vecteurs unitaires du moteur (cordon.Cordon) que la
                 # projection sur le plan de gorge emploie ; la correspondance des efforts d'un profilé avec le repère du joint
                 "Repère du cordon": ("C du bureau", "le repère (n, t, e) du cordon au point : les vecteurs du moteur"),
                 "Repère du joint": ("profilé, six efforts", "les efforts saisis d'un profilé dans le repère du joint"),
                 # (02/01/2027, la suite SUIT) les grandeurs nulles d'un chapitre, sur une ligne au lieu d'un calcul chacune ; que chacune
                 # est bien nulle : ``nuls_so``
                 "Nuls : ": ("C du bureau", "les grandeurs nulles d'un chapitre, réunies")}


def _so_resultat(e_):
    cas_ = ET_SO.cas_actif(e_)
    return DV_SO.resultat(cas_, ET_SO.verifier(copy.deepcopy(cas_)), NC_SO.charge_posee(cas_))


def chapitres_so(R):
    """[(clé, lignes, développement)] : les vérifications, puis le groupe, le transport, la force par mm, les contraintes."""
    if not R.checks:
        return [(DV_SO.CLE_GROUPE, DV_SO.lignes_groupe(R), None)]
    out = [(c.key, DV_SO.developpement(R, c).lignes, DV_SO.developpement(R, c)) for c in R.checks]
    return out + [(DV_SO.CLE_GROUPE, DV_SO.lignes_groupe(R), None), (DV_SO.CLE_TRANSPORT, DV_SO.lignes_transport(R), None),
                  (DV_SO.CLE_FLUX, DV_SO.lignes_flux(R), None), (DV_SO.CLE_GORGE, DV_SO.lignes_gorge(R), None)]


def fautes_so(cas):
    """(lignes à opérateur sans valeurs, valeurs nues — une ligne de texte chiffrée sans sa phrase nommée comprise) des
    développements des soudures (voir les §§ 2 et 13)."""
    vides_, nues_, n_ = [], [], 0
    for nom_, e_ in cas:
        R = _so_resultat(e_)
        for cle_, lignes_, dev_ in chapitres_so(R):
            for s_ in [x for x in lignes_ if isinstance(x, SubD)] + ([dev_.fin.eta] if dev_ else []):
                g_, m_, _r = D.colonnes(s_)
                g_ = RENVOI.sub("", g_)
                if not m_ and " = " in g_ and OPERATEUR.search(g_.split(" = ", 1)[1]):
                    vides_.append((nom_, cle_, g_))
            for x in lignes_:
                n_ += 1
                if isinstance(x, SubD) and not x.template and not SOURCE.search(x.nom):
                    nues_.append((nom_, cle_, D.colonnes(x)[0]))
                elif isinstance(x, TexteD) and not any(p_ in x.texte for p_ in EXCEPTIONS_SO) and (
                        STATUT.match(x.texte) or VALEUR_SEULE.match(x.texte) or re.search(r" = [−\d]", x.texte)):
                    nues_.append((nom_, cle_, x.texte[:60]))
    return vides_, nues_, n_


vides_so, nues_so, n16 = fautes_so(CAS_SO)
chk(f"soudures ({len(CAS_SO)} cas, {n16} lignes) : aucune ligne à opérateur sans valeurs remplacées ; aucune valeur nue — "
    "exceptions nommées (une grandeur d'algorithme, sa valeur et sa phrase) : " + " ; ".join(v[1] for v in EXCEPTIONS_SO.values()),
    not vides_so and not nues_so, (vides_so[:3], nues_so[:3]))


def nuls_so(cas):
    """(les écarts entre les grandeurs que la note dit nulles et celles que le moteur rend nulles — ses lignes, avant la réunion —, leur
    nombre)."""
    f_, n_ = [], 0
    for nom_, e_ in cas:
        R = _so_resultat(e_)
        dits_ = {(c_, m_) for c_, L_, _d in chapitres_so(R) for x in L_ if isinstance(x, TexteD) and x.texte.startswith("Nuls : ")
                 for m_ in x.texte[7:-1].split(" · ")}
        with Muter(DV_SO, "nuls_reunis", lambda L_: L_):
            vrais_ = {(c_, x.nom) for c_, L_, _d in chapitres_so(R) for x in L_ if isinstance(x, SubD) and abs(x.res) < 1e-9}
        f_ += [(nom_, sorted(dits_ ^ vrais_))] if dits_ != vrais_ else []
        n_ += len(dits_)
    return f_, n_


f16z, n16z = nuls_so(CAS_SO)
chk(f"soudures : les {n16z} grandeurs écrites « Nuls : … » sont celles que le moteur rend nulles, toutes et aucune autre", not f16z and n16z >= 10,
    f16z[:2])
with Muter(DV_SO, "resultat_a3", lambda x: "0 mm" if x.nom.startswith("xG") else D.resultat_a3(x)):
    f16zm, _n = nuls_so(CAS_SO)
chk("mutation — une abscisse xG non nulle rangée parmi les nulles : le contrôle rougit", bool(f16zm), f16zm[:1])
_vrai_sub_so = DV_SO.sub
DV_SO.sub = lambda nom, lit, t, v, res, unit="", nd=None: (DV_SO.SubLit(nom, None, {}, float(res), unit, nd, "") if nom == "J"
                                                          else _vrai_sub_so(nom, lit, t, v, res, unit, nd))
try:
    _v, nues_m, _n = fautes_so(CAS_SO[:1])
finally:
    DV_SO.sub = _vrai_sub_so
chk(f"mutation — J écrit par sa seule valeur : {len(nues_m)} valeur(s) nue(s), le contrôle rougit",
    len(nues_m) >= 1 and all(x[2] == "J" for x in nues_m), nues_m[:3])
with Muter(DV_SO, "PHRASE_ARCS", "inerties"):
    _v, nues_m2, _n = fautes_so([c_ for c_ in CAS_SO if c_[0] == "cercle et segment"])
chk(f"mutation — les inerties d'un groupe à arcs sans leur phrase : {len(nues_m2)} valeur(s) nue(s), le contrôle rougit",
    len(nues_m2) == 1 and nues_m2[0][2].startswith("Ix = "), nues_m2)


def lire_so(e_, sans=False):
    """(le texte de la note, celui de sa CONCLUSION : sous son titre, au pied de la dernière colonne)."""
    pdf_ = N3_SO.generer_note(copy.deepcopy(e_), None, {"nom_projet": "Essai", "sans_taux": sans})
    with pymupdf.open(stream=pdf_, filetype="pdf") as dd:
        titre_ = [(pg, x_["bbox"]) for pg in dd for b_ in pg.get_text("dict")["blocks"] for x_ in b_.get("lines", [])
                  if sans_espaces("".join(s_["text"] for s_ in x_["spans"])) == "CONCLUSION"]
        concl_ = " ".join(pg.get_text(clip=pymupdf.Rect(x_[0] - 4, x_[1], pg.rect.width, pg.rect.height - 40)) for pg, x_ in titre_)
        return re.sub(r"\s+", " ", " ".join(pg.get_text() for pg in dd)), re.sub(r"\s+", " ", concl_)


def pdf_so(e_, sans=False):
    return lire_so(e_, sans)[0]


def fautes_pdf_so(cas, sans=False):
    """Les fautes des PDF : MPa, le tiret pour un moins, « −0 », un renvoi sans numéro, un « % » sans les taux, une réserve
    ouverte du moteur (un contrôle qui n'est pas « ok », hors résistance) absente de la CONCLUSION, une exception nommée sans sa phrase, une hypothèse qui redit une limite (sa valeur, ou un γ ou
    un β que la limite écrit déjà)."""
    f_, n_res = [], 0
    for nom_, e_ in cas:
        t_, concl_ = lire_so(e_, sans)
        if "MPa" in t_ or re.search(r"(?<![\w,])-\d", t_) or re.search(r"−0(?![\d,])|−0,0+(?!\d)", t_) or "§?" in t_ or "§⟨" in t_:
            f_.append((nom_, re.findall(r".{20}(?:MPa|§\?|§⟨|−0(?![\d,])|(?<![\w,])-\d).{10}", t_)[:3]))
        if sans and "%" in t_:
            f_.append((nom_, "un % sans les taux", re.findall(r".{25}%", t_)[:2]))
        # une référence suivie d'une autre : « … à confirmer (§4.3.2.2(1)) (EN 1993-1-8 §4.3.2.2(1)) »
        ref2_ = r"\((?:§|EN )(?:[^()]|\([^()]*\))*\)\s*\((?:§|EN )"
        if re.search(ref2_, t_):
            f_.append((nom_, "deux références à la suite", re.findall(".{30}" + ref2_ + ".{20}", t_)[:2]))
        res_ = ET_SO.verifier(copy.deepcopy(ET_SO.cas_actif(e_)))
        R = _so_resultat(e_)
        for c_ in res_.get("controles") or []:
            if c_["etat"] == "ok" or c_["famille"] == CT_SO.RESISTANCE or (c_["famille"] == CT_SO.PIECE and R.checks):
                continue
            n_res += 1
            # une disposition NON OK : au récapitulatif, avec son verdict ; une réserve ouverte : à la conclusion ; chacune
            # UNE fois, sa référence une fois
            zone_ = t_ if c_["famille"] == CT_SO.CONSTRUCTIF and c_["etat"] == "depasse" else concl_
            dits_ = [c_.get("court") or c_["texte"], c_["texte"]]       # (sa ligne courte, ou son texte : le verdict interrompu)
            if c_.get("ref"):
                dits_ = [re.sub(r"\s*\((?:§|EN )(?:[^()]|\([^()]*\))*\)\s*$", "", x_) for x_ in dits_]
            vus_ = [sans_espaces(t_).lower().count(sans_espaces(x_).lower()) for x_ in dits_]
            if not sans and not any(sans_espaces(x_).lower() in sans_espaces(zone_).lower() for x_ in dits_):
                f_.append((nom_, "réserve non nommée", dits_[0][:60]))
            elif not sans and max(vus_) > 1:
                f_.append((nom_, "réserve écrite deux fois", dits_[0][:60], vus_))
        if not sans and res_.get("statut") != CT_SO.NON_CONFORME and "NON OK" in t_:
            f_.append((nom_, "« NON OK » dans la note de cordons qui ne sont pas non conformes", res_.get("statut")))
        for phrase_, (cas_, _p) in EXCEPTIONS_SO.items():
            if cas_ == nom_ and sans_espaces(phrase_) not in sans_espaces(t_):
                f_.append((nom_, "exception sans sa phrase", phrase_))
        if R.checks:
            cols_ = [D.colonnes(l_.sub) for l_ in DV_SO.limites(R)]
            redits_ = [c_[2][2:] for c_ in cols_] + [f"{g_} =" for c_ in cols_ for g_ in re.findall(r"[γβ][A-Za-z0-9]+", c_[0])]
            rep_ = [h for h in TX_SO.hypotheses(R) for v_ in redits_ if v_ in h]
            if rep_:
                f_.append((nom_, "hypothèse qui répète une limite", rep_[:2]))
    return f_, n_res


f16, n_res16 = fautes_pdf_so(CAS_SO)
f16s, _n = fautes_pdf_so(CAS_SO[:3] + CAS_SO[-2:], sans=True)
chk(f"soudures ({len(CAS_SO)} notes, et {len(CAS_SO[:3] + CAS_SO[-2:])} sans les taux) : N/mm² (jamais MPa), le signe moins "
    f"« − », jamais « −0 », chaque renvoi numéroté ; chaque réserve ouverte du moteur nommée dans la note ({n_res16} réserves) ; "
    "chaque exception nommée avec sa phrase ; les hypothèses ne répètent pas les limites ; sans les taux, aucun « % » — le croquis "
    "compris (ses points critiques restent marqués ◉)", not f16 and not f16s and n_res16 >= 3, (f16[:4], f16s[:3], n_res16))
with Muter(CT_SO, "reserves", lambda cs: []):
    f16m, _n = fautes_pdf_so([c_ for c_ in CAS_SO if c_[0] == "cercle et segment"])
chk(f"mutation — les réserves tues dans la conclusion : {len(f16m)} réserve(s) non nommée(s), le contrôle rougit",
    len(f16m) >= 1 and all(x[1] == "réserve non nommée" for x in f16m), f16m[:2])
with Muter(NC_SO, "_REF_FIN", re.compile(r"\s*\((?:§|EN )[^()]*\)\s*$")):
    f16m3, _n = fautes_pdf_so([c_ for c_ in CAS_SO if c_[0] == "cercle et segment"])
chk("mutation — l'expression d'avant pour la référence finale (sans parenthèse imbriquée) : « (§4.3.2.2(1)) (EN 1993-1-8 "
    "§4.3.2.2(1)) », le contrôle rougit", any(x[1] == "deux références à la suite" for x in f16m3), f16m3[:2])
_vrai_recap_so = TX_SO.recap_fin
with Muter(TX_SO, "recap_fin", lambda R_, sans_: [(NC_SO.avec_ref(c_), None) for c_ in CT_SO.reserves(R_.res.get("controles") or [])
                                                  if c_["etat"] != "depasse" and c_["famille"] == CT_SO.DONNEES]
           + _vrai_recap_so(R_, sans_)):
    f16m4, _n = fautes_pdf_so([c_ for c_ in CAS_SO if c_[0] == "cercle et segment"])
chk("mutation — la réserve ouverte aussi au récapitulatif (le récapitulatif d'avant) : écrite deux fois, le contrôle rougit",
    any(x[1] == "réserve écrite deux fois" for x in f16m4), f16m4[:2])
with Muter(TX_SO, "recap_fin", lambda R_, sans_: [(x_[0], R_.res.get("statut") == CT_SO.CONFORME) for x_ in _vrai_recap_so(R_, sans_)]):
    f16m5, _n = fautes_pdf_so([c_ for c_ in CAS_SO if c_[0] == "cercle et segment"])
chk("mutation — les dispositions d'une soudure « à vérifier » marquées NON OK : le contrôle rougit",
    any(x[1].startswith("« NON OK »") for x in f16m5), f16m5[:2])
_vraies_vues_so = TX_SO.VU.vues
with Muter(TX_SO.VU, "vues", lambda sc, taux=True, R=None: _vraies_vues_so(sc, True, R)):   # (NA4 7/7 : le plan de gorge)
    f16m2, _n = fautes_pdf_so(CAS_SO[:1], sans=True)
chk("mutation — le croquis d'une note sans les taux écrit le taux de ses points critiques : le contrôle rougit",
    any(x[1] == "un % sans les taux" for x in f16m2), f16m2[:2])

# ===================================================================== 17. la relecture de NA4 (13/12/2026)
print("— 17. La relecture de NA4 : la projection sur le plan de gorge écrite, la pleine pénétration dite, le repère du joint, "
      "les points « À VÉRIFIER » en réserves, les hypothèses sans mots du code ni redites, la ligne de Mcr, les chapitres "
      "bloqués, la comparaison des modes de la cornière, le jeu, la note sans taux des cornières, « dimensionnant »")
from acier.corniere import developpement as DV_CO, moteur as MO_CO, note_a3 as N3_CO, note_a3_textes as TX_CO  # noqa: E402
from acier.soudures import configurations as CF_SO  # noqa: E402
from api_web import corniere as S_CO, note_corniere as NCO  # noqa: E402


def circulaires(subs):
    """Les lignes de DEUX valeurs dont l'une est le résultat de la ligne multiplié ou divisé par l'autre : « σ⊥ = (q·n)/a =
    250,7/10 » où 250,7 = σ⊥·a — rien n'y est prouvé (une ligne de plus de deux valeurs, « (qx·ex + qy·ey + qz·ez)/a » avec
    e = (1 ; 0 ; 0), peut tomber sur ce rapport sans le porter)."""
    out = []
    for s_ in subs:
        vs_ = [float(v[1]) for v in s_.vals.values() if isinstance(v[1], (int, float))]
        if len(vs_) != 2:
            continue
        r_ = float(s_.res)
        for i, a_ in enumerate(vs_):
            for j, b_ in enumerate(vs_):
                if i != j and b_ and abs(r_) > 1e-12 and (abs(a_ - r_ * b_) <= 1e-9 * max(1.0, abs(a_))
                                                         or abs(a_ - r_ / b_) <= 1e-9 * max(1.0, abs(a_))):
                    out.append((s_.nom, D.colonnes(s_)[1]))
    return out


def gorges(cas):
    """(lignes circulaires, cas sans la ligne du repère) des contraintes dans le plan de gorge des cas calculés."""
    circ_, sans_rep_, n_ = [], [], 0
    for nom_, e_ in cas:
        R = _so_resultat(e_)
        if not R.checks or R.g is None or R.g.get("pleine"):
            continue
        n_ += 1
        lg_ = DV_SO.lignes_gorge(R)
        circ_ += [(nom_,) + x for x in circulaires([x for x in lg_ if isinstance(x, SubD)])]
        if not any(isinstance(x, TexteD) and x.texte.startswith("Repère du cordon") for x in lg_):
            sans_rep_.append(nom_)
    return circ_, sans_rep_, n_


circ17, sans_rep17, n_g17 = gorges(CAS_SO)
chk(f"soudures ({n_g17} cas d'angle calculés) : σ⊥, τ⊥, τ∥ écrits depuis q (§ de la force par mm) et le repère (n, t, e) du "
    "cordon que le moteur donne — aucune valeur remplacée n'est le résultat de sa ligne multiplié ou divisé par un terme",
    n_g17 >= 8 and not circ17 and not sans_rep17, (circ17[:3], sans_rep17))
with Muter(DV_SO, "repere", lambda R_: None):
    circ17m, _s, _n = gorges(CAS_SO[:2])
chk(f"mutation — la projection d'avant, « (q·n)/a = 250,7/10 » (q·n = σ⊥·a) : {len(circ17m)} ligne(s) circulaire(s), le "
    "contrôle rougit", len(circ17m) >= 6, circ17m[:2])

# la pleine pénétration d'un bout à bout « partielle » dite au chapitre des cordons ; le repère du joint d'un profilé
_R7 = _so_resultat(dict(CAS_SO)["pleine pénétration"])
_notes7 = DV_SO.notes_construction(_R7)
chk("bout à bout C7 « partielle p 6 » : le chapitre des cordons dit pourquoi il est vérifié en pleine pénétration — « p1 + p2 "
    "= 12 ≥ t = 12 mm : la pénétration est complète → … (§4.7.1) », les mots du moteur",
    any("p1 + p2 = 12 ≥ t = 12 mm" in n_ for n_ in _notes7) and "p1 + p2 = 12 ≥ t = 12 mm" in pdf_so(dict(CAS_SO)["pleine pénétration"]),
    _notes7)
with Muter(DV_SO, "notes_construction", lambda R_: []):
    _t7m = pdf_so(dict(CAS_SO)["pleine pénétration"])
chk("mutation — la note d'avant, sans la phrase du moteur : « partielle p 6 » au titre et rien qui dise la pleine pénétration, le "
    "contrôle rougit", "p1 + p2" not in _t7m and "partielle p 6" in _t7m)
_R5 = _so_resultat(dict(CAS_SO)["profilé, six efforts"])
_tr5 = DV_SO.lignes_transport(_R5)
_cor5 = ("Repère du joint (x, y dans le plan, z normale) : Fx = Vy = 10 kN · Fy = Vz = 60 kN · Fz = N = −40 kN · Mx,R = My = −25 "
         "kN·m · My,R = Mz = 3 kN·m · Mz,R = T = 2 kN·m")
_eff5 = CF_SO.construire("C5", dict(ET_SO.nouveau_cas("C5")["params"], profil="HEA 200"),
                         {"N": 1, "Vy": 2, "Vz": 3, "My": 4, "Mz": 5, "T": 6})["efforts"]
_lu5 = {("F", 0): _eff5.Vx / 1e3, ("F", 1): _eff5.Vy / 1e3, ("F", 2): _eff5.N / 1e3, ("M", 0): _eff5.Mx / 1e6,
        ("M", 1): _eff5.My / 1e6, ("M", 2): _eff5.Mz / 1e6}
_saisi5 = {"N": 1, "Vy": 2, "Vz": 3, "My": 4, "Mz": 5, "T": 6}
chk("profilé à six efforts : le transport en G commence par la correspondance des efforts saisis avec le repère du joint "
    "(« Mz » du croquis n'est pas « Mz,R ») ; la copie NOMMÉE EFFORTS_PROFIL est celle du moteur (configurations)",
    isinstance(_tr5[0], TexteD) and _tr5[0].texte == _cor5
    and all(abs(_lu5[(g_, i_)] - _saisi5[s_]) < 1e-12 for g_, i_, s_ in DV_SO.EFFORTS_PROFIL), (_tr5[:1], _lu5))
with Muter(DV_SO, "EFFORTS_PROFIL", (("F", 0, "Vz"), ("F", 1, "Vy")) + DV_SO.EFFORTS_PROFIL[2:]):
    _faux5 = [s_ for g_, i_, s_ in DV_SO.EFFORTS_PROFIL if abs(_lu5[(g_, i_)] - _saisi5[s_]) > 1e-12]
chk("mutation — la correspondance avec Vy et Vz échangés : la liaison au moteur rougit", len(_faux5) == 2, _faux5)

# les points « À VÉRIFIER » / « À confirmer » : des réserves, dans la conclusion ; les hypothèses n'en portent pas
CAS_PR17 = CAS_PR + [("PRS monosymétrique", P_PR.etat_de([dict(P_PR.barre_neuve("PRS-C"), profil="PRS", nuance="S235", travees=[28.0],
                                                                 prs={"b1": 300.0, "t1": 30.0, "hw": 1420.0, "tw": 25.0, "b2": 500.0,
                                                                      "t2": 50.0, "a": None, "bords": "oxycoupes", "nom": None},
                                                                 maintiens=[{"x": 28.0 * i / 9, "genre": "haut", "neglige": False}
                                                                            for i in range(1, 9)])]))]
MOTS_CODE = re.compile(r"\(lot \d+\)|[Dd]écision n° \d|sans objet|DEVERSEMENTCAD|\(auto\)")


def hypotheses_pr(cas):
    """(fautes, nombre de points À VÉRIFIER passés en réserves) des notes du choix de profilé : une hypothèse qui porte
    « À VÉRIFIER », un mot du code, un tiret pour un moins, un article sans sa norme (« (§ 8) »), le γ des combinaisons ;
    un point À VÉRIFIER absent de la conclusion ; un titre qui redit l'article de sa référence."""
    f_, n_ = [], 0
    for nom_, e_ in cas:
        e_ = P_PR.normaliser(copy.deepcopy(e_))
        for el_ in e_["elements"]:
            r_ = P_PR.calculer(el_)
            rv_ = P_PR.vue(r_, e_["impression"])
            hyp_, av_ = PG_PR.tri(el_, rv_)
            for h_ in hyp_:
                if "À VÉRIFIER" in h_ or "À confirmer" in h_ or MOTS_CODE.search(h_) or re.search(r"(?<![\w)])-\d", h_) \
                        or re.search(r"(?<!EN 1993-1-\d )(?<!EN 1993-1-\d)§ ?\d", h_) or h_.startswith("γG,sup = "):
                    f_.append((nom_, "hypothèse", h_[:70]))
            res_ = [t_ for t_, _r in PG_PR.reserves(el_, r_, rv_, False)]
            n_ += len(av_)
            for a_ in av_:
                if a_ not in res_:
                    f_.append((nom_, "À VÉRIFIER hors de la conclusion", a_[:70]))
            R_ = PG_PR.resultat_note(el_, r_, e_["impression"])
            for c_ in R_.checks:
                if re.search(r"\(\d+(?:\.\d+)*\(\d+\)\)$", PG_PR.titre(c_.v)):
                    f_.append((nom_, "titre qui redit son article", c_.v["titre"]))
    return f_, n_


f17h, n_av17 = hypotheses_pr(CAS_PR17)
chk(f"choix de profilé ({len(CAS_PR17)} notes, dont un PRS monosymétrique) : aucune hypothèse ne porte « À VÉRIFIER », un mot "
    f"du code (« (lot 8) », « décision n° », « sans objet », « DEVERSEMENTCAD »), un tiret pour un moins, un article sans sa "
    f"norme ni le γ des combinaisons ; chaque point « À VÉRIFIER » ({n_av17}) est une réserve de la conclusion ; aucun titre ne "
    "redit l'article de sa référence", not f17h and n_av17 >= 1, f17h[:4])
with Muter(PG_PR, "propre", lambda h, norme="": h, PG_PR, "A_VERIFIER", "§§§", PG_PR, "_TITRE_ARTICLE", re.compile(r"$^")):
    f17hm, _n = hypotheses_pr(CAS_PR17)
_genres17 = {x[2][:12] for x in f17hm}
chk(f"mutation — les hypothèses d'avant (mots du code, articles sans norme, À VÉRIFIER parmi les hypothèses, titres avec leur "
    f"article) : {len(f17hm)} faute(s), le contrôle rougit", len(f17hm) >= 5 and any("titre" in x[1] for x in f17hm), f17hm[:3])


def textes_pr(e_, sans=False):
    pdf_ = N3_PR.generer_note(copy.deepcopy(e_), {"nom_projet": "Essai", "sans_taux": sans})
    with pymupdf.open(stream=pdf_, filetype="pdf") as dd:
        return re.sub(r"\s+", " ", " ".join(pg.get_text() for pg in dd))


_t17 = textes_pr(CAS_PR[0][1])
_mcr17 = DV_PR.LIGNE_SOLVEUR
_bl17 = "Décision impossible : ss à saisir. Non saisis : ss = 0, c = 0 (borne prudente)."
_rv17 = P_PR.vue(P_PR.calculer(P_PR.normaliser(copy.deepcopy(CAS_PR[0][1]))["elements"][0]), "deux")
chk("barre par défaut : sous Mcr, la ligne qui dit d'où vient λcr (le solveur, la formule (E.1) hors domaine) au lieu de "
    "« Formule hors domaine : solveur. » ; le message du moteur est celui que la copie nomme ; chaque chapitre bloqué de l'âme "
    "(2, chacun pour les deux appuis) dit ce qui manque et la borne ; la conclusion le nomme avec les mêmes mots",
    re.sub(r"\s+", " ", _mcr17) in _t17 and "Formule hors domaine" not in _t17
    and any(DV_PR.MOT_HORS_DOMAINE in (v_.get("messages") or ()) for v_ in _rv17["methodes"]["ec3"]["verifications"])
    and _t17.count(_bl17) == 2 and "décision impossible : ss à saisir" in _t17[_t17.rfind("Réserves"):],
    (_t17.count(_bl17), _mcr17 in _t17))
with Muter(DV_PR, "blocage", lambda R_, c_: None, DV_PR, "MOT_HORS_DOMAINE", "§§§"):
    _t17m = textes_pr(CAS_PR[0][1])
chk("mutation — les chapitres bloqués d'avant (le seul chapitre « âme sous la réaction » dit ce qui manque) et le message "
    "« Formule hors domaine : solveur. » : le contrôle rougit", _t17m.count(_bl17) < 2 and "Formule hors domaine" in _t17m,
    _t17m.count(_bl17))

# la cornière : le taux de l'AUTRE mode n'est plus au récapitulatif ; le jeu a un seul symbole ; |M| sans signe ; (auto)
CAS_CO17 = CAS_CO + [("équilibre, ancrage bas", _co(mode="equilibre", Y=50))]


def fautes_co17(cas):
    f_ = []
    for nom_, c_ in cas:
        res_ = MO_CO.verifier(c_)
        R_ = DV_CO.resultat(res_)
        taux_ = {KT.pct_vu(v_["taux"], v_["ok"]) for v_ in res_["verifications"] if v_.get("taux") is not None}
        for t_, _v in TX_CO.recap_fin(res_, False):
            for p_ in re.findall(r"[\d ,]+ %", t_):
                if p_.strip() not in taux_:
                    f_.append((nom_, "un taux du récapitulatif qu'aucun chapitre ne calcule", t_[:60]))
        for k_, ls_ in DV_CO._chapitres(R_):
            for s_ in ls_:
                g_, m_, _r = D.colonnes(s_[1])
                if re.search(r"\b[XY]j\b", g_ + m_) or m_.startswith("= |−"):
                    f_.append((nom_, "jeu Xj/Yj ou |−M|", g_[:30], m_[:30]))
        if any("(auto)" in TX_CO.texte(a_["message"]) for a_ in res_["avertissements"]):
            f_.append((nom_, "(auto)"))
    return f_


f17c = fautes_co17(CAS_CO17)
chk(f"cornières ({len(CAS_CO17)} cas) : chaque taux du récapitulatif est celui d'un chapitre (le taux de l'autre mode n'y est "
    "plus) ; un seul symbole pour le jeu (Δx, Δy) ; |M| sans signe dans σ ; « (par défaut) », pas « (auto) »", not f17c, f17c[:3])
_vrai_fin_co = TX_CO.recap_fin


def _fin_avant(res_, sans_):
    cp_ = res_.get("comparaison")
    avant_ = [] if cp_ is None or sans_ else [(f"Équilibre, en information : taux maximal {KT.pct_vu(cp_['taux_max'], True)} — "
                                               f"{cp_['gouvernant']['nom']}", None)]
    return avant_ + _vrai_fin_co(res_, sans_)


with Muter(TX_CO, "recap_fin", _fin_avant, DV_CO, "JEUX", {}):
    f17cm = fautes_co17(CAS_CO17)
chk(f"mutation — le récapitulatif d'avant (le taux de l'autre mode) et les jeux Xj, Yj : {len(f17cm)} faute(s), le contrôle "
    "rougit", any("récapitulatif" in x[1] for x in f17cm) and any("jeu" in x[1] for x in f17cm), f17cm[:3])


def corniere_site_sans_taux():
    r_ = NCO.fichier(S_CO.nouvel_etat(), {"nom": "Essai", "sans_taux": True})
    import base64
    with pymupdf.open(stream=base64.b64decode(r_["base64"]), filetype="pdf") as dd:
        return " ".join(pg.get_text() for pg in dd)


chk("cornière : la note du site sans les taux n'a aucun « % » (le routeur transmet l'option, comme les barres et les soudures)",
    "%" not in corniere_site_sans_taux())
_vraie_infos = NCO.infos_doc
with Muter(NCO, "infos_doc", lambda e_, i_: {k_: v_ for k_, v_ in _vraie_infos(e_, i_).items() if k_ != "sans_taux"}):
    _t17s = corniere_site_sans_taux()
chk("mutation — le routeur d'avant, qui perdait l'option : des « % » dans la note « sans les taux », le contrôle rougit", "%" in _t17s)

# « dimensionnant » : la capitale, puis « · » devant le lieu, dans les quatre modules
def _lu17():
    """La dimensionnante que le bandeau imprime."""
    return re.search(r"dimensionnant : .{1,90}", pdf_so(CAS_SO[0][1])).group(0)


_dim17 = _lu17()
chk("soudures : « η max … — dimensionnant : Contrainte de comparaison · haut, gauche, bout libre » (la capitale et « · », "
    "comme les cornières et les barres)", re.search(r"dimensionnant : [A-ZÉ][^,·]+ · ", _dim17) is not None, _dim17)
with Muter(TX_SO, "dimensionnant", lambda R_: "contrainte de comparaison, haut, gauche, bout libre"):
    _dim17m = _lu17()
chk("mutation — l'écriture d'avant (minuscule, virgules) : le contrôle rougit", re.search(r"dimensionnant : [A-ZÉ][^,·]+ · ", _dim17m) is None)

# le tableau des lieux de l'âme écrit FEd comme les chapitres (quatre chiffres significatifs)
_lieux17 = PG_PR.chapitre_lieux(_rv17["ame"], False).lignes[0].lignes
chk("barre par défaut : le tableau des lieux écrit FEd = 44,46 kN, comme les chapitres de l'âme (et non 44,5)",
    all(l_[1] == D.fmt(L_["F_Ed"]) + " kN" for l_, L_ in zip(_lieux17, _rv17["ame"]["lieux"])) and _lieux17[0][1] == "44,46 kN",
    [l_[1] for l_ in _lieux17])


# la colonne grise : le croquis des soudures sur toute sa largeur, l'élévation de la pièce soudée ; la barre et ses efforts au-dessus de
# la section d'une barre en efforts imposés. (02/01/2027, la suite SUIT : le plan de gorge au point qui gouverne, sous le croquis depuis le
# 13/12/2026, est dans la vérification qui décide, avec les formules qui le lisent ; les données en tableau ont pris sa place.)
from acier.note_a3 import recapitulatif as RC_  # noqa: E402
from acier.soudures import note_a3_vues as VU_SO  # noqa: E402
from api_web import note_profil_vues as VU_PR  # noqa: E402


def parts17():
    """({soudure: (titres des vues de la colonne grise, la plus étroite en part de la colonne, chapitres qui portent un dessin)},
    (titres, part de la hauteur de la colonne que les dessins occupent) de la barre en efforts imposés)."""
    so_ = {}
    for nom_ in ("C du bureau", "profilé, six efforts", "montant CHS", "cercle et segment"):
        N3_SO.generer_note(copy.deepcopy(dict(CAS_SO)[nom_]), None, {"nom_projet": "Essai"})
        n_ = N3_SO.derniers_rendus[0].note
        so_[nom_] = ([p_["titre"] for p_ in n_.dessins_poses], round(min(p_["w"] for p_ in n_.dessins_poses) / n_.colonne_grise[2], 2),
                     [f_["cle"] for f_ in n_.figures_posees if f_["h"] > 120])
    N3_PR.generer_note(copy.deepcopy(dict(CAS_PR)["poteau"]), {"nom_projet": "Essai"})
    n_ = N3_PR.derniers_rendus[0].note
    return so_, ([p_["titre"] for p_ in n_.dessins_poses], sum(p_["h"] for p_ in n_.dessins_poses) / n_.colonne_grise[3])


so17, pr17 = parts17()
chk("les dessins d'une soudure : le croquis (et l'élévation de la pièce : " + ", ".join(k for k, v in so17.items() if len(v[0]) > 1)
    + ") sur toute la largeur de la colonne grise ; le plan de gorge au point qui gouverne (σ⊥, τ⊥, τ∥ et la gorge a) dans la vérification "
    f"qui décide ; la barre en efforts imposés : la barre et ses efforts au-dessus de la section ({pr17[1]:.2f} de la colonne)",
    all(v[0][0].startswith("Croquis") or "Élévation" in v[0] for v in so17.values()) and [len(v[0]) for v in so17.values()] == [1, 2, 2, 1]
    and all(v[1] >= 0.94 and v[2] == ["comparaison"] for v in so17.values())
    and pr17[0] == [VU_PR.TITRE_EFFORTS, VU_PR.TITRE_SECTION] and pr17[1] >= 0.75, (so17, pr17))
_vraies_vues_pr = VU_PR.vues
with Muter(VU_SO, "a_une_gorge", lambda R_: False, VU_PR, "vues", lambda el, r: _vraies_vues_pr(el, r)[-1:]):
    so17m, pr17m = parts17()
chk(f"mutation — la note d'avant (aucun plan de gorge, la section seule : {pr17m[1]:.2f} de la colonne) : le contrôle rougit",
    not so17m["C du bureau"][2] and pr17m[1] < 0.75, (so17m, pr17m))

# le récapitulatif d'un document : UN dessin (le kit), les mêmes mots pour les assemblages et les barres — et (13/12/2026)
# pour les cornières et les soudures, qui en ont un à plusieurs éléments ; un document d'un élément n'en a plus (le
# récapitulatif de chaque module est lu sur un document de DEUX éléments : sa page 2)


def recaps17():
    import base64
    a_ = NA.fichier({"version": 1, "assemblages": [asm("plat_ame"), asm("doubles_cornieres")], "actif": 0}, {"nom": "Essai"})
    b_ = copy.deepcopy(CAS_PR[0][1])
    b_["elements"].append(dict(copy.deepcopy(b_["elements"][0]), nom="B2"))
    s_ = S_SO.etat_bureau()
    s_["cas"].append(dict(copy.deepcopy(S_SO.etat_montant()["cas"][0]), nom="S2"))
    pdfs_ = [base64.b64decode(a_["base64"]), N3_PR.generer_note(b_, {"nom_projet": "Essai"}),
             N3_CO.generer_note({"version": 2, "cornieres": [M_CO.nouvelle_corniere(), dict(M_CO.nouvelle_corniere(), nom="C2")]},
                                {"nom_projet": "Essai"}),
             N3_SO.generer_document(s_, {"nom_projet": "Essai"})]
    out_ = []
    for pdf_ in pdfs_:
        with pymupdf.open(stream=pdf_, filetype="pdf") as dd:
            out_.append(re.sub(r"\s+", " ", dd[1].get_text()))
    return out_


def mots17(t_):
    return [m_ for m_ in ("T A U X", "É T A T", "N °") if m_ in t_] + (["dimensionnant :"] if "dimensionnant :" in t_ else [])


r17 = recaps17()
chk("récapitulatif des documents : un seul dessin (acier/note_a3/recapitulatif) — les assemblages, les barres, les cornières et "
    "les soudures (deux éléments chacun) ont les mêmes en-têtes (N°, TAUX, ÉTAT) et « dimensionnant : », plus « η MAX » ni "
    "« dimensionnante : »", all(mots17(t_) == ["T A U X", "É T A T", "N °", "dimensionnant :"] for t_ in r17)
    and not any("η MAX" in t_ or "dimensionnante :" in t_ for t_ in r17), [t_[:160] for t_ in r17])
with Muter(RC_, "TAUX", "TAUX DE TRAVAIL"):
    r17m = recaps17()
chk("mutation — l'en-tête du kit changé : les quatre récapitulatifs changent ensemble (une source), le contrôle d'en-tête rougit",
    all("T A U X D E T R A V A I L" in t_ for t_ in r17m))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)

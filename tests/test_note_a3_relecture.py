# -*- coding: utf-8 -*-
"""Relecture NA3 (13/12/2026) des notes A3 des assemblages : chaque constat corrigé a son contrôle, et chaque contrôle
ROUGIT quand on lui remet le défaut (une mutation, défaite ensuite).

    /usr/bin/python3.12 tests/test_note_a3_relecture.py

 1. Le TAUX d'un assemblage est le même partout — l'écran du site (``eta_R``), le bandeau de sa note, la dernière ligne
    du récapitulatif, le récapitulatif du document du site (``info_recap``) et celui du rapport de Streamlit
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
 8. Le récapitulatif finit par « Taux maximal … — dimensionnant : … » (style du 10/12/2026), « Dimensionnant : … »
    sans les taux.
 9. Rien de répété ni d'inutile : hypothèses sans les γ des limites ni les valeurs du calcul ; éclisses sans « Σ/limite »
    ni « fy/γM0 = 235/1 » ; aucune ligne « sans objet » ; un renvoi par numéro (« § 4 ») ; le signe moins ; pas de
    « −0 ».
10. Un vocabulaire : la poutre portée, la poutre porteuse (aucune « secondaire » ni « principale »), le groupe « Platine
    d'about » ; le sommaire de la garde nomme le mode du pied de poteau.
11. Le kit ne dépend d'aucun module client : ses seuils de couleur sont une copie NOMMÉE de ceux du site, liée ici.
12. La règle « un terme négatif élevé à une puissance s'écrit entre parenthèses » : le moteur des substitutions et
    les soudures écrivent la même chose (deux écritures liées par ce test).
13. NA4 (13/12/2026) : aucune ligne imprimée ne porte une valeur nue, sans formule, sans valeurs remplacées ni source
    (« limite = 48 », « ρ = 1 » seul, « Domaine : Valide », « βLf = 1 ») — sauf les grandeurs d'algorithme NOMMÉES,
    chacune avec sa phrase dans son chapitre ; défauts, exemples publiés et cas gelés des neuf variantes."""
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
    return importlib.import_module(RG.trouver(cle)[1].dossier + ".note_a3")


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
PINCE_KO = [("doubles_cornieres · p1 = 150 mm", asm("doubles_cornieres", None, {"prof_S": "HEA 450", "p1S_u": 150,
                                                                                 "LC_u": 370})),
            ("éclisses · BM1", asm("eclisses", "BM1"))]


def taux_partout(el):
    """(écran, bandeau, fin du récapitulatif, site, Streamlit) — les taux, en nombres ; et les dimensionnantes."""
    cle = el["type"]
    R = R_de(el)
    T = module(cle).TYPE
    ecran = A.taux(A.eta_R(R), 1)                          # (le taux de l'écran, une décimale : api_web.commun.pct)
    d, _r = note(cle, R)
    t = texte_calcul(d)
    nombre = lambda s: float(s.replace(",", "."))  # noqa: E731
    bandeau = nombre(re.search(r"η max (\d+,\d) %", t).group(1))
    fin = nombre(re.search(r"Taux maximal (\d+,\d) %", t).group(1))
    site, st_ = NA.info_recap(R, T), A3.ligne_recap(T, R)
    return ((ecran, bandeau, fin, nombre(site["taux"][:-2]), nombre(st_["taux"][:-2])),
            (re.search(r"Taux maximal \d+,\d % — dimensionnant : (.+?) (?:NON )?OK", t).group(1), site["gov"], st_["gov"]))


for nom_, el in PINCE_KO:
    R = R_de(el)
    (ecran, bandeau, fin, site, st_), (gov_n, gov_s, gov_st) = taux_partout(el)
    chk(f"{nom_} : une pince NON conforme gouverne ({TAS.pince_gouverne(R).lab}) — le taux est le même à l'écran "
        f"({ecran} %), dans le bandeau, à la fin du récapitulatif, au récapitulatif du site et à celui de Streamlit",
        TAS.pince_gouverne(R) is not None and ecran == bandeau == fin == site == st_ > round(R.eta_max * 100, 1),
        (ecran, bandeau, fin, site, st_, round(R.eta_max * 100, 1)))
    chk(f"{nom_} : … et la dimensionnante aussi (« {gov_n} »)", gov_n == gov_s == gov_st and gov_n.startswith("Géométrie"),
        (gov_n, gov_s, gov_st))
# sans pince en cause : le taux de toujours (les huit défauts)
ecarts = []
for k, _ex in DEFAUTS:
    el = asm(k)
    (ecran, bandeau, fin, site, st_), gov = taux_partout(el)
    if not (ecran == bandeau == fin == site == st_) or len(set(gov)) != 1:
        ecarts.append((k, ecran, bandeau, fin, site, st_, gov))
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
chk("éclisses par défaut : « J = Σx² + Σy² = 6 × 30² + 4 × 65² = 22300 mm² » (la note du bureau) et Wnet = Inet/(hp/2) "
    "avec Inet écrit", lignes_ec.get("J = Σx² + Σy²", ("", "", ""))[1:] == ("= 6 × 30² + 4 × 65²", "= 22300 mm²")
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
    "(« + 3 autre(s) ») ; la conclusion est posée sous le récapitulatif",
    "fendage" in t_bm2 and "Sj,ini" in t_bm2 and rendu_bm2.note.conclusion_posee is not None, t_bm2[-400:])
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
    "pas d'étiquette « C = 0 kN »", not ch_soul and "C = 0 kN" not in d_soul[0].get_text(), ch_soul[:3])
SCH_PB = importlib.import_module("acier.assemblages.pied_poteau.platine_beton.manuel.schemas")
SCH_SC = importlib.import_module("acier.assemblages.pied_poteau.platine_beton.schemas")
numero0 = SCH_PB._numero
with Muter(SCH_SC, "compression_etiquetee", lambda R: R.C > 1e-6,
           SCH_PB, "_numero", lambda t, rw, fs: (1e9, 1e9, numero0(t, rw, fs)[2])):
    d_m, _r = note("platine_beton", R_SOUL)
    ch_m = chevauchements(d_m[0])
chk("mutation — les étiquettes d'avant (« C = 0 kN » posée, le numéro d'une tige qui n'est pas un obstacle) : « C = 0 "
    "kN » couvre le numéro « 4 », le contrôle rougit", bool(ch_m) and "C = 0 kN" in d_m[0].get_text(), ch_m[:2])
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

# ===================================================================== 8. la dernière ligne du récapitulatif
print("— 8. « Taux maximal … — dimensionnant : … » ferme le récapitulatif")
sans_ligne = []
for (k, ex, sans), (R, d, _r) in NOTES.items():
    t = texte_calcul(d)
    attendu = "Dimensionnant : " if sans else "Taux maximal "
    if attendu not in t or (sans and re.search(r"Dimensionnant : [^%]*%", t)):
        sans_ligne.append((k, ex, sans))
chk(f"{len(NOTES)} notes : la ligne « Taux maximal … — dimensionnant : … » (« Dimensionnant : … » sans les taux, sans "
    "pourcentage) ferme le récapitulatif", not sans_ligne, sans_ligne[:3])
with Muter(VD, "recap_fin", lambda T, R, sans, num=None: [("Pinces et entraxes (EN 1993-1-8 Tab. 3.3)", True, num or "")]):
    d_m, _r = note("doubles_cornieres", NOTES[("doubles_cornieres", None, False)][0])
chk("mutation — le récapitulatif de la partie 2 (sans la ligne) : le contrôle rougit", "Taux maximal" not in texte_calcul(d_m))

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
titres = [x["titre"] for x in RP.lignes_sommaire([(el_m, {}, None, 1), (el_c, {}, None, 1)], None, a3=True)]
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

# ===================================================================== 12. la règle des parenthèses, deux écritures liées
print("— 12. Un terme négatif élevé à une puissance : la même écriture dans le moteur et dans les soudures")
from acier import substitution as SUB  # noqa: E402
from acier.soudures import formules as FS  # noqa: E402
ECHANTILLON = [(-2.377, 125.4, "**2"), (-157.9, 747.9, "**2"), (-12.5, 3.0, "**3"), (0.0, -4.25, "**2")]


def memes(fs=FS.parentheses):
    out = []
    for a, b, p in ECHANTILLON:
        s = SUB.Sub("x", "a" + p + " + b" + p, dict(a=("a", a), b=("b", b)), 0.0)
        exp = "²" if p == "**2" else "³"
        brut = SUB.fmt(a) + exp + " + " + SUB.fmt(b) + exp
        out.append((SUB.numerique(s), fs(brut)))
    return out


m12 = memes()
chk("acier/substitution.numerique et soudures/formules.parentheses écrivent « (−2,377)² + 125,4² » de la même façon — "
    + " ; ".join(a for a, _b in m12), all(a == b for a, b in m12), m12)
m12m = memes(lambda t: t)
chk("mutation — les soudures sans leur règle : « −2,377² » revient, le contrôle rougit", any(a != b for a, b in m12m))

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


def reduction_na3(V, vpl_sym, vpl, rho, nom="ρ"):
    """La réduction telle que NA3 l'écrivait : « ρ » seul sur sa ligne avec « = 1 »."""
    out = REDUCTION(V, vpl_sym, vpl, rho, nom)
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
    """[(clé, lignes)] : les vérifications, la largeur efficace, les efforts par ancrage."""
    out = [(c.key, DV_CO.developpement(R, c).lignes, DV_CO.developpement(R, c)) for c in R.checks]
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
DV_CO._sub = lambda s_, nom=None: (SubD(s_.nom, None, {}, s_.res, s_.unit, s_.nd) if s_.nom == "W" else _vrai_sub(s_, nom))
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

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)

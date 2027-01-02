# -*- coding: utf-8 -*-
"""Note de calcul des doubles cornières — la note A3 que le site imprime (``note_a3.py`` du paquet) : ses pages de
calcul, puis sa page « PLAN DE PRINCIPE » (trois vues cotées à la même échelle normalisée, la plus grande qui tient).

(29/12/2026, migration vers le seul site, étape 5 — la suite SUIT. Elle gardait la mise en page A4 de cette note, que
le site n'imprimait plus et qui est retirée. Chaque garantie que la note A3 porte est repointée sur elle, lue d'abord
dans son texte ; celles qui ne tenaient qu'à la page A4 sont parties avec elle : deux pages A4, la variante des
formules, le corps de 6,0 pt, le choix des formules « obligatoires », la conclusion qui taisait le taux maximal — le
récapitulatif de la note A3 l'écrit. Les hypothèses sont celles de la note A3 : sobres, sans ce que les chapitres
écrivent — z et MS se lisent au chapitre du groupe S.)

Chaque garantie rougit si on la retire :
  1. FORME : A3 paysage, deux pages de calcul puis le plan de principe, sans débordement (aucun avertissement) sur
     les 31 cas de référence.
  2. CONTENU : statut, taux maximal, dimensionnante, taux par élément ; en-tête COMPACT (2 lignes d'objets + 1 ligne
     d'efforts, pas de géométrie détaillée) ; HYPOTHÈSES ≤ 3 lignes ≤ 110 (textes exacts, défaut et variantes ; les 31
     cas de référence sans segment perdu), références abrégées (MSB P5) ; un chapitre et son taux pour CHAQUE
     vérification active ; Tableau 3.3 ; identification ; légendes ; les phrases supprimées le 21/09/2026 ne reviennent
     pas.
  3. DESSIN p.1 : élévation et plan peints, en notation Eurocode (hc, zc).
  3 bis. PLAN DE PRINCIPE (dernière page) : titre, « Échelle 1:5 » (cas par défaut, échelle et disposition exposées),
     trois vues titrées, renvois de perçage (3×Ø22, 6×Ø22), rayon du grugeage, cote zt, cartouche avec visserie — et
     JAMAIS deux fois la même cote sur la planche.

Lancement : python3 tests/test_assemblages_note.py
"""
import json
import re
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402

from acier.formats import F, pct  # noqa: E402
from acier.assemblages import note_a3_mots as MOTS  # noqa: E402
from acier.assemblages.poutre_poutre.doubles_cornieres import moteur, note, note_a3 as N3  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom
          + (f"   [{info}]" if info and not cond else ""))


from parite_double_corniere import corrige_lu, materiau_du_corrige as _corrige  # noqa: E402

with open("acier/reference/reference_double_corniere.json", encoding="utf-8") as fh:
    REF = corrige_lu(json.load(fh))
# Lot A (16/11/2026) : cette suite compare au CORRIGÉ de référence (textes, nombres, dessins) ; elle tourne donc sur
# SON matériau (EN 1993-1-1 tableau 3.1, sans épaisseur : S355 355/510). Le harnais suit : les notes prennent la table
# belge (tableau 3.3 ANB) — écart nommé et contrôlé par tests/test_assemblages_parite.py §4 et §5.
from acier.assemblages import materiau as _MT  # noqa: E402
_MT.table_du_site = _corrige(REF)
SCRATCH = os.environ.get("TMPDIR", "/tmp")

print("=== 1. Forme ===")
INFOS = {"nom_projet": "Halle A", "partie": "P3/S7", "date": "21/09/2026", "indice": "0", "visserie": "1 rondelle + 1 écrou"}


def pages_de(R_, infos):
    """Le texte de chaque page de la note A3 de ``R_``, dans l'ordre de lecture de ses blocs (pymupdf)."""
    with pymupdf.open(stream=N3.generer_note(R_, infos), filetype="pdf") as d_:
        return [p_.get_text() for p_ in d_]


def calcul(pages):
    """Les pages de calcul d'une note (toutes sauf la dernière, le plan de principe), en une ligne."""
    return " ".join(" ".join(pages[:-1]).split())


R = moteur.compute(dict(id_projet="Halle A", id_rep="P3/S7", id_red="X", id_date="21/09/2026"))
pdf = N3.generer_note(R, INFOS)
rendu = N3.dernier_rendu                    # ce que la note a imprimé (lu tout de suite : chaque note le remplace)
avert = list(N3.derniers_avertissements)
with open(os.path.join(SCRATCH, "note_a3_test.pdf"), "wb") as fh:
    fh.write(pdf)
doc = pymupdf.open(stream=pdf, filetype="pdf")
chk("trois pages : deux de calcul, puis le plan de principe", doc.page_count == 3 and rendu.note.pages == 2,
    f"{doc.page_count} {rendu.note.pages}")
chk("A3 paysage, chaque page", all(abs(p.rect.width - 1190.6) < 1 and abs(p.rect.height - 841.9) < 1 for p in doc),
    str([(p.rect.width, p.rect.height) for p in doc]))
chk("aucun débordement (aucun avertissement)", not avert, str(avert))
pix = doc[0].get_pixmap(dpi=60)
chk("page rendue (pixels non blancs)", sum(1 for i in range(0, len(pix.samples), 3 * 97) if pix.samples[i] < 250) > 300)
nb = 0
for cas in REF["cas"]:
    Rc = moteur.compute(cas["inputs"])
    dc = pymupdf.open(stream=N3.generer_note(Rc, {}), filetype="pdf")
    rc = N3.dernier_rendu
    if dc.page_count != rc.note.pages + 1 or rc.note.pages < 1 or N3.derniers_avertissements or not rc.plan.echelle:
        nb += 1
        print("      ", cas["id"], dc.page_count, rc.note.pages, rc.plan.echelle, N3.derniers_avertissements)
chk("31 cas de référence : des pages de calcul puis le plan de principe, échelle normalisée trouvée, sans débordement",
    nb == 0 and len(REF["cas"]) == 31, f"{nb} {len(REF['cas'])}")

print("\n=== 2. Contenu lu dans le moteur ===")
PAGES = [p.get_text() for p in doc]
t = PAGES[0]
tt = calcul(PAGES)                          # les pages de calcul, en une ligne
s = t.replace(" ", "").replace("\n", "")
chk("bandeau : VÉRIFIÉ, η max, dimensionnante, taux par élément",
    "VÉRIFIÉ" in s and ("ηmax" + pct(R.eta_max, 1).replace(" ", "")) in s and "dimensionnant" in t
    and all(x in t for x in ("Boulons", "Cornières", "Portée", "Porteuse")))
actives = [c for c in R.checks if c.active]
imprimes = {x[1] for x in rendu.note.chapitres_imprimes}        # (numéro, clé, …) de chaque chapitre imprimé
# (02/01/2027, la suite SUIT) deux vérifications identiques n'ont qu'un chapitre, qui les nomme toutes les deux (« Ailes A et B »)
imprimes |= {k for g in rendu.note.P.groupes for b in g.blocs if b.cle in imprimes for k in b.avec}
manq = [c.key for c in actives if c.key not in imprimes or pct(c.eta, 1) not in tt]
chk(f"un chapitre et son taux, tel que le moteur le donne, pour chacune des {len(actives)} vérifications actives",
    not manq and len(actives) == 22, str(manq))
chk("Tableau 3.3 : chaque ligne avec sa valeur et son minimum",
    all(F(x.val, 1) in tt and F(x.min, 1) in tt for x in R.dist) and "TAB.3.3" in s.upper())
chk("identification et cartouche", "Halle A" in t and "P3/S7" in t and "Bureaud'ÉtudesValens" in s and "21/09/2026" in t)
# Amendement 3 (un chk par module) : le rédacteur saisi figure à la page 1, et un champ vide n'y est pas imprimé — les
# doubles cornières l'imprimaient déjà, sans contrôle (consolidation, point 11).
# (27/12/2026, migration vers le seul site, étape 3 : la moitié « export texte » du contrôle est partie avec l'export, que
#  seul l'écran Streamlit offrait ; la moitié « un champ vide n'est pas imprimé » se lit désormais à la page 1.)
doc_red = {"nom_projet": "", "partie": "", "date": "01/11/2026", "indice": "0", "visserie": "1 rondelle + 1 écrou"}
avec_red = pages_de(moteur.compute(dict(id_red="J. Dupont")), doc_red)[0].splitlines()
sans_red = pages_de(moteur.compute(dict()), doc_red)[0].splitlines()
chk("le rédacteur saisi figure à la page 1, et un rédacteur vide n'y laisse rien : une ligne de différence, la sienne "
    "(amendement 3, un chk par module)", [x for x in avec_red if x not in sans_red] == ["J. Dupont"]
    and len(avec_red) == len(sans_red) + 1, str([x for x in avec_red if x not in sans_red])[:200])
chk("légendes de la page 1 : références (MSB P5) et notations abrégées",
    "EC3 = EN 1993-1-8 sauf indication" in t and "MSB P5" in t
    and "hc, zc : hauteur et position des cornières" in t)
chk("conclusion, au pied du calcul", "ASSEMBLAGE VÉRIFIÉ à l'ELU" in tt and "ASSEMBLAGE VÉRIFIÉ" not in PAGES[-1])
# --- en-tête compact (finalisation du 21/09/2026) ; (29/12/2026) la note A3 y écrit « Porteuse » et « Portée », ses mots ; (02/01/2027,
# la suite SUIT : « les données, puis les résolutions ») ses trois lignes sont le tableau « Données », une donnée par ligne
t1_ = " ".join(t.split())
chk("données : Poutre porteuse, Poutre portée · grugée, Cornières",
    "Poutre porteuse HEA 400 S355" in t1_ and "Poutre portée HEA 300 S355 · grugée" in t1_
    # (lot DH, étape 4, K4.7 — le contrôle SUIT) la désignation écrite : « L100×100×10 » (``designation.ecrite``)
    and "Cornières 2 × L100×100×10 S355" in t1_)
chk("données : Boulons, Groupe S, Groupe P",
    "Boulons M20 8.8 cat. A · trous Ø22" in t1_ and "Groupe S 3 × 1" in t1_ and "Groupe P 2 × (3 × 1)" in t1_)
chk("données : les efforts — celui qui agit, et les nuls nommés ensemble ; le dessin le porte",
    "Efforts VEd 125,0 kN · NEd, HEd, MEd nuls" in t1_ and "VEd = 125,0 kN" in t1_)
# --- HYPOTHÈSES de la note A3 : les segments de la note (``note.segments_hypotheses``) rendus SOBRES — sans ce que les
# chapitres écrivent (z, MS, la flexion de la section grugée) ni les coefficients du chapitre « Limites » —, en ≤ 3
# lignes ≤ 110 (``note_a3_mots.hypotheses``).
# Point 10 de la consolidation (01/11/2026) : un § du guide porte TOUJOURS « MSB P5 » (un § nu est de l'EN 1993-1-8,
# légende de la note) — « (§4.2.1.2) » et « (§4.2.4) » nus se lisaient comme l'EN, à côté de « (§4.5.1) ».
ARTICULE = "Articulé : rotule à la face de l'âme porteuse (MSB P5 §4.2.1.1)"
GROUPE_P = "Groupe P : cisaillement centré, 0,80·Fv,Rd (MSB P5 §4.2.1.2)"
MAINTENUE = "Poutre grugée maintenue au déversement (donnée de la saisie)."
HYP_DEFAUT = [ARTICULE + ".", GROUPE_P + ".", MAINTENUE]
lignes = N3.TYPE.hypotheses(R)
chk("HYPOTHÈSES : ≤ 3 lignes de ≤ 110 caractères, textes exacts (défaut : 64 / 61 / 61)",
    lignes == HYP_DEFAUT and [len(x) for x in lignes] == [64, 61, 61], str(lignes))
chk("HYPOTHÈSES imprimées sur la page 1, références abrégées",
    all(x in " ".join(t.split()) for x in HYP_DEFAUT) and "Ip,S" not in tt and "· nettes 1,25" not in tt)
chk("z et MS ne sont plus des hypothèses : le chapitre du groupe S les écrit, MS une seule fois (« MS = VEd·z = 125 × "
    "50/10³ = 6,25 kNm »), z à sa ligne « où » (« centre à z = 50 mm de la face d'appui »)",
    tt.count("MS = VEd·z = 125 × 50/10³ = " + F(R.M_S, 2) + " kNm") == 1 and "centre à z = 50 mm de la face d'appui" in tt
    and not any(re.search(r"\bz = |\bMS\b", x) for x in lignes), str(lignes))
var = {
    "MP > 0, cat B": (dict(opt_exc="Oui", cat="B"),
                      [ARTICULE + ".", "Groupe P : MP = 3,44 kNm par cornière (MSB P5 §4.2.1.2) ; γM3 1,25.", MAINTENUE]),
    "ailes A soudées, MP > 0": (dict(fix_P="Soudée", opt_exc="Oui"),
                                [ARTICULE + ".", "Cordons A : MP = 6,25 kNm par cornière, Leff totale (§4.5.1).", MAINTENUE]),
    "ailes A soudées, MP = 0, sans grugeage": (dict(fix_P="Soudée", d_nt=0, l_n=0),
                                               [ARTICULE + " ; cordons A : centrés, Leff totale (§4.5.1)."]),
    "ailes B soudées, cat C": (dict(fix_S="Soudée", cat="C", classe_boulon="10.9"),
                               [ARTICULE + ".", "Cordons B : MS = VEd·z + |MEd|, Leff totale (§4.5.1).",
                                GROUPE_P + " ; γM3 1,25 ; maintenue au déversement (saisie)."]),
    "les deux soudées, MP > 0": (dict(fix_S="Soudée", fix_P="Soudée", opt_exc="Oui"),
                                 [ARTICULE + ".", "Cordons B : MS = VEd·z + |MEd|, Leff totale (§4.5.1).",
                                  "Cordons A : MP = 6,25 kNm par cornière, Leff totale (§4.5.1) ; maintenue au déversement (saisie)."]),
    "γM2 ≠ γM2,net, cat C": (dict(gamma_M2n=1.2, cat="C"), [ARTICULE + ".", GROUPE_P + " ; γM3 1,25.", MAINTENUE]),
}
ecarts = []
for nom, (inp, attendu) in var.items():
    obtenu = N3.TYPE.hypotheses(moteur.compute(inp))
    if obtenu != attendu:
        ecarts.append((nom, obtenu))
chk("HYPOTHÈSES : variantes (MP > 0 cat B ; ailes A soudées MP > 0 / MP = 0 sans grugeage ; ailes B "
    "soudées cat C ; les deux soudées ; γM2 ≠ γM2,net)", not ecarts and len(var) == 6, str(ecarts))
pertes, trop, err = [], [], []
for cas in REF["cas"]:
    Rc = moteur.compute(cas["inputs"])
    try:
        ls = N3.TYPE.hypotheses(Rc)
    except ValueError as e:
        err.append((cas["id"], str(e)[:60]))
        continue
    txt = " ".join(ls)
    if len(ls) > 3 or any(len(x) > 110 for x in ls):
        trop.append((cas["id"], [len(x) for x in ls]))
    for sg in MOTS.segments_sobres(note.segments_hypotheses(Rc)):
        formes = [sg] if isinstance(sg, str) else list(sg)
        if not any(f[1:] in txt for f in formes):
            pertes.append((cas["id"], formes[-1][:30]))
chk("HYPOTHÈSES des 31 cas de référence : aucun ValueError, ≤ 3 lignes ≤ 110, aucun segment sobre perdu",
    not err and not trop and not pertes, str(err + trop + pertes))
# Les renvois du guide : jamais un § de MSB P5 nu (§4.2.x, §3.2, §2.x) ; « MSB P5 » au plus une fois par ligne
MSB_NU = re.compile(r"(?<!MSB P5 )§(4\.2|3\.2|2\.)")
nus, doubles = [], []
for cas in REF["cas"]:
    for x in N3.TYPE.hypotheses(moteur.compute(cas["inputs"])):
        if MSB_NU.search(x):
            nus.append((cas["id"], x))
        if x.count("MSB P5") > 1:
            doubles.append((cas["id"], x))
for nom, (inp, _a) in var.items():
    for x in N3.TYPE.hypotheses(moteur.compute(inp)):
        if MSB_NU.search(x):
            nus.append((nom, x))
        if x.count("MSB P5") > 1:
            doubles.append((nom, x))
chk("HYPOTHÈSES : aucun renvoi au guide sans « MSB P5 » (31 cas + variantes)", not nus, str(nus[:3]))
chk("HYPOTHÈSES : « MSB P5 » au plus une fois par ligne (31 cas + variantes)", not doubles, str(doubles[:3]))
# --- phrases supprimées le 21/09/2026 : elles ne reviennent pas
chk("plus de géométrie détaillée en tête (elle est cotée aux dessins)",
    "e1/p1" not in t and "hc 190 – zc 50" not in t and "gA 55 – p3" not in t)
chk("plus de « Autres vérifications : formules dans le rapport détaillé »", "Autres vérifications" not in tt)
chk("plus d'hypothèses longues (répartition élastique, interaction quadratique)",
    "répartition élastique" not in tt and "interaction quadratique" not in tt)
chk("MSB toujours abrégé « MSB P5 » (jamais « MSB Part 5 »)", "MSB Part 5" not in tt and "MSB P5" in tt)
# --- aucune information en double sur la page
chk("pas de cartouche sous les dessins (il répétait la ligne de données et les hypothèses)",
    "Cornières : 2 ×" not in tt and "Excentricité de calcul" not in tt and "Grugeage : sup." not in tt
    and "Boulons M20 – classe" not in tt)
chk("la substitution de la dimensionnante est imprimée (91,95 kN, 74,0 %)",
    "= 91,95 kN" in tt and "= 74,0 %" in tt)
pn = pages_de(moteur.compute(dict(V_Ed=400)), {})
chk("cas non vérifié : NON VÉRIFIÉ au bandeau, ASSEMBLAGE NON VÉRIFIÉ à la conclusion",
    "NON VÉRIFIÉ" in pn[0] and "ASSEMBLAGE NON VÉRIFIÉ" in calcul(pn))
tb = calcul(pages_de(moteur.compute(dict(LC_u=260)), {}))
chk("alerte bloquante écrite à la conclusion, en notation Eurocode",
    "Impossible — hauteur disponible insuffisante" in tb and "zc + hc = 50 + 260" in tb)

print("\n=== 3. Dessins ===")
chk("cotes de l'élévation et du plan en notation Eurocode (hc, zc, gA, bA)",
    all(x in t for x in ("hc = 190", "zc 50", "gA = 55", "bA = 100")) and "Lc = 190" not in t)
chk("noms des profilés", "HEA 400" in t and "HEA 300" in t)

print("\n=== 3 bis. Dernière page : PLAN DE PRINCIPE ===")
p2 = PAGES[-1]
q2 = p2.replace(" ", "").replace("\n", "")
chk("titre, échelle normalisée affichée — 1:5 sur le cas par défaut, élévation et plan à gauche, vue de droite à droite",
    "PLANDEPRINCIPE" in q2 and "Échelle1:5" in q2 and "PLAN DE PRINCIPE" not in " ".join(PAGES[:-1])
    and rendu.plan.echelle == 5 and rendu.plan.disposition == "élévation et plan à gauche, droite à droite",
    f"{rendu.plan.echelle} {rendu.plan.disposition}")
chk("trois vues titrées : élévation, vue en plan, vue de droite",
    all(x in q2 for x in ("ÉLÉVATION", "VUEENPLAN", "VUEDEDROITE")))
chk("renvois de perçage : 3×Ø22 (groupe S) et 6×Ø22 (groupe P, deux cornières)",
    "3×Ø22" in p2 and "6×Ø22" in p2)
chk("rayon du grugeage renvoyé (r 10) et position du perçage P depuis le dessus de la porteuse (zt = 85)",
    "r 10" in p2 and "zt = 85" in p2)
chk("cotes de fabrication réparties SANS doublon : hc, gA, p3, bS, c une seule fois chacune",
    p2.count("hc = 190") == 1 and p2.count("gA 55") == 1 and p2.count("p3 = 118,5") == 1
    and p2.count("bS = 300") == 1 and p2.count("c = 150") == 1)
chk("cartouche : assemblage, poutres, cornières (hc · zc), fixations avec Ø des trous, date, indice, échelle",
    all(x in q2 for x in ("ASSEMBLAGE", "POUTRES", "CORNIÈRES", "FIXATIONS", "ÉCHELLE"))
    and "trousØ22" in q2 and "hc190·zc50mm" in q2 and "21/09/2026" in p2)
chk("cartouche : la visserie saisie est écrite (rondelles, écrous)",
    "par boulon : 1 rondelle + 1 écrou" in p2)
chk("le plan de principe ne porte pas les grandeurs de calcul (z, MS : pages de calcul seulement)",
    "MS =" not in p2 and "z = 50" not in p2)
chk("sans visserie fournie, le cartouche porte la composition par défaut",
    "par boulon : 1 rondelle + 1 écrou" in pages_de(moteur.compute(dict()), {})[-1])

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)

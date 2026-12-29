# -*- coding: utf-8 -*-
"""Synthèse des vérifications des doubles cornières sur poteau, regroupées
par élément physique — même structure que les modules poutre–poutre (écran +
note). Rien n'est recalculé.

L'ordre des tables est celui de la liste ordonnée de l'étude
(`POUTRE_POTEAU.md` §8.2) : Boulons · Cornières · Poutre portée · Poteau
porteur · Soudures. La MATRICE des cornières (aile A / aile B / max) est
celle du grand frère : deux colonnes, une ligne par vérification.

Le groupe « Poteau porteur » n'est jamais vide — la pression diamétrale de
l'aile ou de l'âme y est toujours active quand les cornières sont boulonnées
sur le poteau ; en revanche le cisaillement local (``vlP``, ``vnP``) ne vit
qu'en cas (b), et le tronçon en T de l'aile (``tfP``) et l'âme en traction
transversale (``twtP``) qu'en cas (a) avec des boulons tendus."""
from .notation import ref_courte
from acier.assemblages.synthese_commune import lectures, matrice

TABLES = [
    ("boulons", "Boulons",
     [("bv_S", "Cisaillement – groupe S"), ("bv_P", "Cisaillement – groupe P"),
      ("bt_P", "Traction – groupe P"), ("bi_P", "Interaction V + T – groupe P"),
      ("gl_S", "Glissement – groupe S"), ("gl_P", "Glissement – groupe P"),
      ("bvT_S", "Tying – boulons du groupe S")]),
    # table PLATE des cornières, dans l'ordre du §8.2 : c'est elle que la NOTE
    # imprime (une ligne par vérification) ; l'écran rend la même chose en
    # MATRICE aile A / aile B (``matrice_cornieres``), plus compacte.
    ("cornieres", "Cornières",
     [("pdB", "Aile B – pression diamétrale"), ("pdA", "Aile A – pression diamétrale"),
      ("cgB", "Aile B – cisaillement brut"), ("cnB", "Aile B – cisaillement net"),
      ("cbB", "Aile B – rupture de bloc"), ("flB", "Aile B – flexion dans le plan"),
      ("cgA", "Aile A – cisaillement brut"), ("cnA", "Aile A – cisaillement net"),
      ("cbA", "Aile A – rupture de bloc"), ("flA", "Aile A – flexion dans le plan"),
      ("tsA", "Aile A – tronçon en T (NEd)"), ("tnB", "Aile B – traction nette"),
      ("tbB", "Aile B – bloc en traction")]),
    ("portee", "Poutre portée",
     [("pdS", "Pression diamétrale – âme"), ("vgS", "Cisaillement brut – âme"),
      ("vnS", "Cisaillement net – âme"), ("vbS", "Rupture de bloc – âme"),
      ("mN", "Grugeage – flexion + V"), ("m2", "Grugeage – 2e file"),
      ("stN", "Grugeage – stabilité (c)"), ("stD", "Grugeage – stabilité (dc)"),
      ("tnS", "Traction nette – âme"), ("tbS", "Bloc en traction – âme")]),
    ("poteau", "Poteau porteur",
     [("pdP", "Pression diamétrale – aile ou âme"), ("vlP", "Cisaillement local brut – âme"),
      ("vnP", "Cisaillement local net – âme"), ("tfP", "Aile en flexion (tronçon en T)"),
      ("twtP", "Âme en traction transversale"), ("ppP", "Poinçonnement")]),
    ("cordons", "Cordons d'angle",
     [("wS", "Ailes B – effort au point critique"), ("waS", "Ailes B – gorge minimale"),
      ("wlS", "Ailes B – longueur minimale"), ("wtS", "Ailes B – tying"),
      ("wP", "Ailes A – effort au point critique"), ("waP", "Ailes A – gorge minimale"),
      ("wlP", "Ailes A – longueur minimale"), ("wtP", "Ailes A – tying")]),
]
# Matrice des cornières : (libellé, clé aile A, clé aile B)
MATRICE_CORNIERES = [("Pression diamétrale", "pdA", "pdB"), ("Cisaillement brut", "cgA", "cgB"),
                     ("Cisaillement net", "cnA", "cnB"), ("Rupture de bloc", "cbA", "cbB"),
                     ("Flexion dans le plan", "flA", "flB"), ("Traction nette", None, "tnB"),
                     ("Bloc en traction", None, "tbB"), ("Tronçon en T (NEd)", "tsA", None)]
ELEMENTS = [("Boulons", "Boulons"), ("Cornières", "Cornières"), ("Poutre portée", "Portée"),
            ("Poteau porteur", "Poteau"), ("Soudures", "Cordons")]

COURT, _, taux_par_element, lignes, titre_table = lectures(TABLES, ELEMENTS, ref_courte)
for _l, _a, _b in MATRICE_CORNIERES:
    if _a:
        COURT[_a] = "Aile A – " + _l[0].lower() + _l[1:]
    if _b:
        COURT[_b] = "Aile B – " + _l[0].lower() + _l[1:]
matrice_cornieres = matrice(MATRICE_CORNIERES, ref_courte)


def court(c):
    if c.key == "tsA" and "soudées" in c.label:        # ailes A soudées : la même ligne, mais pas un tronçon en T
        return "Aile A – flexion sous traction"
    return COURT.get(c.key, c.label)

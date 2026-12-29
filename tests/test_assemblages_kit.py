# -*- coding: utf-8 -*-
"""Ce qui reste, pour le SITE, du kit des assemblages (charte du 31/10/2026, docs/assemblages/ERGONOMIE.md §13).

(27/12/2026, migration vers le seul site, étape 3.) Cette suite tenait le kit partagé des ÉCRANS Streamlit
d'assemblage — la carte de saisie, ses libellés, ses aides, sa grille, son CSS, les fenêtres d'objet, la barre du
projet — et son premier gabarit, le plat d'âme. Ces écrans sont retirés avec l'application, leurs contrôles avec eux
(docs/site/mesures/2026-12-27_retrait_streamlit.md en tient le compte). Reste ce que le site charge encore ; les
numéros sont ceux d'avant le retrait, un contrôle gardé garde son nom :

  8. HYPOTHÈSES : note_kit.empaqueter → ≤ 3 lignes ≤ 110, aucun segment
     perdu, formes courtes du dernier au premier, ValueError sinon ; sur le
     défaut ET les 13 cas figés du plat d'âme, tels que sa note A3 les écrit.
 10. LE REGISTRE : registre.court (≤ 18), que le site lit pour nommer un assemblage.
 11. LES NOTATIONS : la clé de rangée du pied dite en clair, la ligne « Notations » au pied de la note, les cotes
     réduites à leur symbole, et quatre relectures des notes du pied de poteau.

(29/12/2026, étape 5 — la suite SUIT : la mise en page A4 des notes d'assemblage est retirée ; ce que cette suite
lisait dans la note A4 du plat d'âme et dans celles du pied de poteau est lu dans leur note A3, celle que le site
imprime. Ses hypothèses sont SOBRES — ``note_a3_mots.hypotheses`` : z, γM0 et γM2 se lisent au calcul.)

Lancement : python3 tests/test_assemblages_kit.py
"""
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier import registre  # noqa: E402
from acier.assemblages import note_a3_mots as MOTS, note_kit  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton import entrees as E_pp, note_a3 as N3_PP  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton.calcul import compute as C_pp  # noqa: E402
from acier.assemblages.poutre_poutre.plat_ame import entrees, moteur, note, note_a3 as N3_PA  # noqa: E402
from note_a3_lue import lire  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{info}]" if info and not cond else ""))


u0 = entrees.defaults()
R0 = moteur.compute(dict(u0))

# ================================================================
print("\n=== 8. HYPOTHÈSES : note_kit.empaqueter ===")
emp = note_kit.empaqueter
chk("un segment par ligne quand ils ne tiennent pas ensemble",
    emp(["a" * 60, "b" * 60], n_max=3, larg=110) == ["A" + "a" * 59 + ".", "B" + "b" * 59 + "."])
chk("deux segments sur une ligne quand ils tiennent (« ; » et point final)",
    emp(["un", "deux"], n_max=3, larg=110) == ["Un ; deux."])
chk("forme courte prise du dernier au premier",
    emp([("x" * 50, "x"), ("y" * 70, "y")], n_max=1, larg=110) == ["X" + "x" * 49 + " ; y."])
def _raises(*args, **kw):
    try:
        emp(*args, **kw)
    except ValueError:
        return True
    return False
chk("segment jamais coupé : ValueError si rien ne tient", _raises(["z" * 120], n_max=3, larg=110))
chk("ValueError aussi quand les formes courtes ne suffisent pas",
    _raises([("a" * 100, "a" * 60), "b" * 60, "c" * 60, "d" * 60], n_max=3, larg=110))
chk("le grec n'est pas mis en capitale", emp(["γM0 1,00"], n_max=1, larg=110) == ["γM0 1,00."])
# recherche lexicographique (01/11/2026) : un segment raccourci rend aux suivants leur forme longue
chk("un segment raccourci rend aux suivants leur forme longue (lexicographique, pas un compteur)",
    emp([("a" * 70, "a" * 40), ("b" * 60, "b" * 50)], n_max=1, larg=110) == ["A" + "a" * 39 + " ; " + "b" * 60 + "."])
chk("une_fois : un jeu sans doublon par ligne passe avant",
    emp([("x MSB P5 §1" + "x" * 40, "y" * 20), "z MSB P5 §2"], n_max=1, larg=110, une_fois=note_kit.MSB)
    == ["Y" + "y" * 19 + " ; z MSB P5 §2."])
chk("une_fois : à défaut, le renvoi reste (jamais retiré)",
    emp(["a MSB P5 §1", "b MSB P5 §2"], n_max=1, larg=110, une_fois=note_kit.MSB) == ["A MSB P5 §1 ; b MSB P5 §2."])
chk("coefficients : trois formes quand γM2 = γM2,net, deux sinon (une source pour les trois modules)",
    note_kit.coefficients("γM0 1,00 · γM2 1,25", 1.25, 1.25)
    == ("γM0 1,00 · γM2 1,25 (boulons, soudures, sections nettes)", "γM0 1,00 · γM2 1,25 (boulons, soudures, nettes)",
        "γM0 1,00 · γM2 1,25")
    and note_kit.coefficients("γM0 1,00 (ANB) · γM2 1,25", 1.25, 1.2, tete_net="γM0 1,00 · γM2 1,25")[1]
    == "γM0 1,00 · γM2 1,25 · γM2,net 1,20")
lignes = N3_PA.TYPE.hypotheses(R0)
print("      défaut :", lignes)
chk("plat d'âme, défaut : ≤ 3 lignes ≤ 110", 1 <= len(lignes) <= 3 and all(len(l) <= 110 for l in lignes),
    str([len(l) for l in lignes]))
# (lot de clôture du 27/11/2026, L19 : cordons hp − 2a, poutre grugée maintenue au déversement)
# (24/12/2026, CROI-04 : γM1 1,10 → 1,00)
# (29/12/2026 — la suite SUIT : les lignes de la note A3, sobres ; celles de la note A4 portaient en plus « z = 50,0 mm ;
#  le groupe reprend VEd·z + |MEd| », le grugeage et « γM0 1,00 · γM2 1,25 », que la note A3 écrit à ses chapitres)
chk("textes exacts de la note A3 (défaut) : sobres, sans z ni γM0 · γM2 (lus au calcul)",
    lignes == ["Articulé : rotule à la face de l'âme porteuse (MSB P5 §3.2) ; plat court (zp ≤ tp/0,15 : sans déversement).",
               "Cordons sur hp − 2a, un par face (§4.5.1, §4.5.3.3) ; γM1 = 1,00 (ANB).",
               "Poutre grugée maintenue au déversement (donnée de la saisie)."],
    str(lignes))
with open("tests/ref_plat_ame.json", encoding="utf-8") as fh:
    REF = json.load(fh)
pertes, trop = [], []
for nom, cas in REF.items():
    R = moteur.compute(cas["inp"])
    ls = N3_PA.TYPE.hypotheses(R)
    txt = " ".join(ls)
    if len(ls) > 3 or any(len(l) > 110 for l in ls):
        trop.append((nom, [len(l) for l in ls]))
    for s in MOTS.segments_sobres(note.segments_hypotheses(R)):
        formes = [s] if isinstance(s, str) else list(s)
        if not any(f[1:] in txt for f in formes):
            pertes.append((nom, formes[-1][:30]))
# (29/12/2026 — ni l'un ni l'autre : ces trois noms disaient « 12 cas figés », le fichier en porte 13 ; le nombre lu
#  s'écrit désormais dans le nom et se contrôle)
chk(f"{len(REF)} cas figés : ≤ 3 lignes ≤ 110", not trop and len(REF) == 13, str(trop))
chk(f"{len(REF)} cas figés : aucun segment sobre perdu", not pertes, str(pertes))
# point 10 (01/11/2026) : un § du guide porte toujours « MSB P5 » (un § nu est de l'EN 1993-1-8), une fois par ligne
msb_nu = re.compile(r"(?<!MSB P5 )§(4\.2|3\.2|2\.)")
toutes = [l for cas in REF.values() for l in N3_PA.TYPE.hypotheses(moteur.compute(cas["inp"]))]
chk(f"{len(REF)} cas figés : aucun renvoi au guide sans « MSB P5 », au plus une fois par ligne",
    not [l for l in toutes if msb_nu.search(l) or l.count("MSB P5") > 1],
    str([l for l in toutes if msb_nu.search(l) or l.count("MSB P5") > 1][:2]))
# (lot de clôture du 27/11/2026 : le plat est LONG au sens du SCI P358, sur zp — de l'appui à la PREMIÈRE file ;
#  e2,b = 60 mm → zp = 70 > tp/0,15 = 66,7 mm. Avec e2,b = 40, zp = 50 : plat court, alors que z = 80 le disait long.)
R_long = moteur.compute(dict(u0, hp_u=360, bp_u=160, tp_u=10, V_Ed=350, n2_u="2", cat="B", e2b_u=60))
ls = N3_PA.TYPE.hypotheses(R_long)
R_zp50 = moteur.compute(dict(u0, hp_u=360, bp_u=160, tp_u=10, V_Ed=350, n2_u="2", cat="B"))
chk("variante plat long + cat B : « Plat long » et « γM3 » écrits ; le même plat avec zp = 50 mm est court",
    R_long.long_p and any(l.startswith("Plat long (zp > tp/0,15 : déversement, χLT EC3-1-1)") for l in ls)
    and any("γM3 1,25" in l for l in ls) and not R_zp50.long_p and R_zp50.long_msb
    and any("plat court (zp ≤ tp/0,15 : sans déversement)" in l for l in N3_PA.TYPE.hypotheses(R_zp50)), str(ls))


# ================================================================
print("\n=== 10. Le registre ===")
courts = {a.id: a.court for f in registre.FAMILLES for a in f.assemblages}
chk("registre.court : les sept (quatre disponibles + les trois attaches poutre–poteau "
    "« à venir »), ≤ 18 caractères",
    courts == {"doubles_cornieres": "Doubles cornières", "plat_ame": "Plat d'âme",
               "platine_about": "Platine d'about", "platine_beton": "Pied de poteau",
               "plat_ame_poteau": "Plat d'âme/poteau", "doubles_cornieres_poteau": "Cornières/poteau",
               "platine_about_poteau": "Platine/poteau"}
    and all(len(v) <= 18 for v in courts.values()), str(courts))

# ================================================================
print("\n=== 11. Les notations ===")
from acier.assemblages.pied_poteau.platine_beton import notation as NP_  # noqa: E402
# (lot DH, étape 5, reliquat 57 — le contrôle suit : « y = -200 mm » s'écrivait au trait d'union à l'écran)
# (27/12/2026, étape 3 de la migration : la moitié « l'écran Streamlit l'appelle trois fois » est partie avec l'écran ;
#  la source reste une — le moteur et le site, api_web/assemblages_pied.py, lisent tous deux notation.rangee_lisible)
# (29/12/2026 — la suite SUIT : « la note » sort du nom — la note A4 imprimait cette clé dite en clair, la note A3 désigne
#  la rangée sans la nommer ; restent le moteur et le site)
chk("pied : la clé de rangée du moteur dite en clair (« y-:-200 » → « y− (y = −200 mm) »), une source pour le moteur "
    "et le site",
    NP_.rangee_lisible("y-:-200") == "y− (y = −200 mm)" and NP_.rangee_lisible("x+:150") == "x+ (x = 150 mm)"
    and NP_.rangee_lisible("—") == "—")

# Notations (point 4) : la ligne du pied de la note A4 devait tenir sans « … » (celle du calcul manuel mesurait 801 pt pour
# 798 : coupée — défaut trouvé le 01/11/2026). (27/12/2026, étape 3 : la moitié « l'onglet Méthode la reprend mot pour
# mot » est partie avec l'onglet, que seul l'écran Streamlit montrait.)
# (29/12/2026 — la suite SUIT : la note A3 écrit ses notations dans la colonne de la page 1, sur autant de lignes qu'il
#  faut ; la garantie « rien de coupé » s'y lit : le texte ENTIER de ``notation.py`` est imprimé, sans « … »)
import importlib  # noqa: E402
INFOS = {"nom_projet": "", "partie": "", "date": "01/11/2026", "indice": "0", "visserie": "x"}
Rm_pp, Rc_pp = C_pp(E_pp.defaults()), C_pp(dict(E_pp.defaults(), mode=E_pp.MODE_COMPLET))
Lm, Lc = lire(N3_PP, Rm_pp, INFOS), lire(N3_PP, Rc_pp, INFOS)
# (la note lue, et le type dont elle imprime les notations ; None : la note par défaut du paquet, lue ici)
LUES = [("poutre_poutre.doubles_cornieres", None, None), ("poutre_poutre.plat_ame", lire(N3_PA, R0, INFOS), N3_PA.TYPE),
        ("poutre_poutre.platine_about", None, None), ("pied_poteau.platine_beton", Lc, N3_PP.type_de(Rc_pp)),
        ("pied_poteau.platine_beton.manuel", Lm, N3_PP.type_de(Rm_pp))]
ecarts = []
for mod, lue, T_ in LUES:
    if lue is None:
        p_ = "acier.assemblages." + mod
        n3_ = importlib.import_module(p_ + ".note_a3")
        lue, T_ = lire(n3_, importlib.import_module(p_ + ".moteur").compute({}), INFOS), n3_.TYPE
    p1_ = " ".join(lue.pages[0].split())
    if " ".join(T_.notations.split()) not in p1_ or "…" in p1_ or lue.defauts():
        ecarts.append((mod, lue.defauts()))
chk(f"Notations : la note A3 les imprime en entier sur sa page 1, sans « … » ({len(LUES)} notes)",
    not ecarts and len(LUES) == 5 and N3_PP.type_de(Rm_pp) is not N3_PP.type_de(Rc_pp), str(ecarts))
chk("les cotes réduites à leur symbole y sont définies (zp, c, dc, gh, Δz, p3, e2,b, ℓh, hef, dh, tg, a)",
    all(x in importlib.import_module("acier.assemblages.poutre_poutre.doubles_cornieres.notation").NOTATIONS
        for x in ("hc, zc", "c, dc", "gh, Δz", "gA, p3", "e2,b", "ℓh"))
    and all(x in importlib.import_module("acier.assemblages.pied_poteau.platine_beton.notation").NOTATIONS_MANUEL
            for x in ("hef, dh", "tg", "bc, lc, hc")))
# « répartition élastique » : phrase interdite des notes depuis le 21/09/2026 — la référence du calcul manuel
# l'imprimait (point 23) ; la VUE l'abrège, le moteur garde sa référence
# (29/12/2026 — la suite SUIT, et un CONSTAT pour la relecture norme par norme : ce contrôle lisait la note A4, que le
#  site n'imprimait plus depuis le 12/12/2026. Dans la note A3, la RÉFÉRENCE de la pression reste abrégée — c'est ce
#  qu'il garde ; mais ses lignes de développement, écrites pour elle le 12/12/2026, disent « (répartition élastique :
#  platine rigide, tiges tendues seules) » au chapitre de la traction des tiges — docs/site/mesures, mesure de l'étape 5)
tm = " ".join(" ".join(Lm.pages).split())
from acier.assemblages.pied_poteau.platine_beton.manuel import moteur as MM_  # noqa: E402
Rm_ = MM_.compute(E_pp.defaults())
chk("note du calcul manuel : la référence de la pression est abrégée (« … EC2 §6.7 (répartition) »), jamais "
    "« — répartition élastique » ; le moteur garde sa référence",
    "— répartition élastique" not in tm and "§6.2.5 · EC2 §6.7 (répartition)" in tm and not Lm.defauts()
    and "bet" in Rm_.ck and Rm_.ck["bet"].ref.endswith("§6.7 — répartition élastique"),
    tm[tm.find("§6.7 (") - 40: tm.find("§6.7 (") + 40])
# relecture des notes finales (01/11/2026) : la 1re ligne BOULONS du cartouche du calcul manuel mesurait 273 pt
# pour 168 — coupée d'un « … », elle perdait l'ancrage et hef ; la note complète imprimait « rangée y-:-200 »
pg2 = " ".join(Lm.plan.split())
chk("cartouche du calcul manuel : ancrage et hef en 1re ligne, visserie puis « perçages cotés depuis les bords » "
    "en 2e, rien de coupé", "trous Ø26 · tête Ø40 · hef 300" in pg2
    and "par boulon : x · perçages cotés depuis les bords" in pg2 and "…" not in pg2, pg2[pg2.find("trous") - 40:][:200])
brut_c = "\n".join(Lc.pages)
tc = " ".join(brut_c.split())
orphelines = [l for l in brut_c.splitlines() if l.strip() in ("mm", "kN", "kNm", "kNm/m", "MPa")]
chk("note de la vérification complète : aucune unité seule en tête de ligne (« tT = 8,6 / mm » avant la "
    "relecture du 01/11/2026)", not orphelines and not Lc.defauts(), str(orphelines))
# (29/12/2026 — la suite SUIT : la note A4 écrivait « rangée y− (y = −200 mm) : M = T·m » ; la note A3 désigne la rangée
#  par ce qu'elle est — « Rangée de la tige la plus sollicitée » — et ne la nomme plus ; la clé du moteur n'y est jamais)
chk("note de la vérification complète : la rangée tendue dite en clair (« Rangée de la tige la plus sollicitée »), "
    "jamais par la clé du moteur (« y-:-200 »)",
    "Rangée de la tige la plus sollicitée (" in tc and "y-:-200" not in tc and not re.search(r"[xy][+-]:-?\d", tc),
    tc[tc.find("Tendue — tronçon en T"):][:160])


print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)

# -*- coding: utf-8 -*-
"""Écran, dessins et note du module pied de poteau (AppTest, application
réelle) — lot B.

Chaque garantie rougit si on la retire :
  1. NAVIGATION : la carte « Platine de pied de poteau sur béton » est
     DISPONIBLE dans le catalogue, « Créer » ouvre l'écran dans le projet.
  2. ÉCRAN : deux colonnes, colonne du dessin FIGÉE (CSS sticky, conteneur
     ppb_col_dessin), deux composants (coupe A-A, vue en plan), carte par
     objet SANS la géométrie (elle vit sur le dessin), visserie, onglets.
  3. SOURCE UNIQUE : un message du dessin (cote, poignée) écrit dans
     ppb_<clé> et recalcule ; massif 1 400 → VÉRIFIÉ ; wx = 480 → pince
     bloquante, chip modifiable ; poignée n_ay → 6 tiges ; RHS et crosse.
  4. DESSINS : SVG valides (3 vues × écran/fabrication + domaine) ; la
     répartition est dessinée (zone comprimée, axe neutre, résultante,
     effort de la tige tendue) ; poignées des files et des rangées ; chaque
     cote de fabrication posée UNE fois sur la planche ; domaine : niveau 2
     (polygone) et niveau 1 (losange).
  5. NOTE : 2 pages A4 paysage sans débordement (défaut + cas figés),
     échelle normalisée, cartouche TIGES + visserie, conclusion EC3 / EC2 /
     EC2-4 avec γM0 ANB et αcc.
  6. BENCHMARK dans l'application : VALIDÉ (calculs manuels) ; VAL-B
     chargeable ; exports texte et PDF ; onglets Répartition et Méthode.
  7. PROJET : description de la liste, rapport du projet avec un pied.
  8. ÉTANCHÉITÉ : aucune clé asm_ / fpl_ / pab_ / béton créée.
  9. CHARTE ERGONOMIQUE du 31/10/2026 (§4.4, amendements 2, 3, 5) :
     en-tête Mode · Périmètre en segmented_control, le bloc PÉRIMÈTRE et
     son doublon de la fenêtre Efforts disparus ; POTEAU · MATÉRIAUX ·
     TIGES (↳ grille, ↳ ETA ?) · EFFORTS 3 + 3 ; avancés COEFF. γ ·
     APPUI · RIGIDITÉ ; « Tige », « Visserie par tige » ; 4 « ? » ;
     libellés, aides, options, lignes du kit ; fenêtres d'objet (a_w,
     αcc, périmètre, tg nul) ; légende, périmètre, alertes en replis ;
     rédacteur au cartouche et dans l'export ; HYPOTHÈSES ≤ 3 × 110 (défaut,
     variantes, 6 cas figés) ; rien ne se perd (les 72 clés de l'inventaire
     dans l'un ou l'autre mode).

Lancement : python3 tests/test_pied_poteau_ecran.py
"""
import os
import sys
import xml.etree.ElementTree as ET

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from acier.assemblages import carte as kit  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton import (interface, ecran_saisie, ecran_resultats, moteur,  # noqa: E402
                                                          schemas, note, texte)
from acier.assemblages.pied_poteau.platine_beton.manuel import ecran as EM  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton.calcul import compute as compute_mode  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton.entrees import (CHAMPS, LISTES, champ_visible,  # noqa: E402
                                                                  FORME_I, TYPE_TETE)
from acier.assemblages.pied_poteau.platine_beton.entrees import (FORME_RHS, TYPE_CROSSE, TYPE_ETA, PERIM_EC3,  # noqa: E402
                                                                  PERIM_TOUT, MODE_COMPLET, MODE_MANUEL)
from acier import projet as modele, rapport_projet, registre  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom
          + (f"   [{info}]" if info and not cond else ""))


def md(at):
    return "\n".join(str(m.value) for m in at.markdown) + "\n" + "\n".join(str(c.value) for c in at.caption)


def run(at):
    at.run()
    if at.exception:
        chk("aucune exception", False, str(at.exception[0].message)[:200])
    return at


def cles_widgets(at):
    return {w.key for w in list(at.number_input) + list(at.selectbox) + list(at.text_input) + list(at.checkbox)
            + list(at.segmented_control) if w.key}


def expanders(at):
    return [str(x.label) for x in at.expander]


def message(at, changes, t):
    derniers = at.session_state["ppb_ui_dernier_clic"]
    if derniers.get("ppb_cmp_plan") != t:
        derniers["ppb_cmp_plan"] = t
        for k, v in changes.items():
            at.session_state["ppb_" + k] = ecran_saisie.valeur_widget(k, v)


# ================================================================
print("=== 1. Navigation ===")
at = AppTest.from_file(os.path.join(RACINE, "streamlit_app.py"), default_timeout=240)
at.session_state["page"] = "Assemblages métalliques"
run(at)
# Le catalogue porte depuis le 01/11/2026 trois attaches poutre–poteau « à venir » :
# la mention « À venir » existe donc dans la page, mais JAMAIS sur cette carte-ci, qui
# garde son bouton « Créer ». Le compte se lit dans le registre, pas en dur.
_a_venir = sum(1 for f in registre.FAMILLES for a in f.assemblages if not a.disponible)
chk("la carte « Platine de pied de poteau sur béton » est dans le catalogue, DISPONIBLE (bouton Créer)",
    "Platine de pied de poteau sur béton" in md(at)
    and any(b.key == "asm_btn_open_platine_beton" for b in at.button)
    and md(at).count("À venir") == _a_venir and registre.trouver("platine_beton")[1].disponible,
    f"{md(at).count('À venir')} mentions « À venir » pour {_a_venir} assemblage(s) à venir")
at.button(key="asm_btn_open_platine_beton").click(); run(at)
chk("« Créer » ouvre l'écran dans le projet (entrée A1)", not at.exception
    and at.session_state["asm_courant"] == "platine_beton" and at.session_state["prj_ouvert"] is not None
    and at.session_state["ppb_id_rep"] == "A1")
# Depuis le lot D, l'écran s'ouvre en CALCUL MANUEL ; cette suite décrit la VÉRIFICATION COMPLÈTE : on y passe
# (la disposition par défaut est une grille régulière, la bascule reprend le profilé et les quatre tiges).
chk("l'écran s'ouvre en calcul manuel (lot D)", at.session_state["ppb_mode"] == MODE_MANUEL)
at.segmented_control(key="ppb_mode").set_value(MODE_COMPLET); run(at)
chk("la bascule vers la vérification complète reprend la grille 2 × 2 de 400 × 400 et le HEA 300",
    at.session_state["ppb_mode"] == MODE_COMPLET and float(at.session_state["ppb_w_x"]) == 400.0
    and int(at.session_state["ppb_n_ay"]) == 2 and at.session_state["ppb_prof_c"] == "HEA 300")
chk("en-tête du module", "Platine sur béton – pied de poteau" in md(at))

# ================================================================
print("\n=== 2. Écran ===")
cles = [k for k in at.session_state.to_dict() if k.startswith("ppb_") and k[4:] in interface.CLES]
chk(f"les {len(interface.CLES)} clés d'entrée existent en session", len(cles) == len(interface.CLES), str(len(cles)))
t = md(at)
# Le bandeau nomme la dimensionnante comme la note (synthese.court : « Épaisseur requise tp ») et non plus
# par le libellé du moteur (88 caractères) — charte §9.
# (24/12/2026, le harnais SUIT : avec la raideur d'UNE tige — E·As/Lb, la moitié de E·k16 —, les tiges du cas par défaut
#  tirent 30,3 et 1,6 kN au lieu de 43,2 et 0 ; l'interaction du béton d'ancrage passe de 107,7 à 95,9 %, la console
#  comprimée de 11,5 à 12,2 kNm/m)
chk("cas par défaut, périmètre EC3 : VÉRIFIÉ à 57,5 % (« — 57,5 % · Épaisseur requise tp »), béton d'ancrage à 95,9 % en "
    "information",
    "PIED DE POTEAU VÉRIFIÉ (EC3 — béton d'ancrage en information)" in t and "— 57,5 % · Épaisseur requise tp" in t
    and "Épaisseur requise de la platine" not in t
    and "en information, hors verdict) : Interaction N / V du béton à 95,9 % — satisfait" in t
    and "Ancrages dans le béton (EN 1992-4) — information, hors verdict" in t)
chk("taux par élément : Pied, Platine, Appui, Tiges, Poteau, Soudure (ancrages hors verdict : pas de chip)",
    all(x in t for x in ("Pied", "Platine", "Appui", "Tiges", "Poteau", "Soudure")))
chk("la platine à la main, en tête des vérifications : moment pris de chaque côté, section au nu sous les tiges de coin, "
    "épaisseur requise",
    all(x in t for x in ("Épaisseur de la platine — le calcul à la main", "Moment pris",
                         "mEd = ∫p·s ds sur c = 12,2 kNm/m", "M = T·m = 31,9 × 45,9 = 1,46 kNm",
                         "Section au nu du poteau (y = −h/2)", "M = ΣT·m = 1,46 kNm ≤ Mpl = 0,25·b·tp²·fy/γM0 = 21,13 kNm (b = 392 mm)",
                         "Épaisseur requise 14,4 mm ≤ tp = 25 mm", "tc = √(6·mEd·γM0/fy) = 14,4 mm",
                         "Navier ne s'applique pas")))
# Lot B (brief v12 § 19.1 point 4) : le béton d'ancrage HORS périmètre au-delà de 100 % ne laisse plus « VÉRIFIÉ » : bandeau
# « À VÉRIFIER », avec la raison courte — Mx = 55 kNm
at.number_input(key="ppb_Mx_Ed").set_value(55.0); run(at)
t = md(at)
chk("Mx = 55, périmètre EC3 : À VÉRIFIER (béton d'ancrage à 105,1 %, hors périmètre EC3) à 59,7 %, béton d'ancrage à "
    "105,1 % dit en clair",
    "PIED DE POTEAU À VÉRIFIER (béton d'ancrage à 105,1 %, hors périmètre EC3)" in t
    and "PIED DE POTEAU VÉRIFIÉ" not in t and "— 59,7 % · Épaisseur requise tp" in t
    and "en information, hors verdict) : Interaction N / V du béton à 105,1 %" in t)
at.segmented_control(key="ppb_perim").set_value(PERIM_TOUT); run(at)
t = md(at)
chk("périmètre complet : le béton d'ancrage entre dans le verdict → NON VÉRIFIÉ à 105,1 %",
    "PIED DE POTEAU NON VÉRIFIÉ" in t and "VÉRIFIÉ (EC3" not in t and "105,1 %" in t and "hors verdict" not in t
    and "Ancrages" in t)
at.segmented_control(key="ppb_perim").set_value(PERIM_EC3); run(at)
at.number_input(key="ppb_Mx_Ed").set_value(50.0); run(at)
t = md(at)
chk("deux composants empilés dans la colonne figée (CSS sticky sur ppb_col_dessin)",
    len(at.get("component_instance")) == 2 and "position: sticky" in t and "st-key-ppb_col_dessin" in t)
w = cles_widgets(at)
donnees = {k for k in w if k.startswith("ppb_") and k[4:] in interface.CLES}
chk("la géométrie ne se règle QUE sur le dessin (aucune cote dans la carte)",
    not donnees & {"ppb_" + k for k in ecran_saisie.GEOMETRIE_DESSIN}, str(sorted(donnees)))
chk("carte par objet : en-tête (mode, périmètre), poteau, matériaux, tiges, efforts, visserie, coefficients",
    {"ppb_mode", "ppb_perim", "ppb_forme", "ppb_prof_c", "ppb_nu_c", "ppb_nu_pl", "ppb_ancr", "ppb_classe", "ppb_typ_a", "ppb_n_ax",
     "ppb_n_ay", "ppb_beton", "ppb_fiss", "ppb_hc_u", "ppb_N_Ed", "ppb_Mx_Ed", "ppb_My_Ed", "ppb_Vy_Ed",
     "ppb_visserie", "ppb_g_M0", "ppb_a_cc", "ppb_g_Mc"} <= w)
chk("profilé de la base : pas de dimensions personnalisées affichées", not {"ppb_h_u", "ppb_t_u"} & w)
# Le Tableau 3.3 est replié (amendement 5) : le harnais lit le titre de l'expander.
chk("onglet par défaut : Vérifications (six tableaux, pince Tab. 3.3 repliée, limites écrites en clair)",
    at.session_state["ppb_ui_onglet"] == "Vérifications"
    and all(x in t for x in ("Niveau 1 : interaction linéaire", "Cône de béton du groupe tendu",
                             "Tendue — tronçon en T", "Aile / paroi comprimée", "Contrainte équivalente",
                             "fendage et éclatement latéral"))
    and "Pinces et entraxes (Tab. 3.3) : conforme" in expanders(at))
chk("alertes courtes : tiges de coin (modèle d'ingénieur), soulèvement, bord < 1,5·hef, rigidité",
    all(x in t for x in ("Tiges de coin", "Soulèvement", "Bord du massif à moins de 1,5·hef", "Rigidité du pied")))

# ================================================================
print("\n=== 3. Source unique ===")
message(at, {"bc_u": 1400, "lc_u": 1400, "hc_u": 800}, 1001); run(at)
chk("message du dessin : massif 1 400 → VÉRIFIÉ, et le béton d'ancrage passe aussi (plus d'information « non satisfait »)",
    "PIED DE POTEAU VÉRIFIÉ" in md(at) and float(at.session_state["ppb_bc_u"]) == 1400.0
    and "non satisfait" not in md(at))
message(at, {"w_x": 480}, 1002); run(at)
chk("wx = 480 → pince bloquante (Tab. 3.3), « Localiser » disponible",
    "pince des tiges au bord de la platine" in md(at) and any(b.key == "ppb_btn_al_dist_e" for b in at.button)
    and "NON VÉRIFIÉ" in md(at))
at.button(key="ppb_btn_al_dist_e").click(); run(at)
chk("chip d'alerte : wx modifiable sur place", any(x.key == "ppb_fix_w_x" for x in at.number_input))
at.number_input(key="ppb_fix_w_x").set_value(400.0); run(at)
chk("la chip écrit dans la source unique et le blocage disparaît",
    float(at.session_state["ppb_w_x"]) == 400.0 and "pince des tiges" not in md(at))
message(at, {"n_ay": 3}, 1003); run(at)
lu = {k: at.session_state.get("ppb_" + k) for k in interface.CLES}
chk("poignée « rangées » : n_ay = 3 → six tiges, deux classes de rangée (coin + latérales)",
    float(at.session_state["ppb_n_ay"]) == 3.0 and moteur.compute(lu).n_t == 6 and "Tiges latérales" in md(at))
message(at, {"n_ay": 2}, 1004); run(at)
at.selectbox(key="ppb_typ_a").set_value(TYPE_CROSSE); run(at)
lu = {k: at.session_state.get("ppb_" + k) for k in interface.CLES}
chk("tige à crosse : l'adhérence entre dans la résistance de la tige (formule Ft,bond,Rd à l'écran)",
    moteur.compute(lu).Ft_bond is not None and "Ft,bond,Rd = π·d·hef·fbd" in md(at))
at.selectbox(key="ppb_typ_a").set_value(TYPE_ETA); run(at)
w = cles_widgets(at)
lu = {k: at.session_state.get("ppb_" + k) for k in interface.CLES}
chk("tige post-installée (ETA) : τRk, τRk,ucr, k1, NRk,s, VRk,s dans la carte, alerte « valeurs de l'ETA », hypothèse "
    "« scellée, valeurs ETA », et le moteur vérifie l'arrachement combiné du groupe (§7.2.1.6)",
    {"ppb_eta_tau", "ppb_eta_tau_ucr", "ppb_eta_k1", "ppb_eta_nrks", "ppb_eta_vrks"} <= w and "valeurs de l'ETA" in md(at)
    and "scellée, valeurs ETA" in md(at)
    and moteur.compute(lu).ck["pull"].label.startswith("Arrachement combiné du groupe tendu"))
at.selectbox(key="ppb_typ_a").set_value("Tige à tête (ou plaque d'ancrage)"); run(at)
at.selectbox(key="ppb_forme").set_value(FORME_RHS); run(at)
w = cles_widgets(at)
chk("profil creux : h, b, t demandés, tw / tf / r et la liste des profilés retirés",
    {"ppb_h_u", "ppb_b_u", "ppb_t_u"} <= w and not {"ppb_tw_u", "ppb_tf_u", "ppb_prof_c"} & w)
at.button(key="ppb_btn_reset").click(); run(at)
at.segmented_control(key="ppb_mode").set_value(MODE_COMPLET); run(at)       # les défauts rouvrent le calcul manuel (lot D)
chk("réinitialiser : retour aux défauts (massif 900, profilé en I), repère conservé",
    float(at.session_state["ppb_bc_u"]) == 900.0 and at.session_state["ppb_forme"] != FORME_RHS
    and at.session_state["ppb_id_rep"] == "A1")

# ================================================================
print("\n=== 4. Dessins ===")
R0 = moteur.compute(dict())
for nom, fab in (("écran", False), ("fabrication", True)):
    for f, excl in (("coupe_aa", schemas.EXCLURE_AA), ("plan", schemas.EXCLURE_PLAN), ("coupe_bb", schemas.EXCLURE_BB)):
        o = schemas.options_fabrication(excl, 12) if fab else schemas.options_ecran(R0)
        ET.fromstring(getattr(schemas, f)(R0, o).svg(identifiant="t"))
ET.fromstring(schemas.domaine(R0).svg(identifiant="d"))
chk("SVG valides (3 vues × écran/fabrication + domaine)", True)
sp = schemas.plan(R0, schemas.options_ecran(R0)).svg()
chk("vue en plan écran : zone comprimée (ct), axe neutre (an), résultante (pt), aire efficace (ae), "
    "effort des tiges tendues « T = 30,3 kN » et « T = 1,6 kN », « C = 331,9 kN »",     # (24/12/2026, la suite SUIT la raideur d'une tige ; étape 5 : au dixième)
    all(x in sp for x in ('class="ct"', 'class="an"', 'class="pt"', 'class="ae"', ">T = 30,3 kN<", ">T = 1,6 kN<", ">C = 331,9 kN<")))
chk("vue en plan écran : poignées des rangées et des files (data-action), pièces cliquables",
    all(x in sp for x in ('data-action="n_ay:+1"', 'data-action="n_ay:-1"', 'data-action="n_ax:+1"',
                          'data-group="col"', 'data-group="plate"', 'data-group="anchors"',
                          'data-group="pedestal"', 'data-group="efforts"')))
chk("vue en plan écran : les cotes de niveau 2 (pinces ex, ey ; b, h ; bande c) n'apparaissent qu'au niveau 2",
    ">ex 50<" not in sp and ">c 59,4<" not in sp and ">ex 50<" in schemas.plan(R0, schemas.options_ecran(R0, 2)).svg()
    and ">c 59,4<" in schemas.plan(R0, schemas.options_ecran(R0, 2)).svg())
se = schemas.coupe_aa(R0, schemas.options_ecran(R0)).svg()
chk("coupe A-A écran : mortier (gr), béton (be), tiges (tg), cordon (wb) et symbole « a 8 » éditable",
    all(x in se for x in ('class="gr"', 'class="be"', 'class="tg"', 'class="wb"', 'data-key="a_w"')))
f = 2.4 * 15
sa = schemas.coupe_aa(R0, schemas.options_fabrication(schemas.EXCLURE_AA, f)).svg()
sb = schemas.coupe_bb(R0, schemas.options_fabrication(schemas.EXCLURE_BB, f)).svg()
sf = schemas.plan(R0, schemas.options_fabrication(schemas.EXCLURE_PLAN, f)).svg()
cotes = ("bp = 500", "lp = 500", "wx = 400", "wy = 400", "bc = 900", "lc = 900", "tp 25", "tg 30", "hef = 300",
         "dh 40", "ex 50", "ey 50", "b = 300", "h = 290")
planche = sa + sb + sf
doubles = [c for c in cotes if planche.count(">" + c + "<") > 1]
absentes = [c for c in cotes if planche.count(">" + c + "<") == 0]
chk("plan de principe : chaque cote posée UNE fois sur la planche (bp, lp, wx, wy, bc, lc, tp, tg, hef, dh, "
    "ex, ey, b, h)", not doubles and not absentes, f"doubles {doubles} absentes {absentes}")
chk("plan de principe : ni poignées, ni étiquette des efforts, ni cote cliquable",
    "data-action" not in planche and "data-group" not in planche and "data-key" not in planche)
dom = schemas.domaine(R0)
d2 = [p for p in dom.corps if p["t"] == "poly" and "d2" in p["cls"]]
d1 = [p for p in dom.corps if p["t"] == "poly" and "d1" in p["cls"]]
chk("domaine : polygone du niveau 2 (≥ 60 sommets), losange du niveau 1, point des efforts appliqués",
    len(d2) == 1 and len(d2[0]["pts"]) >= 60 and len(d1) == 1 and len(d1[0]["pts"]) == 4
    and any(p["t"] == "circle" and "pt" in p["cls"] for p in dom.corps))
Rr = moteur.compute(dict(forme=FORME_RHS, prof_c="Personnalisé", h_u=250, b_u=250, t_u=10, bp_u=450, lp_u=450,
                         tp_u=20, n_ay=3, w_x=350, w_y=360, N_Ed=-150, Mx_Ed=40, My_Ed=10, Vy_Ed=30,
                         bc_u=1200, lc_u=1200, hc_u=800))
spr = schemas.plan(Rr, schemas.options_ecran(Rr)).svg()
chk("profil creux, soulèvement : vide intérieur, six tiges, quatre tiges tendues étiquetées",
    spr.count('class="bo"') == 7 and spr.count(">T = ") == 4)

# ================================================================
print("\n=== 5. Note (2 pages) ===")
# (24/12/2026, le harnais SUIT la raideur des tiges : Mx = 55 au lieu de 50 — le béton d'ancrage y dépasse encore 100 %)
R = moteur.compute(dict(id_projet="Halle A", id_rep="PP1", Mx_Ed=55))
pdf = note.generer_note(R, {"nom_projet": "Halle A", "partie": "PP1", "date": "31/10/2026",
                            "indice": "0", "visserie": "1 rondelle + 1 écrou + contre-écrou"})
doc = pymupdf.open(stream=pdf, filetype="pdf")
chk("deux pages A4 paysage, sans débordement, échelle et disposition exposées",
    doc.page_count == 2 and not note.derniers_avertissements
    and note.derniere_echelle is not None and note.derniere_disposition is not None,
    str(note.derniers_avertissements))
t1 = doc[0].get_text(); s1 = t1.replace(" ", "").replace("\n", "")
chk("page 1 : bandeau, en-tête compact (poteau, platine, massif, tiges, efforts), hypothèses, tableaux",
    "VÉRIFIÉ" in s1 and "NONVÉRIFIÉ" not in s1 and "Poteau HEA 300 S355" in t1 and "Platine 500×500×25 S355" in t1
    and "Massif 900×900×600 C30/37 fissuré" in t1 and "Tiges 4 × M24 8.8" in t1 and "NEd 300,0 kN" in t1
    and "AireeﬃcaceEC3§6.2.5" in s1.replace("ffi", "ﬃ") or "AireefficaceEC3§6.2.5" in s1)
chk("page 1 : vue en plan (répartition), coupe A-A, domaine et conclusion EC3 / EC2 / EC2-4 (γM0 ANB, αcc)",
    "RÉPARTITION" in s1 and "COUPEA-A" in s1 and "DOMAINE(Mx,My)" in s1
    and "selonEN1993-1-8§6.2.5et§6.2.8" in s1 and "(γM0:ANBbelge;αcc=0,85)" in s1
    and "PIEDDEPOTEAUÀVÉRIFIER:bétond'ancrageà105,1%,horspérimètreEC3" in s1)       # lot B : le harnais suit
chk("page 1 : le calcul de la platine à la main (moment pris de chaque côté, section au nu, épaisseur requise) et les "
    "ancrages en information",
    "ÉPAISSEURDELAPLATINE" in s1 and "M=T·m=40,0×45,9=1,84kNm" in s1 and "mEd=∫p·sds=13,2" in s1
    and "face y=−h/2:M=ΣT·m=1,84kNm".replace(" ", "") in s1 and "Mpl=21,13kNm" in s1
    and "max(tc;tN;tM;tT;tS)=14,9mmpourtp=25mm" in s1 and "INFORMATION,HORSVERDICT" in s1)
Rc = moteur.compute(dict(perim=PERIM_TOUT, id_rep="PP1", Mx_Ed=55))
pc_ = note.generer_note(Rc, {"nom_projet": "Halle A", "partie": "PP1", "date": "31/10/2026", "indice": "0"})
sc = pymupdf.open(stream=pc_, filetype="pdf")[0].get_text().replace(" ", "").replace("\n", "")
chk("périmètre complet : conclusion EC3 + EC2 + EC2-4, NON VÉRIFIÉ, 2 pages sans débordement",
    "NONVÉRIFIÉ" in sc and "selonEN1993-1-8§6.2.8,EN1992-1-1§6.7etEN1992-4" in sc and "HORSVERDICT" not in sc
    and not note.derniers_avertissements)
t2 = doc[1].get_text(); s2 = t2.replace(" ", "").replace("\n", "")
chk("page 2 : PLAN DE PRINCIPE, coupe A-A, vue en plan, coupe B-B, échelle affichée",
    "PLANDEPRINCIPE" in s2 and all(x in s2 for x in ("COUPEA-A", "VUEENPLAN", "COUPEB-B")) and "Échelle1:" in s2)
chk("page 2 : cartouche TIGES + visserie + Ø des trous + hef, PLATINE + mortier",
    "500×500×25 S355" in t2 and "par tige : 1 rondelle + 1 écrou + contre-écrou" in t2 and "trous Ø26" in t2
    and "hef 300" in t2 and "mortier 30 mm" in t2)
CAS = {"massif1400": dict(bc_u=1400, lc_u=1400, hc_u=800),
       "rhs_soul": dict(forme=FORME_RHS, prof_c="Personnalisé", h_u=250, b_u=250, t_u=10, bp_u=450, lp_u=450, tp_u=20,
                        n_ay=3, w_x=350, w_y=360, N_Ed=-150, Mx_Ed=40, My_Ed=10, Vy_Ed=30, bc_u=1200, lc_u=1200, hc_u=800),
       "crosse": dict(typ_a=TYPE_CROSSE, hef=500, bc_u=1400, lc_u=1400, hc_u=900),
       "gros": dict(prof_c="HEB 400", bp_u=700, lp_u=800, tp_u=40, w_x=560, w_y=660, n_ay=3, ancr="M30",
                    bc_u=1600, lc_u=1800, hc_u=1000, hef=500, d_h=60, N_Ed=1200, Mx_Ed=350, My_Ed=60, Vy_Ed=150),
       "quatre_rangees": dict(n_ay=4, w_y=420, lp_u=560, bc_u=1200, lc_u=1300, hc_u=800, N_Ed=600, Mx_Ed=120),
       "N_seul": dict(Mx_Ed=0, My_Ed=0, Vy_Ed=0, bc_u=1200, lc_u=1200)}
nb = 0
for nom, cas in CAS.items():
    p = note.generer_note(moteur.compute(cas), {})
    dc = pymupdf.open(stream=p, filetype="pdf")
    if dc.page_count != 2 or note.derniers_avertissements or note.derniere_echelle is None:
        nb += 1
        print("      ", nom, dc.page_count, note.derniere_echelle, note.derniers_avertissements)
chk(f"les {len(CAS)} cas figés : 2 pages, échelle trouvée, sans débordement", nb == 0, str(nb))

# ================================================================
print("\n=== 6. Benchmark, exports, onglets ===")
at.session_state["ppb_ui_onglet"] = "Benchmark"; run(at)
# (lot de clôture, 27/11/2026 : les cinq exemples publiés sont rejoués — l'onglet ne dit plus « aucun exemple publié »
#  ni « fiche à compléter » ; le harnais SUIT le changement)
chk("onglet Benchmark : calculs manuels VAL-A et VAL-B, statut VALIDÉ, cinq exemples publiés rejoués (BM1 à BM5)",
    all(x in md(at) for x in ("VAL-A", "VAL-B", "Benchmark du module : VALIDÉ", "#### BM1", "#### BM5"))
    and "Aucun exemple publié" not in md(at))
chk("onglet Benchmark : plus aucune fiche « à compléter » ; un écart publié porte son explication ; validation croisée "
    "indépendante du 31/10/2026 (40 configurations, écarts, figures)",
    all(x in md(at) for x in ("3 % documenté", "Écart expliqué", "Validation croisée indépendante du 31/10/2026 — 40 configurations",
                              "Résultante comprimée C (grille de ressorts", "0,042 %"))
    and "fiche à compléter" not in md(at))
at.button(key="ppb_btn_val_1").click(); run(at)
chk("« Charger ces données » : VAL-B (massif 3 000) dans l'outil, VÉRIFIÉ",
    float(at.session_state["ppb_bc_u"]) == 3000.0 and "PIED DE POTEAU VÉRIFIÉ" in md(at))
at.button(key="ppb_btn_reset").click(); run(at)
at.segmented_control(key="ppb_mode").set_value(MODE_COMPLET); run(at)       # les défauts rouvrent le calcul manuel (lot D)
at.button(key="ppb_btn_pdf").click(); run(at)
# (12/12/2026, lot NA3, le harnais SUIT : le bouton imprime la note A3 du site — la vérification complète par défaut a
#  deux pages de calcul, puis le plan de principe)
chk("« Générer PDF » depuis l'application : la note A3 (3 pages A3 paysage : deux de calcul, le plan de principe)",
    bool(at.session_state.get("ppb_pdf_bytes"))
    and [(round(pg.rect.width), round(pg.rect.height))
         for pg in pymupdf.open(stream=at.session_state["ppb_pdf_bytes"], filetype="pdf")] == [(1191, 842)] * 3)
at.session_state["ppb_ui_onglet"] = "Note"; run(at)
code = "\n".join(str(c.value) for c in at.code)
chk("onglet Note : export texte avec statut, répartition, Tableau 3.3 et références EC2-4",
    "PIED DE POTEAU VÉRIFIÉ (EC3 — béton d'ancrage en information) — taux maximal 57,5 %" in code
    and "Périmètre : EN 1993-1-8 seule" in code and "Répartition élastique" in code
    and "Platine : épaisseur requise 14,4 mm" in code and "; section au nu 6,5)" in code and "moment pris côté comprimé" in code
    and "Tableau 3.3 : conforme" in code and "EC2-4 §7.2.3.2" in code)
at.session_state["ppb_ui_onglet"] = "Répartition"; run(at)
chk("onglet Répartition : domaine (Mx, My), tiges (classe, T, FT,Rd), rangées (tronçons en T)",
    all(x in md(at) for x in ("Domaine résistant (Mx, My)", "Tiges : position, classe, efforts",
                              "Rangées : tronçons en T", 'class="d2"')))
at.session_state["ppb_ui_onglet"] = "Méthode"; run(at)
chk("onglet Méthode : modèle, deux niveaux, ANB belge, limites",
    all(x in md(at) for x in ("Modèle mécanique", "niveau 1", "niveau 2", "Annexe nationale belge",
                              "Limites du modèle")))
at.session_state["ppb_ui_onglet"] = "Vérifications"; run(at)

# ================================================================
print("\n=== 7. Projet ===")
e = modele.trouver(at.session_state["prj_projet"], at.session_state["prj_ouvert"])
chk("la liste décrit un pied : profilé, platine, massif, N, Mx, My, Vy",
    e is not None and modele.description(e["values"]).startswith("HEA 300 · platine 500×500×25 · massif 900×900")
    and "Mx = 50 kNm" in modele.description(e["values"]) and "Vy = 40 kN" in modele.description(e["values"]))
p = modele.nouveau()
modele.ajouter(p, "platine_beton", e["values"], "1 rondelle + 1 écrou")
rp = rapport_projet.generer_rapport(p, {"nom_projet": "Halle A", "partie": "Fondations", "date": "31/10/2026", "indice": "0"})
dr = pymupdf.open(stream=rp, filetype="pdf")
tr = "".join(pg.get_text() for pg in dr)
# (NA5 4/4, le test SUIT la décision du 13/12/2026 : un seul assemblage, pas de page de récapitulatif)
from acier.note_a3 import recapitulatif as RC_  # noqa: E402
chk("rapport du projet avec un pied : garde + note A3 de 3 pages (deux de calcul, le plan) — le récapitulatif à plusieurs "
    "assemblages seulement —, titre du type",
    dr.page_count == 4 + RC_.pages(1) and "Platine de pied de poteau sur béton" in tr, str(dr.page_count))

# ================================================================
print("\n=== 8. Étanchéité ===")
fuites = [k for k in at.session_state.to_dict()
          if k.startswith(("b1_", "dal", "pre", "asm_", "fpl_", "pab_")) and k != "asm_courant"]
chk("aucune clé asm_ / fpl_ / pab_ / béton créée par le module", not fuites, str(fuites[:5]))
at.button(key="ppb_btn_retour").click(); run(at)
chk("◀ Projet ramène à la liste, l'entrée y figure", "asm_courant" not in at.session_state.to_dict()
    and "Assemblages (1)" in md(at))

# ================================================================
print("\n=== 9. Charte ergonomique (§4.4) ===")
D = ecran_saisie.D
at = AppTest.from_file(os.path.join(RACINE, "streamlit_app.py"), default_timeout=240)
at.session_state["page"] = "Assemblages métalliques"
run(at)
at.button(key="asm_btn_open_platine_beton").click(); run(at)
at.segmented_control(key="ppb_mode").set_value(MODE_COMPLET); run(at)
t = md(at)
w = cles_widgets(at)
u = {k: at.session_state.get("ppb_" + k) for k in interface.CLES}
R = moteur.compute(u)
seg = {x.key for x in at.segmented_control}
chk("en-tête : Mode · Périmètre en segmented_control (« Calcul manuel / Vérif. complète », « EC3 seul / EC3 + "
    "EC2-4 »), ni critère ni appui ; le bloc PÉRIMÈTRE (un champ) a disparu",
    {"ppb_mode", "ppb_perim"} <= seg and not {"ppb_crit", "ppb_appui"} & seg and "PÉRIMÈTRE" not in t
    and [kit.affiche(D, "perim", o) for o in CHAMPS["perim"]["o"]] == ["EC3 seul", "EC3 + EC2-4"]
    and [kit.affiche(D, "forme", o) for o in CHAMPS["forme"]["o"]] == ["I / H", "Tube RHS / SHS"])
chk("POTEAU · MATÉRIAUX (Nuance platine · Béton · Fissuré · Massif hc) · TIGES · EFFORTS ELU ; PLATINE et BÉTON "
    "fusionnés", all(x in t for x in ("POTEAU", "MATÉRIAUX", "TIGES", "EFFORTS ELU")) and "BÉTON</div>" not in t
    and [k for g, ls in D.BLOCS if g == "MATÉRIAUX" for lg in ls for k in lg["cles"]] == ["nu_pl", "beton", "fiss", "hc_u"]
    and {"ppb_nu_pl", "ppb_beton", "ppb_fiss", "ppb_hc_u", "ppb_n_ax", "ppb_n_ay", "ppb_T_Ed"} <= w)
chk("vocabulaire du mode : « Tige », « Visserie par tige » (LIBELLE_MODE) ; « Files (x) · Rangées (y) »",
    at.selectbox(key="ppb_ancr").label == "Tige" and at.text_input(key="ppb_visserie").label == "Visserie par tige"
    and at.number_input(key="ppb_n_ax").label == "Files (x)" and at.number_input(key="ppb_n_ay").label == "Rangées (y)")
vis = ecran_saisie.aides_visibles(u)
chk("4 « ? » dans la carte au défaut : Mode, Périmètre, Ancrage, EFFORTS ELU (24 avant)",
    len(vis) == 4 and set(vis) == {"mode", "perim", "typ_a", "EFFORTS ELU"}, str(vis))
av = next(x for x in at.expander if str(x.label) == "Paramètres avancés")
kav = {x.key for x in list(av.number_input) + list(av.selectbox) + list(av.checkbox)}
chk("avancés : COEFF. γ (γM0 · γM2 · γc béton · γMc) + ↳ αcc · APPUI (Cf,d · fg) · RIGIDITÉ (Lc · Contreventé) ; ni "
    "xN / yN ni « Dessin interactif » ; les captions ANB sont devenues le « ? » de COEFF. γ",
    {"ppb_g_M0", "ppb_g_M2", "ppb_g_c", "ppb_g_Mc", "ppb_a_cc", "ppb_C_f", "ppb_f_g", "ppb_L_c", "ppb_contrev"} <= kav
    and not {"ppb_xN", "ppb_yN", "ppb_ui_composant"} & kav and "hypothèse à confirmer sur le texte NBN), mortier" not in t
    and any(getattr(m, "help", None) == D.AIDES["COEFF. γ"] for m in at.markdown))
chk("tête de la colonne dessin : Vue simple / Édition / Cotations complètes + « Dessin interactif » ?",
    any(x.key == "ppb_ui_niveau" for x in at.radio) and "ppb_ui_composant" in w
    and at.checkbox(key="ppb_ui_composant").help == D.AIDES["ui_composant"])
chk("caption d'usage exacte (charte §7)", ecran_resultats.CAPTION_USAGE in t and ecran_resultats.CAPTION_USAGE ==
    "Vue en plan : aire efficace (bleu), zone comprimée (rouge), axe neutre, C et T des tiges. Touche une cote ou une "
    "pièce (poteau, platine, tiges, massif, mortier, efforts).")
# (24/12/2026, la suite SUIT la raideur d'une tige : au défaut le béton d'ancrage passe de 107,7 à 95,9 %, son avis n'a plus lieu d'être)
chk("alertes : les quatre alertes d'information du défaut dans un repli « ⚠️ 4 remarques — … » (textes intégraux dedans)",
    any(x == "⚠️ 4 remarques — Tiges de coin · Soulèvement · Bord du massif à moins de 1,5·hef · Rigidité du pied" for x in expanders(at)),
    str(expanders(at)[:3]))
chk("onglet Vérifications : légende EC / EC + INT / INT (modèle d'ingénieur) après les tables, « Légende et "
    "références », « Périmètre de la vérification — 4 non revérifiés · 0 sans objet » repliés",
    "modèle d'ingénieur (niveau 2, tiges de coin ou latérales)" in t and "Légende et références" in expanders(at)
    and "Périmètre de la vérification — 4 non revérifiés · 0 sans objet" in expanders(at)
    and t.index("Cordons poteau / platine") < t.index("modèle d'ingénieur (niveau 2"))
chk("la ligne d'information dit le nouveau nom du périmètre complet (« EC3 + EC2-4 » en tête de la carte)",
    "Périmètre « EC3 + EC2-4 » en tête de la carte" in t)
at.selectbox(key="ppb_typ_a").set_value(TYPE_ETA); run(at)
w2 = cles_widgets(at)
chk("scellée : ↳ ETA (τRk (MPa) · τRk,ucr (MPa) · k1 cône ; NRk,s (kN) · VRk,s (kN)) et le « ? » du sous-titre (AIDES['ETA'])",
    {"ppb_eta_tau", "ppb_eta_tau_ucr", "ppb_eta_k1", "ppb_eta_nrks", "ppb_eta_vrks"} <= w2
    and any(getattr(m, "help", None) == D.AIDES["ETA"] for m in at.markdown)
    and at.number_input(key="ppb_eta_tau").label == "τRk (MPa)")
at.selectbox(key="ppb_typ_a").set_value(TYPE_TETE); run(at)
# --- données de la carte (contrôles 2 à 6 du kit, appliqués aux deux Descriptions)
for Dx, nom in ((ecran_saisie.D, "complet"), (ecran_saisie.D_MANUEL, "manuel")):
    labs = dict(Dx.LIBELLE, **{k: v for m in Dx.LIBELLE_MODE.values() for k, v in m.items()})
    trop = [(k, v) for k, v in labs.items() if len(v) > 22]
    r4 = [(k, labs[k]) for genre, cles in kit.rangees(Dx) if genre == "objet" and len(cles) == 4 for k in cles if len(labs[k]) > 16]
    r3 = [(k, labs[k]) for genre, cles in kit.rangees(Dx) if genre == "suite" or len(cles) == 3 for k in cles if len(labs[k]) > 20]
    longues = [k for k, v in Dx.AIDES.items() if len(v) > 160]
    fabriquees = [k for k in CHAMPS if k not in Dx.AIDES and kit.aide(Dx, k) is not None]
    opts = [(k, o) for k in CHAMPS for o in (CHAMPS[k].get("o") or []) if len(kit.affiche(Dx, k, o)) > 28]
    lignes5 = [c for genre, c in kit.rangees(Dx) if genre == "objet" and len(c) > 4]
    chk(f"carte {nom} : libellés ≤ 22 / ≤ 16 (rangée de 4) / ≤ 20 (rangée de 3, continuation) ; aides ≤ 160 et "
        f"seulement de AIDES ; options ≤ 28 ; aucune ligne d'objet > 4 cases",
        not (trop or r4 or r3 or longues or fabriquees or opts or lignes5), str([trop, r4, r3, longues, fabriquees, opts, lignes5]))
chk("aucun « ? » sur Nuance, Profilé, Tige, Classe, dimensions, efforts, identification",
    not ({"nu_c", "nu_pl", "prof_c", "ancr", "classe", "h_u", "N_Ed", "Mx_Ed", "id_rep", "id_red", "beton", "hc_u"}
         & set(ecran_saisie.AIDES_MANUEL)))
# --- fenêtres d'objet
g = ecran_resultats._panneaux(R, u)
chk("fenêtres d'objet : titres courts (Poteau, Platine, Tiges, Massif, Mortier, Soudure, Efforts) ; a_w seulement dans "
    "Soudure ; αcc hors du Massif ; le périmètre hors d'Efforts ; libellés LIBELLE, aides AIDES, options courtes",
    [g[k]["titre"] for k in ("col", "plate", "anchors", "pedestal", "grout", "weld", "efforts")]
    == ["Poteau", "Platine", "Tiges", "Massif", "Mortier", "Soudure", "Efforts"]
    and [k for k, grp in g.items() if "a_w" in {c["key"] for c in grp["champs"]}] == ["weld"]
    and "a_cc" not in {c["key"] for c in g["pedestal"]["champs"]} and "perim" not in {c["key"] for c in g["efforts"]["champs"]}
    and all(c["lab"] == ecran_saisie.libelle(c["key"], u) for grp in g.values() for c in grp["champs"])
    and next(c for c in g["col"]["champs"] if c["key"] == "forme")["affichage"][FORME_I] == "I / H")
u_tg = dict(u, t_g=0)
chk("tg = 0 (amendement 2) : tg dans la fenêtre Massif ET dans le panneau Cotes (dessin fixe)",
    "t_g" in {c["key"] for c in ecran_resultats._panneaux(moteur.compute(u_tg), u_tg)["pedestal"]["champs"]}
    and "t_g" in ecran_resultats.cotes_panneau(u_tg) and "t_g" not in {c["key"] for c in g["pedestal"]["champs"]})
at.checkbox(key="ppb_ui_composant").uncheck(); run(at)
cotes = next((x for x in at.expander if str(x.label) == "Cotes"), None)
kc = {x.key for x in cotes.number_input} if cotes is not None else set()
chk("dessin fixe : panneau Cotes = GEOMETRIE_DESSIN ∩ champ_visible (wx, wy, hef, dh, tg…) ; plus de composant",
    {"ppb_cote_" + k for k in ("bp_u", "lp_u", "tp_u", "a_w", "t_g", "bc_u", "lc_u", "w_x", "w_y", "hef", "d_h")} == kc
    and len(at.get("component_instance")) == 0, str(sorted(kc)))
at.checkbox(key="ppb_ui_composant").check(); run(at)
# --- note et export
Rr = moteur.compute(dict(u, id_red="J. Dupont"))
pr = pymupdf.open(stream=note.generer_note(Rr, {"nom_projet": "Halle A", "partie": "PP1", "date": "31/10/2026",
                                                "indice": "0"}), filetype="pdf")
chk("le rédacteur saisi est imprimé au cartouche du plan (p. 2) et dans l'export texte (amendement 3)",
    "J.Dupont" in pr[1].get_text().replace(" ", "") and "Rédacteur : J. Dupont" in texte.construire_texte(Rr)
    and "Rédacteur" not in texte.construire_texte(R))
chk("HYPOTHÈSES du défaut : trois lignes exactes (charte §11), ≤ 110 caractères ; « Aire efficace EC3 §6.2.5 » gardé",
    note.lignes_hypotheses(R) == [
        "Périmètre EN 1993-1-8 : platine, tiges, poteau, cordons, appui fjd ; béton d'ancrage EN 1992-4 en information.",
        "Aire efficace EC3 §6.2.5 : c = 59 mm, Aeff = 1294 cm², fjd = 20,4 MPa (βj 2/3) ; platine rigide, ΣT = 32 kN.",
        "Verdict niveau 1 ; tiges coulées (ψM,N = 1) ; γM0 1,00 · γM2 1,25 · γc 1,50 · γMc 1,50."],
    str(note.lignes_hypotheses(R)))
chk("variantes : périmètre complet (ligne 1), crosse et scellée (ligne 3)",
    note.lignes_hypotheses(moteur.compute(dict(u, perim=PERIM_TOUT)))[0]
    == "Périmètre complet : EN 1993-1-8 et EN 1992-4, béton d'ancrage dans le verdict."
    and note.lignes_hypotheses(moteur.compute(dict(u, typ_a=TYPE_CROSSE)))[2]
    == "Verdict niveau 1 ; tiges à crosse (adhérence) ; γM0 1,00 · γM2 1,25 · γc 1,50 · γMc 1,50."
    and "tiges scellées (ETA)" in note.lignes_hypotheses(moteur.compute(dict(u, typ_a=TYPE_ETA)))[2])
pertes, trop = [], []
for nom, cas in CAS.items():
    Rc = moteur.compute(cas)
    ls = note.lignes_hypotheses(Rc)
    if len(ls) > 3 or any(len(x) > 110 for x in ls):
        trop.append(nom)
    txt = " ".join(ls)
    for sg in note.segments_hypotheses(Rc):
        formes = [sg] if isinstance(sg, str) else list(sg)
        if not any(f[1:] in txt for f in formes):
            pertes.append((nom, formes[-1][:30]))
chk(f"les {len(CAS)} cas figés : ≤ 3 lignes ≤ 110, aucun segment perdu (2 pages sans débordement : section 5)",
    not trop and not pertes, str([trop, pertes]))
# --- rien ne se perd
variantes = [u, dict(u, forme=FORME_RHS, h_u=250, b_u=250, t_u=10), dict(u, prof_c="Personnalisé", h_u=290, b_u=300,
             tw_u=8.5, tf_u=14, r_u=27), dict(u, typ_a=TYPE_ETA), dict(u, typ_a=TYPE_CROSSE),
             dict(u, nu_c="Personnalisé", fy_u=355, fu_u=510, bw_u=0.9), dict(u, t_g=0)]
manquantes = set()
for v in variantes:
    Rv = moteur.compute(v)
    atteignables = (kit.cles_carte(D) | {c["key"] for grp in ecran_resultats._panneaux(Rv, v).values() for c in grp["champs"]}
                    | set(ecran_resultats.cotes_panneau(v)) | set(ecran_resultats.CLES_TETE_DESSIN))
    manquantes |= {k for k in CHAMPS if champ_visible(v, k)} - atteignables
chk("rien ne se perd (vérification complète) : chaque clé visible a une destination (carte, avancés, cartouche, "
    "fenêtres, panneau Cotes, tête du dessin)", not manquantes, str(sorted(manquantes)))
inventaire = set(CHAMPS) | set(LISTES) | {"visserie", "ui_gx", "ui_gy", "ui_gwx", "ui_gwy", "ui_composant"}
um = dict(u, mode=MODE_MANUEL)
dest = (kit.cles_carte(D) | kit.cles_carte(ecran_saisie.D_MANUEL) | set(EM.CLES_TABLES) | set(ecran_resultats.CLES_TETE_DESSIN)
        | {c["key"] for grp in ecran_resultats._panneaux(R, u).values() for c in grp["champs"]}
        | {c["key"] for grp in EM._panneaux(compute_mode(um), um).values() for c in grp["champs"]}
        | set(ecran_resultats.cotes_panneau(u)) | set(ecran_resultats.cotes_panneau(um)))
chk(f"les {len(inventaire)} clés de l'inventaire (CHAMPS, listes, visserie, grille posée, dessin interactif) ont une "
    "destination dans l'un ou l'autre mode", len(inventaire) == 72 and not inventaire - dest, str(sorted(inventaire - dest)))
# (71 depuis le lot de clôture : « contact », l'appui direct du poteau, dans la fenêtre Soudure ; 72 depuis le 24/12/2026 :
#  « eta_tau_ucr », l'adhérence en béton non fissuré d'une tige scellée)


# ================================================================
# Consolidation du 01/11/2026, point 6 : le Tableau 3.3 NON CONFORME — un contrôle par module. L'expander
# s'ouvre d'office (le verdict est dans son titre) et « Localiser » sélectionne l'alerte de la pince.
print("\n=== 10. Tableau 3.3 NON CONFORME ===")
at33 = AppTest.from_file(os.path.join(RACINE, "streamlit_app.py"), default_timeout=240)
at33.session_state["page"] = "Assemblages métalliques"
run(at33)
at33.button(key="asm_btn_open_platine_beton").click(); run(at33)
# l'entrée du projet ré-hydrate l'écran à l'ouverture : on bascule par le choix du mode, comme en tête de suite
at33.segmented_control(key="ppb_mode").set_value(MODE_COMPLET); run(at33)
at33.session_state["ppb_w_x"] = 470.0
run(at33)
e33 = [x for x in at33.expander if str(x.label).startswith("Pinces et entraxes (Tab. 3.3)")]
chk("vérification complète, wx = 470 mm → « Pinces et entraxes (Tab. 3.3) : NON CONFORME », expander ouvert d'office",
    bool(e33) and str(e33[0].label) == "Pinces et entraxes (Tab. 3.3) : NON CONFORME" and e33[0].proto.expanded,
    str([str(x.label) for x in e33]))
at33.button(key="ppb_btn_dist_e_pl").click(); run(at33)
chk("« Localiser » de la ligne NON OK sélectionne son alerte (dist_e) ; sa rangée dit « Masquer »",
    at33.session_state["ppb_ui_alerte"] == "dist_e" and at33.button(key="ppb_btn_al_dist_e").label == "Masquer",
    str(at33.session_state["ppb_ui_alerte"]))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)

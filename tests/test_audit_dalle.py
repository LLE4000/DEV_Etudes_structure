# -*- coding: utf-8 -*-
"""L'AUDIT du 28/11/2026 du module « Dalles béton armé » (dalles coulées en place et prédalles) : une section par constat
corrigé, l'ANCIEN et le NOUVEAU résultat écrits dans l'intitulé de chaque contrôle, sur un cas chiffré — les défauts non
conservatifs d'abord (DE-01, DF-09, DE-12), puis les majeurs (DE-02), puis le reste. Les choix laissés au bureau et ce
qui n'est pas corrigé sont écrits dans docs/beton/DALLE_MOTEUR.md, « Audit du 28/11/2026 — choix à trancher par le
bureau ».

Chaque contrôle rougit quand on retire sa correction (essayé le 28/11/2026, fichier par fichier : le rapport de l'audit).

    /usr/bin/python3.12 tests/test_audit_dalle.py
"""
import copy
import os
import re
import sys
import tempfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from api_web import commun as C  # noqa: E402
from api_web import dalle as P  # noqa: E402
from api_web import dalle_positions as POS  # noqa: E402
from api_web import dalle_predalle as AP  # noqa: E402
from api_web import note_dalle as N  # noqa: E402
import ndc_pdf.section as SEC  # noqa: E402

OK, KO = [], []
NB = C.NBSP


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:300]}"))


def proche(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def note(*saisies, base=None):
    """Une note saisie comme à l'écran (api_web/dalle.modifier) ; chaque saisie doit passer."""
    e = copy.deepcopy(base) if base else P.nouvel_etat()
    for chemin, valeur in saisies:
        m = P.modifier(e, chemin.split("/") if isinstance(chemin, str) else chemin, valeur)
        assert m is None, (chemin, valeur, m)
    return e


def predalle(h, h_pre, *saisies):
    """Une prédalle h / h_pre (l'épaisseur saisie avant et après la peau : les bornes de l'une suivent l'autre)."""
    return note(("type", "predalle"), ("h", str(h)), ("h_pre", str(h_pre)), ("h", str(h)), *saisies)


def calcul(e):
    return P._calculer(P._actif(e))


def codes(r, code):
    return [a for a in r["avertissements"] if a["code"] == code]


# la ligne d'une vérification dans le résultat : (gouvernante, nom, comparaison) — l'expression de tests/test_api_web_dalle.py
CMP = re.compile(r'<div class="el vc( gov)?"[^>]*><div class="l1"><b>([^<]+)</b>.*?<div class="l2"><span class="cmp">(.*?)</span>', re.S)


def messages(html_):
    """Les messages d'un fragment de l'écran (``C.message``), en texte, et leur gravité."""
    return [(N._texte(m), "grave" in cls) for cls, m in re.findall(r'<div class="msg([^"]*)">(.*?)</div>', html_, flags=re.S)]


# ======================================================================== DE-01 (non conservatif, majeur)
print("\n=== DE-01 · une position ou un y_G saisi dans l'enrobage, des couches qui se traversent : dit, écran et note ===")
e1 = note(("sections/0/My_inf", "30"), ("sections/0/faces/inf_y/couches/0/dist", "1"))
r1 = calcul(e1)
g1 = r1["sections"][0]["grandeurs"]
res1 = P.resultat(copy.deepcopy(e1))
obs1 = N.observations(P._actif(e1), r1, 0)
av1 = [a for a in codes(r1, "couche_dans_enrobage") if a["face"] == "inf_y"]
chk("DE-01 · fils Y saisis à 1 cm (c = 3 cm, Ø10, M_y,inf = 30) : AVANT, aucun message (d = 18,0 cm, A_s,req = 556 au lieu "
    "de 645 mm², « Conforme ») ; APRÈS, l'avertissement GRAVE « le bord de ses fils (0,5 cm) entre dans l'enrobage — le d "
    "de la face est surestimé », à l'écran et dans la note PDF — aucun chiffre ne change (556 mm²)",
    len(av1) == 1 and av1[0]["grave"] and proche(g1["As_req_inf_y"], 30e6 / (500 / 1.5 * 0.9 * 180))
    and any("les fils Y du treillis" in t and "entre dans l'enrobage (c = 3 cm" in t and "surestimé" in t and grave
            for t, grave in messages(res1["resultat"]))
    and any("les fils Y du treillis" in o and "entre dans l'enrobage" in o for o in obs1), (av1, obs1[:2]))
e1b = note(("sections/0/My_inf", "30"))
r1b = calcul(e1b)
chk("DE-01 · la même note, position automatique (3,5 cm) : aucun avertissement de position, avant comme après",
    not [a for a in r1b["avertissements"] if a["code"] in ("couche_dans_enrobage", "couches_croisees", "yG_hors_couches")],
    r1b["avertissements"])
e1c = note(("sections/0/My_inf", "30"), ("sections/0/faces/inf_y/yG", "2"))
r1c = calcul(e1c)
av1c = codes(r1c, "yG_hors_couches")
chk("DE-01 · y_G imposé à 2 cm (l'axe de calcul de la couche : 4,5 cm) : AVANT, aucun message (d = 18 cm, A_s,req = 556 au "
    "lieu de 645 mm²) ; APRÈS, l'avertissement GRAVE « y_G imposé à 2 cm, hors de ses couches — d = h − y_G = 18 cm est "
    "surestimé »",
    len(av1c) == 1 and av1c[0]["grave"] and "y_G imposé à 2 cm, hors de ses couches" in av1c[0]["message"]
    and "18 cm est surestimé" in av1c[0]["message"], r1c["avertissements"])
e1d = note(("sections/0/My_inf", "30"), ("sections/0/faces/inf_y/couches/+", "1"), ("sections/0/faces/inf_y/couches/1/dist", "4.5"))
r1d = calcul(e1d)
av1d = codes(r1d, "couches_croisees")
chk("DE-01 · un renfort Y 3 Ø12 saisi à 4,5 cm, au niveau des fils X du treillis (4,5 cm) : AVANT, aucun message "
    "(A_s,req = 658 mm², ni 645 ni 678) ; APRÈS, « … se traversent : leurs axes … sont à 0 cm l'un de l'autre, moins que la "
    "demi-somme de leurs Ø (1,1 cm) »",
    len(av1d) == 1 and av1d[0]["couches"] == [["inf_x", 0], ["inf_y", 1]] and "moins que la demi-somme de leurs Ø (1,1 cm)" in av1d[0]["message"],
    r1d["avertissements"])
e1e = note(("sections/0/My_inf", "20"), ("sections/0/faces/inf_x/couches/0/dist", "3.5"))
r1e = calcul(e1e)
chk("DE-01 · les bases X et Y confondues par une saisie : le moteur le dit déjà (« nappes_confondues ») — UN message, pas "
    "deux (le croisement des deux bases n'est pas redit)",
    len(codes(r1e, "nappes_confondues")) == 1 and not codes(r1e, "couches_croisees"), r1e["avertissements"])
e1f = predalle(22, 6, ("sections/0/faces/inf_y/couches/+", "1"), ("sections/0/faces/inf_x/couches/+", "1"), ("sections/0/My_inf", "30"))
r1f = calcul(e1f)
chk("DE-01 · une prédalle, deux renforts X et Y posés tous deux sur la prédalle : le moteur le dit (« croisement_sur_predalle »)"
    " — pas redit",
    len(codes(r1f, "croisement_sur_predalle")) == 1 and not codes(r1f, "couches_croisees"), r1f["avertissements"])

# ======================================================================== DF-09 (non conservatif, mineur)
print("\n=== DF-09 · la couture écartée de la base qu'elle recouvre (peau épaisse) : dit ===")
e9 = predalle(25, 12, *[(f"sections/0/faces/{f}/couches/0/treillis", "8/8/150/150") for f in ("inf_y", "inf_x", "sup_y", "sup_x")],
              ("sections/0/Mx_inf", "5"))
r9 = calcul(e9)
j9 = r9["sections"][0]["joint"]
av9 = codes(r9, "joint_recouvrement_ecarte")
chk("DF-09 · prédalle 25 / 12 cm, treillis 8/8/150/150 : la couture (12,4 cm, Ø8) est à 74 mm de la base X qu'elle recouvre "
    "(4,2 cm, Ø8) — plus de 4 Ø = 32 mm : AVANT, rien n'était dit (l₀ = 429 mm, 2 × 45 cm) ; APRÈS, l'avertissement « 74 mm de "
    "distance libre … l'EN 1992-1-1 §8.7.2(3) allonge alors le recouvrement … à vérifier » — la longueur ne change pas (le "
    "bureau tranche la lecture)",
    len(av9) == 1 and proche(j9["ecart_libre"], 74.0) and proche(j9["seuil_ecart"], 32.0) and "74 mm de distance libre" in av9[0]["message"]
    and proche(j9["longueur"]["l0"], 428.8796, 1e-5) and j9["longueur"]["cote"] == 45.0, (av9, j9.get("ecart_libre")))
r9b = calcul(predalle(22, 6, ("sections/0/Mx_inf", "5")))
chk("DF-09 · la prédalle par défaut (22 / 6 cm, treillis 10/10/100/100) : la couture à 10 mm de la base, sous 4 Ø = 40 mm — "
    "aucun avertissement, avant comme après",
    not codes(r9b, "joint_recouvrement_ecarte") and proche(r9b["sections"][0]["joint"]["ecart_libre"], 10.0), r9b["avertissements"])

# ======================================================================== DE-12 (non conservatif, mineur)
print("\n=== DE-12 · peau très mince : la couture posée SUR la base principale qui en sort ===")
e12 = predalle(20, 3, ("sections/0/Mx_inf", "22.5"), ("sections/0/couture/d", "8"), ("sections/0/couture/esp", "100"))
r12 = calcul(e12)
s12 = r12["sections"][0]
c12 = s12["joint"]["couture"]
v12 = next(v for v in s12["verifications"] if v["cle"] == "joint")
chk("DE-12 · prédalle 20 / 3 cm, treillis 10/10/100/100 (fils Y : 3,5 cm, dessus 4,0 — hors de la peau), couture Ø8/100, "
    "M_x,inf = 22,5 : AVANT, couture à 3,4 cm (au travers des fils Y), axe 4,5, d = 15,5 cm, A_s,req = 483,9 mm², 96 %, conforme ; "
    "APRÈS, posée sur les fils Y : 3 + 1 + 0,4 = 4,4 cm, axe 5,5, d = 14,5 cm, A_s,req = 517,2 mm², 103 %, NON conforme",
    proche(c12["e_reel"], 4.4) and proche(c12["e"], 5.5) and proche(s12["grandeurs"]["d_joint"], 14.5)
    and proche(s12["grandeurs"]["As_req_joint"], 22.5e6 / (500 / 1.5 * 0.9 * 145)) and v12["etat"] == "nok" and s12["statut"] == "nok"
    and [t["symbole"] for t in c12["detail"]["termes"]] == ["c", "Ø_Y", "Ø/2"] and c12["pose_sur"] == "base",
    (c12["e_reel"], c12["e"], s12["grandeurs"]["d_joint"], v12["etat"]))
inv12 = []
for hp in (3, 3.5, 4, 5, 6):
    s_ = calcul(predalle(20, hp, ("sections/0/Mx_inf", "20")))["sections"][0]
    inv12.append((hp, s_["grandeurs"]["d_joint"], s_["grandeurs"]["d_inf_x"]))
chk("DE-12 · couture automatique, peau de 3 à 6 cm : d au joint jamais plus grand que d en pleine prédalle (la couture est "
    "au-dessus de la base secondaire) — AVANT, h_p = 3 : 15,5 > 14,5 cm et h_p = 3,5 : 15,0 > 14,5 ; APRÈS, jamais",
    all(dj <= dp + 1e-9 for _, dj, dp in inv12), inv12)
txt12 = P.formulaire(e12)
chk("DE-12 · la rubrique Armatures dit où la couture repose : AVANT « sur la prédalle » ; APRÈS « sur la base principale, qui "
    "sort de la peau », pose « c + Ø_Y + ½ Ø = 3 + 1 + 0,4 = 4,4 cm »",
    "sur la base principale, qui sort de la peau" in txt12 and f"c + Ø<sub>Y</sub> + ½ Ø = 3 + 1 + 0,4 = 4,4{NB}cm" in txt12,
    re.findall(r'et-cout-pose">([^<]*(?:<[^>]+>[^<]*)*?)</span>', txt12)[:1])
r12b = calcul(predalle(22, 6, ("sections/0/Mx_inf", "20")))
chk("DE-12 · la prédalle par défaut (peau 6 cm, la base dedans) : la couture reste sur la prédalle, 6 + 0,5 = 6,5 cm (inchangé)",
    proche(r12b["sections"][0]["joint"]["couture"]["e_reel"], 6.5) and r12b["sections"][0]["joint"]["couture"]["pose_sur"] == "predalle")

# ======================================================================== DE-02 et DF-06 (texte, majeur)
print("\n=== DE-02, DF-06 · ce que le calcul ne vérifie pas, et ce qu'est τ ===")
e2 = note(("sections/0/My_inf", "12"), ("sections/0/nappes/inf/mode", "barres"), ("sections/0/faces/inf_y/couches/0/d", "16"),
          ("sections/0/faces/inf_y/couches/0/esp", "500"), ("sections/0/faces/inf_x/couches/0/d", "16"),
          ("sections/0/faces/inf_x/couches/0/esp", "500"))
res2 = P.resultat(copy.deepcopy(e2))
obs2 = N.observations(P._actif(e2), calcul(e2), 0)
ep2 = predalle(22, 6, ("sections/0/My_inf", "12"))
res2p = P.resultat(copy.deepcopy(ep2))
chk("DE-02 · dalle 20 cm, Ø16/500 en X et Y (500 mm > 400 mm de l'EC2 9.3.1.1(3)), « Conforme » : AVANT, sous le résultat et "
    "dans la note, « Non vérifiées : la flèche et la fissuration. » ; APRÈS, « Non vérifiés : l'espacement des barres et "
    "l'armature secondaire minimale (EN 1992-1-1 §9.3.1.1), la flèche et la fissuration. » — la prédalle aussi",
    C.aide(P.NON_VERIFIEES_CSP) in res2["resultat"] and "l'espacement des barres et l'armature secondaire minimale" in P.NON_VERIFIEES_CSP
    and any("l'espacement des barres et l'armature secondaire minimale (EN 1992-1-1 §9.3.1.1)" in o for o in obs2)
    and "Non vérifiées : la flèche et la fissuration." not in res2["resultat"]
    and C.aide(AP.NON_VERIFIES) in res2p["resultat"] and "l'espacement des barres et l'armature secondaire minimale" in AP.NON_VERIFIES,
    obs2[-1:])
chk("DF-06 · τ ≤ τ_adm,I : AVANT, « (une dalle sans étriers) » seulement ; APRÈS, le périmètre dit « méthode du bureau, efforts "
    "de service ; pas le V_Rd,c de l'EC2 » — dalle coulée et prédalle, fenêtres de calcul et note",
    all("méthode du bureau, efforts de service ; pas le V<sub>Rd,c</sub> de l'EC2" in t for t in (P.PERIMETRE_CSP, AP.PERIMETRE))
    # (26/12/2026, réunion de l'étape 5 — la suite SUIT : la note lit un indice de l'écran par son NOM, « V_Rd,c », que la planche
    #  compose — ``note_dalle._texte`` et ``compose``, étape 5, S3 point 5 ; le PDF imprime « VRd,c », l'indice à sa place)
    and C.aide(P.PERIMETRE_CSP) in res2["volets"] and any("pas le V_Rd,c de l'EC2" in o for o in obs2), obs2[-1:])

# ======================================================================== DE-03
print("\n=== DE-03 · prédalle à coulé en place mince : l'armature supérieure dans la peau, la couture à son niveau ===")
r3 = calcul(predalle(12, 8, ("sections/0/My_sup", "5"), ("sections/0/My_inf", "5")))
av3 = codes(r3, "superieure_dans_predalle")
av3c = codes(r3, "couture_croise_superieure")
chk("DE-03 · prédalle 12 / 8 cm (4 cm coulés), treillis 10/10/100/100 en haut : les fils X supérieurs, à 4,5 cm du dessus, ont "
    "leur dessous à 7 cm du bas, DANS la peau de 8 cm ; la couture (8,5 cm du bas) croise les fils Y supérieurs (8,5 cm) — AVANT, "
    "« Conforme », aucun message ; APRÈS, l'avertissement GRAVE « descend dans la prédalle (8 cm) » et celui de la couture",
    len(av3) == 1 and av3[0]["face"] == "sup_x" and av3[0]["grave"] and "(7 cm du dessous de la dalle) descend dans la prédalle (8 cm)"
    in av3[0]["message"] and len(av3c) == 1 and av3c[0]["face"] == "sup_y", (av3, av3c))
r3b = calcul(predalle(22, 6, ("sections/0/My_sup", "5"), ("sections/0/My_inf", "5")))
chk("DE-03 · la prédalle par défaut (22 / 6 cm) : ni l'un ni l'autre, avant comme après",
    not codes(r3b, "superieure_dans_predalle") and not codes(r3b, "couture_croise_superieure"), r3b["avertissements"])

# ======================================================================== DF-03
print("\n=== DF-03 · γs : le coefficient acier ELS du bureau, pas le γs partiel de l'EC2 ===")
opt3 = P._options(P._actif(P.nouvel_etat()))
chk("DF-03 · l'option γs : AVANT « γs acier », aide « Coefficient partiel de l'acier » ; APRÈS « γs acier ELS », aide "
    "« Coefficient acier ELS de la méthode du bureau … Ce n'est pas le γs = 1,15 de l'EC2 : les moments saisis sont de "
    "service » (le mot de la note PDF)",
    "γ<sub>s</sub> acier ELS" in opt3 and C.esc(P.AIDE_GAMMA_S) in opt3 and "Coefficient acier ELS" in P.AIDE_GAMMA_S
    and "1,15 de l'EC2" in P.AIDE_GAMMA_S and "partiel" not in opt3, re.findall(r"γ<sub>s</sub>[^<]*", opt3))

# ======================================================================== DF-07
print("\n=== DF-07 · l'étoile du sélecteur ne rend plus la section non conforme ===")
e7 = note(("sections/0/nappes/inf/mode", "barres"), ("sections/0/nappes/sup/mode", "barres"),
          *[(f"sections/0/faces/{f}/couches/0/{k}", v) for f, dd, es in (("inf_y", 10, 100), ("inf_x", 10, 150), ("sup_y", 8, 150),
                                                                           ("sup_x", 8, 150)) for k, v in (("d", str(dd)), ("esp", str(es)))],
          ("sections/0/Mx_inf", "22"), ("sections/0/My_inf", "20"))
c7 = POS.candidats_base(P._actif(e7), 0, "inf_y", ["barres"])
o7 = next(c for c in c7 if c["optimal"])
x7 = next(c for c in c7 if c["nom"] == "Ø12/250")
sel7 = P.selecteur(e7, "inf_y-0", ["barres"])
chk("DF-07 · dalle 20 cm, inf. Y Ø10/100, inf. X Ø10/150, M_x,inf = 22, M_y,inf = 20 (conforme) : AVANT, la plus petite qui "
    "tient (★) était Ø12/250 — posée, l'inf. X monte de 0,5 cm et passe à 100,04 %, section NON conforme ; APRÈS, ★ = Ø8/100, "
    "section conforme, et Ø12/250 dit « rend non conforme : inf. X »",
    o7["nom"] == "Ø8/100" and o7["statut_section"] == "ok" and x7["degrade"] == ["inf_x"] and not x7["ok"]
    and "rend non conforme : inf. X" in sel7, (o7["nom"], x7["degrade"]))

# ======================================================================== DF-08 et DE-04
print("\n=== DF-08, DE-04 · le joint gouverne la hauteur : l'écran et la note le disent ===")
for h8, hp8, mx8, my8, hj in ((14, 6, "12.5", "5", "15,0"), (16, 8, "14", "0", "17,5")):
    e8 = predalle(h8, hp8, ("sections/0/Mx_inf", mx8), ("sections/0/My_inf", my8))
    sec8 = N.sections(e8)[0]
    v8 = sec8["verifs"][0]["verdicts"][0]
    lignes8 = [N._texte(c_) for _, n_, c_ in CMP.findall(P.resultat(copy.deepcopy(e8))["resultat"]) if n_ == "Hauteur"]
    chk(f"DF-08 · prédalle {h8} / {hp8} cm, M_x,inf = {mx8.replace('.', ',')} : le bloc 1 « Vérification de la hauteur » de la "
        f"note — AVANT vert, « {h8} cm ≥ hauteur minimale de la dalle » (pleine prédalle) ; APRÈS rouge, « {h8} cm < hauteur "
        f"minimale au joint : {hj} cm », comme la ligne Hauteur de l'écran (les mots du verdict du joint, sur une ligne)",
        v8["etat"] == "ko" and v8["texte"].replace(NB, " ") == f"Épaisseur de la dalle : {h8} cm < hauteur minimale au joint : {hj} cm", v8)
    chk(f"DE-04 · la même prédalle, la ligne Hauteur de l'écran : AVANT « … > h = {h8} cm » ; APRÈS « … > h = {h8} cm · joint X »",
        any(l_.endswith(" · joint X") and f"h = {h8} cm" in l_.replace(NB, " ") for l_ in lignes8), lignes8[:2])
sec8b = N.sections(predalle(22, 6, ("sections/0/My_inf", "28")))[0]
chk("DF-08 · une prédalle dont la PLEINE prédalle gouverne la hauteur (22 / 6, M_y,inf = 28) : le bloc 1 inchangé (« hauteur "
    "minimale de la dalle »)", "hauteur minimale de la dalle" in sec8b["verifs"][0]["verdicts"][0]["texte"], sec8b["verifs"][0]["verdicts"])

# ======================================================================== DE-05
print("\n=== DE-05 · la cote d₁ ne cache plus la cote d (ce que l'œil voit : les boîtes des textes tournés) ===")


def boites_cotes(etat):
    """Les boîtes (page, texte, x0, x1, y0, y1) des libellés « d = … » et « d₁ = … » de la coupe, en coordonnées de la PAGE :
    chaque texte écrit par la coupe, mesuré dans sa police et son corps, passé par la matrice du canevas (les cotes
    verticales sont écrites dans un repère tourné)."""
    boites, vrai = [], SEC.draw_text

    def espion(c, x, y, txt, font, size, color=None, align="left", **k):
        lw = vrai(c, x, y, txt, font, size, color, align, **k)
        if txt.startswith(("d = ", "d₁ = ")):
            a, b, cc, d_, e_, f_ = c._currentMatrix
            g = x - (lw if align == "right" else (lw / 2 if align == "center" else 0))
            pts = [(a * px + cc * py + e_, b * px + d_ * py + f_) for px in (g, g + lw) for py in (y - 0.22 * size, y + 0.78 * size)]
            boites.append(((id(c), c.getPageNumber()), txt, min(p[0] for p in pts), max(p[0] for p in pts),
                           min(p[1] for p in pts), max(p[1] for p in pts)))
        return lw
    SEC.draw_text = espion
    try:
        fd, chemin = tempfile.mkstemp(suffix=".pdf")
        os.close(fd)
        N.document(etat, {}, chemin)
        os.remove(chemin)
    finally:
        SEC.draw_text = vrai
    return boites


faux5, n5 = [], 0
for type_ in ("coulee", "predalle"):
    for h5 in (12, 20, 30, 45):
        e5 = note(("type", type_), ("h", str(h5)), ("sections/0/My_inf", "10"))
        bx = boites_cotes(e5)
        d1s, ds = [b for b in bx if b[1].startswith("d₁")], [b for b in bx if b[1].startswith("d = ")]
        n5 += len(d1s)
        faux5 += [(type_, h5, a[1], b[1]) for a in d1s for b in ds
                  if a[0] == b[0] and a[2] < b[3] - 0.3 and b[2] < a[3] - 0.3 and a[4] < b[5] - 0.3 and b[4] < a[5] - 0.3]
chk(f"DE-05 · la coupe de la note, h = 12, 20, 30 et 45 cm, dalle et prédalle ({n5} cotes d₁) : AVANT, « d₁ = 4,5 cm » centré sur "
    "son segment, plus court que lui, recouvrait « d = 15,5 cm » (pdftotext : « d₁ = 4,5 cmd = 15,5 cm ») ; APRÈS, aucune boîte "
    "de d₁ ne chevauche une boîte de d (le libellé passe à droite de la ligne de cote)",
    n5 >= 8 and not faux5, faux5[:3])

# ======================================================================== DE-07
print("\n=== DE-07 · les messages ne parlent plus de l'écran Streamlit ; les tournures ===")
refus7 = []
for cle, val in (("h", "4"), ("b", "10"), ("enrobage", "25"), ("gamma_s", "0,9"), ("jeu_premier_lit", "-1"),
                 ("sections/0/faces/inf_y/couches/0/esp", "20"), ("sections/0/faces/inf_y/couches/0/esp", "600"),
                 ("sections/0/faces/inf_y/couches/0/dist", "0"), ("sections/0/faces/inf_y/yG", "0"), ("h", "20.5")):
    refus7.append(P.modifier(P.nouvel_etat(), cle.split("/"), val))
ep7 = predalle(22, 6)
refus7.append(P.modifier(ep7, ["h"], "6"))
chk("DE-07 · onze refus (bornes de h, b, c, γs, jeu, espacement, axe, y_G ; h = 20,5 ; la prédalle plus épaisse que la dalle) : "
    "AVANT « (bornes de l'écran Streamlit) », « un nombre entier cm », « L'écran Streamlit ramenait la prédalle sans le dire. » ; "
    "APRÈS « entre 25 et 500 mm, pas 600 mm », « un nombre entier de cm », et plus un mot de l'écran Streamlit ni du « module » (lot DH, étape 5)",
    all(m for m in refus7) and not any("Streamlit" in m or "module" in m for m in refus7) and "Épaisseur : un nombre entier de cm, pas 20,5" in refus7
    and "Espacement : entre 25 et 500 mm, pas 600 mm" in refus7, refus7)
e7b = note(("enrobage", "0"), ("sections/0/My_inf", "10"))
res7b = P.resultat(copy.deepcopy(e7b))
chk("DE-07 · enrobage 0 : AVANT « Enrobage nul : comme l'écran Streamlit, le calcul pose… » (écran et note PDF) ; APRÈS « Enrobage "
    "nul : le calcul pose les couches avec un enrobage de 3 cm. »",
    "Enrobage nul : le calcul pose les couches avec un enrobage de 3 cm." in [t for t, _ in messages(res7b["resultat"])]
    and "Streamlit" not in res7b["resultat"]
    and "Enrobage nul : le calcul pose les couches avec un enrobage de 3 cm." in N.observations(P._actif(e7b), calcul(e7b), 0))
e7c = note(("sections/0/nappes/inf/mode", "treillis_renforts"))
m7c = P.modifier(e7c, ["sections", 0, "nappes", "inf", "mode"], "treillis")
chk("DE-07 · Mixte avec 1 renfort, puis « Treillis soudé » : AVANT « porte 1 renfort : « Treillis soudé » seul les retirerait » ; "
    "APRÈS « … seul le retirerait. Le retirer … »",
    bool(m7c) and "seul le retirerait. Le retirer" in m7c and "les retirerait" not in m7c, m7c)

# ======================================================================== DE-09
print("\n=== DE-09 · la copie d'une dalle au nom long ===")
e9n = note(("nom", "D" * 58))
P.gerer_elements(e9n, "dupliquer")
nom9 = e9n["dalles"][1]["nom"]
r9n = P.resultat(e9n)
chk("DE-09 · une dalle de 58 caractères copiée : AVANT, « DDD… (copie) » de 66 caractères, coupé au calcul suivant (« DDD… ( ») "
    "avec l'avis « coupé à 60 à l'ouverture » ; APRÈS, 60 caractères au plus, finissant par « (copie) », et aucun avis",
    len(nom9) <= P.NOM_MAX and nom9.endswith(" (copie)") and nom9.startswith("D" * 52) and "avis" not in r9n
    and "coupé" not in r9n["resultat"], (len(nom9), nom9, r9n.get("avis")))

# ======================================================================== DF-10
print("\n=== DF-10 · la formule de h_u,min dans la note : « / 10 » ===")
sec10 = N.sections(note(("sections/0/My_inf", "30")))[0]
f10 = sec10["verifs"][0]["items"][0]
chk("DF-10 · la note, bloc 1 : AVANT « h_u,min = √(30·10⁶ / (12,96 · 1000 · 0,1709)) = 11,6 cm » (la racine donne 116,4 : des "
    "mm) ; APRÈS « … ) / 10 = 11,6 cm », comme l'écran",
    f10[0] == "f" and "Hauteur utile minimale" in f10[1] and r"} / 10 = \res{11,6" in f10[2], f10)

# ======================================================================== DE-10
print("\n=== DE-10 · deux membres égaux à l'écran ne sont plus séparés par « > » ===")


def ligne(e, nom):
    r = P.resultat(copy.deepcopy(e))
    return next((N._texte(c_) for _, n_, c_ in CMP.findall(r["resultat"]) if n_ == nom), None)


l10a = ligne(note(("sections/0/My_inf", "36.5225")), "Inférieure Y")
l10b = ligne(note(("sections/0/My_inf", "53.21221")), "Hauteur")
l10c = ligne(note(("sections/0/V", "84.5715")), "Effort tranchant")
chk("DE-10 · M_y,inf = 36,5225 (A_s,req = 785,43 > A_s = 785,40 mm²) : AVANT « A_s,néc = 785 > A_s = 785 mm² » ; APRÈS « 785,43 > "
    "785,40 »", l10a is not None and "785,43 > A_s = 785,40" in l10a.replace(NB, " "), l10a)      # (26/12/2026 — la suite SUIT : l'indice nommé)
chk("DE-10 · M_y,inf = 53,21221 (h_min = 20,00003 cm) : AVANT « h_min = 15,5 + 4,5 = 20,0 cm > h = 20 cm » ; APRÈS « … = 20,0 cm ≈ "
    "h = 20 cm » (le taux, 101 %, porte le verdict)", l10b is not None and "20,0 cm ≈ h = 20 cm" in l10b.replace(NB, " "), l10b)
chk("DE-10 · V = 84,5715 (τ = 0,5638100 et τ_adm,I = 0,5638095) : AVANT « τ = 0,56 > τ_adm,I = 0,56 » ; APRÈS « τ = 0,56 N/mm² ≈ "
    "τadm,I = 0,56 N/mm² »", l10c is not None and "0,56 N/mm² ≈ τ_adm,I = 0,56" in l10c.replace(NB, " "), l10c)   # (26/12/2026 — idem)
vol10 = P.resultat(note(("sections/0/My_inf", "36.5225")))["volets"]
chk("DE-10 · la fenêtre de calcul : AVANT « η = 785 / 785 = 101 % » ; APRÈS « η = 785,43 / 785,40 = 101 % »",
    "785,43 / 785,40" in vol10 and "785 / 785<" not in vol10)

# ======================================================================== DE-11
print("\n=== DE-11 · y_G au 1/100 dans sa formule, comme dans d et h_min ===")
e11 = predalle(20, 6, ("sections/0/My_inf", "40"), ("sections/0/faces/inf_y/couches/+", "1"))
fx11 = [N._texte(x) for x in re.findall(r'<div class="fx">(.*?)</div>', P.resultat(copy.deepcopy(e11))["volets"], re.S)]
yg11 = calcul(e11)["sections"][0]["grandeurs"]["yG_inf_y"]
chk(f"DE-11 · prédalle 20 cm, M_y,inf = 40, renfort 3 Ø12 en inf. Y (y_G = {C.fr(yg11, 4)} cm) : AVANT « y_G = … = 5,6 cm » puis "
    f"« d = 20 − 5,56 » ; APRÈS « y_G = … = {P._cm(yg11)} cm », le même nombre que dans d",
    # (26/12/2026, réunion de l'étape 5 — la suite SUIT : « y_G », l'indice nommé par ``note_dalle._texte``)
    any(t.startswith("y_G = Σ") and t.endswith(f" = {P._cm(yg11)} cm") for t in fx11)
    and any(t.startswith(f"d = h − y_G = 20 − {P._cm(yg11)} = ") for t in fx11) and P._cm(yg11) != C.fr(yg11, 1),
    [t for t in fx11 if t.startswith(("y_G", "d = "))][:3])

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom[:160], "|", str(info)[:200])
sys.exit(1 if KO else 0)

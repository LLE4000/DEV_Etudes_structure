# -*- coding: utf-8 -*-
"""La NOTE PDF du module « Maturité du béton » (30/12/2026).

La garde du site ; dès deux coulages, le récapitulatif de leurs objectifs ; puis UNE planche A4 paysage par coulage, celle des
notes Poutre et Dalle (``ndc_pdf/figures.py``) : à gauche la courbe des résistances et les données ; en tête, sur toute la
largeur, les objectifs — la cible, l'âge et le jour où elle est atteinte —, leurs verdicts, les avertissements, puis les
températures quand elles viennent d'un relevé ou de la météo ; dessous le calcul de chaque objectif, le gel, l'essai, les
hypothèses, et les valeurs jour par jour.

RIEN n'est calculé ici (R3) : les nombres et les formules sont ceux du moteur (``beton/maturite``), écrits comme à l'écran
(``api_web/age.py``) ; les dessins sont ceux de l'écran (``api_web/dessin_age.py``). Un objectif daté se juge par sa
comparaison, « 11,9 MPa < 21 MPa » : son taux ne s'imprime pas.

    sections(etat) -> [planche]        les planches, telles que le kit les lit
    pdf(etat, infos) -> octets         ValueError si une planche ne tient pas : jamais une note tronquée
    fichier(etat, infos)               ``age.telecharger(etat, "note_pdf", infos)`` l'appelle, le routeur le contrôle"""
import re
from datetime import datetime
from typing import Dict, List, Optional, Sequence

from beton.maturite import moteur as M
from ndc_pdf import data as ndc_data
from ndc_pdf import figures as FI
from ndc_pdf import riche as RI
from ndc_pdf.svg import peindre_svg

from . import age as A
from . import commun as C
from . import dessin_age as DA
from . import note_commune as NCO

TITRE = "Maturité du béton"
TITRE_NOTE = "Note de calcul — Maturité du béton"
ESTIMATION = "Estimation : avant une opération critique, confirmer la résistance par des éprouvettes conservées sur chantier."
ETATS = {"ok": "Vérifié", "attention": "À la limite", "nok": "Non vérifié"}
BANDES = {"r": "ko", "f": "att"}                     # la couleur d'un objectif daté (``age._niv``) ; vert sinon
AVERTIS = {M.GRAVE: "ko", M.ATTENTION: "att"}
H_TEMPERATURES = 220.0            # unités du dessin : la hauteur du tracé des températures


class Planche(FI.PlancheAFigures):
    LEGENDE_GARDE = "Résistance du béton au jeune âge : EN 1992-1-1 §3.1.2, en âge équivalent à 20 °C."
    TITRE_MINI = 7.0
    title_gap, filet_tab = FI.PlancheAFigures.TITRE_AERE, FI.PlancheAFigures.FILET_AERE


S = Planche()
LARGE, COLONNE, PAGE = S.largeur_colonne({"n_cols": 1}), S.largeur_colonne(), S.largeur_colonne({"n_cols": 1, "bande": False})


# ------------------------------------------------------------------ les textes
def _nom(nom: str) -> str:
    """Un nom TAPÉ, en texte riche : tel quel, « f_ck » (« 70 % de f_ck », le nom d'un modèle) avec son indice."""
    return re.sub(r"\bf_ck\b", "$f_{ck}$", nom.replace("$", " "))


def _plat(nom: str) -> str:
    return nom.replace("f_ck", "fck")


def _message(texte: str, noms: Sequence[str]) -> str:
    """Un message du moteur, ses symboles composés ; le nom d'un objectif reste comme il a été tapé."""
    return "".join(_nom(m) if m in noms else RI.auto(m) for m in re.split("(" + "|".join(map(re.escape, sorted(noms, key=len, reverse=True))) + ")", texte))


def _court(texte: str) -> str:
    """Ce qui n'est pas couvert, sans ses parenthèses ni son pourquoi : l'écran les garde."""
    return re.sub(r" \((?:[^()]|\([^()]*\))*\)", "", texte).split(" : ")[0]


def _atteint(o: Dict, t: Optional[float]) -> str:
    return A._jplus(t) if t is not None else ("jamais" if o["atteignable"] else "non atteignable")


def _f_prevu(o: Dict, f: float) -> str:
    """La résistance à l'âge prévu : au dixième, plus fine quand elle se lirait égale à la cible qu'elle n'atteint pas."""
    nd = 1
    while f < o["cible"] <= round(f, nd) and nd < 4:
        nd += 1
    return A._mpa(f, nd)


def _symbole(o: Dict, t: str = "") -> str:
    return f"$f_{{{'ck' if o['base'] == 'fck' else 'cm'}}}{t}$"


# ------------------------------------------------------------------ les blocs d'un coulage
def _bande(r: Dict, o: Dict) -> Dict:
    """Le verdict d'un objectif daté."""
    quand = f" ({A._instant(o['instant_prevu'], 'à')})" if o["instant_prevu"] else ""
    texte = (f"{_nom(o['nom'])} à {A._jplus(o['age_prevu'], True)}{quand} : {_symbole(o)} = {_f_prevu(o, o['f_prevu'])} "
             f"{'≥' if o['f_prevu'] >= o['cible'] else '<'} {A._cible_o(o)}")
    if o["etat"] == "attention":
        texte += f" ; avec {DA.marge_txt(r['temperature']['marge'])} °C de moins, {_f_prevu(o, o['f_prevu_prudent'])}"
    return {"texte": texte, "etat": BANDES.get(A._niv(o), "ok"), "riche": True,
            "cale": f"atteint à {A._jplus(o['t'])}" if o["t"] is not None else ("jamais atteint" if o["atteignable"] else "non atteignable")}


def _objectifs(r: Dict) -> Dict:
    prudent = r["synthese"]["prudent_distinct"]
    cols = [("Objectif", 98, "left"), ("Cible", 82, "left"), ("Comparée à", 44, "left"), ("Âge équivalent requis", 66, "right"), ("Atteint", 52, "right")]
    cols += [("Jour", 84, "right")] if r["temps"]["date"] else []
    cols += [(f"Prudent (− {DA.marge_txt(r['temperature']['marge'])} °C)", 58, "right")] if prudent else []
    lignes = []
    for o in r["objectifs"]:
        li = [("lab", _nom(o["nom"]), True), ("lab", A._cible_o(o) + (f" ({A._pct_saisi(o['pct'])} % de $f_{{ck}}$)" if o["mode"] == "pct" else "")),
              ("lab", _symbole(o, "(t)")), ("num", A._jours(o["t_T"], 2)), ("num", _atteint(o, o["t"]), True)]
        li += [("num", A._instant(o["instant"]) or "—")] if r["temps"]["date"] else []
        li += [("num", _atteint(o, o["prudent"]["t"]))] if prudent else []
        lignes.append(li)
    noms = [o["nom"] for o in r["objectifs"]]
    bandes = [_bande(r, o) for o in r["objectifs"] if o["age_prevu"] is not None]
    bandes += [{"texte": _message(a["message"], noms), "etat": AVERTIS[a["niveau"]], "riche": True}
               for a in sorted(r["avertissements"], key=lambda a: a["niveau"] != M.GRAVE) if a["niveau"] in AVERTIS]
    items = [("tab", FI.colonnes(LARGE, *cols), lignes)] + [("k", i) for i in range(len(bandes))]
    return {"titre": "Objectifs", "verdicts": bandes, "items": items + [("pr", _message(a["message"], noms)) for a in r["avertissements"] if a["niveau"] not in AVERTIS]}


def _temperatures(r: Dict) -> Dict:
    titre, origine = A._origine_temperatures(r)
    return {"titre": titre, "items": [("fig", DA.temperatures("note", r, DA.LARGEUR_DEBOUT, H_TEMPERATURES), None),
                                      ("pr", f"{origine} · {A._jours_connus(r)}.".replace("$", " "))]}


def _fx(formules: List[Dict]) -> List[tuple]:
    """Des formules du moteur, écrites comme à l'écran (``age._fx``) ; une valeur posée par la loi dit pourquoi."""
    out = []
    for f in formules:
        e = A._fx(f, A._repris(f, formules))
        out.append(FI.substitution(e["parts"], e["res"]) if len(e["parts"]) > 2 else ("pr", f"${RI.tex(e['parts'][0])}$ = " + RI.auto(e["parts"][1])))
    return out


def _durcissement(r: Dict) -> Dict:
    m = r["materiau"]
    source = m["durcissement"]["source"]
    return {"titre": "Béton", "entier": 0.5, "items": _fx(m["formules"]) + [("pr", RI.auto(f"{m['durcissement']['libelle'][:1].upper()}{m['durcissement']['libelle'][1:]} : {source}."))]}


def _objectif(o: Dict) -> Dict:
    """Le calcul d'un objectif, sans ce qui est dit ailleurs : f_cm (le béton), la variante prudente quand elle ne change rien, le
    taux (la comparaison est dans son verdict)."""
    meme = o["prudent"]["t"] == o["t"]
    return {"titre": _plat(o["nom"]), "items": _fx([f for f in o["formules"] if f["cle"] not in ("fcm", "taux") and not (meme and f["symbole"].endswith(M.SYM_PRUDENT))])}


def _gel(r: Dict) -> Dict:
    g = r["gel"]
    mot = "aucun"
    if g["premier_jour"] is not None:
        mot = (A._date_fr(g["date"]) if g["date"] else f"jour {g['premier_jour']}") + f" ({A._deg_nomme(g['T'], g['T_saisi'])})"
    base = "" if r["temperature"]["source"] == "constante" else (" (minimale horaire)" if g["base"] == "minimale" else " (moyenne du jour)")
    return {"titre": "Gel avant 5 MPa — EN 13670 §8.5(12)", "entier": 0.5, "items": _fx(g["formules"]) + [("v", "Premier jour de gel" + base, "", mot, "")]}


def _essai(x: Dict) -> Dict:
    """L'essai et l'âge équivalent où il tombe ; l'écart se lit sur les deux résistances (l'écran donne son pourcentage)."""
    quoi = "Cube de 150 mm" if x["eprouvette"] == "cube" else "Cylindre"
    return {"titre": "Essai sur éprouvettes", "entier": 0.5, "items": [("v", f"{quoi} à {A._jplus(x['age'], True)}", "", C.saisie(x["mpa"], 1), "MPa")] + _fx([f for f in x["formules"] if f["cle"] != "ecart"])}


def _jour_par_jour(r: Dict) -> Dict:
    """Le profil du moteur ; en gras, les jours où un objectif est atteint."""
    tb = r["tableau"]
    cols = [(("Jour", 18, "left"), lambda li: str(li["jour"]))]
    if r["temps"]["date"]:
        cols.append((("Date", 26, "left"), lambda li: A._date_fr(li["date"], False)))
    if r["temperature"]["source"] == "releve":
        cols += [(("T (°C)", 22, "right"), lambda li: A._t_jour(li["T"], li["source"])), (("Source", 40, "left"), lambda li: A.MOTS_SOURCE[li["source"]])]
        cols += [(("T min h", 26, "right"), lambda li: A._fr(li["T_min_h"]))] if tb["horaire"] else []
        cols.append((("k", 24, "right"), lambda li: C.fr(li["k"], 3)))
    cols += [(("$t_T$", 24, "right"), lambda li: C.fr(li["t_T"], 2)), (("$β_{cc}$", 24, "right"), lambda li: C.fr(li["beta"], 3)),
             (("$f_{cm}$", 22, "right"), lambda li: C.fr(li["fcm"], 1)), (("$f_{ck}$", 22, "right"), lambda li: C.fr(li["fck"], 1))]
    atteints = [o["t"] for o in r["objectifs"] if o["t"] is not None]
    lignes = [[("lab" if c[2] == "left" else "num", f(li), any(li["debut"] < t <= li["fin"] + 1e-12 for t in atteints)) for c, f in cols] for li in tb["lignes"]]
    return {"titre": "Valeurs jour par jour", "entier": 1, "items": [("tab", FI.colonnes(COLONNE, *(c for c, _f in cols)), lignes,
                                                        "Jour 0 : le bétonnage. $t_T$ en jours, en fin de jour ; résistances en MPa." + (" En gras : un objectif est atteint." if atteints else ""))]}


def _donnees(r: Dict) -> List[tuple]:
    m, tp, sy, tm = r["materiau"], r["temperature"], r["synthese"], r["temps"]
    du = m["durcissement"]
    beton = [("Classe", "", m["classe"], ""), ("Caractéristique", RI.tex("f_ck"), A._fr(m["fck"], 0), "MPa"), ("Moyenne", RI.tex("f_cm"), A._fr(m["fcm"], 0), "MPa"),
             ("Durcissement", "", {"beton": du["cle"], "ciment": f"ciment {du['cle']}", "r": f"r = {C.nb(du['r'], 2)}"}[du["mode"]], ""),
             ("Calé sur l'essai" if m["cale"] else "Coefficient", "s", C.nb(m["s"], 3), "")]
    fin = (f"{A._date_fr(tm['date'])} à " if tm["date"] else "") + f"{tm['heure']} h"
    if tp["source"] == "releve":
        conditions = [("Températures", "", f"{'météo' if tp['mode'] == 'meteo' and tp['meteo'] else 'relevé'} · {sy['n_jours']} j", ""), ("Moyenne", "", A._fr(sy["T_moy"]), "°C"),
                      ("Minimum · maximum", "", " · ".join(A._deg_nomme(sy[k], sy[k + "_saisi"])[:-3] for k in ("T_min", "T_max")), "°C")]
    else:
        conditions = [("Température constante", "", A._t_jour(tp["T"], "constante"), "°C")]
    if sy["prudent_distinct"]:
        conditions.append(("Variante prudente", "", f"− {DA.marge_txt(tp['marge'])}", "°C"))
    return [("BÉTON", beton), ("CONDITIONS", [("Fin du bétonnage", "", fin, "")] + conditions + [("Loi k(T)", "", m["loi"]["libelle"], "")]
                               + ([("Énergie d'activation", RI.tex("E_a"), C.nb(m["loi"]["Ea_kJ"], 1), "kJ/mol")] if m["loi"]["Ea_kJ"] else []))]


def _titre(c: Dict, i: int) -> str:
    return (c.get("nom") or "").strip() or f"Coulage {i + 1}"


def _planche(c: Dict, r: Dict, i: int) -> Dict:
    A._annee(r)
    courbe = DA.courbe("note", r, DA.LARGEUR_ETROITE)
    larges = [_objectifs(r)] + ([_temperatures(r)] if r["temperature"]["source"] == "releve" else [])
    verifs = [_durcissement(r)] + [_objectif(o) for o in r["objectifs"]] + [_gel(r)] + ([_essai(r["essai"])] if r["essai"] else [])
    verifs += [{"titre": "Hypothèses", "items": [("pr", ESTIMATION), ("pr", RI.auto("Non couvert : " + " ; ".join(map(_court, r["non_couvert"])) + "."))]}, _jour_par_jour(r)]
    for n, v in enumerate(larges + verifs):
        v["num"] = n + 1
    blocs = _donnees(r)
    o = r["objectifs"][r["resume"]["objectif"] if r["resume"]["date"] else 0]
    return {"poutre": _titre(c, i), "section": f"{r['materiau']['classe']} · {A._dur_court(r['materiau'])}", "acier": f"{_plat(o['nom'])} : {_atteint(o, o['t'])}",
            "etat": ETATS[r["resume"]["etat"]] if r["resume"]["date"] else "", "titre_coupe": "RÉSISTANCES", "coupe_h": FI.taille(courbe, S.coupe_w, None)[1],
            "dessin": lambda d, x, y, w, h, _s: peindre_svg(d.c, courbe, x, y, w, h, marge=0.0, riche=True), "blocs": blocs,
            "reserve": 26 + 13 * max(len(lignes) for _t, lignes in blocs), "larges": larges, "verifs": verifs}


# ------------------------------------------------------------------ la note entière
def _recapitulatif(coulages: List[Dict], rs: List[Dict]) -> Dict:
    """Tous les objectifs de la note : la page qu'on garde sur le chantier."""
    A._ANNEE[0] = None                             # (les dates en entier : les coulages peuvent être de deux années)
    cols = FI.colonnes(PAGE, ("Coulage", 120, "left"), ("Béton", 104, "left"), ("Fin du bétonnage", 84, "left"), ("Objectif", 112, "left"), ("Cible", 50, "right"),
                       ("Atteint", 58, "right"), ("Jour", 104, "right"), ("Âge prévu", 46, "right"), ("Résistance à l'âge prévu", 74, "right"), ("État", 58, "right"))
    lignes = []
    for i, (c, r) in enumerate(zip(coulages, rs)):
        m, tm = r["materiau"], r["temps"]
        for k, o in enumerate(r["objectifs"]):
            date = o["age_prevu"] is not None
            tete = [_titre(c, i).replace("$", " "), f"{m['classe']} · {A._dur_court(m)}", (f"{A._date_fr(tm['date'])} à " if tm["date"] else "") + f"{tm['heure']} h"] if k == 0 else [""] * 3
            lignes.append([("lab", tete[0], True), ("lab", tete[1]), ("lab", tete[2]), ("lab", _nom(o["nom"])), ("num", A._cible_o(o)), ("num", _atteint(o, o["t"]), True),
                           ("num", A._instant(o["instant"]) or "—"), ("num", A._jplus(o["age_prevu"], True) if date else "—"),
                           ("num", _f_prevu(o, o["f_prevu"]) if date else "—"), ("num", ETATS[o["etat"]] if date else "", o["etat"] == "nok")])
    dates = [r["resume"]["etat"] for r in rs if r["resume"]["date"]]
    pire = next((e for e in ("nok", "attention", "ok") if e in dates), None)
    return {"poutre": "Récapitulatif", "section": f"{len(rs)} coulages", "etat": ETATS.get(pire, ""), "bande": False, "n_cols": 1,
            "verifs": [{"num": 1, "titre": "Objectifs", "items": [("tab", cols, lignes)]}]}


def sections(etat: Dict) -> List[Dict]:
    coulages = etat.get("coulages") or []
    if not coulages:
        raise ValueError("La note n'a aucun coulage : rien à imprimer.")
    rs = [M.calculer(A._moteur(c)) for c in coulages]
    return ([_recapitulatif(coulages, rs)] if len(rs) > 1 else []) + [_planche(c, r, i) for i, (c, r) in enumerate(zip(coulages, rs))]


def pdf(etat: Dict, infos: Optional[Dict] = None) -> bytes:
    doc = ndc_data.construire_doc(NCO.infos_doc(NCO.nom_note(infos, etat.get("coulages"), TITRE), infos, TITRE), datetime.today().strftime("%d/%m/%Y"))
    return S.note(sections(etat), dict(doc, titre=TITRE_NOTE))


def fichier(etat: Dict, infos: Optional[Dict] = None) -> Dict:
    return NCO.fichier(NCO.nom_note(infos, etat.get("coulages"), TITRE), pdf(etat, infos))

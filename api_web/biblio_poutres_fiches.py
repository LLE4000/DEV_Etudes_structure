# -*- coding: utf-8 -*-
"""La vue « FORMULAIRE » de la rubrique Poutres (docs/site/BIBLIOTHEQUE_AUTRES.md § 9.3) : le CHOIX VISUEL — schéma
d'appuis, puis chargement, puis variante — et la FICHE du cas : le schéma coté et, tout de suite après (à côté de lui au
PC), les FORMULES — réactions, V(x), M(x), θ(x) et w(x) par tronçon avec leur domaine, valeurs remarquables et leurs
positions ; puis un bloc repliable (domaine de validité, convention de signes, légende : fermé à l'écran, imprimé en
entier) ; puis l'EXEMPLE NUMÉRIQUE et ses diagrammes. Une fiche se lit et s'imprime sans rien saisir ; « Ouvrir ce cas
dans le calculateur » règle les appuis, les portées, la charge et la rigidité de l'exemple.

Les formules sont celles du moteur (rdm/formulaire_poutres.py), qui les ÉVALUE pour l'exemple et les a comparées à la
résolution générale avant de les rendre ; les diagrammes sont ceux du calculateur (api_web/biblio_poutres_dessin.py).
Ce fichier choisit, compose et formate.
"""
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

from acier.profiles import catalogue as KA
from api_web import biblio_autres as A
from api_web import biblio_formulaire as FO
from api_web import biblio_poutres as BP
from api_web import biblio_poutres_dessin as D
from api_web import commun as C
from rdm import formulaire_poutres as FP

n, r, m = A.n, A.r, A.m
PROFIL_EXEMPLE = "IPE 300"
# le choix visuel : (clé, libellé, nombre d'appuis et de travées, les fiches de l'étape 2)
SCHEMAS = (
    ("appuis", "Deux appuis", "2 appuis · 1 travée", ("appuis_P", "appuis_q")),
    ("console", "Console", "1 encastrement", ("console_P", "console_q")),
    ("enc_app", "Encastrée–appuyée", "1 encastr. + 1 appui", ("enc_app_q", "enc_app_P")),
    ("bi_enc", "Bi-encastrée", "2 encastrements", ("bi_enc_q", "bi_enc_P")),
    ("continue_2", "Continue", "3 appuis · 2 travées", ("continue_2_q",)),
    ("continue_4", "Continue", "5 appuis · 4 travées", ("continue_4_q",)),
    ("continue_autres", "Continue · autres", "4 ou 6 appuis, inégales", ("continue_3_q", "continue_5_q", "generale")),
)
SCHEMA_DE = {f: s for s, _, _, fs in SCHEMAS for f in fs}
LIB_CHARGE = {"appuis_P": ("Ponctuelle", "P en x = a"), "appuis_q": ("Répartie", "q sur toute la portée"),
              "console_P": ("Ponctuelle", "P en x = a"), "console_q": ("Répartie", "q sur toute la longueur"),
              "enc_app_q": ("Répartie", "q sur toute la portée"), "enc_app_P": ("Ponctuelle", "P en x = a"),
              "bi_enc_q": ("Répartie", "q sur toute la portée"), "bi_enc_P": ("Ponctuelle", "P en x = a"),
              "continue_2_q": ("Répartie", "q sur les 2 travées"), "continue_4_q": ("Répartie", "q sur les 4 travées"),
              "continue_3_q": ("4 appuis · 3 travées", "q sur les 3 travées égales"), "continue_5_q": ("6 appuis · 5 travées", "q sur les 5 travées égales"),
              "generale": ("Méthode générale", "travées inégales, charges quelconques")}
UNITE = {"R": "kN", "Me": "kN·m", "V": "kN", "M": "kN·m", "θ": "mrad", "w": "mm"}          # l'exemple numérique
UNITE_SYM = {"R": "kN", "Me": "kN·m", "V": "kN", "M": "kN·m", "θ": "rad", "w": "m"}        # les formules (unités cohérentes)
FACTEUR = {"θ": 1000.0, "w": 1000.0}             # rad → mrad, m → mm
CONVENTIONS = ("x se compte depuis l'appui A (l'encastrement d'une console), vers la droite.",
               "Une charge vers le bas est positive ; une réaction vers le haut est positive.",
               "V(x) : somme des forces à gauche de la section ; V = dM/dx.",
               "M(x) > 0 quand la fibre inférieure est tendue ; un moment d'encastrement est négatif (fibre supérieure tendue).",
               "w(x) > 0 vers le bas (E·I·w″ = −M) ; θ(x) = w′(x) > 0 quand la poutre descend vers la droite.")


# ================================================================================================ la rigidité de l'exemple
def rigidite_exemple() -> Dict:
    """IPE 300, flexion autour de y (l'exemple de toutes les fiches ; le calculateur s'ouvre avec lui) : E, I, E·I."""
    p = KA.par_nom()[PROFIL_EXEMPLE]
    E = BP.E_ACIER
    return {"profil": PROFIL_EXEMPLE, "E": E, "I": p["Iy"], "EI": E * p["Iy"] * 1e-5}


# ================================================================================================ les dessins
def _appui(x: float, y: float, typ: str, gauche: bool = True, k: float = 1.0) -> str:
    if typ == "E":
        s = -1 if gauche else 1
        hach = "".join(f'<path class="sol" d="M{x:.1f} {y - 9 * k + 4.5 * k * j:.1f}l{s * 5 * k:.1f} {4 * k:.1f}"/>' for j in range(5))
        return f'<g class="appui"><path class="mur" d="M{x:.1f} {y - 11 * k:.1f}V{y + 11 * k:.1f}"/>{hach}</g>'
    return (f'<g class="appui"><path class="tri" d="M{x:.1f} {y + 1.5 * k:.1f}l{-6 * k:.1f} {10 * k:.1f}h{12 * k:.1f}z"/>'
            f'<path class="sol" d="M{x - 8 * k:.1f} {y + 13.5 * k:.1f}h{16 * k:.1f}"/></g>')


def _appuis_de(schema: str) -> Tuple[List[float], List[str]]:
    """Positions relatives (0…1) et types (A appui, E encastrement, L libre) des appuis d'un schéma."""
    if schema == "appuis":
        return [0.0, 1.0], ["A", "A"]
    if schema == "console":
        return [0.0, 1.0], ["E", "L"]
    if schema == "enc_app":
        return [0.0, 1.0], ["E", "A"]
    if schema == "bi_enc":
        return [0.0, 1.0], ["E", "E"]
    if schema.startswith("continue_") and schema[-1].isdigit():
        k = int(schema[-1])
        return [i / k for i in range(k + 1)], ["A"] * (k + 1)
    return [0.0, 5 / 12, 1.0], ["A", "A", "A"]                 # travées inégales (la méthode générale)


def picto(schema: str, charge: Optional[str] = None, a_rel: Optional[float] = None) -> str:
    """Un pictogramme du choix visuel (64 × 30) : les appuis, et la charge si elle est donnée (``a_rel`` : la position
    relative d'une charge ponctuelle)."""
    x0, x1, y = 7.0, 57.0, 17.0
    X = lambda t: x0 + (x1 - x0) * t                                       # noqa: E731
    pos, typ = _appuis_de(schema)
    s = f'<path class="poutre" d="M{x0:.1f} {y:.1f}H{x1:.1f}"/>'
    for i, (t, ty) in enumerate(zip(pos, typ)):
        if ty != "L":
            s += _appui(X(t), y, ty, i == 0, 0.62)
    if charge == "P":
        xa = X(0.5 if a_rel is None else a_rel)
        s += f'<path class="ch" d="M{xa:.1f} {y - 13:.1f}V{y - 4:.1f}"/><path class="ch pte" d="M{xa:.1f} {y - 1.5:.1f}l-2.6 -4.5h5.2z"/>'
    elif charge == "q":
        s += f'<path class="ch-b" d="M{x0:.1f} {y - 2:.1f}V{y - 9:.1f}H{x1:.1f}V{y - 2:.1f}"/>'
    return f'<svg class="fo-pic" viewBox="0 0 64 30" aria-hidden="true">{s}</svg>'


def schema_symbolique(fid: str, var: str) -> str:
    """Le SCHÉMA COTÉ de la fiche, en lettres : appuis et leurs noms, la charge (P ou q), les cotes (a, b, L), l'axe x
    depuis A, le sens positif de w, les réactions et les moments d'encastrement."""
    fi = FP.FICHES[fid]
    schema = fi["schema"]
    W_, x0, x1, yb = 640.0, 78.0, 562.0, 84.0
    X = lambda t: x0 + (x1 - x0) * t                                       # noqa: E731
    pos, typ = _appuis_de(schema)
    t = D.texte
    s = ""
    # la charge
    if fi["charge"] == "P":
        a_rel = {"milieu": 0.5, "bout": 1.0}.get(var, 0.36)
        xa = X(a_rel)
        s += f'<g class="charge"><path class="ch fo" d="M{xa:.1f} {yb - 52:.1f}V{yb - 5:.1f}"/><path class="ch pte" d="M{xa:.1f} {yb - 3:.1f}l-3.6 -7.5h7.2z"/>'
        s += t(xa, yb - 58, "P", "ch-t") + "</g>"
    else:
        xa = None
        nb = 26
        fl = "".join(f'<path class="ch" d="M{x0 + (x1 - x0) * j / nb:.1f} {yb - 30:.1f}V{yb - 6:.1f}"/>'
                     f'<path class="ch pte" d="M{x0 + (x1 - x0) * j / nb:.1f} {yb - 3:.1f}l-3 -6h6z"/>' for j in range(nb + 1))
        s += f'<g class="charge"><path class="ch-b" d="M{x0:.1f} {yb - 3:.1f}V{yb - 30:.1f}H{x1:.1f}V{yb - 3:.1f}z"/>{fl}{t((x0 + x1) / 2, yb - 38, "q", "ch-t")}</g>'
    # la poutre, les appuis, leurs noms
    s += f'<path class="poutre" d="M{x0:.1f} {yb:.1f}H{x1:.1f}"/>'
    noms = "ABCDEF"
    for i, (tt, ty) in enumerate(zip(pos, typ)):
        x = X(tt)
        if ty == "L":
            s += t(x + 4, yb + 26, "B (libre)", "nom", "end")
            continue
        s += _appui(x, yb, ty, i == 0, 1.25)
        s += t(x, yb + 38, noms[i], "nom")
    if xa is not None and 0 < xa - x0 < x1 - x0:
        s += t(xa, yb + 20, "C", "nom")
    # les réactions (et les moments d'encastrement, une ligne plus bas : la feuille de style écrit ces textes jusqu'à 20 unités au
    # téléphone — à 14 unités d'écart, « M_A » mordait « R_A »)
    y_re = yb + 90
    for i, (tt, ty) in enumerate(zip(pos, typ)):
        if ty == "L":
            continue
        x = X(tt)
        ancre = "start" if i == 0 else ("end" if i == len(pos) - 1 else "middle")
        xt = x - 12 if ancre == "start" else (x + 12 if ancre == "end" else x)
        s += f'<path class="re" d="M{x:.1f} {yb + 74:.1f}V{yb + 52:.1f}"/><path class="re pte" d="M{x:.1f} {yb + 49:.1f}l-3.6 7.5h7.2z"/>'
        s += t(xt, y_re, f"R_{noms[i]}", "re-t", ancre)
        if ty == "E":
            s += t(xt, y_re + 23, f"M_{noms[i]}", "re-t", ancre)
    # les cotes
    yc = y_re + (47 if "E" in typ else 34)
    rangs: List[List[Tuple[float, float, str]]] = []         # a et b (une charge ponctuelle), puis la portée ou les travées
    if fi["charge"] == "P" and var != "bout":
        rangs.append([(0.0, a_rel, "a")] + ([(a_rel, 1.0, "b")] if schema != "console" else []))
    if schema.startswith("continue_") and schema[-1].isdigit():
        k = int(schema[-1])
        rangs.append([(j / k, (j + 1) / k, "L") for j in range(k)])
    elif schema == "generale":
        rangs.append([(0.0, 5 / 12, "L_1"), (5 / 12, 1.0, "L_2")])
    else:
        rangs.append([(0.0, 1.0, "L")])
    for i, rang in enumerate(rangs):
        y_ = yc + 24 * i
        for u, v, nom in rang:
            xa_, xb_ = X(u), X(v)
            s += f'<path class="cote" d="M{xa_:.1f} {y_:.1f}H{xb_:.1f}M{xa_:.1f} {y_ - 5:.1f}v10M{xb_:.1f} {y_ - 5:.1f}v10"/>'
            s += t((xa_ + xb_) / 2, y_ - 6, nom, "cote-t")
    ycL = yc + 24 * (len(rangs) - 1)
    # l'axe x et le sens positif de la flèche
    ya = ycL + 30
    s += (f'<g class="fo-axe"><path d="M{x0:.1f} {ya:.1f}H{x0 + 70:.1f}"/><path class="pte" d="M{x0 + 74:.1f} {ya:.1f}l-7 -3.4v6.8z"/>'
          f'{t(x0 + 82, ya + 4, "x", "fo-ax", "start")}'
          f'<path d="M{x1 - 30:.1f} {ya - 16:.1f}V{ya + 2:.1f}"/><path class="pte" d="M{x1 - 30:.1f} {ya + 6:.1f}l-3.4 -7h6.8z"/>'
          f'{t(x1 - 22, ya + 2, "w > 0", "fo-ax", "start")}</g>')
    H = ya + 22
    return (f'<svg class="rdm-svg fo-svg" viewBox="0 0 {W_:.0f} {H:.0f}" role="img" aria-label="Schéma coté : appuis, charge, cotes, axe x et sens '
            f'positif de la flèche">{s}</svg>')


# ================================================================================================ l'exemple numérique
def _val(genre: str, v: float) -> float:
    return v * FACTEUR.get(genre, 1.0)


def _ligne_exemple(q: Dict, variables: Dict[str, float], cle: str) -> Dict:
    """Une ligne de la feuille : la formule de la fiche, les valeurs remplacées (× 1000 pour des mm ou des mrad), le
    résultat ÉVALUÉ par le moteur."""
    genre = q["genre"]
    vv = dict(variables, x=q["x_val"]) if q.get("x_val") is not None else variables
    val = FO.remplacer(q["f"], vv)
    if genre in FACTEUR:
        val = f"({val}) × 1000"
    nom = q["nom"] + (f" · {q['ou']}" if q.get("ou") else "")
    if q.get("x_val") is not None and q["ou"] and q["x"] not in ("0", "L"):
        nom += f" = {r(q['x_val'])} m"
    return A.ligne(q["sym"], nom, q["f"], val, r(_val(genre, q["valeur"]), 3 if genre == "θ" else 2), UNITE[genre], q.get("si_txt", ""),
                   False, cle)


def _donnee(k: str, v: float) -> str:
    """Une donnée de l'exemple, une écriture partout : une charge entière (« P = 20 kN »), une longueur à deux décimales."""
    return C.fr(v, 0) if k in ("P", "q") else r(v)


def _donnees_txt(donnees: Dict[str, float], rig: Dict) -> str:
    unites = {"P": "kN", "q": "kN/m", "L": "m", "a": "m", "L_1": "m", "L_2": "m"}
    d = " · ".join(f"{m(k)} = {_donnee(k, v)} {unites[k]}" for k, v in donnees.items())
    return (f'{d} · {C.esc(rig["profil"])}, flexion autour de y : E = {C.fr(rig["E"], 0)} MPa, I<sub>y</sub> = {r(rig["I"], 1)} cm⁴ '
            f'→ E·I = {r(rig["EI"], 1)} kN·m²')


def _diagrammes(sol, EI: float) -> str:
    noms = BP.noms_charges(sol.charges)
    return f'<figure class="rdm-dessin fo-diag">{D.dessin(sol, sol.charges, noms, None, "mm", 1000.0 / EI, 2, glisser=False)}</figure>'


# ================================================================================================ « Ouvrir ce cas dans le calculateur »
def sel_calcul(fid: str, var: str) -> Dict:
    """Les paramètres du calculateur pour l'exemple de la fiche : modèle, portées, UNE charge (les autres effacées),
    rigidité de l'exemple (IPE 300, axe fort), section lue et grandeur de la bande remises à leur défaut."""
    fi = FP.FICHES[fid]
    d = FP.donnees_de_variante(fid, var, fi["exemples"][var or ""]) if fi.get("general") else dict(fi["exemples"][""])
    p: Dict = {"vue": "calculer", "modele": fi["modele"], "n": 1, "x": None, "g": "M", "rig": "acier", "fam": "IPE", "profil": PROFIL_EXEMPLE, "axe": "y"}
    for i in range(2, 6):
        p[f"L{i}"] = None
    if fi["modele"] == "continue":
        if fid == "generale":
            p.update(nt=2, L1=d["L_1"], L2=d["L_2"])
        else:
            p.update(nt=fi["n"], L1=d["L"])
    else:
        p.update(nt=None, L1=d["L"])
    if fi["charge"] == "P":
        p.update(t1="P", v1=d["P"], a1=d["a"], b1=None, s1=None)
    else:
        p.update(t1="q", v1=d["q"], a1=None, b1=None, s1=None)
    return p


# ================================================================================================ les fiches
def _choix(fid: str, var: str) -> str:
    schema = SCHEMA_DE[fid]
    e1 = [({"fiche": fs[0], "var": None}, picto(k), lib, sous, k == schema) for k, lib, sous, fs in SCHEMAS]
    fs = next(f for k, _, _, f in SCHEMAS if k == schema)
    e2 = [({"fiche": f, "var": None}, picto(FP.FICHES[f]["schema"] if not f.startswith("continue_") else f"continue_{FP.FICHES[f]['n']}",
                                          {"P": "P", "q": "q"}.get(FP.FICHES[f]["charge"])), LIB_CHARGE[f][0], LIB_CHARGE[f][1], f == fid) for f in fs]
    etapes = [FO.etape(1, "Schéma d'appuis", e1), FO.etape(2, "Chargement", e2)]
    vs = FP.FICHES[fid]["variantes"]
    if vs:
        e3 = [({"fiche": fid, "var": k}, picto(schema, "P", {"milieu": 0.5, "bout": 1.0}.get(k, 0.33)), lib, txt, k == var) for k, lib, txt, _ in vs]
        etapes.append(FO.etape(3, "Variante", e3))
    return FO.choix(etapes, "Une fiche se lit et s'imprime sans rien saisir ; « Ouvrir ce cas dans le calculateur » règle les appuis et les charges.")


def _bloc_formules(titre: str, grp: Sequence[Dict]) -> str:
    return f'<h4>{titre}</h4>' + FO.formules([FO.formule(q["sym"], q["f"], UNITE_SYM[q["genre"]], q["nom"],
                                                         " · ".join(x for x in (q["ou"], q.get("si_txt", "")) if x)) for q in grp])


def _troncons(troncons: Sequence[Dict]) -> str:
    out = ""
    for t in troncons:
        lignes = [FO.formule(f"{g}(x)", t[g], {"V": "kN", "M": "kN·m", "θ": "rad", "w": "m"}[g]) for g in ("V", "M", "θ", "w")]
        out += f'<div class="fo-tr"><h5>Tronçon {t["nom"]} · <span>{m(t["domaine"])}</span></h5>{FO.formules(lignes)}</div>'
    return f'<h4>Par tronçon</h4><div class="fo-trs">{out}</div>'


def _tete(fid: str, var: str, sous_titre: str) -> str:
    fi = FP.FICHES[fid]
    href = FO.lien("poutres", fiche=fid, var=var or None)
    return FO.entete(fi["titre"], sous_titre, sel_calcul(fid, var),
                     href, "Appuis, portées, charge et rigidité de l'exemple : la saisie en cours est remplacée")


def _cadre(fid: str, var: str, corps: str, hyp: Sequence[str]) -> str:
    fi = FP.FICHES[fid]
    entete = A.entete_impression(f"Formulaire de poutres · {fi['titre']}", fi["appuis"], hyp)
    return f'<div class="rdm rdm-fo">{entete}{_choix(fid, var)}<article class="fo-fiche" data-fiche="{fid}">{corps}</article></div>'


def fiche_simple(fid: str, var: str) -> Tuple[str, Dict]:
    """Une fiche à une travée : (HTML, ce que la bande dit)."""
    fi = FP.FICHES[fid]
    rig = rigidite_exemple()
    ex = FP.exemple(fid, var, rig["EI"])
    g = fi["general"]
    donnees = list(fi["donnees"]) + list(FP.COMMUNES)
    vs = dict((k, (lib, txt)) for k, lib, txt, _ in fi["variantes"])
    sous = f'{fi["appuis"]} · rigidité E·I constante' + (f" · variante : {vs[var][0].lower()} ({m(vs[var][1])})" if var else "")
    corps = _tete(fid, var, sous)
    # les FORMULES d'abord, à côté du schéma au PC : celles de la variante choisie (valeurs immédiates), puis le cas
    # général — réactions, V, M, θ, w par tronçon, valeurs remarquables — puis les valeurs immédiates d'une autre variante
    avant, apres = "", ""
    for k, (titre, grp) in (fi["particulier"] or {}).items():
        bloc = FO.section(titre, _bloc_formules("Valeurs immédiates", grp), "fo-imm" + (" on" if k == var else ""))
        if k == var:
            avant += bloc
        else:
            apres += bloc
    contenu = _bloc_formules("Réactions" + (" et moments d'encastrement" if any(q["genre"] == "Me" for q in g["reactions"]) else ""), g["reactions"])
    if g["derives"]:
        contenu = FO.formules([FO.formule(s, f, "m" if s in ("b", "c") else "") for s, f in g["derives"]]) + contenu
    contenu += _troncons(g["troncons"]) + _bloc_formules("Valeurs remarquables", g["remarquables"])
    figure = f'<figure class="rdm-dessin fo-dessin">{schema_symbolique(fid, var)}</figure>'
    corps += FO.flux(figure, avant + FO.section(g["titre"], contenu, "fo-gen") + apres)
    # le domaine, la convention et la légende : un bloc compact et repliable SOUS les formules (imprimé en entier)
    corps += FO.repli("Domaine de validité, convention de signes, légende",
                      f'<div class="fo-cols">{FO.puces("Domaine de validité", fi["validite"])}{FO.puces("Convention de signes", CONVENTIONS)}'
                      f'{FO.legende(donnees)}</div>')
    # l'exemple : la formule, puis les valeurs, puis le résultat du moteur
    titre_ex = "Exemple numérique" + (f" · {vs[var][0].lower()}" if var else "")
    lignes = [_ligne_exemple(q, ex["variables"], f"ex_{i}") for i, q in enumerate(ex["lignes"])]
    corps += FO.section(titre_ex, f'<p class="fo-exd">{_donnees_txt(ex["donnees"], rig)}</p>{A.feuille([("Formule, valeurs, résultat", "contrôlés contre la résolution générale", lignes)])}'
                        f'{_diagrammes(ex["sol"], rig["EI"])}', "fo-ex")
    cle = next((q for q in ex["lignes"] if q["genre"] == "M" and q.get("ext") == "M_max"), None) or next(q for q in ex["lignes"] if q["genre"] in ("Me", "M"))
    unites = {"P": "kN", "q": "kN/m", "L": "m", "a": "m"}
    bande = {"valeur": r(cle["valeur"]), "unite": "kN·m", "sym": cle["sym"], "nom": f"{cle['nom']} — {cle['f']}",
             "phrase": "exemple de la fiche : " + " · ".join(f"{k} = {_donnee(k, v)} {unites[k]}" for k, v in ex["donnees"].items())}
    hyp = [fi["appuis"] + " · " + (vs[var][0] if var else g["titre"]), "Poutre droite de rigidité E·I constante, élastique linéaire, petites déformations (Euler-Bernoulli).",
           "Conventions : x depuis A ; charge vers le bas positive ; M > 0 fibre inférieure tendue ; w > 0 vers le bas."]
    return _cadre(fid, var, corps, hyp), bande


def _frac(x: Fraction) -> str:
    """Une fraction exacte, le signe moins typographique : « −3/28 »."""
    s = str(abs(x.numerator)) if x.denominator == 1 else f"{abs(x.numerator)}/{x.denominator}"
    return (A.MOINS + s) if x < 0 else s


def fiche_continue(fid: str) -> Tuple[str, Dict]:
    """La fiche d'une poutre continue à travées ÉGALES sous charge uniforme : la méthode (trois moments), les
    coefficients exacts du moteur, les formules par travée, l'exemple (résolution générale) et les contrôles."""
    fi = FP.FICHES[fid]
    k = fi["n"]
    rig = rigidite_exemple()
    d = fi["exemples"][""]
    q, L = d["q"], d["L"]
    ex = FP.exemple_continue(k, q, L, rig["EI"])
    c, sol = ex["coef"], ex["sol"]
    noms = "ABCDEF"
    corps = _tete(fid, "", f'{fi["appuis"]} · rigidité E·I constante · charge uniforme q sur toutes les travées')
    donnees = (("q", "charge répartie uniforme, sur toutes les travées", "kN/m"), ("L", "portée de chaque travée (toutes égales)", "m")) + FP.COMMUNES[:1] + (
        ("x", "abscisse depuis l'appui de gauche de la travée", "m"), ("M_g, M_d", "moments sur les appuis de gauche et de droite de la travée", "kN·m"),
        ("V_g", "effort tranchant à droite de l'appui de gauche de la travée", "kN"))
    validite = ("Travées ÉGALES, rigidité E·I constante, appuis simples indéformables, charge uniforme sur TOUTES les travées.",
                "Pour des travées inégales ou d'autres charges (partielles, ponctuelles, couples), voir la méthode générale : "
                "le calculateur résout les équations de compatibilité.") + FP.VALIDITE[1:]
    # les FORMULES d'abord, à côté du schéma au PC : réactions et moments sur appuis (coefficients EXACTS du moteur), la
    # travée — V, M, θ, w —, les extrema par travée ; puis la méthode (les équations de compatibilité)
    appuis = ([FO.formule(f"R_{noms[i]}", f"{_frac(x)}·q·L", "kN", f"réaction en {noms[i]} · coefficient {r(float(x), 4)}") for i, x in enumerate(c["R"])]
              + [FO.formule(f"M_{noms[i]}", f"{_frac(x)}·q·L²", "kN·m", f"moment sur l'appui {noms[i]} · coefficient {r(float(x), 4)}")
                 for i, x in enumerate(c["M"]) if 0 < i < k])
    formules = FO.section(f"Réactions et moments sur appuis · {k + 1} appuis / {k} travées égales",
                          FO.formules(appuis) + '<p class="rdm-aide">Fractions exactes du système des trois moments résolu en nombres rationnels ; '
                          'la résolution générale les recoupe à chaque fiche.</p>', "fo-gen")
    formules += FO.section("Dans chaque travée · x depuis son appui de gauche",
                           FO.formules([FO.formule("V_g", FP.TRAVEE_CONTINUE["V_g"], "kN")] + [FO.formule(f"{g_}(x)", FP.TRAVEE_CONTINUE[g_], u) for g_, u in
                                                                                             (("V", "kN"), ("M", "kN·m"), ("θ", "rad"), ("w", "m"))]), "fo-gen")
    ent_t = "<tr><th>Travée</th>" + "".join(f"<th>{noms[j]}{noms[j + 1]}</th>" for j in range(k)) + "</tr>"
    lig_t = ("<tr><th>M<sub>t,max</sub> / (q·L²)</th>" + "".join(f'<td><b>{_frac(a)}</b><span>{r(float(a), 4)}</span></td>' for a, _ in c["Mt"]) + "</tr>"
             + "<tr><th>en x / L</th>" + "".join(f'<td><b>{_frac(x0)}</b><span>{r(float(x0), 4)}</span></td>' for _, x0 in c["Mt"]) + "</tr>"
             + "<tr><th>w<sub>max</sub> · E·I / (q·L⁴)</th>" + "".join(f'<td><b>{r(w, 5)}</b><span>en x = {r(x_, 3)}·L</span></td>' for w, x_ in c["w"]) + "</tr>"
             + "<tr><th>V<sub>g</sub> ; V<sub>d</sub> / (q·L)</th>" + "".join(f'<td><b>{_frac(a)} ; {_frac(b)}</b></td>' for a, b in zip(c["Vg"], c["Vd"])) + "</tr>")
    t_tr = f'<div class="fo-tab-c"><table class="fo-tab"><thead>{ent_t}</thead><tbody>{lig_t}</tbody></table></div>'
    formules += FO.section("Extrema par travée", f'{t_tr}<p class="rdm-aide">Moments et positions : fractions exactes ; les flèches viennent de la '
                           'résolution générale.</p>', "fo-coef")
    meth = FO.formules([FO.formule("trois moments", FP.TROIS_MOMENTS.split(" = ")[0], "", "Clapeyron (1857) : écrite à l'appui B, entre les travées 1 et 2 ; "
                                   "de même à chaque appui intermédiaire", "= " + FP.TROIS_MOMENTS.split(" = ")[1]),
                        FO.formule("travées égales", FP.TROIS_MOMENTS_EGALES.split(" = ")[0], "", "E·I·ω = q·L³/24 à chaque bout de chaque travée ; "
                                   f"aux appuis de rive, M_A = M_{noms[k]} = 0", "= " + FP.TROIS_MOMENTS_EGALES.split(" = ")[1])])
    formules += FO.section("Méthode : équations de compatibilité (théorème des trois moments)", meth, "fo-gen")
    corps += FO.flux(f'<figure class="rdm-dessin fo-dessin">{schema_symbolique(fid, "")}</figure>', formules)
    corps += FO.repli("Domaine de validité, convention de signes, légende",
                      f'<div class="fo-cols">{FO.puces("Domaine de validité", validite)}{FO.puces("Convention de signes", CONVENTIONS)}{FO.legende(donnees)}</div>')
    # l'exemple
    lignes = []
    v = {"q": q, "L": L}
    for i, a in enumerate(sol.appuis):
        lignes.append(A.ligne(f"R_{a['nom']}", f"réaction en {a['nom']}", f"{_frac(c['R'][i])}·q·L", f"{n(float(c['R'][i]), 6)} × {n(q)} × {n(L)}", r(a["R"]),
                              "kN", "coefficient exact", False, f"R_{a['nom']}"))
    for i, a in enumerate(sol.appuis):
        if 0 < i < k:
            lignes.append(A.ligne(f"M_{a['nom']}", f"moment sur l'appui {a['nom']}", f"{_frac(c['M'][i])}·q·L²", f"{n(float(c['M'][i]), 6)} × {n(q)} × {n(L)}²", r(a["M"]),
                                  "kN·m", "coefficient exact", False, f"M_{a['nom']}"))
    for j, (Mt, x0) in enumerate(c["Mt"]):
        tt = sol.extremes["travees"][j]
        lignes.append(A.ligne(f"M_t,{j + 1}", f"moment maximal en travée {noms[j]}{noms[j + 1]} · x = {_frac(x0)}·L = {r(float(x0) * L)} m depuis {noms[j]}",
                              f"{_frac(Mt)}·q·L²", f"{n(float(Mt), 6)} × {n(q)} × {n(L)}²", r(tt["M_max"][0]), "kN·m", "coefficient exact", False, f"Mt{j + 1}"))
    for j, (w, x_) in enumerate(c["w"]):
        tt = sol.extremes["travees"][j]
        lignes.append(A.ligne(f"w_max,{j + 1}", f"flèche maximale en travée {noms[j]}{noms[j + 1]} · x = {r(x_ * L)} m depuis {noms[j]}", "coefficient·q·L⁴/(E·I)",
                              f"{n(w, 6)} × {n(q)} × {n(L)}⁴ / {n(rig['EI'], 2)} × 1000", r(tt["f_max"][0] / rig["EI"] * 1000.0, 2), "mm", "résolution générale",
                              False, f"w{j + 1}"))
    somme = sum(a["R"] for a in sol.appuis)
    mom = sum(a["R"] * a["x"] for a in sol.appuis)
    ctl = [A.ligne("Σ R", "équilibre vertical : Σ R = n·q·L", f"{k}·q·L", " + ".join(n(a["R"], 4) for a in sol.appuis), r(somme), "kN", f"= {r(k * q * L)} kN",
                   False, "eqV"),
           A.ligne("Σ R·x", "moments par rapport à A : Σ R_i·x_i = q·(n·L)²/2", f"q·({k}·L)²/2", " + ".join(f"{n(a['R'], 4)} × {n(a['x'])}" for a in sol.appuis),
                   r(mom), "kN·m", f"= {r(q * (k * L) ** 2 / 2)} kN·m", False, "eqM")]
    corps += FO.section("Exemple numérique", f'<p class="fo-exd">{_donnees_txt({"q": q, "L": L}, rig)} · {k} travées de {r(L)} m</p>'
                        f'{A.feuille([("Réactions, moments, flèches", "coefficient exact × q·L (ou q·L²) ; flèches de la résolution générale", lignes), ("Contrôles d'équilibre", "", ctl)])}'
                        f'{_diagrammes(sol, rig["EI"])}', "fo-ex")
    i_m = min(range(1, k), key=lambda i: c["M"][i])
    a_m = sol.appuis[i_m]
    bande = {"valeur": r(a_m["M"]), "unite": "kN·m", "sym": f"M_{a_m['nom']}", "nom": f"moment sur l'appui {a_m['nom']} — {_frac(c['M'][i_m])}·q·L²",
             "phrase": f"exemple, {k} × {r(L)} m sous {r(q)} kN/m : " + " · ".join(f"{m('R_' + a['nom'])} = {r(a['R'])}" for a in sol.appuis) + " kN"}
    hyp = [f"{fi['appuis']} de {r(L)} m, q = {r(q)} kN/m", "Rigidité E·I constante ; appuis simples indéformables ; théorème des trois moments."]
    return _cadre(fid, "", corps, hyp), bande


def fiche_generale() -> Tuple[str, Dict]:
    """La méthode générale : superposition, travée isostatique (formulaire), paramètres initiaux, liaisons hyperstatiques
    et équations de compatibilité ; l'exemple de deux travées inégales ; le renvoi au calculateur."""
    fid = "generale"
    fi = FP.FICHES[fid]
    rig = rigidite_exemple()
    ex = FP.exemple_generale(rig["EI"])
    corps = _tete(fid, "", "Travées inégales, charges partielles, triangulaires, ponctuelles, couples : la méthode du calculateur")
    validite = ("Rigidité E·I constante sur toute la poutre, comportement linéaire : les effets des charges s'additionnent.",
                "Poutre sur deux appuis, encastrée–appuyée, bi-encastrée, console, ou continue de 2 à 5 travées sur appuis simples ; jusqu'à huit "
                "charges réparties (totales ou partielles), triangulaires, ponctuelles ou couples.") + FP.VALIDITE[1:]
    donnees = (("L_i", "portée de la travée i", "m"), ("q, P, C", "charge répartie, ponctuelle, couple (horaire positif)", "kN/m, kN, kN·m"),
               ("a, b", "position d'une charge depuis l'appui de gauche de sa travée, b = L − a", "m"),
               ("ω_A, ω_B", "rotations d'appui de la travée rendue isostatique (positives sous une charge vers le bas)", "rad"),
               ("M_A, M_B…", "moments sur appuis (négatifs : fibre supérieure tendue)", "kN·m")) + FP.COMMUNES
    # les FORMULES d'abord, à côté du schéma au PC : V, M, w par les paramètres initiaux, les équations de compatibilité,
    # puis la travée isostatique (son tableau prend toute la largeur)
    iso = "".join(f'<tr><th>{C.esc(nom)}</th><td>{m(ra)}</td><td>{m(wa)}</td><td>{m(wb)}</td></tr>' for nom, _t, ra, wa, wb in FP.ROTATIONS)
    t_iso = (f'<div class="fo-tab-c"><table class="fo-tab fo-tab-g"><thead><tr><th>Charge (travée sur deux appuis, portée L)</th><th>R<sub>A</sub></th>'
             f'<th>E·I·ω<sub>A</sub></th><th>E·I·ω<sub>B</sub></th></tr></thead><tbody>{iso}</tbody></table></div>')
    formules = FO.section("1 · Paramètres initiaux (Clebsch, Macaulay)", FO.formules([
        FO.formule("V(x)", "R_A − Σ P·⟨x − a⟩⁰ − Σ q·⟨x − a⟩¹", "kN"),
        FO.formule("M(x)", "M_A + R_A·x − Σ P·⟨x − a⟩¹ − Σ q·⟨x − a⟩²/2 + Σ C·⟨x − a⟩⁰", "kN·m"),
        FO.formule("E·I·w(x)", "E·I·ω_0·x − M_A·x²/2 − R_A·x³/6 + Σ P·⟨x − a⟩³/6 + Σ q·⟨x − a⟩⁴/24 − Σ C·⟨x − a⟩²/2", "kN·m³",
                   "⟨x − a⟩ⁿ vaut (x − a)ⁿ à droite de la charge, 0 à gauche")]), "fo-gen")
    formules += FO.section("2 · Liaisons hyperstatiques : équations de compatibilité", FO.formules([
        FO.formule("M_A", "−3·E·I·ω_A/L", "kN·m", "encastrée en A, appuyée en B (rotation nulle en A)"),
        FO.formule("M_A", "−2·(2·E·I·ω_A − E·I·ω_B)/L", "kN·m", "bi-encastrée (et M_B en échangeant A et B)"),
        FO.formule("trois moments", FP.TROIS_MOMENTS.split(" = ")[0], "", "poutre continue : la rotation est continue sur chaque appui intermédiaire "
                   "(écrite à l'appui B, entre les travées 1 et 2)", "= " + FP.TROIS_MOMENTS.split(" = ")[1]),
        FO.formule("R_i", "R_i° ± (M_d − M_g)/L", "kN", "puis chaque travée reçoit ses moments d'appui")])
        + '<p class="rdm-aide">Un système tridiagonal (une équation par appui intermédiaire) : le calculateur le résout pour 2 à 5 travées, '
          'avec des charges quelconques, et écrit chaque équation, ses valeurs et sa solution dans la feuille de calcul.</p>', "fo-gen")
    formules += FO.section("3 · Superposition et travée isostatique",
                           '<p>Le comportement est linéaire : les effets des charges s\'additionnent. Chaque travée, rendue isostatique (sur deux '
                           'appuis), reçoit ses charges ; ω<sub>A</sub> et ω<sub>B</sub> sont ses rotations d\'appui, positives pour une charge vers le bas.</p>'
                           f'{t_iso}<p class="rdm-aide">Une charge partielle ou trapézoïdale se somme de la même façon (fonctions F et G du '
                           'formulaire) : le calculateur écrit chaque terme dans sa feuille.</p>', "fo-gen")
    corps += FO.flux(f'<figure class="rdm-dessin fo-dessin">{schema_symbolique(fid, "")}</figure>', formules)
    corps += FO.repli("Domaine de validité, convention de signes, légende",
                      f'<div class="fo-cols">{FO.puces("Domaine de validité", validite)}{FO.puces("Convention de signes", CONVENTIONS)}{FO.legende(donnees)}</div>')
    d = ex["donnees"]
    eq = ex["equation"]
    lignes = [A.ligne("équation", "appui B : M_A = M_C = 0", f"2·M_B·(L_1 + L_2) = −6·(q·L_1³/24 + q·L_2³/24)",
                      f"−6 × ({n(d['q'])} × {n(d['L_1'])}³ / 24 + {n(d['q'])} × {n(d['L_2'])}³ / 24)", r(eq["second"], 2), "kN·m²", "Clapeyron", False, "eq")]
    for i, q_ in enumerate(ex["lignes"]):
        lignes.append(A.ligne(q_["sym"], q_["nom"], q_["f"], FO.remplacer(q_["f"], ex["variables"]), r(q_["valeur"]), UNITE[q_["genre"]], "", False, f"g{i}"))
    corps += FO.section("Exemple numérique · deux travées inégales", f'<p class="fo-exd">{_donnees_txt(d, rig)}</p>'
                        f'{A.feuille([("Trois moments, puis réactions", "contrôlés contre la résolution générale", lignes)])}'
                        f'{_diagrammes(ex["sol"], rig["EI"])}', "fo-ex")
    MB = ex["lignes"][0]
    bande = {"valeur": r(MB["valeur"]), "unite": "kN·m", "sym": "M_B", "nom": "moment sur l'appui B (deux travées inégales)",
             "phrase": f"exemple : L₁ = {r(d['L_1'])} m, L₂ = {r(d['L_2'])} m, q = {r(d['q'])} kN/m"}
    hyp = ["Méthode générale du calculateur : superposition, paramètres initiaux, trois moments.", "Rigidité E·I constante ; appuis indéformables."]
    return _cadre(fid, "", corps, hyp), bande


# ================================================================================================ la vue
def fiche_lue(brut: Dict) -> Tuple[str, str, Optional[str]]:
    """(fiche, variante, message) : une fiche inconnue ouvre la fiche par défaut, et le dit."""
    fid = brut.get("fiche")
    msg = None
    if fid in (None, ""):
        fid = FP.FICHE_DEFAUT
    elif not isinstance(fid, str) or fid not in FP.FICHES:
        msg = f"« fiche » ignorée : « {str(fid)[:40]} » n'est pas une fiche du formulaire"
        fid = FP.FICHE_DEFAUT
    var = FP.variante(fid, brut.get("var") if isinstance(brut.get("var"), str) else None)
    return fid, var, msg


def rendre(params: Optional[Dict], hote: str = "page") -> Dict:
    brut = params if isinstance(params, dict) else {}
    fid, var, msg = fiche_lue(brut)
    fi = FP.FICHES[fid]
    titre = "Formulaire de poutres"
    try:
        if fid == "generale":
            tableau, bd = fiche_generale()
        elif fid.startswith("continue_"):
            tableau, bd = fiche_continue(fid)
        else:
            tableau, bd = fiche_simple(fid, var)
    except (FP.ErreurControle, FP.P.ErreurControle) as ex:
        # une formule de la fiche ne redonne pas la résolution générale : aucune valeur n'est montrée
        tableau = (f'<div class="rdm rdm-fo">{_choix(fid, var)}<article class="fo-fiche" data-fiche="{fid}">'
                   f'{A.refus("Fiche refusée", C.esc(str(ex)) + ".")}</article></div>')
        return {"titre": f"{titre} · {fi['titre']}", "barre": "", "tableau": tableau, "bande": A.bande("—", "", "", "fiche refusée", "contrôle du calcul en défaut"),
                "pourquoi": A.volet(titre, fi["titre"], BP.VOLET, BP.SOURCES), "sources": A.sources(*BP.SOURCES),
                "params": {"fiche": fid, "var": var or None}, "message": msg}
    boutons = (f'<button type="button" class="btn"{A.sel(sel_calcul(fid, var))}>{C.icon("calculator")}<span>Ouvrir dans le calculateur</span></button>')
    bande = A.bande(bd["valeur"], bd["unite"], bd["sym"], m(bd["nom"]), bd["phrase"], (), boutons, "Imprimer la fiche")
    return {"titre": f"{titre} · {fi['titre']}", "barre": "", "tableau": tableau, "bande": bande,
            "pourquoi": A.volet(titre, fi["titre"], BP.VOLET, BP.SOURCES), "sources": A.sources(*BP.SOURCES),
            "params": {"fiche": fid, "var": var or None}, "message": msg}

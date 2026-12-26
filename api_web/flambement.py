# -*- coding: utf-8 -*-
"""Le module « Flambement » du site : une note de barres comprimées (une ou plusieurs), chacune vérifiée au flambement
par flexion autour de ses deux axes (EN 1993-1-1 §6.3.1), un I ou un H au flambement par torsion (§6.3.1.4), et en
résistance de section (§6.2.4) — les champs de saisie, le résultat, la grande fenêtre de calcul (chaque formule
substituée), le sélecteur de profilés trié par masse et les dessins (la barre et sa déformée par axe, la section, les
courbes χ(λ̄)), rendus en fragments HTML.

NOUVEAU CALCUL : l'écran Streamlit (modules/flambement.py) affiche « Page en construction » ; il n'y a donc aucune
parité à tenir, et l'avertissement « nouveau calcul, à valider par le bureau » est posé en tête du résultat. Le calcul
est celui du moteur ``acier/flambement`` ; ce fichier MET EN FORME, il ne calcule rien.

L'écran est l'établi COMPACT (api_web/etabli_compact.py, la mise en forme des poutres — 11/11/2026) : à gauche la ligne
de la barre ouverte (son nom, la liste, copier, supprimer) et cinq rubriques en accordéon, la dernière (« Hypothèses »)
secondaire ; au centre les vues sous leur en-tête technique ; à droite la tête (le mot du verdict) et le bloc « Vérifications »
— le flambement autour de chaque axe, par torsion pour un I ou un H, et la résistance de la section, chacune disant ce
qu'elle compare (N_Ed face à sa résistance) ; chaque ligne ouvre la fenêtre de calcul.
"""
import copy
import math
import re
from typing import Dict, List, Optional, Sequence

from acier.flambement import entree as EN
from acier.flambement import moteur as MO
from acier.flambement import normes as NO
from acier.flambement import section as SE
from acier.profiles import familles as FA
from acier.profiles.designation import ecrite

from . import commun as C
from . import dessin_flambement as DF
from . import etabli_compact as E

MODULE = "flambement"
PAGE = "flambement"
GENRE = E.Genre("Barres", "la barre", "cette barre", "une barre")
CLASSES_BLOC = {"p": "ok", "f": "warn", "r": "nok"}
PARCOURS = [
    # une barre élancée en S355 (classe 4 : l'aire efficace), une cornière, un tube formé à froid, un U, des maintiens,
    # un coefficient et une longueur saisis, et les refus
    {"action": "modifier", "chemin": ["profil"], "valeur": "IPE 400"},
    {"action": "modifier", "chemin": ["famille"], "valeur": "L"},
    {"action": "modifier", "chemin": ["famille"], "valeur": "CHS-F"},
    {"action": "modifier", "chemin": ["profil"], "valeur": "UPN 200"},
    {"action": "modifier", "chemin": ["profil"], "valeur": "HD 400x1086.0"},
    {"action": "modifier", "chemin": ["axes", "z", "maintiens"], "valeur": "2"},
    {"action": "modifier", "chemin": ["axes", "z", "torsion"], "valeur": True},
    {"action": "modifier", "chemin": ["N"], "valeur": "-5"},
    {"action": "modifier", "chemin": ["L"], "valeur": "0"},
    {"action": "modifier", "chemin": ["gamma_M1"], "valeur": "0,9"},
    {"action": "selecteur", "role": "profil", "familles": ["L", "CHS"], "froid": False},
    {"action": "selecteur", "role": "profil", "familles": ["AUTRES"], "froid": True},
]

# les puces du sélecteur : (clé, libellé, familles du catalogue)
PUCES = [("IPE", "IPE", ("IPE",)), ("HEA", "HE A", ("HEA",)), ("HEB", "HE B", ("HEB",)), ("HEM", "HE M", ("HEM",)), ("HD", "HD", ("HD",)),
         ("UPE", "UPE", ("UPE",)), ("UPN", "UPN", ("UPN",)), ("L", "Cornières", ("L", "LI")), ("CHS", "CHS", ("CHS",)),
         ("SHS", "SHS", ("SHS",)), ("RHS", "RHS", ("RHS",)), ("AUTRES", "Autres séries", ("IPE A", "IPE O", "IPN", "HEAA", "HL", "HP"))]
FAMILLES_PUCE = {k: f for k, _, f in PUCES}
PUCE_DE = {f: k for k, _, fs in PUCES for f in fs}
PUCE_DE.update({"CHS-F": "CHS", "SHS-F": "SHS", "RHS-F": "RHS"})
FROIDS = {"CHS": "CHS-F", "SHS": "SHS-F", "RHS": "RHS-F"}
PUCES_DEFAUT = {"lamine_I": ("IPE", "HEA", "HEB"), "U": ("UPE", "UPN"), "L": ("L",), "creux_chaud": ("CHS", "SHS", "RHS"),
                "creux_froid": ("CHS", "SHS", "RHS")}
NUANCES = list(NO.NUANCES)
PLANS = {"y": "la barre fléchit dans le plan de l'âme (axe fort)", "z": "la barre fléchit hors du plan de l'âme (axe faible)"}
PLANS_L = {"y": "axe principal fort de la cornière", "z": "axe principal faible de la cornière (il gouverne d'ordinaire)"}
PLANS_CREUX = {"y": "axe parallèle au côté b", "z": "axe parallèle au côté h"}
# (24/12/2026) le flambement par torsion d'un I suppose les maintiens de l'axe faible au milieu de l'âme. Sur une seule semelle, la barre flambe
# autour d'elle, sous un effort plus petit (IPE A 300 sur 8 m : N_cr = 472 kN au lieu de 853) : dit, pas vérifié (FLAMBEMENT_MOTEUR.md § 10)
AIDE_SEMELLE = "fixés sur une seule semelle, la barre peut flamber autour d'elle : non vérifié (EN 1993-1-1, annexe BB.3.3.1)."


# ------------------------------------------------------------------ l'état de la note : des barres
def nouvel_etat() -> Dict:
    return {"version": 1, "barres": [EN.nouvelle_barre("P1")], "actif": 0}


def normaliser(etat: Dict) -> Dict:
    """L'état reçu de l'écran relu par le moteur ; une barre illisible (fichier abîmé) lève une erreur claire. Une note
    SANS barres (clé absente, nulle, liste vide) est une note neuve ; des « barres » qui ne sont pas une liste sont une
    note abîmée, REFUSÉE — comme la cornière, le bois et le catalogue (audit du 28/11/2026, FC-05 : avant, elle
    s'ouvrait en silence sur une note neuve, que l'enregistrement suivant écrivait par-dessus le fichier)."""
    barres = etat.get("barres") if isinstance(etat, dict) else None
    if not barres:
        return nouvel_etat()
    if not isinstance(barres, list):
        raise ValueError("note illisible : « barres » doit être une liste de barres")
    out = {"version": 1, "barres": [EN.normaliser(b) for b in barres]}
    try:
        actif = int(etat.get("actif", 0) or 0)
    except (TypeError, ValueError):
        actif = 0
    out["actif"] = min(max(0, actif), len(out["barres"]) - 1)
    return out


def _barre(etat: Dict) -> Dict:
    return etat["barres"][etat["actif"]]


def _nom_suivant(etat: Dict) -> str:
    pris = {b.get("nom") for b in etat["barres"]}
    i = len(etat["barres"]) + 1
    while f"P{i}" in pris:
        i += 1
    return f"P{i}"


def _indice(x) -> int:
    try:
        return int(x)
    except (TypeError, ValueError):
        return 0


def gerer_elements(etat: Dict, action: str, index: Optional[int] = None) -> None:
    """Les barres de la note : en ouvrir une, en ajouter, en copier une (``index`` ; sans : l'ouverte — la copie
    s'insère juste après), en supprimer une (jamais la dernière)."""
    bs = etat["barres"]
    if action == "activer":
        etat["actif"] = min(max(0, _indice(index)), len(bs) - 1)
    elif action == "ajouter":
        bs.append(EN.nouvelle_barre(_nom_suivant(etat)))
        etat["actif"] = len(bs) - 1
    elif action == "dupliquer":
        i = etat["actif"] if index is None else min(max(0, _indice(index)), len(bs) - 1)
        b = copy.deepcopy(bs[i])
        b["nom"] = f"{b.get('nom') or 'Barre'} (copie)"
        bs.insert(i + 1, b)
        etat["actif"] = i + 1
    elif action == "supprimer" and len(bs) > 1:
        i = min(max(0, _indice(index)), len(bs) - 1)
        del bs[i]
        if etat["actif"] > i or etat["actif"] >= len(bs):
            etat["actif"] = max(0, etat["actif"] - 1)


# ------------------------------------------------------------------ la saisie
NOMBRES = {("N",), ("L",), ("gamma_M0",), ("gamma_M1",)}


def _choisir_dans_famille(b: Dict, famille: str) -> str:
    """Un changement de famille retient, dans la nouvelle famille, le plus léger qui tient ; à défaut le moins chargé."""
    cands = [c for c in MO.candidats(b, [famille]) if c["taux"] is not None]
    if not cands:
        raise ValueError(f"aucun profilé {famille} calculable")
    best = MO.plus_leger(cands)
    return (best or min(cands, key=lambda c: c["taux"]))["nom"]


def modifier(etat: Dict, chemin: Sequence, valeur) -> Optional[str]:
    """Écrit une saisie dans la barre ouverte. Une valeur hors domaine (traction, longueur nulle, γ < 1…) est REFUSÉE
    avec un message, jamais ramenée en silence à une autre ; la barre reste alors intacte."""
    b = _barre(etat)
    avant = copy.deepcopy(b)
    chemin = [str(c) for c in chemin]
    try:
        if chemin == ["nom"]:
            b["nom"] = str(valeur if valeur is not None else "")
        elif chemin == ["famille"]:
            f = str(valeur)
            if f not in SE.FABRICATION:
                return f"Famille inconnue : « {valeur} »"
            if SE.profil(b["profil"])["famille"] != f:
                b["profil"] = _choisir_dans_famille(b, f)
        elif chemin == ["profil"]:
            SE.profil(str(valeur))
            b["profil"] = str(valeur)
        elif chemin == ["nuance"]:
            if valeur not in NO.NUANCES:
                return f"Nuance inconnue : « {valeur} »"
            b["nuance"] = valeur
        elif tuple(chemin) in NOMBRES or (len(chemin) == 3 and chemin[0] == "axes" and chemin[1] in ("y", "z")
                                          and chemin[2] in ("k", "Lcr", "maintiens")):
            x = C.lire_nombre(valeur)
            if x is None:
                return f"Nombre illisible : « {valeur} »"
            cle = chemin[-1]
            if cle == "maintiens":
                if x != int(x):
                    return "Nombre entier de maintiens attendu"
                x = int(x)
            msg = EN.verifier_valeur(cle, x)
            if msg:
                return f"Saisie refusée : {msg}"
            if chemin[0] == "axes":
                b["axes"][chemin[1]][cle] = x
                if cle == "maintiens" and x == 0:              # plus de maintien : la case qui parlait d'eux tombe
                    b["axes"][chemin[1]].pop(EN.TORSION, None)
            else:
                b[cle] = x
        elif chemin == ["axes", "z", EN.TORSION]:
            tenue = C.lire_bool(valeur)
            if tenue is None:
                return f"Case illisible : « {valeur} »"
            b["axes"]["z"][EN.TORSION] = tenue
        elif len(chemin) == 3 and chemin[0] == "axes" and chemin[1] in ("y", "z") and chemin[2] == "appuis":
            if valeur not in EN.K_APPUIS:
                return f"Appuis inconnus : « {valeur} »"
            ax = b["axes"][chemin[1]]
            if valeur != ax["appuis"]:
                # passer à un coefficient ou une longueur saisis part de la longueur de flambement en cours
                if valeur == "k":
                    ax["k"] = round(EN.coefficient(ax, b["L"]), 4)
                elif valeur == "L":
                    ax["Lcr"] = round(EN.longueur_flambement(ax, b["L"]), 4)
                else:                                          # d'autres appuis : la case « torsion » ne vaut plus pour eux
                    ax.pop(EN.TORSION, None)
                ax["appuis"] = valeur
        else:
            return f"Champ inconnu : {'/'.join(chemin)}"
        etat["barres"][etat["actif"]] = EN.normaliser(b)
    except (ValueError, KeyError, TypeError) as e:
        etat["barres"][etat["actif"]] = avant
        return f"Saisie refusée : {e}"
    return None


def choisir_section(etat: Dict, role: str, nom: str) -> None:
    """La ligne choisie dans le sélecteur de profilés."""
    b = _barre(etat)
    SE.profil(nom)
    b["profil"] = nom
    etat["barres"][etat["actif"]] = EN.normaliser(b)


# ------------------------------------------------------------------ les nombres
def _kN(x: float) -> str:
    return C.fr(x, 1)


def _Rd(r: Dict, x: float) -> str:
    """Une RÉSISTANCE (kN) du résultat ``r``, écrite à côté de N_Ed saisi : une décimale, et plus quand il en faut pour que les
    deux nombres disent la relation du calcul (``commun.ecart`` ; 24/12/2026). Avant, l'écran écrivait « 564,36 kN > 564,4 kN »
    pour une résistance de 564,353 kN."""
    return C.ecart(x, r["N"], 1)


def _nEd(x: float) -> str:
    """N_Ed SAISI écrit dans un texte (en-têtes, données, vérifications, liste) : tel que saisi, par l'écrivain commun
    des saisies (``commun.saisie(x, 0)`` : « 500 », « 500,125 », les milliers séparés par l'espace fine comme les
    résistances qu'il côtoie — « 12 500 kN ≤ … 2 942,5 kN », audit du 28/11/2026, FC-14). Avant (lot DH, étape 4, P11),
    une copie locale de cette écriture (``C.nb`` puis les milliers à la main) : la même sortie, une source de plus."""
    return C.saisie(x, 0)


def _nEd_bande(x: float) -> str:
    """N_Ed SAISI dans la bande de l'en-tête des vues, passé comme un texte déjà écrit (``etabli_compact.entete``) : une
    décimale au moins, comme les efforts de la bande (« 500,0 »), plus si la saisie en a (« 500,125 » — la bande écrivait
    « 500,1 », C.fr à une décimale ; lot DH, étape 4, P11, comme la bande des assemblages)."""
    return C.saisie(x, 1)


def _L(x: float) -> str:
    """La longueur SAISIE de la barre, en mètres : telle que saisie (``commun.saisie(x, 2)`` : « 4,00 », « 4,005 » —
    deux décimales écrivaient « 4,00 » pour 4,005 ; lot DH, étape 4, P11)."""
    return C.saisie(x, 2)


def _lcr(x: float) -> str:
    """Une longueur de flambement L_cr (L/(n + 1), k·L, ou saisie), en mètres : l'écriture des longueurs du choix de
    profilé (``commun.metres`` : la saisie quand la valeur tombe sur le millimètre, « 1,0 × 4,005 = 4,005 m » ; deux
    décimales sinon, « 0,7 × 4,005 = 2,80 m » ; décision du bureau du 19/12/2026, doc du module § 9)."""
    return C.metres(x)


def _k(k: float) -> str:
    s = f"{k:.3f}".rstrip("0")
    return (s + "0" if s.endswith(".") else s).replace(".", ",")


def _g(x: float) -> str:
    """Un coefficient γ : 1,0 · 1,05 · 1,1."""
    return _k(x)


def _n3(x: float) -> str:
    return C.fr(x, 3)


def _nom(nom: str) -> str:
    """Un nom de profilé À L'ÉCRAN, écrit par l'écriture UNIQUE des désignations (``acier.profiles.designation.ecrite`` :
    « CHS 114.3x6.3 » → « CHS 114,3×6,3 », « L 180x180x13 » → « L 180×180×13 ») — avant, le seul « x » devenait « × » et
    le point restait (lot DH, étape 4, P11, K4.7) ; le nom du catalogue reste la clé des requêtes."""
    return ecrite(nom)


BARRE = '<i class="fl-barre">λ</i>'
GRECS = re.compile(r"([λχφερψα])(̄?)_([A-Za-z0-9éèàùâ]+(?:,[A-Za-z0-9éèàùâ]+)*)")


def _grecs(h: str) -> str:
    """Les indices des lettres grecques que la brique commune (C.symb_math) laisse en ligne (λ_y, χ_z, φ, ρ, ε),
    et le λ̄ surligné (le macron combinant se décale selon la police)."""
    return GRECS.sub(lambda m: f"{m.group(1)}{m.group(2)}<sub>{m.group(3)}</sub>", h).replace("λ̄", BARRE)


def _fx(lignes: List[Dict]) -> str:
    return _grecs(C.lignes_fx(lignes))


def _li(parts: List[str], res: str, niveau: str = "") -> Dict:
    return {"parts": parts, "res": res, "niveau": niveau}


# ------------------------------------------------------------------ la saisie : le cadre Données
def _plans(fab: str) -> Dict[str, str]:
    return PLANS_L if fab == "L" else (PLANS_CREUX if fab.startswith("creux") else PLANS)


def _libelle_famille(f: str) -> str:
    return FA.FAMILLES[f]["libelle"]


def _contour(p: Dict):
    """Le contour exact du profilé (acier/profiles, source unique du catalogue), en mm."""
    return FA.contours(p["famille"], p["dims"])


def _axe_form(a: str, ax: Dict, r: Optional[Dict], nom_axe: str, fab: str, L: float) -> str:
    """Une rubrique « Flambement autour de … » : les appuis dans ce plan (ce que le plan veut dire est au survol de ⓘ), le
    champ que les appuis demandent, puis le rappel de ce qui en résulte : k, L_cr et la courbe."""
    L_ = C.ligne
    plan = f"Autour de {nom_axe} : {_plans(fab)[a]}. Le premier appui nommé est le pied de la barre."
    if ax["appuis"] not in ("AA", "k", "L"):
        plan += " Le coefficient est celui d'Euler ; un coefficient de pratique se saisit avec « Coefficient k saisi »."
    s = L_("Appuis", C.choix(["axes", a, "appuis"], ax["appuis"], [(k, t) for k, t, _ in EN.APPUIS]), aide=plan, full=True)
    torsion = a == "z" and fab == "lamine_I"
    if ax["appuis"] == "AA":
        s += L_("maintiens", C.num(["axes", a, "maintiens"], ax["maintiens"], "", entier=True, mini=0, maxi=EN.MAINTIENS_MAX), "n",
                "Maintiens latéraux intermédiaires, équidistants, dans ce plan (lisses, butons) : L_cr = L / (n + 1)."
                + (f" Supposés au milieu de l'âme ; {AIDE_SEMELLE}" if torsion else ""))
    elif ax["appuis"] == "k":
        s += L_("coefficient", C.num(["axes", a, "k"], ax["k"], "", dec=4), "k", "L_cr = k·L (0,85 de pratique pour encastrée–articulée…).")
    elif ax["appuis"] == "L":
        s += L_("longueur", C.num(["axes", a, "Lcr"], ax["Lcr"], "m", dec=4), "L<sub>cr</sub>", "Saisie directement, en mètres.")
    lcr = EN.longueur_flambement(ax, L)
    if torsion and lcr < L:                      # (24/12/2026) la case n'est offerte que là où elle change L_T
        s += C.case(["axes", a, EN.TORSION], bool(ax.get(EN.TORSION)),
                    "ces maintiens tiennent aussi la torsion" if ax["appuis"] == "AA" else "L<sub>cr</sub> vaut aussi pour la torsion")
    milieu = ax["appuis"] == "AA" and ax["maintiens"] and not ax.get(EN.TORSION)          # (l'hypothèse de L_T, dite là où elle compte)
    # k et L_cr rappelés sous le menu : sur une tablette en portrait, le libellé du menu est coupé avant « k = … »
    s += C.aide(f"k = {_k(EN.coefficient(ax, L))} · L<sub>cr</sub> = {_lcr(lcr)} m"
                + (f" · courbe <b>{r['axes'][a]['courbe']}</b>" if r and r.get("axes") else "")
                + (f" · torsion : L<sub>T</sub>{C.NBSP}={C.NBSP}{_lcr(r['torsion']['Lcr'])}{C.NBSP}m" + ", maintiens au milieu de l'âme" * bool(milieu)
                   if torsion and r and r.get("torsion") else ""))
    return s


def formulaire(etat: Dict, r: Optional[Dict] = None) -> str:
    """Les cinq rubriques de la barre ouverte : 1 Barre, 2 Effort et longueur, 3 et 4 le flambement autour de chaque axe,
    5 Hypothèses (secondaire). Le nom de la barre se modifie sur sa ligne, en tête de la colonne."""
    b = _barre(etat)
    p = SE.profil(b["profil"])
    fab = SE.FABRICATION[p["famille"]]
    L_ = C.ligne
    fams = [(f, _libelle_famille(f)) for f in SE.FAMILLES]
    profs = [(n, f"{_nom(n)} · {C.fr(SE.profil(n)['masse'], 1)} kg/m") for n in SE.noms([p["famille"]])]      # (la valeur : la clé)
    sec = (r or {}).get("section")
    if sec:
        t = sec["t"]
        fy_txt = (f"f<sub>y</sub> = {C.fr(sec['fy'], 0)} N/mm² (t = {C.nb(t, 1)} mm : {C.esc(sec['source_fy'])}) · "
                  f"classe {sec['classe'] if fab != 'L' or sec['classe'] == 4 else '1 à 3'} en compression")
    else:
        fy_txt = f"Calcul impossible : {C.esc((r or {}).get('motif', ''))}"
    s1 = (L_("Famille", C.choix(["famille"], p["famille"], fams), full=True)
          + L_("Profilé", C.choix(["profil"], b["profil"], profs), full=True,
               aide="Le sélecteur du résultat (la ligne « Section ») trie les profilés par masse et marque le plus léger qui tient (★).")
          + L_("Nuance", C.segments(["nuance"], b["nuance"], [(n, n) for n in NUANCES]), full=True)
          + C.aide(fy_txt))
    s2 = (L_("compression", C.num(["N"], b["N"], "kN"), "N<sub>Ed</sub>", "Valeur de calcul à l'ELU ; compression positive.")
          + L_("longueur", C.num(["L"], b["L"], "m", dec=4), "L", "Longueur d'épure entre les appuis d'extrémité."))
    noms_axes = SE.NOMS_AXES[fab]
    secs_axes = ""
    for i, a in enumerate(("y", "z")):
        ax = b["axes"][a]
        lcr = EN.longueur_flambement(ax, b["L"])
        resume = f"{C.esc(EN.LIB_APPUIS[ax['appuis']].split(' · ')[0])} · L<sub>cr</sub> {_lcr(lcr)} m"
        secs_axes += C.section(3 + i, f"Flambement autour de {noms_axes[i]}", resume, _axe_form(a, ax, r, noms_axes[i], fab, b["L"]), False, f"ax{a}")
    s5 = (C.ligne2(("γ<sub>M0</sub>", C.num(["gamma_M0"], b["gamma_M0"], ""), "Résistance de la section, §6.2.4 ; ANB belge : 1,0."),
                   ("γ<sub>M1</sub>", C.num(["gamma_M1"], b["gamma_M1"], ""), "Flambement, §6.3.1 ; ANB belge : 1,0."))
          + C.aide("E = 210 000 N/mm² · f<sub>y</sub> selon l'épaisseur, option a de l'ANB belge (3.2.1(1))"
                   + (f" : {C.esc(sec['source_fy'])}" if sec else "")
                   + " · ε de chaque paroi avec la f<sub>y</sub> de son épaisseur · courbes du Tableau 6.2 selon le profilé, l'axe et "
                   "l'épaisseur · classe 4 : aire efficace de l'EN 1993-1-5 §4.4."))
    return (C.section(1, "Barre", f"{C.esc(_nom(b['profil']))} · {b['nuance']}", s1, True, "br")
            + C.section(2, "Effort et longueur", f"N<sub>Ed</sub> {_nEd(b['N'])} kN · L {_L(b['L'])} m", s2, False, "ef")
            + secs_axes
            + C.section(5, "Hypothèses", f"γ<sub>M0</sub> {_g(b['gamma_M0'])} · γ<sub>M1</sub> {_g(b['gamma_M1'])}{' · ANB' if _anb(b) else ''}", s5, False, "me", secondaire=True))


def _dims(b: Dict) -> str:
    """« · HEA 200 · 4,00 m » : ce qu'on lit d'une barre dans la liste de la note (HTML)."""
    return f"· {C.esc(_nom(b['profil']))} · {_L(b['L'])}{C.NBSP}m"


def arbre(etat: Dict, r: Optional[Dict] = None) -> str:
    """La colonne de gauche COMPACTE (api_web/etabli_compact.arbre_compact, la même que la poutre) : la ligne de la barre
    ouverte (son nom, qu'un clic modifie ; la liste des barres de la note ; copier, supprimer), que l'écran pose dans
    l'en-tête du panneau, puis ses cinq rubriques."""
    noms = [(b.get("nom") or f"P{i + 1}", _dims(b), False) for i, b in enumerate(etat["barres"])]
    return E.arbre(GENRE, noms, etat["actif"], formulaire(etat, r), "barre", compact=True)


# ------------------------------------------------------------------ le résultat
def _calculer(b: Dict) -> Dict:
    return MO.verifier(b)


def _taux(r: Dict) -> Optional[float]:
    return r.get("taux_max")


def _niv(t: Optional[float]) -> str:
    return C.niveau(t) if t is not None else "x"


def _gov_txt(r: Dict) -> str:
    g = r.get("gouvernant")
    if g in ("y", "z"):
        return f"flambement {r['axes'][g]['nom']}"
    return {"T": "flambement par torsion", "section": "résistance de la section"}.get(g, "")


def resume_note(etat: Dict, resultats: List[Dict]) -> Dict:
    """Le résumé de la NOTE : le taux et la vérification de sa barre la plus chargée ; son NIVEAU est le moins bon de
    ses barres, comme le statut de la note (``statut_html``) : une barre « Calcul impossible » le dit (audit du
    28/11/2026, FC-02 — avant, la note {HEA 200, HL 920x970} se résumait « Conforme 63 % » dans la liste des notes
    pendant que l'écran disait « Calcul impossible »)."""
    vals = [(t, i) for i, r in enumerate(resultats) if (t := _taux(r)) is not None]
    if not vals:
        return {"taux": None, "niveau": "x", "statut": "Calcul impossible", "gouvernant": ""}
    t, i = max(vals)
    nivs = [_niv(_taux(x)) for x in resultats]
    niv = C.pire_niveau(nivs)
    return {"taux": C.pct(t), "niveau": niv, "statut": C.STATUTS[niv][1],
            "gouvernant": f"{etat['barres'][i].get('nom') or 'Barre'} · {_nom(resultats[i]['profil'])} · {_gov_txt(resultats[i])}"}


def elements(etat: Dict, resultats: List[Dict]) -> str:
    """Rien : les barres de la note sont la LIGNE de l'élément, en tête de la colonne de gauche (``arbre``)."""
    return ""


def _nouveau() -> str:
    return (f'<div class="fl-nouveau">{C.message(C.icon("info") + "<span><b>Nouveau calcul</b> EN 1993-1-1 §6.3.1, à valider par le bureau</span>")}'
            '</div>')


def _symb_A(sec: Dict) -> str:
    return "A_eff" if sec["classe"] == 4 else "A"


# l'indice d'une paroi d'un I ou d'un U quand ses parois n'ont pas la même f_y (notation de l'EN 1993-1-5 : f_yf, f_yw)
_IND_PAROI = {"semelle": "f", "âme": "w"}


def _classe_lignes(r: Dict) -> List[Dict]:
    sec = r["section"]
    eps = sec["epsilon"]
    out = []
    t = sec["t"]
    par_paroi = sec["fy_par_paroi"]
    if par_paroi:
        # les parois n'ont pas la même f_y (palier de la table) : chacune la sienne (f_yf, f_yw de l'EN 1993-1-5), puis la
        # f_y de calcul de la section, la plus petite ; l'ε de chaque paroi avec SA f_y
        ind = [_IND_PAROI.get(pa["nom"], pa["nom"]) for pa in sec["parois"]]
        for pa, i in zip(sec["parois"], ind):
            out.append(_li([f"f_y{i}", f"{pa['nom']} · {r['nuance']} · t = {C.nb(pa['t'], 1)} mm · {pa['source_fy']}"], f"{C.fr(pa['fy'], 0)} N/mm²"))
        out.append(_li(["f_y", f"min({' ; '.join('f_y' + i for i in ind)}), f_y de calcul de la section",
                        f"min({' ; '.join(C.fr(pa['fy'], 0) for pa in sec['parois'])})"], f"{C.fr(sec['fy'], 0)} N/mm²"))
        for pa, i in zip(sec["parois"], ind):
            out.append(_li([f"ε_{i}", f"√(235 / f_y{i})", f"√(235 / {C.fr(pa['fy'], 0)})"], _n3(pa["epsilon"])))
    else:
        out.append(_li(["f_y", f"{r['nuance']} · t = {C.nb(t, 1)} mm · {sec['source_fy']}"], f"{C.fr(sec['fy'], 0)} N/mm²"))
        out.append(_li(["ε", "√(235 / f_y)", f"√(235 / {C.fr(sec['fy'], 0)})"], _n3(eps)))
    if sec["fabrication"] == "L":
        p = SE.profil(r["profil"])
        cl = sec["classe"]
        out.append(_li(["h / t", f"{C.nb(p['h'], 1)} / {C.nb(p['t'], 1)}"], f"{C.fr(sec['h_t'], 2)} {'≤' if sec['h_t'] <= 15 * eps else '>'} 15·ε = {C.fr(15 * eps, 2)}"))
        out.append(_li(["(b + h) / (2·t)", f"({C.nb(p['b'], 1)} + {C.nb(p['h'], 1)}) / (2 × {C.nb(p['t'], 1)})"],
                       f"{C.fr(sec['bh_2t'], 2)} {'≤' if sec['bh_2t'] <= 11.5 * eps else '>'} 11,5·ε = {C.fr(11.5 * eps, 2)} · "
                       + ("classe 1 à 3" if cl < 4 else "classe 4")))
    else:
        for pa in sec["parois"]:
            typ = pa["type"]
            lims = NO.LIMITES_CLASSE[typ]
            e_p = pa["epsilon"]                    # l'ε de la paroi, avec la f_y de son épaisseur
            k = e_p ** 2 if typ == "tube" else e_p
            cl = pa["classe"]
            lim = lims[min(cl, 3) - 1]
            sym = "d / t" if typ == "tube" else f"c / t ({pa['nom']})"
            e_txt = "ε²" if typ == "tube" else (f"ε_{_IND_PAROI.get(pa['nom'], pa['nom'])}" if par_paroi else "ε")
            sgn = ">" if cl == 4 else "≤"
            if pa.get("cote"):                     # tube rectangulaire : c = b − 3t (EN 1993-1-5 §4.4(2))
                d, v = pa["cote"]
                expr = [f"({d} − 3·t) / t", f"({C.nb(v, 1)} − 3 × {C.nb(pa['t'], 1)}) / {C.nb(pa['t'], 1)}"]
            else:
                expr = [f"{C.nb(pa['c'], 1)} / {C.nb(pa['t'], 1)}"]
            out.append(_li([sym] + expr, f"{C.fr(pa['c_t'], 2)} {sgn} {C.nb(lim, 1)}·{e_txt} = {C.fr(lim * k, 2)} · classe {cl}"))
    if sec["classe"] == 4:
        # cornière : la largeur de référence est h pour les deux ailes (EN 1993-1-5 §4.4(2)), une seule ligne
        corniere = sec["fabrication"] == "L"
        for pa in (sec["parois"][:1] if corniere else sec["parois"]):
            ind = "ailes" if corniere else (pa["cote"][0] if pa.get("cote") else pa["nom"])
            ks = NO.K_SIGMA[pa["type"]]
            e_s = f"ε_{_IND_PAROI.get(pa['nom'], pa['nom'])}" if par_paroi else "ε"
            out.append(_li([f"λ̄_p,{ind}", "(h/t) / (28,4·ε·√k_σ)" if corniere else f"(c/t) / (28,4·{e_s}·√k_σ)",
                            f"{C.fr(pa['c_t'], 2)} / (28,4 × {_n3(pa['epsilon'])} × √{C.nb(ks, 2)})"], _n3(pa["lambda_p"])))
            if pa["lambda_p"] <= NO.LAMBDA_P_LIM[pa["type"]]:
                out.append(_li([f"ρ_{ind}", f"λ̄_p ≤ {C.nb(NO.LAMBDA_P_LIM[pa['type']], 3)}"], "1,000"))
            else:
                f_txt = "(λ̄_p − 0,22) / λ̄_p²" if pa["type"] == "interne" else "(λ̄_p − 0,188) / λ̄_p²"
                v = _n3(pa["lambda_p"])
                out.append(_li([f"ρ_{ind}", f_txt, f"({v} − {'0,22' if pa['type'] == 'interne' else '0,188'}) / {v}²"], _n3(pa["rho"])))
        reduites = [pa for pa in sec["parois"] if pa["rho"] < 1.0]
        if reduites:
            termes = " − ".join(f"{pa['n']} × (1 − {_n3(pa['rho'])}) × {C.nb(pa['c'], 1)} × {C.nb(pa['t'], 1)}" for pa in reduites)
            out.append(_li(["A_eff", "A − Σ n·(1 − ρ)·c·t", f"{C.fr(sec['A'], 0)} − {termes}"], f"{C.fr(sec['A_eff'], 0)} mm²"))
        else:
            out.append(_li(["A_eff", "A, aucune paroi réduite (ρ = 1)"], f"{C.fr(sec['A_eff'], 0)} mm²"))
    else:
        out.append(_li(["A", "catalogue", f"{C.fr(sec['A'] / 100, 2)} cm²"], f"{C.fr(sec['A'], 0)} mm²"))
    sA = _symb_A(sec)
    out.append(_li(["N_c,Rd", f"{sA}·f_y / γ_M0", f"{C.fr(sec['A_eff'], 0)} × {C.fr(sec['fy'], 0)} / {_g(r['gamma_M0'])}"], f"{_Rd(r, sec['NcRd'])} kN"))
    t_s = next(v for v in r["verifications"] if v["cle"] == "section")["taux"]
    out.append(_li(["η_N", "N_Ed / N_c,Rd", f"{_nEd(r['N'])} / {_Rd(r, sec['NcRd'])}"], f"{C.pc(C.pct(t_s, 1))} %", C.niveau(t_s)))
    return out


def _axe_lignes(r: Dict, a: str) -> List[Dict]:
    ax = r["axes"][a]
    sec = r["section"]
    i = "y" if a == "y" else "z"
    ia = ax["nom"][0]                              # y, z, u, v : l'indice écrit
    out = []
    if ax["appuis"] == "AA" and ax["maintiens"]:
        out.append(_li([f"L_cr,{ia}", "L / (n + 1)", f"{_L(r['L'])} / ({ax['maintiens']} + 1)"], f"{_lcr(ax['Lcr'])} m"))
    elif ax["appuis"] == "L":
        out.append(_li([f"L_cr,{ia}", "saisie"], f"{_lcr(ax['Lcr'])} m"))
    else:
        out.append(_li([f"L_cr,{ia}", "k·L", f"{_k(ax['k'])} × {_L(r['L'])}"], f"{_lcr(ax['Lcr'])} m"))
    sA = _symb_A(sec)
    out.append(_li([f"N_cr,{ia}", f"π²·E·I_{ia} / L_cr,{ia}²", f"π² × 210 000 × {C.fr(ax['I'], 1)}·10⁴ / {C.fr(ax['Lcr'] * 1000, 0)}²"],
                   f"{_kN(ax['Ncr'])} kN"))
    out.append(_li([f"λ̄_{ia}", f"√({sA}·f_y / N_cr,{ia})", f"√({C.fr(sec['A_eff'], 0)} × {C.fr(sec['fy'], 0)} / ({_kN(ax['Ncr'])}·10³))"],
                   _n3(ax["lambdabar"])))
    if sec["classe"] < 4:
        out.append(_li([f"λ̄_{ia}", f"L_cr,{ia} / (i_{ia}·λ_1)", f"{C.fr(ax['Lcr'] * 1000, 0)} / ({C.fr(ax['i'] * 10, 1)} × {C.fr(ax['lambda1'], 1)})"],
                       f"{_n3(ax['lambdabar'])} (contrôle)"))
    out.append(_li([f"α_{ia}", f"courbe {ax['courbe']} · {ax['regle']}"], C.nb(ax["alpha"], 2)))
    lb = _n3(ax["lambdabar"])
    out.append(_li([f"φ_{ia}", "½·[1 + α(λ̄ − 0,2) + λ̄²]", f"½·[1 + {C.nb(ax['alpha'], 2)}·({lb} − 0,2) + {lb}²]"], _n3(ax["phi"])))
    ph = _n3(ax["phi"])
    out.append(_li([f"χ_{ia}", "1 / (φ + √(φ² − λ̄²)) ≤ 1", f"1 / ({ph} + √({ph}² − {lb}²))"], _n3(ax["chi"])))
    out.append(_li([f"N_b,{ia},Rd", f"χ_{ia}·{sA}·f_y / γ_M1", f"{_n3(ax['chi'])} × {C.fr(sec['A_eff'], 0)} × {C.fr(sec['fy'], 0)} / {_g(r['gamma_M1'])}"],
                   f"{_Rd(r, ax['NbRd'])} kN"))
    out.append(_li([f"η_{ia}", f"N_Ed / N_b,{ia},Rd", f"{_nEd(r['N'])} / {_Rd(r, ax['NbRd'])}"], f"{C.pc(C.pct(ax['taux'], 1))} %", C.niveau(ax["taux"])))
    del i
    return out


def _torsion_lignes(r: Dict) -> List[Dict]:
    """Le flambement par torsion d'un I ou d'un H, chaque formule substituée : L_T, i_0, N_cr,T, puis la chaîne des axes."""
    T, sec, az = r["torsion"], r["section"], r["axes"]["z"]
    sA, aire, fy = _symb_A(sec), C.fr(sec["A_eff"], 0), C.fr(sec["fy"], 0)
    d_ou = ("L_cr,z, tenue en torsion aux mêmes points" if T["Lcr"] < r["L"] else        # (la case cochée)
            "L_cr,z, plus longue que L" if T["Lcr"] > r["L"] else "L, entre les appuis d'extrémité")
    out = [_li(["L_T", d_ou], f"{_lcr(T['Lcr'])} m")]
    out.append(_li(["i_0", "√(i_y² + i_z²)", f"√({C.fr(T['iy'] * 10, 2)}² + {C.fr(T['iz'] * 10, 2)}²)"], f"{C.fr(T['i0'], 2)} mm"))
    out.append(_li(["N_cr,T", "(G·I_t + π²·E·I_w / L_T²) / i_0²",
                    f"({C.fr(T['G'], 0)} × {C.fr(T['It'], 2)}·10⁴ + π² × 210 000 × {C.fr(T['Iw'], 0)}·10⁶ / {C.fr(T['Lcr'] * 1000, 0)}²) / {C.fr(T['i0'], 2)}²"],
                   f"{_kN(T['Ncr'])} kN"))
    lb, ph = _n3(T["lambdabar"]), _n3(T["phi"])
    out.append(_li(["λ̄_T", f"√({sA}·f_y / N_cr,T)", f"√({aire} × {fy} / ({_kN(T['Ncr'])}·10³))"], lb))
    out.append(_li(["α_T", f"courbe {T['courbe']} · celle de l'axe {az['nom']}"], C.nb(T["alpha"], 2)))
    out.append(_li(["φ_T", "½·[1 + α(λ̄ − 0,2) + λ̄²]", f"½·[1 + {C.nb(T['alpha'], 2)}·({lb} − 0,2) + {lb}²]"], ph))
    out.append(_li(["χ_T", "1 / (φ + √(φ² − λ̄²)) ≤ 1", f"1 / ({ph} + √({ph}² − {lb}²))"], _n3(T["chi"])))
    out.append(_li(["N_b,T,Rd", f"χ_T·{sA}·f_y / γ_M1", f"{_n3(T['chi'])} × {aire} × {fy} / {_g(r['gamma_M1'])}"], f"{_Rd(r, T['NbRd'])} kN"))
    out.append(_li(["η_T", "N_Ed / N_b,T,Rd", f"{_nEd(r['N'])} / {_Rd(r, T['NbRd'])}"], f"{C.pc(C.pct(T['taux'], 1))} %", C.niveau(T["taux"])))
    return out


def _sub(s: str) -> str:
    """« N_b,y,Rd » → N<sub>b,y,Rd</sub> (HTML)."""
    return _grecs(C.symb_math(s))


def _tableau(r: Dict) -> List[Dict]:
    sec = r["section"]
    sA = "A<sub>eff</sub>" if sec["classe"] == 4 else "A"
    g = r["gouvernant"]
    out = []
    for a in ("y", "z"):
        ax = r["axes"][a]
        ia = ax["nom"][0]
        out.append({"nom": f"Flambement {ax['nom']}", "sous": f"courbe {ax['courbe']} · {BARRE} = {_n3(ax['lambdabar'])} · χ = {_n3(ax['chi'])}",
                    "formule": f"N<sub>Ed</sub> ≤ χ<sub>{ia}</sub>·{sA}·f<sub>y</sub> / γ<sub>M1</sub>", "valeur": f"N<sub>Ed</sub> = {_nEd(r['N'])} kN",
                    "limite": f"N<sub>b,{ia},Rd</sub> = {_Rd(r, ax['NbRd'])} kN", "taux": C.pct(ax["taux"], 1), "niveau": C.niveau(ax["taux"]), "gov": g == a})
    T = r["torsion"]
    if T:
        out.append({"nom": "Flambement par torsion", "sous": f"courbe {T['courbe']} · {BARRE} = {_n3(T['lambdabar'])} · χ = {_n3(T['chi'])}",
                    "formule": f"N<sub>Ed</sub> ≤ χ<sub>T</sub>·{sA}·f<sub>y</sub> / γ<sub>M1</sub>", "valeur": f"N<sub>Ed</sub> = {_nEd(r['N'])} kN",
                    "limite": f"N<sub>b,T,Rd</sub> = {_Rd(r, T['NbRd'])} kN", "taux": C.pct(T["taux"], 1), "niveau": C.niveau(T["taux"]), "gov": g == "T"})
    t_s = next(v for v in r["verifications"] if v["cle"] == "section")["taux"]
    cl = "classe 1 à 3" if sec["fabrication"] == "L" and sec["classe"] < 4 else f"classe {sec['classe']}"
    out.append({"nom": "Section", "sous": f"{C.esc(_nom(r['profil']))} · {cl}", "formule": f"N<sub>Ed</sub> ≤ {sA}·f<sub>y</sub> / γ<sub>M0</sub>",
                "valeur": f"N<sub>Ed</sub> = {_nEd(r['N'])} kN", "limite": f"N<sub>c,Rd</sub> = {_Rd(r, sec['NcRd'])} kN", "taux": C.pct(t_s, 1),
                "niveau": C.niveau(t_s), "gov": g == "section"})
    return out


def _anb(b: Dict) -> bool:
    """Les deux coefficients sont ceux de l'annexe belge : son nom ne suit que SES valeurs, pas une valeur saisie."""
    return (b["gamma_M0"], b["gamma_M1"]) == (NO.GAMMA_M0, NO.GAMMA_M1)


def _hypotheses(r: Dict) -> List[str]:
    sec = r["section"]
    cl = "classe 1 à 3" if sec["fabrication"] == "L" and sec["classe"] < 4 else f"classe {sec['classe']}"
    aire = (f"A<sub>eff</sub> = {C.fr(sec['A_eff'] / 100, 2)} cm²" if sec["classe"] == 4 else f"A = {C.fr(sec['A'] / 100, 2)} cm²")
    G = f" · G = {C.fr(r['torsion']['G'], 0)} N/mm²" if r["torsion"] else ""
    return [f"Acier <b>{r['nuance']}</b> · f<sub>y</sub> = {C.fr(sec['fy'], 0)} N/mm² · E = 210 000 N/mm²{G}",
            f"<b>{C.esc(_nom(r['profil']))}</b> · {aire} · {cl}",
            f"N<sub>Ed</sub> = <b>{_nEd(r['N'])} kN</b> · L = {_L(r['L'])} m",
            f"γ<sub>M0</sub> = {_g(r['gamma_M0'])} · γ<sub>M1</sub> = {_g(r['gamma_M1'])}{' (ANB)' if _anb(r) else ''}"]


def _fiche(p: Dict, r: Dict) -> List[tuple]:
    sec = r.get("section")
    out = [("A", C.fr(p["A"], 2), "cm²")]
    if sec and sec["classe"] == 4:
        out.append(("A_eff", C.fr(sec["A_eff"] / 100, 2), "cm²"))
    for cle, ax in SE.axes(p).items():
        ia = ax["nom"][0]
        out.append((f"I_{ia}", C.fr(ax["I"], 1), "cm⁴"))
    for cle, ax in SE.axes(p).items():
        ia = ax["nom"][0]
        out.append((f"i_{ia}", C.fr(ax["i"], 2), "cm"))
    if r.get("torsion"):
        out += [("I_t", C.fr(p["It"], 2), "cm⁴"), ("I_w", C.fr(p["Iw"], 0), "cm⁶")]
    out.append(("masse", C.fr(p["masse"], 1), "kg/m"))
    if sec:
        out.append(("f_y", C.fr(sec["fy"], 0), "N/mm²"))
        out.append(("classe", ("1 à 3" if sec["fabrication"] == "L" and sec["classe"] < 4 else str(sec["classe"])), ""))
    return out


def _vue_note(etat: Dict, resultats: List[Dict]) -> str:
    """La vue « Toutes les barres » : une ligne par barre (un tableau, posé dans la feuille)."""
    lignes = ""
    for i, (b, r) in enumerate(zip(etat["barres"], resultats)):
        t = _taux(r)
        if t is None:
            chip, nb, gv = '<span class="chip c">—</span>', "—", C.esc(r.get("motif", ""))
            lcr = "—"
        else:
            chip = C.chip(C.pct(t), C.niveau(t))
            nb = _Rd(r, min(v["limite"] for v in r["verifications"]))
            gv = r["axes"][r["gouvernant"]]["nom"] if r["gouvernant"] in ("y", "z") else ("torsion" if r["gouvernant"] == "T" else "section")
            lcr = " / ".join(_lcr(r["axes"][a]["Lcr"]) for a in ("y", "z"))
        lignes += (f'<tr class="{"on" if i == etat["actif"] else ""}"><td class="nm">{C.esc(b.get("nom") or f"Barre {i + 1}")}</td>'
                   f'<td>{C.esc(_nom(b["profil"]))} · {b["nuance"]}</td><td class="n">{_nEd(b["N"])}</td><td class="n">{_L(b["L"])}</td>'
                   f'<td class="n">{lcr}</td><td class="n">{nb}</td><td>{gv}</td><td class="n">{chip}</td></tr>')
    return (f'<div class="fl-vue"><table class="vtab"><thead><tr><th>Barre</th><th>Profilé · nuance</th><th class="n">N<sub>Ed</sub> kN</th>'
            f'<th class="n">L m</th><th class="n">L<sub>cr</sub> fort / faible m</th><th class="n">N<sub>Rd</sub> kN</th>'
            f'<th>Gouverne</th><th class="n">Taux</th></tr></thead><tbody>{lignes}</tbody></table></div>')


def _optimal(b: Dict) -> Optional[Dict]:
    """Le plus léger qui tient parmi les familles par défaut du sélecteur (l'étoile de la ligne « Section »)."""
    fams = _familles_de(_puces_defaut(b))
    return MO.plus_leger(MO.candidats(b, fams))


def _extents(p: Dict) -> Dict[str, float]:
    """La largeur de la section dans chaque plan de flambement (mm) : autour de y, la barre fléchit selon z. Pour une
    cornière, les plans sont ceux des axes PRINCIPAUX : autour de u-u elle fléchit selon v, autour de v-v selon u
    (u fait l'angle α du catalogue avec y-y) ; la largeur est l'étendue du contour exact projeté sur cette direction."""
    if p["famille"] in ("L", "LI"):
        a = math.radians(float(p.get("alpha_deg") or 0.0))
        pts = [(float(q[0]), float(q[1])) for ring in _contour(p) for q in ring]

        def etendue(dy: float, dz: float) -> float:
            proj = [y * dy + z * dz for y, z in pts]
            return max(proj) - min(proj)
        return {"y": etendue(-math.sin(a), math.cos(a)), "z": etendue(math.cos(a), math.sin(a))}
    ez = float(p.get("z_sup") or 0) + float(p.get("z_inf") or 0)
    ey = float(p.get("y_droite") or 0) + float(p.get("y_gauche") or 0)
    return {"y": ez or float(p.get("h") or p.get("d") or 100), "z": ey or float(p.get("b") or p.get("d") or 100)}


def _classe_txt(sec: Dict) -> str:
    return "classe 1 à 3" if sec["fabrication"] == "L" and sec["classe"] < 4 else f"classe {sec['classe']}"


def _entete(titre: str, r: Dict, b: Dict, legende: str = "") -> str:
    """L'en-tête technique d'une vue : le profilé et sa nuance ; la longueur de la barre ; la longueur de flambement et la
    courbe de chaque axe ; à droite, l'effort de compression. Les lignes sont du TEXTE : « Lcr », sans indice."""
    lignes = [f"L = {_L(b['L'])} m"]
    if r.get("axes"):
        lignes.append(" · ".join(f"{ax['nom']} : Lcr {_lcr(ax['Lcr'])} m, courbe {ax['courbe']}" for ax in (r["axes"]["y"], r["axes"]["z"]))
                      + (f" · torsion : LT {_lcr(r['torsion']['Lcr'])} m" if r["torsion"] else ""))
    return E.entete(titre, f"{C.esc(_nom(r['profil']))} · {r['nuance']}", lignes, [("N", "Ed", _nEd_bande(b["N"]), "kN")], legende)


def resultat(etat: Dict) -> Dict:
    """Le calcul de la barre ouverte et sa mise en forme : la tête (le nom, le profilé, l'effort, la longueur),
    le mot du verdict), l'avertissement « nouveau calcul », le bloc « Vérifications » (deux lignes par vérification : ce
    qu'elle compare, puis sa jauge ; celle qui gouverne sous le filet bleu), les avertissements du moteur, la masse ; la
    fenêtre de calcul, les vues sous leur en-tête
    technique, la colonne de gauche, le résumé de la note."""
    b = _barre(etat)
    r = _calculer(b)
    resultats = [r if i == etat["actif"] else _calculer(q) for i, q in enumerate(etat["barres"])]
    p = SE.profil(b["profil"])
    nom = b.get("nom") or "Barre"
    sous = f"{C.esc(_nom(r['profil']))} · {r['nuance']}"
    # (25/12/2026) le MOT du verdict de la barre ouverte, à droite de son nom (``etabli_compact.tete_resultats``) ; au
    # téléphone il ne se répète pas quand c'est aussi celui de la note, que dit la barre du haut
    resume = resume_note(etat, resultats)
    niv_b = "x" if r["statut"] == MO.IMPOSSIBLE else C.niveau(r["taux_max"])
    tete = E.tete_resultats(C.esc(nom), f"{sous} · N<sub>Ed</sub> = {_nEd(b['N'])} kN · L = {_L(b['L'])} m",
                            C.verdict_mot(niv_b, None if niv_b == "x" else C.pct(r["taux_max"])), redit=niv_b == resume["niveau"])
    vues = []
    if r["statut"] == MO.IMPOSSIBLE:
        # (charte E19) le motif du refus se lit sous le verdict, en rouge, une fois
        corps = (f'{tete}{_nouveau()}{C.avis(C.esc(r["motif"]), grave=True)}'
                 f'<div class="els">' + C.ligne_res("Section", C.esc(_nom(r["profil"])), None, "c", pk="profil") + '</div>'
                 + C.message("Choisissez un autre profilé dans le sélecteur, ou une autre nuance.", True))
        volets = ""
        vues.append({"cle": "section", "titre": f"Section {_nom(p['nom'])}", "court": "Section", "svg": DF.section_ecran("fl_section", p, r, _fiche(p, r)),
                     "legende": r["motif"], "entete": _entete("Section", r, b, r["motif"])})
    else:
        niv = C.niveau(r["taux_max"])
        # CE QUI GOUVERNE se lit dans le tableau, juste dessous : sa ligne porte le filet bleu (``gov``). Ni ligne en tête qui
        # la redit, ni mot ni taux dans l'en-tête de ce bloc, le seul — le mot du verdict est dans la tête (charte d'ergonomie
        # E26 ; le propriétaire, 26/11/2026 : « ça ne sert à rien de l'afficher alors qu'en dessous on le voit »)
        g = r["gouvernant"]
        opt = _optimal(b)
        leger = f"Plus léger qui tient : {_nom(opt['nom'])} · {C.pc(C.pct(opt['taux']))} %" if opt and opt["nom"] != b["profil"] else ""
        sec = r["section"]
        n_ed = f"N<sub>Ed</sub> {_nEd(r['N'])}"
        rows = ""
        for v in r["verifications"]:
            signe = "≤" if v["taux"] <= 1 else "&gt;"
            if v["cle"] in ("y", "z"):
                ax = r["axes"][v["cle"]]
                cmp_ = f"{n_ed} {signe} N<sub>b,{ax['nom'][0]},Rd</sub> {_Rd(r, ax['NbRd'])} kN · courbe {ax['courbe']}"
                rows += C.ligne_verif(f"Flambement {ax['nom']}", cmp_, C.pct(v["taux"]), C.niveau(v["taux"]), calcul="s0",
                                      piece=f"L<sub>cr</sub> {_lcr(ax['Lcr'])}{C.NBSP}m", gov=g == v["cle"])
            elif v["cle"] == "T":
                T = r["torsion"]
                cmp_ = f"{n_ed} {signe} N<sub>b,T,Rd</sub> {_Rd(r, T['NbRd'])} kN · courbe {T['courbe']}"
                rows += C.ligne_verif(v["nom"], cmp_, C.pct(v["taux"]), C.niveau(v["taux"]), calcul="s0",
                                      piece=f"L<sub>T</sub> {_lcr(T['Lcr'])}{C.NBSP}m", gov=g == "T")
            else:
                cmp_ = f"{n_ed} {signe} N<sub>c,Rd</sub> {_Rd(r, sec['NcRd'])} kN · {_classe_txt(sec)}"
                rows += C.ligne_verif("Section", cmp_, C.pct(v["taux"]), C.niveau(v["taux"]), calcul="s0", pk="profil", piece=C.esc(_nom(r["profil"])),
                                      gov=g == "section", leger=leger)
        efforts = f"f<sub>y</sub> = {C.fr(sec['fy'], 0)} N/mm² · {_classe_txt(sec)} en compression · γ<sub>M1</sub> = {_g(b['gamma_M1'])}"
        bloc = E.bloc(0, "Vérifications", CLASSES_BLOC.get(niv, "inc"), "", efforts, rows, theme=True)
        messages = "".join(C.message(_grecs(C.symb_math(a))) for a in r["avertissements"][1:])
        if any(ax["negligeable"] for ax in r["axes"].values()):
            messages += C.message(f"{BARRE} ≤ 0,2 autour d'un axe : χ = 1, le flambement y est sans effet (§6.3.1.2(4)).")
        corps = f'{tete}{_nouveau()}<div class="et-blocs">{bloc}</div>{messages}'
        detail = (f'<div class="ck-g"><div class="ck-t">Matériau et section</div>{_fx(_classe_lignes(r))}</div>'
                  + "".join(f'<div class="ck-g"><div class="ck-t">Flambement autour de {r["axes"][a]["nom"]}</div>{_fx(_axe_lignes(r, a))}</div>'
                            for a in ("y", "z"))
                  + (f'<div class="ck-g"><div class="ck-t">Flambement par torsion (§6.3.1.4)</div>{_fx(_torsion_lignes(r))}</div>' if r["torsion"] else ""))
        # (24/12/2026) la torsion d'un I ou d'un H est vérifiée ; il ne flambe par flexion-torsion que tenu sur une seule semelle
        torsion = "barre tenue sur une seule semelle (annexe BB.3.3.1), " if r["torsion"] else "flambement par torsion et flexion-torsion (§6.3.1.4), "
        pied_ck = (f'<div class="ck-autres">Nouveau calcul EN 1993-1-1 §6.3.1, à valider par le bureau. Non vérifiés ici : {torsion}'
                   'déversement, flexion composée (§6.3.3).</div>')
        volets = C.fenetre_calcul("s0", f"{C.esc(nom)} · {C.esc(_nom(r['profil']))} · {r['nuance']}",
                                  f"N<sub>Ed</sub> = {_nEd(r['N'])} kN · L = {_L(r['L'])} m · EN 1993-1-1 §6.3.1",
                                  _hypotheses(r), _tableau(r), detail, pied_ck)
        ay, az = r["axes"]["y"], r["axes"]["z"]
        regle = r["courbes"]["regle"]
        pt = " et de la torsion" if r["torsion"] else ""
        # (titre de l'en-tête, ce qu'on lit sur le dessin — en texte, sans indice : « tf », pas « t_f »)
        for cle, titre, court, svg, legende, ent, lu, echelle in (
                ("barre", f"Barre {nom}", "Barre", DF.barre_ecran("fl_barre", r, _extents(p), nom), f"{_nom(r['profil'])} · L = {_L(r['L'])} m",
                 "Barre", "le mode de flambement dans chaque plan, sa longueur de flambement et son taux", True),
                ("section", f"Section {_nom(p['nom'])}", "Section", DF.section_ecran("fl_section", p, r, _fiche(p, r)),
                 f"{_classe_txt(sec)} · courbes {ay['courbe']} ({ay['nom']}) et {az['courbe']} ({az['nom']}) · {regle}",
                 "Section", f"{_classe_txt(sec)} en compression · {regle.replace('_', '')}", True),
                # un graphique : pas de « mm · à l'échelle » (site/web/js/etabli.js)
                ("courbes", "Courbes de flambement", "Courbes χ", DF.courbes_ecran("fl_courbes", r),
                 f"χ selon l'élancement réduit, courbes a0 à d (Tableau 6.1), et le point de chaque axe{pt}",
                 "Courbes de flambement", f"χ selon l'élancement réduit, courbes a0 à d (Tableau 6.1), et le point de chaque axe{pt}", False)):
            v = {"cle": cle, "titre": titre, "court": court, "svg": svg, "legende": legende, "entete": _entete(ent, r, b, lu)}
            if not echelle:
                v["echelle"] = False
            vues.append(v)
    if len(etat["barres"]) > 1:
        legende = f"{len(etat['barres'])} barres · la ligne surlignée est ouverte"
        vues.append({"cle": "note", "titre": "Toutes les barres", "court": "Toutes", "svg": _vue_note(etat, resultats), "legende": legende,
                     "entete": E.entete("TOUTES LES BARRES", f"{len(etat['barres'])} barres dans la note", [], None, "la ligne surlignée est ouverte")})
    # (25/11/2026 : plus de cadre au pied du résultat — ``commun.infos`` ; la masse de la barre ne se lit que là)
    pied = C.infos((f'Masse de la barre · {C.fr(p["masse"], 1)} kg/m × {_L(b["L"])} m', f'{C.fr(p["masse"] * b["L"], 0)}{C.NBSP}kg'))
    # le statut de la NOTE (dès deux barres) : le moins bon de ses éléments ; seule, le verdict le dit déjà
    nivs = [_niv(_taux(x)) for x in resultats]
    statut = C.statut(C.pire_niveau(nivs)) if len(resultats) > 1 else ""
    return {"resultat": f'<div class="pbody">{corps}{pied}</div>', "volets": volets, "vues": vues, "phrase": "", "statut_html": statut,
            "resume": resume, "donnees": arbre(etat, r), "elements": elements(etat, resultats)}


# ------------------------------------------------------------------ le sélecteur de profilés
def _puces_defaut(b: Dict) -> List[str]:
    f = SE.profil(b["profil"])["famille"]
    puces = list(PUCES_DEFAUT[SE.FABRICATION[f]])
    if PUCE_DE[f] not in puces:
        puces.append(PUCE_DE[f])
    return puces


def _familles_de(puces: Sequence[str], froid: bool = True) -> List[str]:
    out = []
    for k in puces:
        out += list(FAMILLES_PUCE.get(k, ()))
        if froid and k in FROIDS:
            out.append(FROIDS[k])
    return out


def selecteur(etat: Dict, role: str, familles: Optional[Sequence[str]] = None, froid: bool = True) -> str:
    """Les profilés des familles cochées, vérifiés avec les données de la barre ouverte, TRIÉS PAR MASSE ; le retenu
    (✓) et le plus léger qui tient (★) marqués ; une fenêtre autour d'eux."""
    b = _barre(etat)
    puces = [k for k in (familles or []) if k in FAMILLES_PUCE] or _puces_defaut(b)
    cands_tous = MO.candidats(b, _familles_de(puces, froid))
    cands = [c for c in cands_tous if c["taux"] is not None]
    ecartes = len(cands_tous) - len(cands)
    best = MO.plus_leger(cands)
    cur = b["profil"]
    noms = [c["nom"] for c in cands]
    i_o = noms.index(best["nom"]) if best else 0
    i_c = noms.index(cur) if cur in noms else i_o

    def prop(c):
        p = SE.profil(c["nom"])
        ax = SE.axes(p)
        ia, iz = ax["y"]["nom"][0], ax["z"]["nom"][0]
        return (f"{_libelle_famille(p['famille'])} · A = {C.fr(p['A'], 2)} cm² · i<sub>{ia}</sub> = {C.fr(ax['y']['i'], 2)} cm · "
                f"i<sub>{iz}</sub> = {C.fr(ax['z']['i'], 2)} cm · courbes {c['courbes']['y']} / {c['courbes']['z']}")
    # le taux ENTIER : la pastille commune (C.chip) écrit « > 999 % » au-delà de son plafond, la valeur exacte au survol
    # (audit du 28/11/2026, FC-16 : avant, min(taux, 9,99) faisait lire « 999 % » une barre à 12 594 %)
    rows = [{"nom": c["nom"], "libelle": _nom(c["nom"]), "col": C.fr(c["masse"], 2), "taux": C.pct(c["taux"]), "niveau": C.niveau(c["taux"]),
             "cur": c["nom"] == cur, "opt": best is not None and c["nom"] == best["nom"], "prop": prop(c)} for c in cands]
    filtres = "".join(f'<button type="button" class="fchip{" on" if k in puces else ""}" data-famille="{k}">{C.esc(t)}</button>' for k, t, _ in PUCES)
    filtres += f'<button type="button" class="fchip{" on" if froid else ""}" data-froid="1">Creux formés à froid</button>'
    sous = "triés par masse · un clic retient le profilé"
    if ecartes:
        sous += f" · {ecartes} hors du champ écarté{'s' if ecartes > 1 else ''} (t &gt; 80 mm, tube de classe 4)"
    return C.selecteur(role, f"Barre {C.esc(b.get('nom') or '')} · profilé", sous, filtres, rows, max(0, min(i_o, i_c) - 4), "kg/m")

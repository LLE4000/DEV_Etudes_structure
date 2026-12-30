# -*- coding: utf-8 -*-
"""Soudures (api_web/soudures.py) — LES MOTS ET LES NOMBRES : les menus, les minimums, les bornes et les aides des champs (ce
fichier en est la source), un nombre lu ou refusé, l'écriture d'une valeur et d'un symbole, ce que disent la méthode et les
aciers d'un cas, la correspondance entre les efforts saisis et le repère du joint.
"""
import copy
import math
import re
from typing import Dict, List, Optional, Tuple

from acier.assemblages.poutre_poutre.doubles_cornieres import formules as KF
from acier import ecriture as EC
from acier import formats as AF
from acier.profiles import catalogue as CAT
from acier.profiles import familles as FA
from acier.soudures import configurations as CF
from acier.soudures import libres as LB
from acier.soudures import criteres as K
from acier.soudures import etat as ET
from acier.soudures import affichage as AFF
from acier.soudures.affichage import taux_texte

from . import commun as C
from . import soudures_dessin as SD
from . import soudures_phrase as SP

MODES = {K.EUROCODE: "Eurocode (ELU)", K.ELS: "Méthode ELS (bureau)"}
CRITERES = {K.DIRECTIONNELLE: "directionnelle (§4.5.3.2)", K.SIMPLIFIEE: "simplifiée (§4.5.3.3)"}
COTES_C4 = ("gauche", "droite", "bas", "haut")
FRONTAUX = {0: "aucun", 1: "un (bout du plat B)", 2: "deux (bouts de B et de A)"}
SEMELLES = {"deux faces": "deux faces (ext. + int.)", "extérieur": "face extérieure seule"}
PENETRATIONS = {"pleine": "pleine (la pièce gouverne)", "partielle": "partielle (gorge = pénétration p)"}
G_OPTIONS = {9.81: "9,81 N/kg", 10.0: "10 N/kg"}
JONCTION_AIDE = ("Cordons d'angle : gorge a sur chaque face. Pénétration partielle (EN 1993-1-8 §4.7.2) : pénétration p par face ; "
                 "avec un cordon de renfort a_r, cordon à pénétration profonde de gorge p + a_r (§4.5.2(3)) ; deux faces avec 2p ≥ t et "
                 "t − 2p ≤ min(t/5 ; 3 mm) : traitée comme pleine (§4.7.3). Pleine pénétration (§4.7.1) : la soudure vaut la pièce, "
                 "sa section t × l est vérifiée au métal de base (fy/γM0) — le cas d'une cornière reconstituée de deux plats épais.")
TRONCONS_AIDE = ("Au lieu d'un cordon continu : n tronçons de l mm, aux deux bouts et régulièrement entre (pourtour : "
                 "régulièrement, le premier en haut). EN 1993-1-8 §4.3.2.2 : espacement ≤ min(200 mm ; 12 t en compression ; 16 t en traction).")
C8_AIDE = ("Chaque ligne est un **segment** (P1 → P2) ou un **arc** (centre, rayon, angles en degrés, sens trigonométrique ; "
           "0 → 360 = cercle). Côté : la pièce rapportée est à gauche (+1) ou à droite (−1) du sens de parcours — "
           "pour un cercle, +1 = la pièce est à l'intérieur. Tronçons n = 0 : élément continu.")
# les minimums des champs numériques de l'écran Streamlit (min_value), par chemin ; absent : pas de minimum
MINIMUMS: Dict[Tuple, float] = {
    ("params", "b"): 10.0, ("params", "tB"): 1.0, ("params", "L_rec"): 10.0, ("params", "tA"): 1.0, ("params", "a"): 1.0,
    ("params", "l"): 10.0, ("params", "h"): 10.0, ("params", "t"): 1.0, ("params", "e"): 0.0, ("params", "bx"): 10.0,
    ("params", "by"): 10.0, ("params", "tp"): 1.0, ("params", "p"): 1.0, ("params", "renfort"): 0.0,
    ("params", "a_f"): 1.0, ("params", "p_f"): 1.0, ("params", "renfort_f"): 0.0,
    ("params", "a_w"): 1.0, ("params", "p_w"): 1.0, ("params", "renfort_w"): 0.0,
    ("methode", "gamma_M2"): 1.0, ("methode", "k"): 1.0, ("methode", "gamma_F"): 1.0,
    ("troncons", "n"): 1, ("troncons", "l"): 1.0,
    ("element", "a"): 1.0, ("element", "n"): 0, ("element", "l"): 1.0,
}
NUMERIQUES = {"C1": ("b", "tB", "L_rec", "tA", "a"), "C2": ("l", "tB", "tA", "a", "p", "renfort"),
              "C3": ("h", "t", "e", "a", "p", "renfort"), "C4": ("bx", "by", "t", "a", "xV", "yV"),
              "C5": ("tp", "a_f", "p_f", "renfort_f", "a_w", "p_w", "renfort_w"), "C6": ("tp", "a", "p", "renfort"),
              "C7": ("b", "t", "p"), "C8": ("xR", "yR", "zR")}
BOOLEENS = {"C1": ("retours", "lateraux"), "C2": ("deux_cordons", "retours"), "C3": ("deux_cordons", "retours"), "C4": ("retours",),
            "C5": ("ame", "retours"), "C6": (), "C7": ("deux_faces",), "C8": ()}
TRONCONS = {"C1": ("troncons",), "C2": ("troncons",), "C3": ("troncons",), "C4": ("troncons",),
            "C5": ("troncons_semelles", "troncons_ame"), "C6": ("troncons",), "C7": (), "C8": ()}
COORDS_SEGMENT = ("x1", "y1", "x2", "y2")
COORDS_ARC = ("xc", "yc", "r", "ang1", "ang2")
# la portée d'un nombre saisi (mm, kN, kN·m, coefficients) : au-delà, le moteur déborde (1e300 mm → NaN, puis une
# erreur Python au lieu d'un résultat) ; l'écran Streamlit l'accepte et s'arrête sur une trace. Le site refuse et le dit.
BORNE = 1e6
# le nombre de tronçons d'un cordon : au-delà, une ligne de résultat et une fenêtre de calcul PAR tronçon rendent l'écran
# illisible et le navigateur lent (200 tronçons : 400 lignes, 2,5 Mo de fenêtres) — écart voulu, l'écran Streamlit n'a
# pas de maximum
N_TRONCONS_MAX = 100
# les gorges proposées par le sélecteur (mm) ; la valeur saisie s'y ajoute toujours
GORGES = (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 14.0, 15.0, 16.0, 18.0, 20.0)
PENETRATIONS_P = (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0, 15.0, 16.0, 18.0, 20.0)
# les libellés courts des efforts (le texte complet, le sens, est l'aide du moteur : CF.EFFORTS)
EFFORTS_COURTS = {      # courts : ils tiennent à côté du champ sur une tablette (le sens complet est l'aide du moteur)
    "C1": {"N": "traction", "V": "transversal"},
    "C2": {"N": "arrachement", "Va": "le long", "Vp": "en travers", "M": "flexion"},
    "C3": {"V": "verticale", "N": "horizontale"},
    "C4": {"V": "verticale", "H": "horizontale", "N": "arrachement"},
    "C5": {"N": "normal", "Vz": "selon l'âme", "Vy": "selon les ailes", "My": "axe fort", "Mz": "axe faible", "T": "torsion"},
    "C6": {"N": "normal", "Vz": "vertical", "Vy": "horizontal", "My": "axe horizontal", "Mz": "axe vertical", "T": "torsion"},
    "C7": {"N": "traction", "V": "cisaillement", "M": "flexion"},
    "C8": {"N": "hors plan", "Vx": "selon x", "Vy": "selon y", "Mx": "flexion x", "My": "flexion y", "Mz": "torsion"},
}
VUES_COURTES = {"Vue en plan": "Plan", "Coupe A-A": "Coupe A-A", "Élévation": "Élévation", "Coupe horizontale": "Coupe",
                "Vue de face": "Face", "Vue du plan de joint": "Plan de joint"}
GROUPES_PROFIL = {"C5": "I/H", "C6": "creux"}


def _est_nombre(x) -> bool:
    """Un nombre fini, dans la portée du moteur (``BORNE``)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and abs(x) <= BORNE


def _lu(v) -> str:
    """Une valeur lue dans une note, telle qu'un refus la répète : un nombre à la française, tel que tapé (la règle du
    moteur des soudures, ``affichage.saisie`` : « 9,8 », « 0,95 », « −20 ») ; des tronçons ou des efforts par leurs
    composantes (« n = 1,5 ; l = 37,5 ») ; un autre texte tel quel. Avant (lot DH, étape 3, P7), le refus écrivait la
    valeur Python (« 9.8 », « {'n': 1.5, 'l': 37.5} »)."""
    if isinstance(v, dict):
        return " ; ".join(f"{k} = {_lu(x)}" for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return "(" + " ; ".join(_lu(x) for x in v) + ")"
    return AFF.saisie(float(v)) if _est_nombre(v) else str(v)


def _cas(etat: Dict) -> Dict:
    return ET.cas_actif(etat)


# ------------------------------------------------------------------ la saisie
def _nombre(valeur, mini=None, entier=False, unite="", maxi=None) -> float:
    x = C.lire_nombre(valeur)
    if x is None or not math.isfinite(x):          # un NaN brut du JSON est illisible, comme « NaN » en texte (SDR-19)
        raise _Refus(f"Nombre illisible : « {valeur} »")
    # (27/12/2026, réunion de l'étape 5 — règle du signe) au-delà, un refus répète le NOMBRE lu, dans l'écriture du site (« −20,5 ») :
    # la saisie telle que tapée gardait le trait d'union du clavier
    if abs(x) > BORNE:
        raise _Refus(f"Hors de portée : « {EC.repete(x)} » (au plus {C.fr(BORNE, 0)} en valeur absolue)")
    if entier and abs(x - round(x)) > 1e-9:
        raise _Refus(f"Nombre entier attendu : « {EC.repete(x)} »")
    if mini is not None and x < mini - 1e-12:
        raise _Refus(f"Au moins {C.nb(mini)}{(' ' + unite) if unite else ''} : « {EC.repete(x)} » est refusé")
    if maxi is not None and x > maxi + 1e-12:
        raise _Refus(f"Au plus {C.nb(maxi)}{(' ' + unite) if unite else ''} : « {EC.repete(x)} » est refusé")
    return int(round(x)) if entier else float(x)


class _Refus(Exception):
    """Une saisie refusée : le message part à l'écran, la note reste intacte."""


def _profils(groupe: str) -> List[str]:
    """Les profilés d'un groupe du catalogue, dans l'ordre du catalogue (la liste de l'écran Streamlit)."""
    return [n for n, r in CAT.par_nom().items() if FA.FAMILLES.get(r["famille"], {}).get("groupe") == groupe]


def _familles(groupe: str) -> List[str]:
    pres = {r["famille"] for r in CAT.par_nom().values()}
    return [f for f, d in FA.FAMILLES.items() if d.get("groupe") == groupe and f in pres]


def _taille(rec: Dict) -> float:
    return float(rec.get("d") or max(rec.get("h") or 0.0, rec.get("b") or 0.0))


SANS_GORGE = "Pleine pénétration : sans gorge, la pièce gouverne (son épaisseur t)"


def _a_gorge(p: Dict) -> List[Dict]:
    """Les cordons libres qui ont une gorge ou une pénétration : une PLEINE pénétration n'en a pas, elle vaut la pièce."""
    return [el for el in p.get("elements") or [] if LB.soudure_de(el) not in LB.ENTIERES]


# ------------------------------------------------------------------ nombres et symboles
def _fr(x: Optional[float], nd: int = 1) -> str:
    """Un résultat à la française (C.fr) avec le signe moins typographique « − », celui des substitutions du moteur
    (« −105,8 » dans la même fenêtre que « (−157,9)² ») ; le trait d'union « - » ne s'y lit pas comme un signe."""
    return C.fr(x, nd).replace("-", "−")


def _relu(x: Optional[float], nd: int = 1) -> str:
    """Une valeur RELUE d'une saisie (une longueur, une gorge, un effort) : telle que saisie (``C.saisie``, au moins ``nd``
    décimales) quand elle tombe sur le millième — la saisie, ou ce qui s'en déduit exactement (« 80,125 kN », « 100,5 mm ») ;
    à ``nd`` décimales sinon, un résultat (un effort tourné dans le repère du joint, la longueur d'un arc). La règle du
    moteur (``affichage.est_saisie``) ; le signe « − » comme ``_fr`` (lot DH, étape 3, P7 : 80,125 s'écrivait « 80,13 »)."""
    if x is None or not AFF.est_saisie(x):
        return _fr(x, nd)
    return C.saisie(x, nd, 3).replace("-", "−")


def _effort(x: Optional[float]) -> str:
    """Un effort au point de référence, dans le plan du joint (kN, kN·m) : l'écriture UNIQUE des efforts de l'écran
    (``soudures_phrase.effort`` — le cadre Efforts, la fenêtre de calcul, la ligne « Transport » de la carte)."""
    return SP.effort(x)


_INDICE_TEXTE = re.compile(r"(?<![A-Za-zÀ-ÿ])([A-Za-zσητγαμβ])_([A-Za-z0-9]+(?:,[A-Za-z0-9]+)*)")


def _texte_indices(texte: str) -> str:
    """Un message du moteur en HTML : échappé, puis ses symboles écrits avec leur indice (« M_x » → M<sub>x</sub>,
    « f_vw,d » → f<sub>vw,d</sub>). Un symbole d'une lettre seulement : un nom saisi (« plat_A ») reste tel quel."""
    return _INDICE_TEXTE.sub(r"\1<sub>\2</sub>", C.esc(C.indices(texte)))          # (« fu/(βw·γM2) » : f_u/(β_w·γ_M2), étape 5)


def _fr_moteur(x: float, nd: int) -> str:
    """Un nombre qui côtoie une formule du moteur (tableau et verdict de la fenêtre de calcul) arrondi COMME le moteur
    l'imprime (``acier.formats.F`` : demi vers l'extérieur sur la valeur exacte) : F_adm = 98,1 × 5 = 490,5 N/mm s'écrit
    « 491 » dans la formule ; C.fr (arrondi au pair de Python) l'écrirait « 490 » dans le tableau voisin. Un nombre non fini
    (NaN, ∞) s'écrit « — » (audit du 28/11/2026, SDR-02 : avant, ``int("—")`` arrêtait l'écran)."""
    if x is None or not math.isfinite(x):
        return "—"
    s = AF.F(x, nd)
    ent, _, dec = s.partition(",")
    signe = "−" if ent.startswith("-") else ""
    ent = f"{int(ent.lstrip('-')):,}".replace(",", " ")
    return signe + ent + ("," + dec if dec else "")


_TEXTE_SVG = re.compile(r"(<text\b[^>]*>)([^<]*)(</text>)")
_TAILLE_SVG = re.compile(r'font-size="([\d.]+)"')


def indices_svg(svg: str) -> str:
    """Les symboles des dessins du moteur écrits avec leur indice : « h_p = 200 » → h<tspan>p</tspan> = 200, comme
    les dessins de la poutre (M<sub>inf</sub>) — le moteur, partagé avec l'écran Streamlit et la note, écrit « h_p ».
    Seuls les TEXTES des dessins changent (un symbole d'une lettre suivi de « _ ») : ni un trait, ni une cote, ni un
    nombre ; un nom saisi (« plat_A ») n'est pas touché. Le décalage est en unités du dessin (la taille du texte)."""
    def texte(m):
        corps = m.group(2)
        if "_" not in corps:
            return m.group(0)
        t = _TAILLE_SVG.search(m.group(1))
        return m.group(1) + SD.indices_texte(corps, float(t.group(1)) if t else 11.0) + m.group(3)
    return _TEXTE_SVG.sub(texte, svg)


_SYMBOLES_COLLES = ((re.compile(r"(?<![A-Za-zÀ-ÿ])f([uy])(?![A-Za-zÀ-ÿ])"), r"f_\1"), (re.compile(r"βw"), "β_w"),
                    (re.compile(r"γM([02])"), r"γ_M\1"))


def _encart(svg: str) -> str:
    """L'encart de la gorge (dessin.encart_gorge) : son critère s'écrit « σ_c ≤ fu/(βw·γM2) » ; les symboles collés y
    prennent leur indice comme dans la fenêtre de calcul (f<sub>u</sub>, β<sub>w</sub>, γ<sub>M2</sub>)."""
    def texte(m):
        corps = m.group(2)
        for motif, rempl in _SYMBOLES_COLLES:
            corps = motif.sub(rempl, corps)
        return m.group(1) + corps + m.group(3)
    return indices_svg(_TEXTE_SVG.sub(texte, svg))


def _fx(lignes: List[Dict]) -> str:
    """Les lignes « symbole = formule = valeurs = résultat » (C.lignes_fx), les indices grecs du moteur compris."""
    return C.lignes_fx(lignes).replace("β_w", "β<sub>w</sub>").replace("_⊥", "<sub>⊥</sub>")


def _ligne_fx(s) -> Dict:
    # (les termes d'un « max(η_c, η⊥) » restent des fractions, comme dans l'ancien écran : la parité GELÉE des nombres —
    # tests/test_api_web_soudures.py, section B — l'exige ; la note PDF les écrit en pourcentage, formules.ecrire)
    parts, r = KF.morceaux(s)
    if s.nom.startswith("η") and s.nd == -1:
        return {"parts": parts, "res": taux_texte(s.res), "niveau": C.niveau(s.res)}
    return {"parts": parts, "res": r, "niveau": ""}                 # (ses milliers : ``commun.terme_fx``)


def _maj(s: str) -> str:
    return s[:1].upper() + s[1:]


def _pct(t: Optional[float]) -> str:
    """LE taux écrit (``affichage.taux_texte`` : une décimale, deux si l'arrondi cachait le franchissement de 100 %) — la
    règle unique du module, celle du ◉ et de la note ; avant, l'entier maintenu dans sa bande de couleur (``C.pct``)."""
    return taux_texte(t, nbsp=True)


_TEXTE_PUCE = re.compile(r'(<span class="chip[^"]*"[^>]*>(?:<small>η</small>)?)[^<]*(</span>)')
_TEXTE_PCT = re.compile(r'(<span class="pct [^"]*"[^>]*>)[^<]*(</span>)')


def _puce(t: Optional[float], niv: str, xl: bool = False) -> str:
    """La pastille d'un taux (``C.chip``, le composant partagé) avec le taux écrit par la règle du module (``_pct``) :
    le composant garde sa forme et sa couleur, seul son texte change."""
    return _TEXTE_PUCE.sub(lambda m: m.group(1) + C.esc(_pct(t)) + m.group(2), C.chip(C.pct(t), niv, xl), count=1)


def _ligne(nom: str, comparaison: str, t: Optional[float], niv: str, **kw) -> str:
    """Une ligne de résultat (``C.ligne_verif``, le composant partagé : sa jauge, sa couleur) dont le taux est écrit par
    la règle du module (``_pct``)."""
    h = C.ligne_verif(nom, comparaison, C.pct(t), niv, **kw)
    return _TEXTE_PCT.sub(lambda m: m.group(1) + C.esc(_pct(t)) + m.group(2), h, count=1)


# ------------------------------------------------------------------ les lectures de l'écran Streamlit
def acier_du_cas(cas: Dict) -> Tuple[Optional[Dict], str]:
    """L'acier de référence du cas, chaque pièce à SON épaisseur (``etat.acier_cordon`` avec la configuration : f_y et
    f_u selon l'épaisseur, option a de l'ANB) — ou (None, la raison) quand le moteur refuse (épaisseur au-delà des
    tableaux de l'ANB, profilé inconnu) : l'écran le dit au lieu de s'arrêter."""
    try:
        return ET.acier_cordon(cas["params"], cas["config"]), ""
    except ValueError as e:
        return None, str(e)


def texte_aciers(ac: Optional[Dict], pourquoi: str = "") -> str:
    """L'aide de la rubrique Aciers : l'acier de référence du cordon, la valeur RETENUE de f_u et de f_y et d'où elle vient
    (la pièce, sa nuance, son épaisseur, la bande et le tableau de l'ANB : ``etat.texte_fu`` / ``texte_fy``)."""
    if ac is None:
        return f"Acier de référence impossible : {C.esc(pourquoi)}."
    fy = (f"f<sub>y</sub> = {C.nb(ac['fy_min'])} N/mm² (pleine pénétration ; {C.esc(ET.texte_fy(ac))})" if ac["fy_min"] is not None
          else "f<sub>y</sub> : sans objet (épaisseurs non saisies : aucune pleine pénétration)")
    hyp = ET.texte_hypothese(ac)            # une épaisseur non saisie que le calcul suppose (support « plat » de C3, C4)
    return (f"Acier de référence <b>{C.esc(ac['nuance_ref'])}</b> (la pièce la plus faible) : f<sub>u</sub> = {C.nb(ac['fu'])} N/mm² "
            f"({C.esc(ET.texte_fu(ac))}), β<sub>w</sub> = {C.nb(ac['bw'])} ; {fy}. NBN EN 1993-1-1 ANB, 3.2.1(1) : f<sub>y</sub> et f<sub>u</sub> "
            f"selon l'épaisseur de chaque pièce." + (f" Hypothèse — {C.esc(hyp)}." if hyp else ""))


def phrase_methode(cas: Dict) -> str:
    """La ligne sous le switch de méthode (``_switch`` de l'écran Streamlit) : ce que la position choisie change."""
    m = cas["methode"]
    ac, _ = acier_du_cas(cas)
    if m["mode"] == K.ELS and ac is None:
        return (f"<b>Efforts de service</b>, sans coefficient : résultante par mm de cordon ≤ k·a avec <b>k = {C.nb(m['k'], 3)} kg/(mm·cm)</b> "
                f"= {C.fr(K.tau_adm_bureau(m['k'], m['g']), 1)} N/mm² sur la gorge.")
    if m["mode"] == K.ELS:
        kq = K.k_equivalent_eurocode(ac["fu"], ac["bw"], m["gamma_M2"], m["gamma_F"], m["g"])
        return (f"<b>Efforts de service</b>, sans coefficient : résultante par mm de cordon ≤ k·a avec <b>k = {C.nb(m['k'], 3)} kg/(mm·cm)</b> "
                f"= {C.fr(K.tau_adm_bureau(m['k'], m['g']), 1)} N/mm² sur la gorge — l'Eurocode donnerait f<sub>vw,d</sub>/γ<sub>F</sub> = "
                f"{C.fr(kq['tau_N_mm2'], 1)} N/mm² ({C.fr(kq['k_kg_mm_cm'], 0)} kg/(mm·cm)) pour le {C.esc(ac['nuance_ref'])} (section Méthode).")
    return (f"<b>Efforts de calcul (ELU)</b> : EN 1993-1-8 §4.5.3, méthode {CRITERES[m['ec']].split(' (')[0]}, f<sub>u</sub> et β<sub>w</sub> "
            f"de l'acier de référence, γ<sub>M2</sub> = {C.nb(m['gamma_M2'])}. Le taux selon la méthode ELS du bureau est donné à côté, "
            f"avec les mêmes efforts, à titre indicatif.")


def texte_pleine(cas: Dict, t: Optional[float]) -> str:
    """Le texte de la jonction à pleine pénétration (``_jonction`` de l'écran Streamlit) : la soudure vaut la pièce, et
    la gorge de deux cordons d'angle qui donnerait la même résistance en traction (``criteres.gorge_pleine_resistance``)."""
    if not t:
        return "La soudure vaut la pièce : sa section est vérifiée au métal de base, f<sub>y</sub>/γ<sub>M0</sub> (§4.7.1)."
    ac, _ = acier_du_cas(cas)
    if ac is None or ac["fy_min"] is None:
        return f"La soudure vaut la pièce (t = {C.nb(t)} mm) : sa section t × l est vérifiée au métal de base, f<sub>y</sub>/γ<sub>M0</sub> (§4.7.1)."
    # la gorge de pleine résistance : la f_y de LA paroi rapportée à SON épaisseur (etat.gorge_pleine), pas la plus faible
    gp = ET.gorge_pleine(ac, float(t), float(cas["methode"].get("gamma_M2", K.GAMMA_M2)))
    fy_gorge = (f" (f<sub>y</sub> = {C.nb(gp['fy'])} N/mm² de la paroi rapportée, {C.esc(gp['nuance'])} de {C.nb(t)} mm : "
                f"{C.esc(ET._bande(gp['domaine_fy']))}, {C.esc(gp['domaine_fy'].split(' (')[0])})" if gp["fy"] != ac["fy_min"] else "")
    return (f"La soudure vaut la pièce (t = {C.nb(t)} mm) : sa section t × l est vérifiée au métal de base, f<sub>y</sub>/γ<sub>M0</sub> (§4.7.1), "
            f"f<sub>y</sub> = {C.nb(ac['fy_min'])} N/mm² ({C.esc(ET.texte_fy(ac))}). "
            f"Pour la même résistance en traction avec deux cordons d'angle{fy_gorge}, il faudrait a ≥ {C.fr(gp['ratio_dir'], 2)}·t = "
            f"<b>{C.fr(gp['directionnelle'], 1)} mm</b> (directionnelle) ou {C.fr(gp['ratio_simp'], 2)}·t = <b>{C.fr(gp['simplifiee'], 1)} mm</b> "
            f"(simplifiée) de chaque côté.")


def epaisseurs_profil(nom: str) -> Tuple[Optional[float], Optional[float]]:
    """(t_f, t_w) d'un profilé du catalogue — t pour un tube —, comme ``_epaisseurs_profil`` de l'écran Streamlit."""
    try:
        rec = CF._profil(nom)
    except ValueError:
        return None, None
    return float(rec.get("tf", 0) or 0) or None, float(rec.get("tw", rec.get("t", 0)) or 0) or None


def comparaison(res: Dict) -> List[Dict]:
    """Les quatre lectures de la même soudure, mêmes efforts (la carte RÉSULTAT de l'écran Streamlit) : clé, libellé,
    taux, choisie. Vide quand tout le groupe est à pleine pénétration (la pièce gouverne, une seule lecture)."""
    comp = res.get("comparaison") or {}
    if not comp or res.get("pleine"):
        return []
    m = res["methode"]
    kq = res.get("k_equivalent") or {}
    lignes = [("directionnelle", "EC3 directionnelle", m.mode == K.EUROCODE and m.ec == K.DIRECTIONNELLE),
              ("simplifiee", "EC3 simplifiée", m.mode == K.EUROCODE and m.ec == K.SIMPLIFIEE),
              ("bureau", f"ELS bureau k = {C.nb(m.k)}", m.mode == K.ELS),
              ("bureau_equiv", f"ELS k Eurocode = {C.fr(kq.get('k_kg_mm_cm', 0), 0)}", False)]
    return [{"cle": c, "libelle": lib, "taux": comp[c], "choisie": sel} for c, lib, sel in lignes if comp.get(c) is not None]


def nature_chaine(c: Dict) -> str:
    """La colonne « longueur efficace » du tableau des cordons de l'écran Streamlit."""
    return ("pleine pénétration : gorge = t, la pièce" if c.get("pleine") else "pénétration partielle" if c["bout_a_bout"] else
            ("pourtour" if c["ferme"] else ("chaîne (l − 2a)" if c["continu"] else ("retours (l entière)" if c["retours"] else "l − 2a"))))


def message_grave(msg: str) -> bool:
    """Un avertissement (en couleur) plutôt qu'une note, comme l'écran Streamlit les trie."""
    return msg.startswith("Refus") or "DÉPASSÉ" in msg or "ne compte pas" in msg or "ne tiennent pas" in msg


# ------------------------------------------------------------------ les efforts saisis dans le repère du plan de joint
_COMPOSANTES = (("Vx", "V_x"), ("Vy", "V_y"), ("N", "N"), ("Mx", "M_x"), ("My", "M_y"), ("Mz", "M_z"))


def correspondance_axes(cfg: str, params: Optional[Dict] = None) -> List[Tuple[str, str, int]]:
    """Chaque effort saisi et la composante du plan de joint que le moteur en fait (``configurations.construire``,
    effort par effort) : (symbole saisi, symbole du plan de joint, signe). Le cadre Efforts nomme les efforts dans le
    repère de la pièce (C5 : V_z le long de l'âme, M_y d'axe fort) ; la vue du plan de joint, les efforts réduits et les
    formules, dans celui du joint (V_y, M_x) — le même effort sous deux noms, que l'écran Streamlit ne relie pas.
    Rien n'est recopié : la correspondance est LUE au moteur, sur les paramètres du cas (``params`` ; à défaut ceux du
    gabarit neuf : un bout à bout C7 soudé d'une seule face n'a pas le repère d'un C7 à deux faces)."""
    out = []
    cles = [c[0] for c in CF.EFFORTS[cfg]]
    for cle, lib, _, _ in CF.EFFORTS[cfg]:
        try:
            e = CF.construire(cfg, copy.deepcopy(params or CF.PARAMS_DEFAUT[cfg]), {k: (1.0 if k == cle else 0.0) for k in cles})["efforts"]
        except (ValueError, KeyError, TypeError):      # pragma: no cover — les défauts du moteur se construisent
            return []
        comp = [(nom, getattr(e, attr)) for attr, nom in _COMPOSANTES if abs(getattr(e, attr)) > 1e-12]
        if len(comp) == 1:
            out.append((lib.split(" (")[0], comp[0][0], 1 if comp[0][1] > 0 else -1))
    return out


def phrase_axes(cfg: str, params: Optional[Dict] = None) -> str:
    """« Dans le plan de joint : V_z saisi devient V_y, … » — seulement les efforts dont le nom ou le signe change."""
    morceaux = [f"{C.symb_math(s)} devient {'−' if signe < 0 else ''}{C.symb_math(j)}" for s, j, signe in correspondance_axes(cfg, params)
                if s != j or signe < 0]
    if not morceaux:
        return ""
    return " Dans le repère du joint, celui des dessins et des formules : " + ", ".join(morceaux) + "."

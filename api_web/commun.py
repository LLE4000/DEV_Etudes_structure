# -*- coding: utf-8 -*-
"""Ce que les modules du site partagent : le code couleur, les nombres à la française et les COMPOSANTS de l'écran
(ligne de résultat, verdict, grande fenêtre de calcul, sélecteur, champs de saisie, sections repliables, bouton de
téléchargement, bouton d'importation de la météo).

Ils sont écrits ici, en Python, et tournent dans le navigateur avec le moteur (Pyodide) : l'écran ne fait qu'afficher
les fragments HTML qu'on lui rend et renvoyer ce que l'utilisateur saisit. Il ne calcule rien, ne recopie aucun seuil.
Les classes CSS sont celles de la charte (site/web/css/charte.css), reprise des maquettes validées par le bureau.

L'arrondi est celui des formules des moteurs (``acier.formats.F``, c'est-à-dire ``acier.js.to_fixed``) : DEMI VERS
L'EXTÉRIEUR, appliqué à la valeur binaire exacte du nombre. Un tableau et la formule voisine écrivent donc le même
chiffre (490,5 → « 491 » des deux côtés). La règle n'est pas recopiée ici : ``_fixe`` appelle ``to_fixed``.
"""
import base64
import decimal
import html
import importlib
import json
import math
import numbers
import re
import unicodedata
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from acier import js as JS
from beton import position as POSITION
from acier.garde_corps import membres as ME

from .icones import ICONES

NBSP = "\u00a0"              # espace insécable : entre un nombre et son unité
FINE = "\u202f"              # espace fine insécable : entre les milliers
MOINS = "\u2212"             # le signe moins (U+2212) d'un nombre ÉCRIT ; la valeur d'un champ garde « - » (``num``)


class Info(str):
    """Ce que ``modifier`` rend pour INFORMER d'une action réussie (« Base des prix importée », « Fichier lu ») : le routeur
    le pose dans « info », que l'écran dit sans l'alarme d'un refus ; un texte ordinaire reste un REFUS (« message »)."""
NIVEAUX = {ME.NOK: "r", ME.ATTENTION: "f", ME.OK: "p"}
PLAFOND_TAUX = 999           # au-delà, un taux s'écrit « > 999 % » (la valeur exacte au survol) : comme acier.formats.pct


# ------------------------------------------------------------------ code couleur et nombres
def niveau(t: Optional[float]) -> str:
    """Le code couleur du bureau : « r » au-dessus de 100 %, « f » (vert foncé) de 95 à 100 %, « p » (vert pâle) en
    dessous ; c'est le statut du moteur qui tranche (membres.statut, seuils en source unique)."""
    if t is None:
        return "c"
    return NIVEAUX.get(ME.statut(t), "p")


def _fini(x) -> bool:
    """Un nombre réel fini — un nombre de numpy aussi (numpy.int64, numpy.float32 : ce ne sont ni des ``int`` ni des
    ``float`` de Python, et ``fr`` les écrivait « — »)."""
    return isinstance(x, numbers.Real) and not isinstance(x, bool) and math.isfinite(x)


# (copie NOMMÉE : acier/formats.fixe et formats.nb sont les mêmes, pour les en-têtes, textes et notes des moteurs, qui
#  n'importent pas l'écran ; tests/test_api_web_assemblages.py § 14 les lie. Une copie, et non un import : charger
#  acier/formats.py ici l'ajouterait à l'empreinte de TOUS les modules — leurs pastilles « Vérifié » tomberaient)
def _fixe(x: float, nd: int) -> str:
    """``x`` écrit avec ``nd`` décimales (point décimal), arrondi DEMI VERS L'EXTÉRIEUR sur la valeur binaire exacte :
    la règle des moteurs (``acier.js.to_fixed``), appelée — pas recopiée. La précision décimale est élargie pour qu'un
    très grand nombre (1e30) s'écrive au lieu de lever. Le signe d'un zéro est ôté : jamais « -0 ». Un nombre de numpy
    passe d'abord en nombre Python (``to_fixed`` tronquait un numpy.float32 à l'entier)."""
    x = int(x) if isinstance(x, numbers.Integral) else float(x)
    with decimal.localcontext() as ctx:
        ctx.prec = 420                            # 309 chiffres pour le plus grand flottant, plus les décimales
        s = JS.to_fixed(x, int(nd))
    if s.startswith("-") and not s.strip("-0."):
        s = s[1:]
    return s


# (lot DH, étape 4, tête — T2, reliquat 38 ; décision du bureau du 19/12/2026) LE SIGNE d'un nombre écrit à l'écran : « − »
#  (U+2212), jamais le trait d'union — ``fr``, ``nb`` et ``saisie`` le posent ; la VALEUR d'un champ (``num``) garde « - »,
#  et ``lire_nombre`` lit les deux. COPIE NOMMÉE de l'écrivain du signe du moteur (``acier/ecriture.signe`` : les textes du
#  moteur l'appellent), liée par tests/test_api_web_ecritures.py § 1 ter — une copie et non un import, comme ``saisie``.
def _signe(s: str) -> str:
    """Le trait d'union d'un nombre écrit (« -1,50 ») devient le signe moins « − » ; un zéro n'a pas de signe (« -0,00 »
    s'écrit « 0,00 ») ; un texte qui ne commence pas par « - » est rendu tel quel."""
    if not s.startswith("-"):
        return s
    return s[1:] if not s.strip("-0,") else MOINS + s[1:]


def _grouper(ent: str) -> str:
    """La partie entière en tranches de trois chiffres, séparées par l'espace fine insécable."""
    signe, chiffres = ("-", ent[1:]) if ent.startswith("-") else ("", ent)
    tranches = []
    while len(chiffres) > 3:
        chiffres, tranches = chiffres[:-3], [chiffres[-3:]] + tranches
    return signe + FINE.join([chiffres] + tranches)


def pct(t: Optional[float], nd: int = 0):
    """Un taux à afficher, arrondi au plus proche (demi vers l'extérieur, comme les formules des moteurs) SANS quitter
    la bande de sa couleur : 94,98 % s'affiche 94 % (95 % se lirait vert foncé), 100,2 % s'affiche 101 % (100 % se
    lirait admis), 63,7 % reste 64 %, 63,5 % donne 64 %. None (ou un taux non numérique) : None."""
    if t is None or (isinstance(t, float) and math.isnan(t)):
        return None
    x, n, k = t * 100, niveau(t), 10 ** nd
    if math.isinf(x):
        return x
    v = float(_fixe(x, nd))
    if n == "r":
        v = max(v, 100 + 1 / k)
    elif n == "f":
        v = min(max(v, 95.0), 100.0)
    else:
        v = min(v, 95 - 1 / k)
    return int(v) if nd == 0 else round(v, nd)


def pc(v) -> str:
    """Un taux déjà arrondi (pct), écrit à la française : « 64 », « 63,7 », « 1 455,3 » ; « — » s'il manque."""
    if v is None:
        return "—"
    if isinstance(v, float) and math.isinf(v):
        return "∞" if v > 0 else "−∞"
    return fr(v, 0 if v == int(v) else 1)


def fr(x: Optional[float], nd: int = 1) -> str:
    """Un nombre de RÉSULTAT à la française : ``nd`` décimales, virgule décimale, espace fine insécable entre les
    milliers, arrondi demi vers l'extérieur comme les formules des moteurs (490,5 → « 491 », 1,25 → « 1,3 » ; 2,675
    vaut 2,67499… en binaire → « 2,67 », comme le moteur), le signe moins « − » (« −10,1 »). « — » si absent ou non
    fini ; jamais « -0 »."""
    if x is None or not _fini(x):
        return "—"
    ent, _, dec = _fixe(x, nd).partition(".")
    return _signe(_grouper(ent) + ("," + dec if dec else ""))


def nb(x: Optional[float], dec: int = 3) -> str:
    """Une valeur saisie (coefficient, dimension) écrite telle quelle, sans arrondi au-delà de ``dec`` décimales :
    1,25 reste 1,25 (un format de taux en ferait « 1,2 »), 210000 reste 210000 (seuls les zéros APRÈS la virgule
    s'ôtent), 0,5 à zéro décimale donne 1 (demi vers l'extérieur). Pas de séparateur de milliers (``num`` les pose
    dans un champ). Le chiffre écrit est relu et comparé à la valeur ; le signe moins « − » (« −2,35 ») ; jamais « -0 » ;
    « — » si non fini."""
    if x is None:
        return ""
    if not _fini(float(x)):
        return "—"
    s = _fixe(float(x), dec)
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    assert abs(float(s) - float(x)) <= 0.5 * 10 ** -dec * (1 + 1e-9) + 1e-12 * max(1.0, abs(float(x))), (x, s)
    return _signe(s.replace(".", ","))


def _nb(x: Optional[float], dec: int = 3) -> str:
    """``nb`` avec le trait d'union d'un négatif : l'écriture de la VALEUR d'un champ (``num``), que le moteur relit — la
    copie nommée de ``acier.formats.nb`` (tests/test_api_web_assemblages.py § 14). Le formateur reste ``nb`` (la règle
    écrite une fois : tests/test_formats_lus.py, FORMATEURS_DU_SITE)."""
    return nb(x, dec).replace(MOINS, "-")


# ------------------------------------------------------------------ la règle de SAISIE (lot DH, K5.1)
# Une valeur SAISIE se relit telle que l'état la GARDE — dans un texte (``saisie``) comme dans son champ (``num``) ; un
# nombre CALCULÉ garde la règle d'un résultat (``fr``). (docs/site/MODULES_SITE.md § 4 bis)
DECIMALES_CHAMP = 6        # un champ montre la valeur gardée jusqu'à six décimales : jamais moins que la saisie


def _saisie_seule(x: Optional[float], nd: int = 0, dec: int = 3) -> str:
    """La valeur gardée écrite avec au moins ``nd`` décimales, jusqu'à ``dec``, SANS séparateur de milliers : ce que le
    CHAMP écrit avant de poser les siens (``num``) — ``saisie`` y ajoute ceux d'un texte."""
    dec = max(int(dec), int(nd))
    s = _nb(x, dec)
    if nd <= 0 or s in ("", "—"):
        return s
    ent, _, d = s.partition(",")
    return f"{ent},{d.ljust(int(nd), '0')}"


def saisie(x: Optional[float], nd: int = 0, dec: int = 3) -> str:
    """Une valeur SAISIE, celle que l'état GARDE, écrite dans un texte de l'écran ou d'une note du site : AU MOINS ``nd``
    décimales (le style « 6,00 m »), plus si la saisie en a, jusqu'à ``dec`` (demi vers l'extérieur au-delà), jamais
    moins — ``saisie(x, 2, 3)`` : 6 → « 6,00 », 0,125 → « 0,125 », 6,005 → « 6,005 » (deux décimales écrivaient
    « 6,00 » : la valeur avait l'air ronde), 6,0004 → « 6,00 ». C'est ``nb`` avec un minimum, et les milliers séparés
    comme ``fr`` les sépare (l'espace fine insécable : 1234,5 → « 1 234,5 ») — un effort saisi de 1 000 kN ou plus
    s'écrit comme la résistance de sa ligne (décision du 17/12/2026 ; un champ garde les siens : ``num``) ; le signe
    moins « − » (« −0,875 » ; un champ garde « - ») ; jamais « -0 » ; « » sans valeur, « — » si non fini. COPIE NOMMÉE de l'écrivain « comme saisi » du moteur
    (``acier/ecriture.saisie``, lot DH, étape 4 : les substitutions des soudures et des fondations de grue l'appellent),
    liée valeur par valeur par tests/test_api_web_ecritures.py § 1 ter — une copie et non un import : charger
    acier/ecriture.py ici l'ajouterait à l'empreinte de TOUS les modules (leurs pastilles « Vérifié » tomberaient)."""
    s = _saisie_seule(x, nd, dec)
    if s in ("", "—"):
        return s
    ent, virgule, d = s.partition(",")
    return _signe(_grouper(ent) + virgule + d)


# (décision du 17/12/2026) une abscisse ou une longueur en MÈTRES du choix de profilé : la règle de la saisie quand la
# valeur tombe sur le millimètre, celle d'un résultat sinon
SUR_LE_MM = 1e-6          # |1000·x − round(1000·x)| au plus : la valeur tombe sur le millimètre


# ---- les longueurs ENREGISTRÉES hors du millimètre (lot DH, étape 5, reliquat 62)
# Depuis le 19/12/2026 une longueur ou une position du choix de profilé et du plancher se SAISIT au millimètre (au-delà, elle est
# refusée). Une note enregistrée avant en garde une à 6,0049 m : elle s'ouvre, elle se calcule sur cette valeur (rien ne la change),
# elle est NOMMÉE à l'écran (« … — à ressaisir ») et jamais écrite arrondie (« 6,00 m »). La note ouverte les dit ici
# (``retenir_hors_mm``, à chaque relecture) ; ``metres`` les reconnaît. COPIE NOMMÉE d'``acier/ecriture.py``
# (l'écran n'importe pas le moteur ici) : tests/test_etats_anciens.py les lie.
HORS_MM = set()


def retenir_hors_mm(longueurs) -> list:
    """Retient les longueurs (m) hors du millimètre parmi ``longueurs`` — à la place de celles d'avant — et les rend."""
    HORS_MM.clear()
    HORS_MM.update(round(float(x), 9) for x in longueurs if isinstance(x, (int, float)) and not isinstance(x, bool)
                   and _fini(x) and abs(1000.0 * x - round(1000.0 * x)) > SUR_LE_MM)
    return sorted(HORS_MM)


def longueurs_a_ressaisir(noms) -> str:
    """Le message d'une note enregistrée avant la règle du millimètre : [(nom, longueur en m)] → « Longueur enregistrée au-delà du
    millimètre : portée, 6,0049 m — à ressaisir. » ; trois nommées au plus, « et 2 autres » ; vide s'il n'y en a pas."""
    dits = list(dict.fromkeys(f"{nom}, {saisie(x, 2, DECIMALES_CHAMP)}{NBSP}m" for nom, x in noms if x is not None and round(float(x), 9) in HORS_MM))
    if not dits:
        return ""
    s, n = "s" if len(dits) > 1 else "", len(dits) - 3
    suite = f" ; et {n} autre{'s' if n > 1 else ''}" if n > 0 else ""
    return message(f"Longueur{s} enregistrée{s} au-delà du millimètre : {esc(' ; '.join(dits[:3]))}{suite} — à ressaisir.")


def metres(x: Optional[float]) -> str:
    """Une ABSCISSE ou une LONGUEUR en mètres écrite par le choix de profilé (note, écran, dessin) : l'écriture de la
    SAISIE (``saisie(x, 2, 3)``) quand la valeur tombe sur le millimètre (|1000·x − round(1000·x)| ≤ ``SUR_LE_MM``) — une
    saisie, et ce qui s'en déduit exactement : un appui, un maintien, une borne de charge, le bout d'un débord, un
    tronçon, L_d — ; deux décimales sinon (``fr(x, 2)`` : une position CALCULÉE, un extrême, une racine, une fraction de
    portée). 6,125 → « 6,125 » (deux décimales écrivaient « x = 6,13 m » à côté de « L = 6,125 m ») ; 6 → « 6,00 » ;
    2,2222 → « 2,22 ». « — » si absent ou non fini. Décision du 17/12/2026 : UNE écriture pour toutes les abscisses et
    longueurs du module. COPIE NOMMÉE pour les textes du moteur, qui n'importe pas l'écran : ``acier/barre/longueurs.py``
    (``metres``), liée valeur par valeur par tests/test_api_web_ecritures.py."""
    if x is None or not _fini(x):
        return "—"
    v = float(x)
    if round(v, 9) in HORS_MM:                         # (enregistrée avant la règle du millimètre : jamais arrondie)
        return saisie(v, 2, DECIMALES_CHAMP)
    if abs(1000.0 * v - round(1000.0 * v)) <= SUR_LE_MM:
        return saisie(v, 2, 3)
    return fr(v, 2)


# (lot DH, étape 4, K5.3c — décision du bureau du 19/12/2026) une valeur CALCULÉE comparée à une SAISIE, dans une ligne qui
# écrit les deux : le pas des étriers de la grue (« pas 150,2 ≤ pas max 150,4 mm »), la distance d'une plaque au bord de la
# dalle du SAF (« 0,499 m < 0,50 m »). La saisie s'écrit telle que saisie (``saisie``) ; le côté calculé garde la règle de
# sa ligne tant qu'elle dit la relation, et prend sinon les décimales qui l'en départagent — le principe
# d'``acier.formats.f_ecart`` (le moteur), sur la précision de la ligne. Jamais « a < a », jamais une relation qui se lit
# fausse (« pas 150,2 ≤ pas max 150 mm »).
ECART_DECIMALES_MAX = 6         # au-delà, les deux valeurs sont tenues pour égales (comme acier.formats.f_ecart)


def ecart(x: Optional[float], ref: Optional[float], nd: int = 1, nd_ref: int = 0, dec_ref: int = 3) -> str:
    """``x`` (calculé) écrit à ``nd`` décimales (``fr`` : la règle de sa ligne), sauf quand cette écriture, lue à côté de
    ``ref`` écrite telle que saisie (``saisie(ref, nd_ref, dec_ref)``), ne dit plus la relation de ``x`` à ``ref`` —
    l'égalité d'écriture de deux valeurs différentes (« 0,50 m < 0,50 m »), ou l'ordre inversé (« 150 » pour 150,4 contre
    la saisie 150,2) : alors avec les décimales qui la disent, jusqu'à ``ECART_DECIMALES_MAX``. Deux valeurs que ces décimales ne
    séparent pas sont ÉGALES et s'écrivent égales : leur écart est celui de l'arithmétique (0,49999999999 contre 0,5 : « 0,50 » ; un
    châssis de grue tourné de 90° écrivait « 0,500000 m ≥ 0,50 m » — lot DH, étape 5). « — » si ``x`` manque."""
    t = fr(x, nd)
    if x is None or ref is None or not _fini(x) or not _fini(ref) or t == "—":
        return t
    vrai = 0 if fr(x, ECART_DECIMALES_MAX) == fr(ref, ECART_DECIMALES_MAX) else (x > ref) - (x < ref)
    lu_ref = lire_nombre(saisie(ref, nd_ref, dec_ref))
    for n in range(nd, ECART_DECIMALES_MAX + 1):
        v = lire_nombre(fr(x, n))
        if v is not None and lu_ref is not None and ((v > lu_ref) - (v < lu_ref)) == vrai:
            return fr(x, n)
    return t


# les pas d'arrondi de l'axe de calcul (beton/position.ARRONDIS) en mots — les segments des options de la poutre et des
# dalles, leurs résumés, les hypothèses de la prédalle : une source
ARRONDIS_TXT = tuple((a, "aucun" if not a else f"{nb(a)} cm") for a in POSITION.ARRONDIS)


def dec_resultat(x: float, nd: int) -> int:
    """Les décimales d'un RÉSULTAT : ``nd``, moins celles qui passeraient quatre chiffres significatifs — jamais sous deux (« 6,321 kg/m »
    pour une barre, « 18,96 kg/m » pour trois : trois décimales y étaient celles d'une saisie ; lot DH, étape 5, décision 7 bis)."""
    entiers = len(str(int(abs(x)))) if x is not None and _fini(float(x)) and abs(x) >= 1 else 0
    return nd if nd <= 2 else max(2, min(nd, 4 - entiers))


_EXPOSANTS = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def puissance(x: float, nd: int = 0, fois: str = "·") -> str:
    """Un nombre écrit en puissance de dix, ``nd`` décimales : « 6·10⁻¹⁷ », « 3,7·10⁻⁶ », « −1,00 × 10³⁰⁰ » ; zéro : « 0 »."""
    if not x:
        return "0"
    m, e = f"{float(x):.{nd}e}".split("e")
    return f"{fr(float(m), nd)}{fois}10{str(int(e)).translate(_EXPOSANTS)}"


def qte(x: Optional[float], unite: str, nd: int = 1) -> str:
    """Une QUANTITÉ : la valeur (``fr``) et son unité liées par une espace insécable — « 1 380,5 kg/m³ » ne se coupe
    jamais entre le nombre et l'unité, ni dans l'unité (« t / m³ » : ses espaces deviennent insécables). ``unite`` est
    du HTML du module (« mm<sup>2</sup> » permis ; jamais un texte saisi). « — » si la valeur manque."""
    if x is None or not _fini(x):
        return "—"
    u = _insecable(unite)
    return f"{fr(x, nd)}{NBSP}{u}" if u else fr(x, nd)


def _insecable(h: str) -> str:
    """Les espaces d'un texte HTML rendues insécables, HORS des balises (« <span class="u"> » garde la sienne)."""
    return re.sub(r"(<[^>]*>)| ", lambda m: m.group(1) or NBSP, str(h or ""))


def lire_nombre(v) -> Optional[float]:
    """Ce que l'utilisateur a tapé (« 1 100 », « 0,5 », 12) → un nombre ; None si ce n'en est pas un. Le signe moins
    « − » que l'écran ÉCRIT (``fr``, ``nb``, ``saisie``) se lit comme le trait d'union : un nombre copié d'un texte du
    site et collé dans un champ (« −0,875 ») se lit (lot DH, étape 4 ; avant : None)."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if not isinstance(v, str):
        return None
    s = v.replace(" ", "").replace(NBSP, "").replace(FINE, "").replace(",", ".").replace(MOINS, "-")
    if "_" in s:                       # float() lirait « 1_5 » comme 15 : une faute de frappe (audit du 28/11/2026, PBA-08)
        return None
    try:
        x = float(s)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def lire_auto(v) -> Optional[float]:
    """La lecture d'un champ « vide = automatique » (``num(..., auto=…)``) : un champ VIDÉ rend None — le module
    prend alors la valeur automatique ; un nombre rend ce nombre ; tout autre texte lève ValueError avec un message
    à montrer tel quel (texte simple), l'état restant intact."""
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    x = lire_nombre(v)
    if x is None:
        t = str(v).strip()
        t = t if len(t) <= 40 else t[:39] + "…"
        raise ValueError(f"« {t} » n'est pas un nombre : laisser le champ vide pour la valeur automatique.")
    return x


# ------------------------------------------------------------------ texte
def esc(s) -> str:
    return html.escape(str(s), quote=True)


_INDICE_ECRIT = re.compile(r"<sub>(.*?)</sub>", re.S)
_BALISE = re.compile(r"</?[a-zA-Z][^>]*>")


def en_texte(fragment: str) -> str:
    """Un fragment de l'ÉCRAN dit en TEXTE, pour une infobulle (``title``, ``aria-label`` : le navigateur n'y compose rien, une
    balise s'y lirait telle quelle — « filtre : I<sub>y</sub> ≥ 20 000 », réunion du 26/12/2026). Un indice se NOMME
    (« I<sub>y</sub> » → « I_y » : l'écriture des aides, que la bulle au doigt recompose — js/commun.js, ``phrase``), les autres
    balises tombent, les entités se disent (« d&#x27;âme » → « d'âme »). Le résultat est un texte : il s'échappe (``esc``) là où
    il se pose."""
    return html.unescape(_BALISE.sub("", _INDICE_ECRIT.sub(lambda m: "_" + m.group(1), fragment)))


MOT_LONG = 18        # au-delà, un mot tapé (« POUTRE_B12_NIVEAU_1 ») impose sa longueur à la colonne d'un tableau


def nom_tape(nom) -> str:
    """Un nom TAPÉ, dans une case de tableau. D'un seul mot très long, sans espace où passer à la ligne, il élargissait sa colonne
    jusqu'à chasser les autres de l'écran : il se coupe où la ligne finit (css/site.css, ``.nt``). Un nom ordinaire sort tel quel."""
    return f'<bdi class="nt">{esc(nom)}</bdi>' if any(len(m) > MOT_LONG for m in str(nom).split()) else esc(nom)


_GRECQUES = "Α-Ωα-ωϐϑϕϖϰϱϵ"
_CAR_INDICE = rf"A-Za-z0-9éèàùêç{_GRECQUES}Øø⊥∥"             # (« L_Ø », la longueur des barres d'un diamètre : lot DH, étape 5)
# (le diamètre Ø porte son indice comme une lettre — Ø_Y, Ø_étr, Ø_l : la règle de position du 13/11/2026 écrit
#  « c + Ø_Y + Ø/2 + jeu » ; avant, il restait « Ø_Y », le tiret bas à l'écran)
_SYMBOLE = re.compile(rf"([A-Za-z{_GRECQUES}Øøℓ][\u0300-\u036f]*['′]?)_([{_CAR_INDICE}]+(?:,[{_CAR_INDICE}]+)*)")


def symb_math(s: str, noms=()) -> str:
    """Un symbole du moteur écrit comme dans la note : q_h → q<sub>h</sub>, W_el,y → W<sub>el,y</sub>, χ_LT →
    χ<sub>LT</sub>, λ̄_LT → λ̄<sub>LT</sub>, σ_⊥ → σ<sub>⊥</sub>, M_Rd,θ → M<sub>Rd,θ</sub>, Ø_Y → Ø<sub>Y</sub> : toutes
    les lettres grecques, minuscules et majuscules (et leurs variantes ϕ ϑ ϵ), et le diamètre Ø portent un indice (texte
    échappé).

    ``noms`` : les textes TAPÉS par l'utilisateur que ``s`` peut citer — le nom d'une poutre, d'un sondage, d'un objectif, d'un
    cas. Chacun se lit comme il a été tapé : « POUTRE_B12 » n'est pas « POUTRE » et son indice.
    (27/12/2026, réunion de l'étape 5 — trouvé à l'ŒIL sur les photos de l'état final, aucun contrôle ne le voyait : la ligne d'un
    résultat écrit ses symboles depuis l'étape 5, et le nom tapé d'une poutre, d'un objectif, d'un sondage y prenait un indice ;
    la version en ligne l'écrivait tel quel. tests/test_noms_tapes.py balaie tous les modules.)"""
    s = str(s)
    cites = sorted({str(n) for n in noms if n and "_" in str(n) and str(n) in s}, key=len, reverse=True)
    if not cites:
        return _SYMBOLE.sub(r"\1<sub>\2</sub>", html.escape(s, quote=False))
    out, i = [], 0
    for m in re.finditer("|".join(re.escape(n) for n in cites), s):
        out += [_SYMBOLE.sub(r"\1<sub>\2</sub>", html.escape(s[i:m.start()], quote=False)), html.escape(m.group(0), quote=False)]
        i = m.end()
    return "".join(out) + _SYMBOLE.sub(r"\1<sub>\2</sub>", html.escape(s[i:], quote=False))


# Ce qu'une phrase CITE entre guillemets est ce que l'utilisateur a tapé — sa saisie dans son refus : « Date illisible « P_12 » »,
# « « tw » n'est pas un nombre ». Une citation se lit telle quelle : ni indice posé, ni symbole renommé.
_CITATION = re.compile(r"(«[^«»]*»)")


def refus(s: str) -> str:
    """Le MESSAGE D'UN REFUS tel que le routeur le rend à la page : ses symboles nommés d'une seule façon (``indices`` : « t_w »,
    « h_c »), HORS de ce qu'il cite entre guillemets."""
    return "".join(m if i % 2 else indices(m) for i, m in enumerate(_CITATION.split(s or "")))


def refus_html(s: str) -> str:
    """Le même message, ÉCRIT : chaque symbole avec son indice, une citation telle quelle (échappée). Le bandeau de la page le
    compose de même (js/commun.js, ``phrase`` : la copie nommée, liée caractère par caractère par tests/test_site_js.py)."""
    return "".join(html.escape(m, quote=False) if i % 2 else symb_math(m) for i, m in enumerate(_CITATION.split(str(s))))


def phrase(s: str, autres=(), noms=()) -> str:
    """Une PHRASE du moteur (une hypothèse, un avertissement, un sous-titre) posée dans la page : échappée, chaque symbole avec son
    indice, qu'il y soit écrit « V_ELS » ou « VEd » (``indices`` puis ``symb_math``). Un texte TAPÉ par l'utilisateur ne passe pas
    par ici : il s'échappe (``esc``). ``noms`` : les NOMS que la phrase peut citer (une fiche de bibliothèque : « Plaque de grue
    composite · 1000 × 1000 ») — un nom se lit comme sa fiche le porte, ses nombres ne se groupent pas (``milliers``)."""
    return symb_math(indices(milliers(s, noms), autres))


# ------------------------------------------------------------------ un texte du MOTEUR, à l'écriture de l'écran
# (lot DH, étape 5 : cette règle était celle de api_web/assemblages.py ; tous les écrans la lisent)
# UN JEU FERMÉ (lot DH, étape 5) : avant, tout mot de deux à cinq lettres hors d'une liste de mots français était un symbole —
# « assemblage l_ong (L_j > 15d) », « r_ive », « d_roit », « l'a_xe », « l'âme s_eule, t_rous déduits », « q_ui l_ui » se lisaient
# dans les fenêtres du joint par éclisses et de la platine, et un texte (une alerte, un paramètre retenu) ne pouvait pas passer
# par la règle : il gardait « Mj,Rd », « fjd » bruts à côté de « M<sub>j,Rd</sub> ». Un jeton est un symbole s'il est NOMMÉ ici,
# ou si sa forme le dit (``_est_symbole`` : une virgule d'indice, une capitale ou un chiffre dans l'indice, une base grecque) ; un
# jeton COMMENCE un mot (« vérifi-ées », « arrêt-s » n'en ouvrent pas un : une lettre accentuée est une lettre).
SYMBOLES = frozenset((
    "fu fy fub fyb fuk fyk fck fcd fjd fbd fvw "                                   # résistances
    "tp tf tw tc tb tg te ts hp hc hw hb ht hef bp bc bf bs bw beff lp lc lw lf ln lx ly leff "          # dimensions
    "dc dn dw dm dh db dv ep es ex ey ew ec eb rc rp rb rs zc zp zeff zb yb yc wx wy wc wmax xmax ymax pmax qx qy qz aw "
    "nc np ns nf nr nt nv ntrous kc kb ks kr kw kt kcr kucr krot kser gh gv gp "                            # nombres, facteurs
    "Ac Aeff Af Ah Anet Ant Anv Ap As Av Avn Aw Cf Ecm Ed Rd Fb Fc Ff Fp Ft Fv Fw Fx Fy Fz Inet Ip It Iw Ix Iy Iz "
    "Lb Lc Lcr Leff Lf Lj Lmin Lp Lw Mb Mc Mel Mg Mj Mmax Mpl Mw Mx My Mz Nb Nc Nnet Npl Nt Nu Nw Sj Tmax Vb Vc Veff Vn Vpl Vw Vx Vy "
    "Vz Wel Wn Wnet Wpl FT1 FT2 FT3 NT").split())
_UNITES_MOTS = frozenset(("kN", "kNm", "kNmm", "MPa", "GPa", "kPa", "daN", "MN", "MNm", "Nm", "Nmm", "kWh", "kVA", "kW"))
_GREC = "σητγαμβφχψλτρεξκℓ"
# les efforts et les résistances (« VEd », « MRd », « FEd ») : deux capitales puis une minuscule, la forme d'un sigle (« HEa »)
_EFFORT = re.compile(r"[FNVMTHRQGPmnvqpsE](?:Ed|Rd|Rk|Ek)|F[CT](?=,)")
# (un symbole peut porter son argument, « Mw(x) », « FT,Rd(rangée) » ; « ln( », « max( » sont des fonctions ; « M_0Ed,fi » a déjà son
# indice : « Ed,fi » n'y commence pas un symbole)
_JETON = re.compile(rf"(?<![^\W\dΣΔ])(?<![.,²³⁰])(?<!\.\d)(?<!_\d)(?!ex(?:\.| æquo)|(?:ln|log|exp|sin|cos|tan|min|max|abs|sqrt)\()"
                    rf"([A-Za-z{_GREC}])([A-Za-z0-9]+(?:,[A-Za-z0-9]+)*)(?!\w)")
_SIGLE = re.compile(r"[A-Z]{2,}\d*[A-Za-z]?|[A-Z]\d+[A-Za-z]?[A-Z0-9]*")   # EC3, COMP, HEA, ELU, GL24h, BE500S ; M20, S355J0H, C30, P358, A1


def _est_symbole(base: str, reste: str, autres=()) -> bool:
    """« Fv,Rd », « γM2 », « VEd », « d0 », « bP », « αb » : des symboles ; « HEA », « EC3 », « S355 », « M20 », « kNm », un
    espacement (« Ø12 e15 »), un mot français : non."""
    mot = base + reste
    if mot in SYMBOLES or mot in autres or _EFFORT.match(mot) and re.fullmatch(r"\w+(?:,\w+)*", mot) and len(mot.split(",")[0]) <= 3:
        return True
    if re.fullmatch(r"e\d{2,}|d[A-Z]", mot):              # (« V = dM/dx » : une dérivée)
        return False
    tete = mot.split(",")[0]
    if mot in _UNITES_MOTS or _SIGLE.fullmatch(mot) or (tete != mot and re.fullmatch(r"[A-Z]{2,}", tete) and tete not in SYMBOLES):
        return False
    if "," in reste:
        return True
    if re.search(r"[A-Z0-9]", reste):
        return len(mot) <= 5                    # (« VbRd » ; un nom propre, « AutoCAD », « DAfStb », n'est pas un symbole)
    return base in _GREC and len(reste) <= 5


def indices(s: str, autres=()) -> str:
    """La notation des moteurs de l'acier (« Fv,Rd », « γM2 », « fub », « tp ») écrite pour ``symb_math`` (« F_v,Rd »,
    « γ_M2 », « f_ub », « t_p ») : la première lettre d'un symbole est sa base, le reste son indice (``_est_symbole``). Les
    mots français, les sigles, les nuances et les unités restent tels quels : la règle vaut pour une formule comme pour une
    phrase du moteur. ``autres`` : les symboles propres à un moteur que la forme ne dit pas (« MS », « MP » des platines)."""
    s = re.sub(r"(σ['′])(v0)(?!\w)", r"\1_\2", s or "")                     # « σ'v0 » du sol : σ'_v0
    s = re.sub(r"(?<![\w.,])([A-Z]),(Ed|Rd)(?!\w)", r"\1\2", s)            # « F,Ed » du moteur : F_Ed
    s = re.sub(r"(?<![\w.,])et(?= ?[=+×] ?[\w(])|^et$", "e_t", s)          # la pince « et = min(e1,t ; 5d) » : jamais la conjonction
    s = re.sub(r"(?<!\w)([A-Z])⁰([A-Za-z]+(?:,[A-Za-z0-9]+)*)(?!\w)", r"\1_\2⁰", s)       # « N⁰Rk,c » : N_Rk,c⁰
    # un exposant (« Fz² ») n'empêche pas l'indice : il est mis de côté le temps de la règle (² et ³ sont des \w)
    s = s.replace("²", "\x01").replace("³", "\x02").replace("⁰", "\x03")
    s = _JETON.sub(lambda m: f"{m.group(1)}_{m.group(2)}" if _est_symbole(m.group(1), m.group(2), autres) else m.group(0), s)
    return s.replace("\x01", "²").replace("\x02", "³").replace("\x03", "⁰")


# Les milliers : un moteur écrit ses formules et ses lignes sans séparateur (« J = 22300 mm² », « 11144,5 MPa »), l'écran écrit
# les siens avec l'espace fine (« 22 300 ») : UNE règle les pose où l'écran écrit un texte du moteur. Ne sont pas des
# nombres à grouper : un numéro de norme ou une désignation (« EN 1993-1-8:2005 », « ISO 7089 », « HEA 1000 »), une date ou une
# édition (« 10/11/2026 », « (…, mai 2018) », « Ergon 2018 · M_Rd », « (Clapeyron, 1857) ») — un nombre de 1800 à 2099 ne se
# groupe que si ce qui l'entoure dit que c'en est un : une égalité, une opération, une décimale, une unité —, les dimensions
# collées d'un nom (« Panneau 1250×625×18 », comme « L100×100×10 »).
_GRAND = re.compile(r"(?<![\w.,:§\u202f])(\d{4,})(?!(?![²³⁴])[\w:.]|-\d|\u202f\d)")              # (« 1100³ » : un nombre et sa puissance)
_SIGNE_AVANT = re.compile(r"(?:[=×+−√≤≥<>]\s*|\S·|\S/|\s/\s)$")
_SIGNE_APRES = re.compile(r"^(?:,\d|\s*[=×≤≥<>²³⁴]|\s[+−]\s(?!A(?:C|\d)\b)|·\S|/\S|\s/\s|\s(?:k?N|k?Nm|mm|cm|m|MPa|GPa|kPa|kg|%)(?![A-Za-z]))")
_NOM_AVANT = re.compile(r"[A-Z]{2,}\s?(?:[\d-]+/)*$|(?<![\d,])\d{1,2}/\d{1,2}/$|\d×$")
_MOIS_AVANT = re.compile(r"(?<![\d,/])(?:0?[1-9]|1[0-2])/$")            # (« 11/2026 » ; « 42,5/68438 » est un quotient)


def _se_groupe(s: str, m) -> bool:
    """Le nombre ``m`` de ``s`` (quatre chiffres au moins, sans séparateur) en est-il un — et non une norme, une désignation, une date ?"""
    avant, apres = s[max(0, m.start() - 12):m.start()], s[m.end():m.end() + 8]
    if _NOM_AVANT.search(avant) or re.match(r"×\d|\s(?:AA|[ABMR])(?!\w)", apres):          # (« 1000 AA », « 1100 M » : un HE du menu)
        return False
    n = m.group(1)
    if len(n) != 4 or n[:2] not in ("18", "19", "20"):
        return True
    return not _MOIS_AVANT.search(avant) and bool(_SIGNE_AVANT.search(avant) or _SIGNE_APRES.match(apres))


def milliers(s: str, noms=()) -> str:
    """Les nombres d'au moins quatre chiffres d'un texte du moteur, leurs milliers séparés par l'espace fine insécable
    (« 22300 mm² » → « 22 300 mm² », « 1447,2 N/mm » → « 1 447,2 N/mm »). ``noms`` : les noms que le texte peut CITER — un nom de
    fiche est une clé (la liste, le sélecteur et la note enregistrée l'écrivent « … · 1000 × 1000 ») : la phrase qui le cite l'écrit
    de même (réunion de l'étape 5 : l'avis « À vérifier — Plaque … · 1 000 × 1 000 … » lisait le même nom d'une seconde façon)."""
    s = s or ""
    cites = [(m.start(), m.end()) for n in noms if n for m in re.finditer(re.escape(n), s)]
    return _GRAND.sub(lambda m: _grouper(m.group(1)) if not any(a <= m.start() < b for a, b in cites) and _se_groupe(s, m) else m.group(1), s)


def icon(nom: str) -> str:
    return ICONES[nom]


def _taux_txt(taux) -> Tuple[str, str]:
    """(texte, attribut title) d'un taux déjà arrondi : « 64 % » ; au-delà de 999 %, « > 999 % » et la valeur exacte
    au survol (un nombre de huit chiffres casse la pastille) ; « — » s'il manque."""
    if taux is None:
        return "—", ""
    if taux > PLAFOND_TAUX:
        ent, _, dec = pc(taux).partition(",")
        exact = (ent if not ent.lstrip("-").isdigit() else _grouper(ent)) + ("," + dec if dec else "")
        return f"&gt;{NBSP}{PLAFOND_TAUX}{NBSP}%", f' title="{exact}{NBSP}%"'
    return f"{pc(taux)}{NBSP}%", ""


def chip(taux, niv: str, xl: bool = False) -> str:
    """La pastille d'un taux (déjà arrondi, ``pct``) dans sa couleur. ``xl`` : le VERDICT — un MOT (``verdict_mot``), plus
    jamais un pourcentage en grand (le propriétaire, 25/12/2026 : « des gros pourcentages géants… il faut que tout ait un
    sens ») : un taux d'utilisation n'est pas la réponse, « conforme » l'est ; le taux se lit sur la ligne qui gouverne."""
    if xl:
        return verdict_mot(niv, taux)
    txt, titre = _taux_txt(taux)
    return f'<span class="chip {niv}"{titre}>{txt}</span>'


STATUTS = {"p": ("p", "Conforme"), "f": ("f", "Conforme, attention"), "r": ("r", "Non conforme"), "c": ("c", "À compléter"),
           "x": ("r", "Calcul impossible"),
           "i": ("c", "Consultation"),
           # « n » : le calcul tourne mais ne dit rien (aucune sollicitation) ; « v » : conforme au calcul, une
           # disposition constructive reste à vérifier (espacement sous le minimum) — jamais « Conforme » tout court
           "n": ("c", "Données incomplètes"),
           "v": ("v", "À vérifier")}
# la pastille de l'en-tête du téléphone n'a la place que d'un mot (à 360 px, « Données incomplètes » y prenait 152 px et
# coupait l'état de l'enregistrement) : la forme courte d'un statut trop long pour elle, le statut entier au survol
STATUTS_COURTS = {"n": "Incomplet"}
# du plus grave au moins grave : « i » (une consultation) ne dit rien d'une note qui vérifie autre chose
GRAVITE = ("x", "c", "r", "n", "v", "f", "p", "i")


def pire_niveau(niveaux: Iterable[str]) -> str:
    """Le niveau d'une NOTE de plusieurs éléments : le PIRE des leurs (``GRAVITE``). La seule règle, lue par le résumé (l'accueil, la
    liste des notes, l'en-tête du téléphone) et par la pastille de l'en-tête de tous les modules : un élément impossible, à compléter,
    non conforme, incomplet ou à vérifier ne laisse jamais la note au vert. Décision du 24/12/2026 (second audit, CROI-02) :
    docs/site/MODULES_SITE.md ; tests/test_niveau_note.py la tient pour tous les modules."""
    return min(niveaux, key=GRAVITE.index)


MARQUES_VERDICT = {"p": "check", "f": "check", "r": "x", "v": "triangle-alert", "c": "minus"}


def verdict_mot(niv: str, taux=None) -> str:
    """Le verdict d'un élément, en UN MOT sous sa marque (✓, ✕, !) : « Conforme », « Non conforme », « À vérifier »… — les mots
    de ``STATUTS``, la couleur de leur classe. Le même pour tous les modules (``chip(…, xl=True)``). ``taux`` (déjà arrondi,
    ``pct``) : le taux qui fait ce verdict, AU SURVOL seulement — écrit, il se lit sur la ligne qui gouverne."""
    cls, txt = STATUTS.get(niv, STATUTS["c"])
    survol = ""
    if taux is not None:
        ecrit, exact = _taux_txt(taux)
        survol = exact or f' title="{ecrit}"'            # (au-delà de 999 % : la valeur exacte, comme la pastille d'une ligne)
    return f'<span class="vd {cls}"{survol}><i>{icon(MARQUES_VERDICT.get(cls, "minus"))}</i>{txt}</span>'


def majuscule(texte_: str) -> str:
    """La phrase commence par une majuscule — sauf par un SYMBOLE : « γ_adm = 0,15 » ne devient pas « Γ_adm » (une autre
    grandeur)."""
    return texte_ if "\u0370" <= texte_[:1] <= "\u03ff" else texte_[:1].upper() + texte_[1:]


def avis(objet: str, raison: str = "", bouton: str = "", grave: bool = False, calcul: str = "") -> str:
    """Ce qui reste À VÉRIFIER, sur UNE ligne sous le verdict (charte d'ergonomie E18) : ``objet`` (HTML déjà composé) se
    lit ; ``raison`` (texte) s'ouvre d'un appui sur la ligne — l'aide du site, ``.aide[title]`` : la même bulle sur les trois
    formats, un survol ne se fait pas au doigt ; ``bouton`` (HTML) : ce qui le règle d'un appui. ``grave`` : le motif d'un
    refus ou d'une règle violée, en rouge (E19, E20). ``calcul`` : la clé de la fenêtre de calcul que la ligne ouvre. Le même
    pour tous les modules (``css/etabli.css``, ``.et-avis``)."""
    survol = f' class="aide" title="{esc(raison)}"' if raison else ""
    ouvre = f' data-calcul="{esc(calcul)}" title="Voir le calcul"' if calcul else ""
    return (f'<div class="et-avis{" grave" if grave else ""}"{ouvre}><i>{icon("x" if grave else "triangle-alert")}</i>'
            f'<span{survol}>{objet}</span>{bouton}</div>')


def gouverne(titre: str, corps: str, taux, niv: str, calcul: str = "") -> str:
    """CE QUI GOUVERNE, sous la tête qui dit le mot du verdict (``etabli_compact.tete_resultats(…, verdict)``) : la
    vérification (``titre``, HTML du module), ce qu'elle compare (``corps``, HTML) et son taux (déjà arrondi, ``pct`` ;
    None : pas de taux), PETIT, à droite — la ligne qui gouverne, dite en tête du résultat sous le filet bleu des lignes
    qui gouvernent (``.el.gov``). Un appui ouvre son calcul (``calcul``). Le même pour tous les modules
    (``css/etabli.css``, ``.verdict.gv``)."""
    ouvre = f' data-calcul="{esc(calcul)}" title="Voir le calcul"' if calcul else ""
    droite = ""
    if taux is not None:
        txt, survol = _taux_txt(taux)
        droite = f'<span class="pct {STATUTS.get(niv, STATUTS["c"])[0]}"{survol}>{txt}</span>'
    return f'<div class="verdict gv"{ouvre}><div class="gov"><b>{titre}</b>{corps}</div>{droite}</div>'


def statut(niv: str) -> str:
    """La pastille d'état de la note : conforme, attention (95 à 100 %), non conforme, à compléter."""
    cls, txt = STATUTS[niv]
    return f'<span class="status {cls}"><span class="dot"></span>{txt}</span>'


def infos(*lignes, classe: str = "") -> str:
    """Les lignes d'information À LA FIN du corps du résultat, à la suite des blocs : (libellé, valeur) ou (libellé,
    valeur, infobulle), en HTML — la masse d'une pièce, une flèche donnée pour information. Sans ligne : rien.

    Il n'y a PLUS de cadre au pied du panneau Résultat (le propriétaire, 25/11/2026 : « en bas à droite, c'est écrit
    poutre – poutre, doubles cornières, supérieur à 100 %, 95 à 100 %, inférieur à 95 %, il y a un code couleur. J'aimerais
    qu'on vire ce cadre-là, il ne sert à rien. Et ça peut être pour tous les modules »). Le code couleur, le nom du module,
    sa méthode et sa version n'y sont plus ; ce qui était une DONNÉE et ne se lisait que là se lit ici.
    tests/test_reference_refonte.py refuse le retour du cadre (« pfoot », le code couleur) dans le résultat d'un module."""
    lignes = [x for x in lignes if x]
    if not lignes:
        return ""
    out = ""
    for x in lignes:
        titre = f' title="{esc(x[2])}"' if len(x) > 2 and x[2] else ""
        out += f'<div class="mass"{titre}><span>{x[0]}</span><b>{x[1]}</b></div>'
    return f'<div class="pinfos{" " + classe if classe else ""}">{out}</div>'


# ------------------------------------------------------------------ résultat, calcul, sélecteur
def _largeur(taux) -> float:
    """La longueur de la jauge, bornée à [0, 100] % : un taux négatif (une traction comptée en η_N) laisse la jauge
    VIDE — une largeur CSS négative serait ignorée par le navigateur et la jauge s'afficherait pleine."""
    if taux is None or (isinstance(taux, float) and math.isnan(taux)):
        return 0
    return max(0, min(taux, 100))


def ligne_res(nom: str, piece: str, taux, niv: str, calcul: str = "", pk: str = "", gov: bool = False, leger: str = "",
              sans_taux: str = "à compléter") -> str:
    """Une vérification du résultat, sur DEUX lignes : le nom et la pièce, puis la jauge et le taux. La ligne entière
    ouvre le calcul détaillé ; la pièce, quand elle se choisit (profilé, armatures), ouvre le sélecteur. ``taux`` est
    déjà arrondi (pct) ; None : le texte ``sans_taux`` (« à compléter » ; un module de consultation choisit le sien,
    « consultation », « — »…). ``piece`` est déjà du HTML. La jauge est bornée à [0, 100] % ; un taux de plus de
    999 % s'écrit « > 999 % » (la valeur exacte au survol)."""
    etoile = f'<span class="leger" title="{esc(leger)}">{icon("star")}</span>' if leger else ""
    if pk:
        p = f'<button class="prof" data-pk="{esc(pk)}" title="Choisir">{etoile}<span>{piece}</span>{icon("chevron-down")}</button>'
    else:
        p = f'<span class="prof"><span>{piece}</span></span>'
    ouvre = f' data-calcul="{esc(calcul)}" title="Voir le calcul"' if calcul else ""
    txt, titre = _taux_txt(taux) if taux is not None else (esc(sans_taux), "")
    return (f'<div class="el{" gov" if gov else ""}"{ouvre}><div class="l1"><b>{esc(nom)}</b>{p}</div>'
            f'<div class="l2"><div class="bar"><b class="{niv}" style="width:{_largeur(taux)}%"></b></div>'
            f'<span class="pct {niv}"{titre}>{txt}</span></div></div>')


def ligne_verif(nom: str, comparaison: str, taux, niv: str, calcul: str = "", pk: str = "", piece: str = "", gov: bool = False,
                etat_txt: str = "", leger: str = "", noms=()) -> str:
    """Une vérification en DEUX LIGNES au plus (l'établi compact) : 1) le nom, la pièce (quand elle se choisit : un
    bouton qui ouvre le sélecteur) et le taux ; 2) ce qu'on compare, en clair (« néc. 1 206 ≤ posé 1 257 mm² »), et une
    jauge fine. La ligne entière ouvre la fenêtre de détail ``calcul``.

    ``taux`` (déjà arrondi, ``pct``) est un TAUX D'UTILISATION ; une vérification qui n'en a pas (une disposition
    constructive, une vérification non effectuée) passe ``taux`` None et dit son état en mots (``etat_txt``, dans la
    couleur ``niv``) — jamais un rapport fourni / minimum déguisé en pourcentage. ``comparaison`` et ``piece`` sont du
    HTML du module ; ``nom`` (ses symboles « N_Ed » indexés), ``etat_txt`` et ``leger`` du texte (échappés). ``leger`` : une disposition plus légère
    qui tient (l'étoile du sélecteur), dite par une étoile dans le bouton de la pièce et au survol ; sans lui, la sortie
    est la même, à l'octet près. ``noms`` : les textes TAPÉS que ``nom`` cite ou qu'il est — une poutre, un sondage, un objectif, un
    cas : ils se lisent tels quels (``symb_math``)."""
    ouvre = f' data-calcul="{esc(calcul)}" title="Voir le détail"' if calcul else ""
    etoile = f'<span class="leger" title="{esc(leger)}">{icon("star")}</span>' if leger and pk else ""
    p = (f'<button class="prof" data-pk="{esc(pk)}" title="Choisir une disposition">{etoile}<span>{piece}</span>{icon("chevron-down")}</button>'
         if pk else (f'<span class="prof"><span>{piece}</span></span>' if piece else ""))
    if taux is not None:
        txt, titre = _taux_txt(taux)
        droite = f'<span class="pct {niv}"{titre}>{txt}</span>'
        jauge = f'<div class="bar"><b class="{niv}" style="width:{_largeur(taux)}%"></b></div>'
    else:
        droite = f'<span class="et-mot {niv}">{esc(etat_txt or "—")}</span>'
        jauge = ""
    cls = "el vc" + (" gov" if gov else "") + ("" if calcul else " fixe")
    return (f'<div class="{cls}"{ouvre}><div class="l1"><b>{symb_math(nom, noms)}</b>{p}{droite}</div>'
            f'<div class="l2"><span class="cmp">{comparaison}</span>{jauge}</div></div>')


def verdict_valeur(x: Optional[float], unite: str, titre: str, comparaison: str = "", niv: str = "c", nd: int = 1,
                   symbole: str = "", calcul: str = "", classe: str = "") -> str:
    """Le VERDICT d'une valeur qui n'est PAS un pourcentage (un taux d'armature en kg/m³, une section en mm²…) : le
    même dessin que le verdict d'un taux (``chip(…, xl=True)`` puis la vérification et sa comparaison), la valeur
    (``fr(x, nd)``) en grand et l'unité en petit dans la pastille. ``titre`` est du TEXTE (échappé) ; ``comparaison``,
    ``unite`` et ``symbole`` sont du HTML du module (« ≥ A<sub>s,req</sub> = 1 206 mm² ») ; ``calcul`` : la fenêtre
    de calcul que le verdict ouvre ; ``classe`` : une classe de plus pour la feuille du module.

    La pastille ne se comprime jamais (``flex:none``) : sous une comparaison longue, la charte la réduisait à 114 px
    pour « 1 380,5 kg/m³ » qui en demande 164 (mesuré dans Chromium, colonne du résultat de 316 px)."""
    s = f"<small>{symbole}</small>" if symbole else ""
    u = f"<small>{_insecable(unite)}</small>" if unite else ""
    ouvre = f' data-calcul="{esc(calcul)}" title="Voir le calcul"' if calcul else ""
    cls = f"verdict {esc(classe)}" if classe else "verdict"
    return (f'<div class="{cls}"{ouvre}><span class="chip xl {niv}" style="flex:none">{s}{fr(x, nd)}{u}</span>'
            f'<div class="gov"><b>{esc(titre)}</b>{comparaison}</div></div>')


def ligne_fx(parts: Sequence[str], resultat: str, niveau: str = "", fin: str = "", classe: str = "s") -> str:
    """UNE ligne de calcul, « symbole = formule = valeurs = résultat » : le SEUL compositeur de l'écran — toutes les fenêtres
    de calcul passent par lui (lot DH, étape 5, S1 ; défaut d'origine, au téléphone : « M_Ed = » ⏎ « 40,85 kN·m »).

    Chaque « = » est DANS le même morceau que ce qui le suit (``.eg``) : la ligne se replie ENTRE les morceaux, et une ligne de
    suite commence par « = » — aucune ne finit par lui, quelle que soit la largeur de l'écran (tests/test_ligne_calcul.py). Un
    morceau plus large que la ligne se replie sous sa formule (css/charte.css, ``.fx``), à l'endroit que la règle des notes
    permet (js/lignes.js).

    ``parts`` : le symbole (``classe`` « » : un nom en clair, « tassement max »), puis la formule, les valeurs… ; ``resultat`` :
    ce que vaut le dernier « = », en pastille de couleur si ``niveau`` ; ``fin`` : ce qui suit le résultat sans s'en séparer (la
    cellule du classeur). Tout est du HTML : l'appelant a échappé ses textes."""
    nom = f'<span class="{classe}">{parts[0]}</span>' if classe else f"<span>{parts[0]}</span>"
    res = f'<span class="{"chip " + niveau if niveau else "r"}">{resultat}</span>{fin}'
    morceaux = [f"<span>{p}</span>" for p in parts[1:]] + [res]
    return f'<div class="fx">{nom}' + "".join(f' <span class="eg"><span class="eq">=</span> {m}</span>' for m in morceaux) + "</div>"


_ARGUMENT = re.compile(r"(?<!\w)(max|min)\(|\(|\)|,\s+")


def arguments(s: str) -> str:
    """Dans un min() ou un max(), les arguments séparés par « ; » : la virgule décimale ne s'y confond plus — « max(1 017 − 24,5 ×
    0,45 − 1 004, 515,29 − … » se lisait « 1 004,515 ». La règle des notes A3 (``acier/note_a3/developpement._sep``), que quatre
    écrans ne suivaient pas (lot DH, étape 5 ; tests/test_ecritures_ecran.py les lie). Une virgule hors d'un min ou d'un max reste."""
    s, pile = s or "", []

    def un(m):
        t = m.group(0)
        if t[0] == ",":
            return " ; " if pile and pile[-1] else t
        if t == ")":
            del pile[-1:]
        else:
            pile.append(m.group(1))
        return t
    return _ARGUMENT.sub(un, s)


def terme_fx(s: str) -> str:
    """Un morceau d'une ligne de calcul (la formule, ses valeurs, son résultat) : ses symboles avec leur indice, ses milliers
    séparés comme ceux du résultat — « 0,04 × 1000 × 200 = 8 000 mm² » se lisait de deux façons sur la même ligne —, les
    arguments d'un min ou d'un max séparés par « ; » (lot DH, étape 5)."""
    return symb_math(milliers(arguments(s)))


def lignes_fx(lignes: List[Dict]) -> str:
    """Les lignes « symbole = formule = valeurs = résultat » d'un groupe (les taux en pastille de couleur)."""
    return "".join(ligne_fx([symb_math(li["parts"][0])] + [terme_fx(p) for p in li["parts"][1:]], terme_fx(li["res"]), li.get("niveau") or "")
                   for li in lignes)


def txt_arrondi(pas_cm) -> str:
    """Le pas d'arrondi de l'axe de calcul en mots (beton/position.py) : « 0,5 cm », « aucun »."""
    return dict(ARRONDIS_TXT).get(pas_cm, f"{nb(pas_cm)} cm")


# (lot DH, K1.1 et K1.6) la largeur qu'un texte de l'ÉCRAN prend au plus, pour replier une ligne d'un dessin et pour la règle de
# place libre (``rdm/placement.py``) : la police de l'écran (system-ui) n'a pas de métrique ici — une estimation PRUDENTE,
# caractère par caractère, en cadratins (droit, gras), mesurée le 18/12/2026 au-dessus d'Inter (la police système du
# navigateur du harnais) et d'Arial (Liberation Sans) sur chaque texte des dessins de la barre et du profilé ; DejaVu Sans,
# plus large, y tient à 2 % près. Un indice (« σ_adm,d ») est compté à la taille du texte. La note passe la métrique de SA
# police (Carlito, ``note_profil_vues``).
LARGEUR_ECRAN = {"nul": (0.0, 0.0), "etroit": (0.38, 0.41), "minuscule": (0.65, 0.69), "chiffre": (0.65, 0.68),
                 "signe": (0.67, 0.68), "capitale": (0.78, 0.80), "large": (1.0, 1.04)}
_NULS_ECRAN = frozenset("_\u200b\u200c\u200d\u2060")
_ETROITS_ECRAN = frozenset("fijlrtı .,:;'’·|()[]!\u00a0\u202f")
_LARGES_ECRAN = frozenset("mwMWœŒ%ψφ")


def _sorte_ecran(ch: str) -> str:
    if ch in _NULS_ECRAN:
        return "nul"
    if ch in _ETROITS_ECRAN:
        return "etroit"
    if ch in _LARGES_ECRAN:
        return "large"
    if ch.isdigit():
        return "chiffre"
    if ch.islower():
        return "minuscule"
    return "capitale" if ch.isupper() else "signe"


def largeur_ecran(texte: str, fs: float, gras: bool = False) -> float:
    """La largeur prudente d'un texte de l'écran, gras ou non, à la taille ``fs``."""
    g = 1 if gras else 0
    return fs * sum(LARGEUR_ECRAN[_sorte_ecran(ch)][g] for ch in str(texte))


def replier(texte: str, largeur: float, fs: float, gras: bool = False, aux_points: bool = False) -> List[str]:
    """Les lignes d'un texte replié aux espaces, chacune au plus ``largeur`` (estimée par ``largeur_ecran``) ; un mot plus
    large que la ligne reste seul sur la sienne. ``aux_points`` : un texte trop large se coupe d'abord APRÈS ses « · » (le
    point finit sa ligne), et aux espaces seulement dans un morceau qui ne tient pas — « … à la portée · » / « flexion et
    effort tranchant », plutôt qu'un mot seul sur la dernière ligne."""
    def remplir(pieces: Sequence[str]) -> List[str]:
        lignes: List[str] = []
        for p in pieces:
            essai = f"{lignes[-1]} {p}" if lignes else p
            if lignes and largeur_ecran(essai, fs, gras) <= largeur:
                lignes[-1] = essai
            else:
                lignes.append(p)
        return lignes
    t = str(texte)
    if aux_points and " · " in t and largeur_ecran(t, fs, gras) > largeur:
        m = t.split(" · ")
        return [li for bloc in remplir([x + " ·" for x in m[:-1]] + m[-1:]) for li in remplir(bloc.split(" "))]
    return remplir(t.split(" "))


def rappel_jeu(jeu_cm: float, pas_cm: float, sujet: str = "Barres dessinées") -> str:
    """La ligne DISCRÈTE sous un dessin d'armatures (décision du propriétaire du 13/11/2026) : les barres sont dessinées à
    leur position réelle ; le jeu de pose et l'arrondi n'entrent que dans le calcul (beton/position.py). « » sans l'un
    ni l'autre. Les longueurs en mm, comme les cotes des dessins. ``sujet`` : le nom ET son participe accordé
    (« Barres dessinées », « Lits dessinés »)."""
    jeu, pas = float(jeu_cm or 0.0), float(pas_cm or 0.0)
    # (lot DH, étape 4, K1.6 — décision du bureau du 19/12/2026) l'insécable entre un nombre et son unité, et devant « · » :
    #  replié à la largeur du dessin (``replier``), le rappel ne sépare jamais « 5 » de « mm », et le point médian finit sa
    #  ligne au lieu d'en ouvrir une
    morceaux = [x for x in ((f"un jeu de pose de {nb(jeu * 10.0, 1)}{NBSP}mm" if jeu else ""),
                            (f"l'arrondi au {nb(pas * 10.0, 1)}{NBSP}mm" if pas else "")) if x]
    return f"{sujet} à leur position réelle{NBSP}· le calcul ajoute {' et '.join(morceaux)}" if morceaux else ""


def fx_axe(f: Dict) -> Dict:
    """La ligne du détail de l'AXE de calcul d'une couche (dalle, prédalle) ou d'un lit (poutre) — la règle de position du
    13/11/2026 (beton/position.py), la même ligne pour les trois modules : « e₁ = c + Ø/2 + jeu = 3 + 0,6 + 1 = 4,6 →
    5,0 cm » (la position réelle terme à terme, le jeu de pose, puis l'arrondi quand il change le nombre). ``f`` : une
    formule « e » du moteur, ``{"couche": rang, "detail": P.detail(...)}``."""
    det = f["detail"]
    jeu = det["jeu"] > 0

    def cm(x: float) -> str:
        return nb(round(x, 2), 2)

    def cm1(x: float) -> str:
        return fr(x, 1) if abs(round(x, 1) - x) < 1e-9 else fr(x, 2)
    parts = [f"e_{f['couche'] + 1}", " + ".join(t["symbole"] for t in det["termes"]) + (" + jeu" if jeu else ""),
             " + ".join(cm(t["valeur"]) for t in det["termes"]) + (f" + {cm(det['jeu'])}" if jeu else "")]
    res = (f"{cm1(det['brut'])} → " if abs(det["axe"] - det["brut"]) > 1e-9 else "") + f"{cm1(det['axe'])} cm"
    return {"parts": parts, "res": res, "niveau": ""}


COLONNES = ("Vérification", "Formule", "Valeur", "Limite", "Taux")


def _case_taux(li: Dict) -> str:
    """La dernière case d'une ligne du tableau : la pastille du taux ; une ligne qui n'a pas de taux mais un ÉTAT (une
    disposition constructive : « OK », « À vérifier ») le dit en mots, dans sa couleur (``etat_txt``)."""
    if li.get("etat_txt"):
        return f'<span class="chip {li["niveau"]}">{esc(li["etat_txt"])}</span>'
    return chip(li.get("taux"), li["niveau"])


# au plus, dans une colonne de valeurs, une valeur avec son symbole et son unité (« σéq = 177,8 N/mm² ») : elle reste d'un tenant
CASE_COURTE = 20
# un NOMBRE (« 1,35 », « Ø16 » ; pas « 25/11 », une date) et le mot qui le suit, son unité ou la chose comptée (ndc_pdf/coupures.py, 4)
_NOMBRE_FIN, _SUITE_NOMBRE = re.compile(r"(?:^|Ø|[^\w/.,])\d[\d.,\u202f]*$"), re.compile(r"[^\W_]|[%‰°µ]")
_RELATIONS_CASE = tuple("=≤≥<>≈±") + ("&lt;", "&gt;")


def case_valeur(h) -> Tuple[str, str]:
    """(la classe, le HTML) d'une case de VALEURS d'un tableau de calcul. Un nombre ne se sépare ni du mot qui le suit ni du signe
    qui l'annonce ; s'il faut se replier, c'est DEVANT ce signe (« σéq ⏎ = 177,8 N/mm² », jamais « σéq = ⏎ 177,8 ») ; une case longue —
    un texte, une suite de grandeurs : « A0 · plan 1/25 · détails 1/10 » — porte « tx » et se replie dans sa colonne (charte.css,
    ``.vtab td.tx``)."""
    morceaux = re.split(r"(<[^>]*>)", str(h or ""))              # (les rangs pairs : le texte ; impairs : les balises)
    lu = "".join(morceaux[::2])
    lie = list(lu)
    for i, ch in enumerate(lu):
        if ch == " " and i and (lu[:i].endswith(_RELATIONS_CASE) or (_SUITE_NOMBRE.match(lu, i + 1) and _NOMBRE_FIN.search(lu[:i]))):
            lie[i] = NBSP
        elif ch == NBSP and i and lu.startswith(_RELATIONS_CASE, i + 1):
            lie[i] = " "
    k = 0
    for r in range(0, len(morceaux), 2):
        n = len(morceaux[r])
        morceaux[r], k = "".join(lie[k:k + n]), k + n
    return ("tx" if len(html.unescape(lu).strip()) > CASE_COURTE else ""), "".join(morceaux)


def _case_td(classe: str, h) -> str:
    longue, lie = case_valeur(h)
    return f'<td class="{classe}{" " + longue if longue else ""}">{lie}</td>'


def colonne_texte(titre: str) -> str:
    """Les attributs d'une case de la 2e colonne d'un tableau de calcul. ``fo`` : une FORMULE, que le détail du calcul redonne ligne
    par ligne — le téléphone ne la montre pas deux fois. ``fo inf`` : une INFORMATION que rien d'autre ne redonne (« Cellule »,
    « Position », « D'où elle vient ») — elle se lit aux trois formats ; au téléphone, sous sa ligne, avec son titre (charte.css)."""
    return 'class="fo"' if titre in ("Formule", "Calcul", "") else f'class="fo inf" data-titre="{esc(re.sub(r"<[^>]+>", "", titre))}"'


def fenetre_calcul(ident: str, titre: str, sous_titre: str, hyps: Sequence[str], lignes: List[Dict], detail: str, pied: str = "",
                   colonnes: Sequence[str] = COLONNES) -> str:
    """La grande fenêtre de calcul, LA MÊME pour tous les modules : les hypothèses, un tableau (vérification, formule,
    valeur, limite, taux), puis le détail des formules sur deux colonnes. ``colonnes`` : les cinq titres du tableau,
    pour un module qui ne vérifie pas (un quantitatif : « Armature, Formule, Masse, Apport au taux, Part ») ; du HTML
    du module. Une ligne sans taux (``taux`` None) porte « — »."""
    if len(colonnes) != 5:
        raise ValueError(f"fenetre_calcul : cinq titres de colonnes attendus, pas {len(colonnes)}")
    c, fo = list(colonnes), colonne_texte(colonnes[1])
    hyp = "".join(f"<span>{h}</span>" for h in hyps)
    rows = "".join(
        f'<tr class="{"gov" if li.get("gov") else ""}"><td class="nm">{li["nom"]}{("<span>" + li["sous"] + "</span>") if li.get("sous") else ""}</td>'
        f'<td {fo}>{li["formule"]}</td>{_case_td("n v", li["valeur"])}{_case_td("n", li["limite"])}'
        f'<td class="n">{_case_taux(li)}</td></tr>' for li in lignes)
    table = (f'<table class="vtab"><thead><tr><th>{c[0]}</th><th {fo}>{c[1]}</th><th class="n">{c[2]}</th><th class="n">{c[3]}</th>'
             f'<th class="n">{c[4]}</th></tr></thead><tbody>{rows}</tbody></table>')
    return (f'<div class="flyout calcul" id="ck-{esc(ident)}"><div class="fl-h"><div><b>{titre}</b><span>{sous_titre}</span></div>'
            f'<button class="pcoll" data-fermer="1" title="Fermer">{icon("x")}</button></div><div class="ck-hyp">{hyp}</div>'
            f'<div class="ck-body">{table}<div class="ck-sub">Le détail du calcul</div><div class="ck-cols">{detail}</div>{pied}</div></div>')


def selecteur(ident: str, titre: str, sous_titre: str, filtres: str, rows: List[Dict], debut: int, unite: str,
              etoile: str = "le plus léger qui tient", pastille: str = "taux", vide: Optional[str] = None) -> str:
    """Le sélecteur, LE MÊME pour les profilés et les armatures : trié par ordre de grandeur, le retenu (✓) et l'optimal
    (★, le plus léger qui tient) marqués ; un clic choisit (le calcul est relancé) ; sous la liste, les propriétés de la
    ligne survolée. ``rows`` : nom, col (la colonne d'ordre de grandeur), taux (arrondi ; None : pas de pastille),
    niveau, cur, opt, prop — et, facultatifs (sans eux, la sortie est la même à l'octet près) : ``etat`` (texte), ce
    qu'une ligne SANS taux dit à sa place, dans une pastille de sa couleur — courte, la pastille fait 52 px (« exclue »
    pour une cornière que la charge ne peut pas atteindre) ; ``inactif`` (vrai), une ligne que le moteur ne peut pas retenir — elle porte
    ``aria-disabled`` (grisée par la feuille de l'établi, le parcours ne la choisit pas ; un clic la demande quand même,
    et le refus du moteur se lit) ; ``libelle`` (texte, lot DH, étape 4), ce que la ligne ÉCRIT quand ce n'est pas sa clé
    — la désignation d'un profilé écrite à la française (``acier.profiles.designation.ecrite`` : « CHS 60,3×2,5 ») ;
    ``data-choix`` garde la CLÉ (``nom`` : « CHS 60.3x2.5 », ce que lisent l'état, le parcours et le harnais). Le pied dit « ✓ retenu · ★ <etoile> · <unite> · <pastille> » : ``etoile=""`` retire
    la légende ★ et ``pastille=""`` le « · taux » (un module de consultation, sans optimal ni vérification). ``vide``
    (HTML) : ce qu'une liste SANS ligne dit à la place de « Aucune section dans cette sélection » — « » pour ne rien
    dire là (les propositions d'un assemblage disent pourquoi, et quoi changer, dans ``filtres``)."""
    def pastille_(r):
        if r.get("taux") is not None:
            return chip(r["taux"], r["niveau"])
        return f'<span class="chip {r["niveau"]}">{esc(r["etat"])}</span>' if r.get("etat") else ""
    # l'attribut d'une ligne inactive est préparé HORS de la f-string : un antislash dans son expression est une
    # erreur de syntaxe avant Python 3.12, et le harnais (contrôle des briques) charge ce module avec le python3 du
    # système (3.11) — trouvé par le harnais complet du 10/11/2026
    def inactif_(r):
        return ' aria-disabled="true"' if r.get("inactif") else ""
    lignes = "".join(
        f'<button class="pk-row{" cur" if r["cur"] else ""}{" opt" if r["opt"] else ""}"{inactif_(r)} '
        f'data-choix="{esc(r["nom"])}" data-prop="{esc(r.get("prop", ""))}">'
        f'<span class="mk">{icon("check") if r["cur"] else (icon("star") if r["opt"] else "")}</span>'
        f'<span class="nm">{esc(r.get("libelle") or r["nom"])}</span><span class="kg">{r["col"]}</span>'
        f'{pastille_(r)}</button>' for r in rows)
    prop0 = next((r.get("prop", "") for r in rows if r["cur"]), "")
    if rows:
        vide = ""
    elif vide is None:
        vide = '<div class="pk-vide">Aucune section dans cette sélection.</div>'
    leg_etoile = f'<span>{icon("star")}{etoile}</span>' if etoile else ""
    leg_unite = f"{unite} · {pastille}" if pastille else unite
    return (f'<div class="flyout picker" id="pk-{esc(ident)}" data-pk="{esc(ident)}" data-debut="{debut}"><div class="fl-h"><div><b>{titre}</b><span>{sous_titre}</span></div>'
            f'<button class="pcoll" data-fermer="1" title="Fermer">{icon("x")}</button></div><div class="filters">{filtres}</div>'
            f'<div class="pk-list">{lignes}{vide}</div><div class="pk-prop">{prop0}</div>'
            f'<div class="fl-foot"><span>{icon("check")}retenu</span>{leg_etoile}<span>{leg_unite}</span></div></div>')


# ------------------------------------------------------------------ saisie
def _attr_chemin(chemin: Sequence) -> str:
    return esc("/".join(str(c) for c in chemin))


def ligne(label: str, champ: str, sym: str = "", aide: str = "", full: bool = False) -> str:
    """Une ligne de saisie : le symbole, le libellé (l'aide au survol de l'icône), le champ."""
    s = f'<span class="sym">{sym}</span>' if sym else ""
    a = f'<span class="aide" title="{esc(aide)}">{icon("info")}</span>' if aide else ""
    return f'<div class="row{" full" if full else ""}"><label>{s}<span>{label}</span>{a}</label>{champ}</div>'


def ligne2(*paires: Tuple[str, str, str]) -> str:
    """DEUX champs (ou plus) sur une seule ligne : les données condensées (demande de l'ingénieur, 11/2026 — « béton et
    acier sur la même ligne, la largeur et la hauteur sur la même ligne »). Chaque paire (libellé HTML court, champ, aide
    en texte : au survol de son icône ⓘ, jamais en paragraphe)."""
    out = ""
    for label, champ, aide in paires:
        a = f'<span class="aide" title="{esc(aide)}">{icon("info")}</span>' if aide else ""
        out += f'<label><span>{label}</span>{a}</label>{champ}'
    return f'<div class="row2 n{len(paires)}">{out}</div>'


def _place(texte_: str) -> str:
    """La place que demande le texte d'un champ pour se lire entier, en largeurs de chiffre (``--n``, que lisent css/site.css et
    css/etabli.css : deux champs sur une ligne se partagent la place, jamais au-dessous de leur texte) ; « » jusqu'à deux chiffres."""
    n = math.ceil(sum(1.0 if ch.isalnum() or ch in "=×+−±" else 0.5 for ch in texte_))
    return f' style="--n:{n}"' if n > 2 else ""


def valeur_champ(valeur, dec: int = 3, entier: bool = False, nd: int = 0) -> str:
    """La valeur écrite DANS un champ de nombre — ceux des modules (``num``) et ceux des bibliothèques (étape 5 du lot DH : les leurs
    avaient deux écrivains, sans milliers, l'un à deux décimales : 6,005 gardé se montrait « 6,01 ») : la valeur gardée, ``nd`` décimales
    au moins, jusqu'à ``DECIMALES_CHAMP`` ; les milliers à l'espace fine ; le « - » du clavier ; « » sans valeur."""
    if valeur is None or not _fini(float(valeur)):
        return ""
    v = _fixe(float(valeur), 0) if entier else _saisie_seule(valeur, nd, max(dec, DECIMALES_CHAMP))
    if v and not entier and abs(float(valeur)) >= 1000:
        ent, _, dec_ = v.partition(",")
        v = f"{int(ent):,}".replace(",", FINE) + ("," + dec_ if dec_ else "")
    return v


# La marque d'un champ numérique « vide = automatique » (envoyé en texte : js/commun.js le vide au clic et lui rend son texte indicatif).
# ``num`` est SEUL à la poser ; qui veut la reconnaître dans un champ rendu lit ce nom (tests/test_note_garde_corps.py : écrite une fois).
VIDE_AUTO = ' data-vide="auto"'


def num(chemin: Sequence, valeur, unite: str = "", dec: int = 3, entier: bool = False, desactive: bool = False, mini=None, maxi=None,
        auto: str = "", nd: int = 0) -> str:
    """Un champ numérique lié à un CHEMIN de l'état (« geometrie/H ») : l'écran renvoie le texte tapé, le moteur le lit.

    Le champ MONTRE LA VALEUR GARDÉE (la règle de saisie, lot DH, K5.1) : jamais moins de décimales qu'elle, jusqu'à
    ``DECIMALES_CHAMP`` (six) — ``dec`` n'en retire plus (« 200,5 » tapé dans un champ à ``dec=0`` se montrait « 201 » :
    la valeur gardée, 200,5, n'était écrite nulle part) ; au-delà de six, ``dec`` en ajoute. Une valeur CALCULÉE posée
    dans un champ est arrondie dès sa source (le module la garde arrondie : le champ la montre telle quelle).

    ``nd`` : les décimales de CE champ, montrées même rondes (« q_h 0,50 kN/m », « L 4,00 m », « γ_M0 1,0 ») — celles que les textes
    du même écran écrivent (``saisie(x, nd)``) : une grandeur, une écriture par écran (lot DH, étape 5, reliquat 61 c ;
    tests/test_ecritures_ecran.py). Zéro par défaut : telle que tapée.

    ``auto`` (« vide = automatique ») : le texte indicatif du champ vide (« auto · 3,5 ») ; le champ accepte alors
    d'être VIDÉ. Il part comme un texte (l'écran refuse un nombre vide) et le module le lit par ``lire_auto`` : None
    pour un champ vidé (il prend l'automatique), le nombre sinon, un message pour tout autre texte. ``valeur`` None :
    le champ s'affiche vide, le texte indicatif en clair."""
    v = valeur_champ(valeur, dec, entier, nd)
    lim = (f' data-min="{mini}"' if mini is not None else "") + (f' data-max="{maxi}"' if maxi is not None else "")
    u = f'<span class="u">{unite}</span>' if unite else ""
    lk = icon("lock") if desactive else ""
    sorte = "texte" if auto else ("entier" if entier else "nombre")
    vide = f'{VIDE_AUTO} placeholder="{esc(auto)}"' if auto else ""
    return (f'<div class="field{" locked" if desactive else ""}"{_place(v or auto)}>{lk}<input data-chemin="{_attr_chemin(chemin)}" data-sorte="{sorte}"'
            f' inputmode="decimal" value="{esc(v)}"{lim}{vide}{" disabled" if desactive else ""}>{u}</div>')


def texte(chemin: Sequence, valeur: str, indice: str = "", desactive: bool = False, suite: str = "") -> str:
    """Un texte d'une ligne (un nom, une liste courte) ; ``desactive`` : verrouillé, comme ``num`` ; ``suite`` (texte) : ce que
    l'écran en DÉDUIT, écrit en gris au bout du champ, à la place d'une unité (« trou de 14 mm » après « cheville M12 ») — sans
    elle, la sortie est la même à l'octet près."""
    lk = icon("lock") if desactive else ""
    u = f'<span class="u">{esc(suite)}</span>' if suite else ""
    return (f'<div class="field text{" locked" if desactive else ""}">{lk}<input data-chemin="{_attr_chemin(chemin)}" data-sorte="texte"'
            f' value="{esc(valeur or "")}" placeholder="{esc(indice)}"{" disabled" if desactive else ""}>{u}</div>')


def texte_long(chemin: Sequence, valeur: str, indice: str = "", desactive: bool = False) -> str:
    """Un texte LIBRE qui peut être long (la source d'une valeur, une remarque) : le champ prend la hauteur de son texte (css/site.css,
    ``.field.long``) — sur une ligne, « Ergon · guide technique 2018, p. 30 (…) » s'y coupait à la moitié. Entrée le valide, comme un
    champ d'une ligne (js/etabli.js)."""
    lk = icon("lock") if desactive else ""
    return (f'<div class="field text long{" locked" if desactive else ""}">{lk}<textarea data-chemin="{_attr_chemin(chemin)}" data-sorte="texte"'
            f' rows="{max(1, math.ceil(len(valeur or "") / 28))}" placeholder="{esc(indice)}" spellcheck="false"{" disabled" if desactive else ""}>{esc(valeur or "")}</textarea></div>')


def zone_texte(chemin: Sequence, valeur: str, lignes: int = 5, indice: str = "", desactive: bool = False, coller: bool = False) -> str:
    """Un texte sur plusieurs lignes (un tableau collé depuis Excel, une liste de couches…) : il part au moteur en
    quittant la zone, comme un champ ; ``desactive`` : verrouillé ; ``coller`` : un TABLEAU qu'on y colle part aussitôt
    (l'écran quitte la zone pour nous — data-coller, js/etabli.js) : sur un téléphone, rien ne dit qu'il faut la quitter
    pour qu'il soit lu, et le clavier cache ce qui s'affiche dessous."""
    # (l'attribut est préparé HORS de la f-string : un antislash dans l'expression d'une f-string est une erreur de
    #  syntaxe avant Python 3.12, et le harnais charge ce fichier avec le python3 du système — tests/test_site_web.py § 10)
    colle = ' data-coller="1"' if coller else ""
    return (f'<div class="field area{" locked" if desactive else ""}"><textarea data-chemin="{_attr_chemin(chemin)}" data-sorte="texte" rows="{int(lignes)}"'
            f' placeholder="{esc(indice)}" spellcheck="false"{colle}{" disabled" if desactive else ""}>'
            f'{esc(valeur or "")}</textarea></div>')


def fichier(chemin: Sequence, libelle: str, accept: str = ".csv,.txt") -> str:
    """Un bouton qui lit un fichier du PC : le moteur reçoit {"nom": …, "texte": …} au chemin donné (2 Mo au plus)."""
    return (f'<label class="btn sm fichier">{icon("upload")}{esc(libelle)}<input type="file" data-chemin="{_attr_chemin(chemin)}"'
            f' accept="{esc(accept)}" hidden></label>')


CHOIX_COURT = 12     # le libellé d'un choix qui tient toujours sur la ligne d'un menu, à tous les formats


def menu(chemin: Sequence, opts: str, lu: str, desactive: bool = False) -> str:
    """Le cadre d'un menu déroulant, LE MÊME pour tous (les modules à groupes d'options aussi) : ``opts``, le HTML de ses options ;
    ``lu``, le libellé du choix. Un libellé LONG (« 8 pieux — 2 poutres support sur 4 semelles de 2 pieux ») se lit entier, sur
    plusieurs lignes, dans le champ : un <select> ne replie pas son texte, ``data-lu`` l'écrit par-dessus lui (css/site.css,
    ``.field.select[data-lu]`` ; js/commun.js le suit quand le choix change)."""
    long_ = f' data-lu="{esc(lu)}"' if len(lu) > CHOIX_COURT else ""
    return (f'<div class="field select"{long_}><select data-chemin="{_attr_chemin(chemin)}" data-sorte="choix"{" disabled" if desactive else ""}>{opts}</select>'
            f'{icon("chevron-down")}</div>')


def choix(chemin: Sequence, valeur, options: Iterable[Tuple], desactive: bool = False) -> str:
    """Un menu déroulant ; ``options`` : (valeur, libellé)."""
    options = list(options)
    opts = "".join(f'<option value="{esc(k)}"{" selected" if k == valeur else ""}>{esc(t)}</option>' for k, t in options)
    return menu(chemin, opts, next((str(t) for k, t in options if k == valeur), str(options[0][1]) if options else ""), desactive)


def choix_groupes(chemin: Sequence, valeur, groupes: Iterable[Tuple], desactive: bool = False) -> str:
    """Un menu déroulant en GROUPES ; ``groupes`` : (titre, [valeurs]) — un titre ``None`` : des options hors groupe ;
    chaque option a sa valeur pour libellé (le même attribut ``data-chemin`` que ``choix``)."""
    def _opt(k):
        return f'<option value="{esc(k)}"{" selected" if k == valeur else ""}>{esc(k)}</option>'
    opts = "".join("".join(_opt(k) for k in noms) if t is None else
                   f'<optgroup label="{esc(t)}">{"".join(_opt(k) for k in noms)}</optgroup>' for t, noms in groupes if noms)
    return menu(chemin, opts, str(valeur), desactive)


def segments(chemin: Sequence, valeur, options: Iterable[Tuple], desactive: bool = False) -> str:
    """Un choix court en segments (deux à quatre options) ; ``desactive`` : verrouillé (aucun segment ne répond).
    Une option est (valeur, libellé) ou (valeur, libellé, explication au survol) — le troisième terme, facultatif
    (« Mixte » des dalles, 13/11/2026), ajoute un ``title`` ; sans lui, la sortie est la même, à l'octet près."""
    off = " disabled" if desactive else ""

    def survol(o):
        return f' title="{esc(o[2])}"' if len(o) > 2 and o[2] else ""
    bt = "".join(f'<button type="button" class="{"on" if o[0] == valeur else ""}" data-chemin="{_attr_chemin(chemin)}" data-sorte="choix" data-valeur="{esc(o[0])}"{survol(o)}{off}>{symb_math(o[1])}</button>'
                 for o in options)
    return f'<div class="seg full{" locked" if desactive else ""}">{bt}</div>'


def case(chemin: Sequence, valeur: bool, texte_: str, desactive: bool = False) -> str:
    """Une case à cocher ; ``desactive`` : verrouillée."""
    return (f'<label class="case"><input type="checkbox" data-chemin="{_attr_chemin(chemin)}" data-sorte="case"{" checked" if valeur else ""}'
            f'{" disabled" if desactive else ""}><span>{texte_}</span></label>')


def section(n: int, titre: str, resume: str, corps: str, ouvert: bool = True, cle: str = "", *, secondaire: bool = False) -> str:
    """Une section repliable du cadre Données (le numéro, le titre, un résumé quand elle est repliée). ``secondaire`` : une
    étape d'OPTIONS (méthode, réglages) que l'établi compact range sous « Options », repliée — le moteur le dit, l'écran
    le lit (data-secondaire). Sans lui, la sortie est la même, à l'octet près."""
    sec2 = ' data-secondaire="1"' if secondaire else ""
    return (f'<div class="sec{" open" if ouvert else ""}" data-sec="{esc(cle or n)}"{sec2}><div class="sechd" data-replier="1"><span class="n">{n}</span>'
            f'<span class="tt">{titre}</span><span class="sum">{resume}</span>{icon("chevron-down")}</div>'
            f'<div class="rows">{corps}</div></div>')


def lire_bool(valeur):
    """Une case à cocher ou un bouton bascule tel que l'écran l'envoie (vrai/faux, « true »/« false », « 1 »/« 0 ») ;
    None sinon (la saisie est refusée par le module, avec un message)."""
    return {True: True, False: False, "true": True, "false": False, "1": True, "0": False}.get(
        valeur.strip().lower() if isinstance(valeur, str) else valeur)


def compte(n: int, mot: str, des: str = "", aucun: str = "aucun") -> str:
    """« aucun objet », « 1 objet », « 3 objets » (30/12/2026) : un nombre et ce qu'il compte, accordé — jamais « objet(s) ».
    ``des`` : le pluriel, quand un « s » au bout ne suffit pas."""
    return f"{n} {mot if n == 1 else des or mot + 's'}" if n else f"{aucun} {mot}"


def aide(texte_: str) -> str:
    return f'<div class="hint">{texte_}</div>'


def hypotheses(lignes: Sequence[str], titre: str = "Hypothèses et limites") -> str:
    """Les hypothèses du calcul et ce que le module ne couvre pas, REPLIÉES sous UNE ligne au pied du résultat (charte E27
    — le propriétaire, 25/12/2026 : « qu'il n'y ait pas trop de texte, d'explications ») : un <details> natif, fermé par
    défaut. Sa ligne se lit comme une rubrique des données : le titre à gauche, sur la colonne ; à droite, combien de
    lignes il tient, puis le chevron. Un appui l'ouvre, et js/etabli.js garde son état d'un calcul à l'autre
    (``data-volet``). ``lignes`` : le HTML de chaque ligne, une phrase chacune. Sans ligne : rien.

    Ce qui parle de CE calcul (un avertissement que ses données déclenchent) et la mise en garde qui change l'usage du
    résultat (une estimation à confirmer) ne se replient pas : c'est un message (``message``) ou une aide laissée visible
    (E21). Se replie ce qui vaut pour tous les calculs du module : sa méthode, ses limites permanentes."""
    lignes = [x for x in lignes if x]
    if not lignes:
        return ""
    return (f'<details class="et-volet hyps" data-volet="hypotheses"><summary><span class="t">{titre}</span>'
            f'<span class="r">{len(lignes)}</span>{icon("chevron-right")}</summary><div class="et-volet-c">{"".join(aide(x) for x in lignes)}</div></details>')


def message(texte_: str, grave: bool = False) -> str:
    return f'<div class="msg{" grave" if grave else ""}">{texte_}</div>'


def points(tete: str, textes: Sequence[str], ecrire=esc) -> str:
    """« ``tete`` : » puis ses points, mêmes mots. UN point le suit sur sa ligne ; PLUSIEURS font une LISTE, un par ligne : un
    avertissement à cinq points (« À regarder : … ; … ; … » d'une fondation de grue) se lisait au téléphone en douze lignes d'un
    seul tenant (lot DH, étape 5, 23/12/2026). Ce que des points voisins répètent devant leur « : » (« contrôle de géométrie non
    respecté ») se dit une fois, en tête des leurs. ``tete`` est du HTML ; ``ecrire`` écrit un point (``symb_math`` : un texte du
    moteur)."""
    rangs = []                                             # [ce qui se répète (ou « »), [les points]]
    for t in textes:
        dit, sep, suite = str(t).partition(" : ")
        if sep and rangs and rangs[-1][0] == dit:
            rangs[-1][1].append(suite)
        else:
            rangs.append([dit if sep else "", [suite if sep else dit]])
    lignes = [ecrire(f"{dit} : {l[0]}" if dit else l[0]) if len(l) == 1
              else f'{ecrire(dit)} :<ul class="pts">' + "".join(f"<li>{ecrire(x)}</li>" for x in l) + "</ul>" for dit, l in rangs]
    if len(textes) < 2:
        return f"{tete} : {''.join(lignes)}"
    return f'{tete} :<ul class="pts">' + "".join(f"<li>{x}</li>" for x in lignes) + "</ul>"


# ------------------------------------------------------------------ télécharger un fichier propre au module
TYPES_FICHIER = ("application/json", "text/csv", "text/plain")
# les fichiers BINAIRES, rendus en base 64 (clé « base64 » à la place de « texte ») : la note de calcul PDF, l'archive .zip
# d'un export en plusieurs fichiers, et le classeur .xlsx (le « Générateur SAF » : LE fichier SAF, lot 5)
TYPES_BINAIRES = ("application/pdf", "application/zip", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
BINAIRE_MAX = 15 * 1024 * 1024        # octets, décodés (15 Mo)
NOM_FICHIER_MAX = 120                  # caractères
TEXTE_FICHIER_MAX = 5 * 1024 * 1024    # octets, en UTF-8 (5 Mo)
_INTERDITS_NOM = re.compile(r'[\\/:*?"<>|]+')
# les caractères INVISIBLES d'un nom : contrôle, mise en forme (l'inversion du sens d'écriture, U+202E, fait lire un
# « .json » comme un « .exe »), séparateurs de ligne et de paragraphe
_INVISIBLES = ("Cc", "Cf", "Zl", "Zp")


def _visible(s: str) -> str:
    """``s`` sans ses caractères invisibles (chacun devient « - »)."""
    return "".join("-" if unicodedata.category(ch) in _INVISIBLES else ch for ch in s)


def bouton_telecharger(quoi: str, libelle: str, icone: str = "download") -> str:
    """Un bouton qui fait télécharger un fichier PROPRE AU MODULE (le JSON de l'écran Streamlit, un tableau CSV…) :
    l'écran envoie {"action": "telecharger", "quoi": <quoi>} et le routeur appelle ``telecharger(etat, quoi)`` du
    module, qui rend {"nom", "type", "texte"}. ``quoi`` et ``libelle`` sont échappés."""
    return f'<button type="button" class="btn sm" data-telecharger="{esc(quoi)}">{icon(icone)}{esc(libelle)}</button>'


def telecharger_note(note: str):
    """Le ``telecharger`` d'un module dont le seul fichier est sa note PDF : ``api_web/<note>.fichier(etat, infos)``, chargé à la demande."""
    def telecharger(etat: Dict, quoi: str, infos: Optional[Dict] = None) -> Optional[Dict]:
        return importlib.import_module(f"{__package__}.{note}").fichier(etat, infos) if quoi == "note_pdf" else None
    return telecharger


def nom_fichier(base, extension: str) -> str:
    """Un nom de fichier SÛR tiré d'un nom saisi (« Poutre P1/2 : RDC » → « Poutre P1-2 - RDC.json ») : sans
    / \\ : * ? " < > | ni caractère de contrôle ou invisible (inversion du sens d'écriture…), sans « .. », 120
    caractères au plus extension comprise ; « note » si rien ne reste. Le nom rendu passe toujours le contrôle du
    routeur (``refus_fichier``)."""
    ext = ("." + str(extension).lstrip(".")) if extension else ""
    s = _INTERDITS_NOM.sub("-", _visible(str(base or "")))
    s = re.sub(r"\.{2,}", ".", " ".join(s.split())).strip(" .-") or "note"
    s = s[:max(1, NOM_FICHIER_MAX - len(ext))].rstrip(" .") or "note"
    return s + ext


def refus_fichier(f) -> Optional[str]:
    """Pourquoi un fichier rendu par ``telecharger`` d'un module est refusé (texte simple), ou None s'il est bon : un
    dictionnaire {"nom", "type", "texte"} ; un nom non vide, de 120 caractères au plus, sans « / », « \\ », « .. » ni
    caractère de contrôle ou invisible ; un type parmi TYPES_FICHIER ; un texte de 5 Mo au plus (UTF-8). Un fichier
    BINAIRE (TYPES_BINAIRES : la note PDF) porte « base64 » à la place de « texte » : du base 64 valide, 15 Mo au plus."""
    if not isinstance(f, dict):
        return "aucun fichier n'a été préparé"
    nom, typ, texte_ = f.get("nom"), f.get("type"), f.get("texte")
    if not isinstance(nom, str) or not nom.strip(" ."):
        return "le nom du fichier est vide"
    if len(nom) > NOM_FICHIER_MAX:
        return f"le nom du fichier dépasse {NOM_FICHIER_MAX} caractères"
    if "/" in nom or "\\" in nom or ".." in nom:
        return "le nom du fichier ne peut contenir ni « / », ni « \\ », ni « .. »"
    if _visible(nom) != nom:
        return "le nom du fichier contient un caractère de contrôle ou invisible"
    if typ in TYPES_BINAIRES:
        b64 = f.get("base64")
        if not isinstance(b64, str) or not b64:
            return "le contenu du fichier n'est pas un binaire en base 64"
        try:
            n = len(base64.b64decode(b64, validate=True))
        except (ValueError, TypeError):
            return "le contenu du fichier n'est pas un binaire en base 64 valide"
        if n > BINAIRE_MAX:
            return f"le fichier dépasse 15 Mo ({fr(n / 1024 / 1024, 1)} Mo)"
        return None
    if typ not in TYPES_FICHIER:
        return f"type de fichier non permis : « {str(typ)[:40]} » (permis : {', '.join(TYPES_FICHIER + TYPES_BINAIRES)})"
    if not isinstance(texte_, str):
        return "le contenu du fichier n'est pas un texte"
    try:
        taille = len(texte_.encode("utf-8"))
    except UnicodeEncodeError:
        return "le contenu du fichier n'est pas un texte valide"
    if taille > TEXTE_FICHIER_MAX:
        return f"le fichier dépasse 5 Mo ({fr(taille / 1024 / 1024, 1)} Mo)"
    return None


# ------------------------------------------------------------------ importer la météo du lieu (Open-Meteo), à la demande
def bouton_meteo(chemin: Sequence, libelle: str, plan, petit: bool = False) -> str:
    """Un bouton qui IMPORTE la météo d'un lieu (Open-Meteo), à la demande de l'utilisateur — une importation de
    DONNÉES, jamais du code ; le calcul reste hors ligne.

    ``plan`` : le PLAN calculé par le moteur (``beton.maturite.meteo.plan``) — le lieu à géocoder (ou sa position), les
    plages de dates de l'archive et des prévisions, les variables. Il part sur le bouton (``data-meteo``, JSON échappé) ;
    au clic, l'écran (``js/meteo.js``) construit lui-même les adresses — vers les trois d'Open-Meteo, et elles seules —,
    fait les appels, puis envoie au module ``{"action": "modifier", "chemin": <chemin>, "valeur": {"lieu", "plan",
    "geocodage", "reponses"}}`` : les réponses BRUTES, que le module lit (``meteo.py``) et GARDE dans la note. Pendant
    la récupération, le bouton dit « Récupération de la météo… » ; un refus (pas de réseau, lieu introuvable, service en
    panne) arrive en message, jamais une exception.

    ``plan`` = ``{"erreur": "<message>"}`` : la récupération est impossible (pas de lieu, dates hors de portée…) — le
    bouton est grisé et le message écrit dessous. ``libelle`` et le message sont des TEXTES (échappés) ; ``petit`` : un
    bouton secondaire (le détail horaire)."""
    erreur = plan.get("erreur") if isinstance(plan, dict) else "le plan de la récupération manque"
    donnees = json.dumps(plan if isinstance(plan, dict) else {"erreur": erreur}, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    b = (f'<button type="button" class="btn meteo{" sm" if petit else ""}" data-meteo="{esc(donnees)}" data-meteo-chemin="{_attr_chemin(chemin)}"'
         f'{" disabled" if erreur else ""}>{icon("cloud-sun")}<span>{esc(libelle)}</span></button>')
    return f'<div class="meteo-bt">{b}</div>' + (message(esc(erreur), True) if erreur else "")

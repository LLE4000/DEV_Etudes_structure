# -*- coding: utf-8 -*-
"""Ce que l'écran des assemblages ÉCRIT d'une valeur du moteur, pour les suites qui comparent les deux.

(lot DH, étape 5 — décision du bureau du 23/12/2026) L'écran écrit une valeur du moteur dans SON écriture : les milliers séparés,
« kN·m », un E_d saisi comme dans son champ (« 125 », pas « 125,0 »). Les suites comparaient le texte brut du moteur
(« 1316,0 kN ») ; elles comparent la VALEUR, et lisent l'écriture de l'écran."""
import html
import re

_NOMBRE = re.compile(r"[−-]?\d[\d\u202f\u00a0]*(?:[,.]\d+)?")


def nombre(texte):
    """Le premier nombre d'un texte (« 1 316,0 », « −12,5 kN ») et ses décimales écrites ; None sans nombre."""
    m = _NOMBRE.search(texte or "")
    if m is None:
        return None
    ecrit = re.sub(r"[\u202f\u00a0]", "", m.group(0)).replace("−", "-").replace(",", ".")
    return float(ecrit), len(ecrit.partition(".")[2])


def meme_valeur(ecran, moteur):
    """Les deux écritures portent-elles la même valeur (à l'arrondi de la plus courte) ? Sans nombre : le même texte."""
    a, b = nombre(ecran), nombre(moteur)
    if a is None or b is None:
        return ecran == moteur
    return abs(a[0] - b[0]) <= 0.5 * 10 ** -min(a[1], b[1]) + 1e-9


def ed_rd(A, c):
    """(« E_d unité », « R_d unité », l'écriture vaut-elle le moteur ?) d'une vérification, tels que sa fenêtre les écrit
    (``assemblages.ed_rd``) ; les valeurs du moteur sont celles de ``ed_saisi.ed_rd``."""
    ed, rd, un = A.ed_rd(c)
    from acier.assemblages import ed_saisi as ES          # (à l'appel : ce fichier se charge avant que la racine soit au chemin)
    ed0, rd0, _un0 = ES.ed_rd(c)
    suite = f" {un}" if un else ""
    # (réunion de l'étape 5) la case du tableau lie le nombre à son unité (``commun.case_valeur`` : un nombre tient à son unité)
    case = lambda t: A.C.case_valeur(t)[1]  # noqa: E731
    return case(ed + suite), case(rd + suite), meme_valeur(ed, ed0) and meme_valeur(rd, rd0)


_UNITES_SITE = ((re.compile(r"(?<![A-Za-z])kNm(?![A-Za-z])"), "kN·m"), (re.compile(r"(?<![A-Za-z])MPa(?![A-Za-z])"), "N/mm²"),
                (re.compile(r"(?<=[A-Za-zσταβηγλ])_(?=[A-Za-z])"), ""), (re.compile(r"[\u202f\u00a0]"), " "))


def meme(ecran, moteur) -> bool:
    """Deux textes (ou deux tableaux de textes) disent-ils la même chose, chacun dans son écriture ? Les mêmes mots, les mêmes valeurs
    (``meme_valeur``) — les milliers séparés, « kN·m », « N/mm² », l'indice d'un symbole et les zéros de fin d'une saisie sont ceux
    du site ; l'écran Streamlit écrit « Mx = 50,0 kNm »."""
    if isinstance(ecran, (list, tuple)) and isinstance(moteur, (list, tuple)):
        return len(ecran) == len(moteur) and all(meme(a, b) for a, b in zip(ecran, moteur))
    if not (isinstance(ecran, str) and isinstance(moteur, str)):
        return ecran == moteur
    a, b = _NOMBRE.split(html.unescape(ecran)), _NOMBRE.split(html.unescape(moteur))
    for motif, par in _UNITES_SITE:
        a, b = [motif.sub(par, x) for x in a], [motif.sub(par, x) for x in b]
    return a == b and all(meme_valeur(x, y) for x, y in zip(_NOMBRE.findall(ecran), _NOMBRE.findall(moteur)))


def sans_notation(texte):
    """Un message du moteur sans la notation que l'écran pose — l'indice d'un symbole (« f_y/γ_M0 », « fy/γM0 ») et l'espace des
    milliers — : la même phrase, des deux côtés."""
    return re.sub(r"(?<=[A-Za-zσταβηγλ])_(?=[A-Za-z])|[\u202f\u00a0 ]", "", html.unescape(texte))


def nu(texte):
    """Un nom lu dans la page, sans son échappement (« Plat d&#x27;âme », « Plat d'âme » : le même)."""
    return html.unescape(texte)

# -*- coding: utf-8 -*-
"""Un RECOUVREMENT SIMPLE à UNE SEULE rangée de boulons (EN 1993-1-8 §3.6.1(10), éq. (3.2)) : Fb,Rd de chaque boulon ne
dépasse pas 1,5·fu·d·t/γM2, et des rondelles se posent sous la tête et sous l'écrou — une seule source pour les moteurs,
l'écran et la note (24/12/2026 ; docs/assemblages/ECARTS_ET_CORRECTIONS.md §10).

- OÙ : les plats d'âme à une rangée (n1 = 1 : le plat et l'âme portée) et le groupe P des doubles cornières à une rangée
  (l'aile A et l'élément porteur). L'effort VERTICAL n'y croise qu'une rangée : c'est Fb,ver,Rd qui est plafonnée. À
  l'horizontale (NEd), la même rangée de deux boulons en compte deux : Fb,hor,Rd ne change pas.
- ET les semelles du joint par éclisses (un couvre-joint d'un seul côté, une rangée par côté du joint), dans le sens de la
  poutre : ``eclisses/pieces.py`` lit ici ``K`` et ``MOT``.
- PAS la platine d'about : l'âme soudée la tient, et la procédure du SCI P358 que le bureau suit traite n1 = 1 sans ce
  plafond. PAS le groupe S des cornières : deux plans de cisaillement, l'âme y est tenue des deux côtés.
- Un plat à deux rangées ou plus suit le Tableau 3.4 seul ; le prédimensionnement ne propose jamais une rangée.
- Une seule FILE sous NEd (plats d'âme, ELU) : dans le sens de NEd, le recouvrement n'a qu'une rangée. Le guide que le
  bureau suit (SCI P358) vérifie ce cas sans plafond, et le calcul fait de même ; quand le plafond ferait dépasser 100 %,
  le statut le dit avec ce taux (``raison_file``).
- Les doubles cornières poutre–poutre rejouées sur le corrigé de référence gardent sa règle, sans plafond.

La pièce ``K`` d'un calcul ``R`` est plafonnée quand ``R`` porte ``Fb1_K`` (la valeur du plafond, kN).

La VISSERIE du cartouche suit la règle (relecture du 24/12/2026 : la note exigeait deux rondelles et son cartouche en
commandait une) : dès qu'une pièce est plafonnée, la visserie par défaut s'écrit « 2 rondelles + 1 écrou » ; une visserie
SAISIE est gardée telle quelle, et un avis le dit si elle compte moins de deux rondelles.

Pur : bibliothèque standard seulement."""
import re

from acier.formats import F, pct
from acier.js import dv, hyp, mn
from acier.resultats import Alerte

K = 1.5
MOT = "une rangée, un plan (§3.6.1(10)) : rondelles sous la tête et sous l'écrou"
# la règle dans l'onglet Méthode des quatre attaches qui l'ont (« {UNE_RANGEE} » dans leurs ``methode.py``)
METHODE = """à UNE seule rangée (recouvrement simple), `Fb,ver,Rd ≤ 1,5·fu·d·t/γM2` et des
  rondelles sous la tête et sous l'écrou (§3.6.1(10))"""
# … et celle des deux plats d'âme (« {UNE_FILE} »)
METHODE_FILE = """une seule FILE sous `NEd` (ELU) : `Fb,hor,Rd` sans ce plafond, comme le
  SCI P358 ; statut « À VÉRIFIER » quand le plafond ferait dépasser 100 %"""


def plafond(fu, d, t, gM2):
    """1,5·fu·d·t/γM2, en kN."""
    return dv(K * fu * d * t, gM2) / 1000


def poser(R, piece, fu, d, t, gM2):
    """Plafonne ``R.Fbv_<piece>`` et garde le plafond (``R.Fb1_<piece>``)."""
    R["Fb1_" + piece] = plafond(fu, d, t, gM2)
    R["Fbv_" + piece] = mn(R["Fbv_" + piece], R["Fb1_" + piece])


def raison_file(R, NEd):
    """Plats d'âme : la raison « à vérifier » d'une seule file sous ``NEd`` (l'effort de l'ELU, dans les deux sens ; 0 en
    chaînage), ou faux. Le taux est celui de la pression diamétrale du boulon le plus chargé, sur le plat (L) et sur l'âme
    portée (S), avec le plafond posé sur Fb,hor,Rd aussi : la raison n'est là que s'il dépasse 100 %. Elle tient au détail
    (files, boulon, épaisseur) : le prédimensionnement ne propose pas une solution qui la porte."""
    if R.n_2 != 1 or not NEd:
        return False
    eta = max(hyp(dv(R.Fz_b, R["Fbv_" + p]), dv(R.Fx_b, mn(R["Fbh_" + p], plafond(fu, R.d_b, t, R.u.g_M2))))
              for p, fu, t in (("L", R.fu_L, R.t_p), ("S", R.fu_S, R.tw_S)))
    if not eta > 1 + 1e-9:
        return False
    return "une seule file sous NEd : " + pct(max(eta, 1.001), 1) + " avec le plafond du §3.6.1(10)"      # (jamais « 100,0 % »)


def plafonnee(R, piece):
    """La pièce est-elle plafonnée dans ce calcul ?"""
    return ("Fb1_" + piece) in R


# ---- la visserie du cartouche -----------------------------------------------------------------------------------------
VISSERIE_DEFAUT = "1 rondelle + 1 écrou"        # par boulon : la visserie proposée par les quatre attaches qui ont la règle
VISSERIE = "2 rondelles + 1 écrou"              # … et ce qu'elle devient dès qu'une pièce est plafonnée
TITRES = {"une_rondelle": "Une rangée, un plan (§3.6.1(10)) : 2 rondelles par boulon"}
_NOMBRES = {"un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4}
_RONDELLES = re.compile(r"(?:\b(\d+|une?|deux|trois|quatre)\s*[x×]?\s*)?\brond(elles|elle|\.)", re.IGNORECASE)


def active(R):
    """Une pièce au moins est-elle plafonnée dans ce calcul ?"""
    return any(str(k).startswith("Fb1_") for k in R)


def rondelles(texte):
    """Le nombre de rondelles par boulon que dit une visserie saisie (« 1 rondelle sous la tête + 1 rondelle + 1 écrou » :
    2) ; « rondelles » sans nombre : 2 ; aucune n'est nommée : 0."""
    n = 0
    for q, fin in _RONDELLES.findall(str(texte or "")):
        n += int(q) if q.isdigit() else _NOMBRES.get(q.lower(), 2 if fin.lower() == "elles" else 1)
    return n


def visserie(R, saisie):
    """La visserie par boulon que le cartouche écrit : la ``saisie`` ; vide ou par défaut, celle que la règle demande."""
    s = str(saisie or "").strip()
    if s not in ("", VISSERIE_DEFAUT):
        return s
    return VISSERIE if active(R) else VISSERIE_DEFAUT


def avis_visserie(R, saisie):
    """Ajoute à ``R`` l'avis d'une visserie saisie qui compte moins de deux rondelles quand une pièce est plafonnée —
    l'écran et la note l'appellent (la visserie est une annotation : le moteur ne la connaît pas), l'avis reste unique."""
    n = rondelles(visserie(R, saisie))
    if active(R) and n < 2 and not any(a.id == "une_rondelle" for a in R.alerts):
        R.alerts.append(Alerte(
            id="une_rondelle", block=False, fields=[], dims=[], elems=["boltsP" if plafonnee(R, "A") else "bolts"], covers=[],
            msg="Recouvrement simple à une seule rangée de boulons : des rondelles sous la tête ET sous l'écrou (EN 1993-1-8 "
                "§3.6.1(10)).",
            why="La visserie saisie " + ("en compte " + str(n) if n else "n'en nomme aucune") + "."))


# ---- ce que l'écran et la note en écrivent ----------------------------------------------------------------------------
def formule(R, piece, t):
    """La suite de la formule de Fb,Rd (``t`` : le symbole de l'épaisseur), ou rien."""
    return (" ; Fb,ver,Rd ≤ 1,5·fu·d·" + t + "/γM2 ; " + MOT) if plafonnee(R, piece) else ""


def valeur(R, piece):
    """La valeur du plafond parmi les valeurs d'une vérification, ou rien."""
    return (" ; 1,5·fu·d·t/γM2 = " + F(R["Fb1_" + piece], 1) + " kN") if plafonnee(R, piece) else ""


def gabarit(R, piece, k1, ab, kt=""):
    """Le gabarit d'une substitution de Fb,ver,Rd : ``k1*ab*fu*d*t/γM2`` (× ``kt``), plafonné si la pièce l'est."""
    if plafonnee(R, piece):
        return "min(" + k1 + "*" + ab + kt + ", 1.5)*fu*d*t/gM2/1000"
    return k1 + "*" + ab + "*fu*d*t/gM2/1000" + kt


def ou(R, piece):
    """Ce que la ligne « où / quoi » de la note ajoute, ou rien."""
    return (" · " + MOT) if plafonnee(R, piece) else ""

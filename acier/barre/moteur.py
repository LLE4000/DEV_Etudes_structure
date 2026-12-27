# -*- coding: utf-8 -*-
"""LA BARRE VÉRIFIÉE par ses deux méthodes — l'historique du bureau (NBN B 51-001, charges de service) et
l'Eurocode 3 (ELU) —, depuis ses données d'écran (acier/barre/entree.py). docs/acier/BARRES_ACIER.md § 9.

DEUX MODES :

« efforts » (le mode des classeurs) — les efforts sont donnés : ceux de service vont à la méthode historique, ceux de
calcul à l'Eurocode. Une vérification par méthode.

« chargee » — la barre a ses appuis, ses cas de charge, ses maintiens ; le module fait la statique (statique.py) et les
combinaisons (combinaisons.py), puis cherche, vérification par vérification, l'occurrence la plus DÉFAVORABLE :

    Eurocode 3 : pour chaque combinaison (6.10) —
        la SECTION dans chaque section à vérifier (appuis, ruptures de chargement, extremum du moment de chaque
        travée), avec les efforts qui s'y trouvent ENSEMBLE, des deux côtés d'un saut ;
        la BARRE par tronçon de déversement : flambement sous N, déversement sous le diagramme réel du tronçon
        (M_cr numérique, charges à leur niveau), flexion composée avec le plus grand moment du tronçon.
    Méthode historique : pour chaque combinaison de service (G + ΣQ) — dans chaque section à vérifier, aux deux
        bouts de chaque tronçon et aux maintiens d'une seule semelle, chaque section avec SON moment et la longueur de
        déversement L_d de SA semelle comprimée (``_Lc_historique``, ci-dessous ; à une frontière de tronçons : le côté
        gauche avec le tronçon de gauche, le côté droit avec celui de droite).

LE MAINTIEN D'UNE SEULE SEMELLE dans la méthode ELS (lot DH, K7.3 ; décision du bureau du 16/12/2026 — « Chaque zone de
même signe est vérifiée avec son propre moment et la longueur entre les maintiens de SA semelle comprimée. Le taux ne saute
plus et suit la mécanique. » —, lue SECTION PAR SECTION) : dans un tronçon (entre deux sections tenues : appuis, fourches,
encastrements, maintiens complets), chaque section est vérifiée avec son moment et le L_d de sa semelle comprimée — celle
que le SIGNE de M comprime de ce côté de la section (M ≥ 0 : la haute ; l'effort normal ne change pas la règle ; un M de
l'ordre du bruit, |M| ≤ NEGLIGEABLE × le plus grand |M| de la combinaison, est nul : la haute, sans effet sur le taux).
Les points tenus d'une semelle sont les deux bouts du tronçon et les maintiens de CETTE semelle ; un point d'inflexion
(M = 0) n'en est pas un. L_d d'une section = la longueur de l'intervalle entre les deux points tenus consécutifs de sa
semelle qui l'ENCADRENT, jamais coupé à une racine de M ; à un point tenu, ses deux côtés — le gauche avec l'intervalle de
gauche, le droit avec celui de droite. Les sections vérifiées gagnent les abscisses des maintiens d'une seule semelle, des
deux côtés : le plus grand |M| d'un intervalle tombe souvent sur l'un d'eux (sans elles, la règle serait NON
CONSERVATIVE : IPE 300 de 6 m, G = Q = 5 kN/m, maintiens hauts à 2,5 et 3,5 m, 62,98 % au lieu de 78,79 %). Une section
où M est nul reste vérifiée (H-EQ, H-SIGMA, l'effort normal : à un appui simple, M = 0 et V est maximal). Le bout LIBRE
d'une console ou d'un débord garde sa longueur imposée (``_libres``). Chaque vérification rendue garde son tronçon et son
INTERVALLE (les deux points tenus qui l'encadrent, la semelle comprimée, L_d) : la note et l'écran écrivent le L_d de
l'occurrence qui gouverne. Avant : le signe du moment lu en 23 points du tronçon décidait de TOUS ses maintiens d'une seule
semelle, et le plus long intervalle servait à toutes ses sections — une zone négative plus courte que L/24 n'était pas
vue, une plus longue faisait tomber les maintiens du tronçon entier, et le taux sautait (docs/acier/BARRES_ACIER.md § 9).

L'enveloppe garde, pour chaque vérification, où elle a été trouvée (la combinaison, l'abscisse ou le tronçon) et les
formules de CETTE occurrence : la note imprime ce qui a décidé.

Ce que la barre chargée ne fait pas (v1) : la flexion d'axe faible et les charges horizontales (le mode « efforts »
les prend) ; la flèche n'est donnée qu'à titre d'information.

La FLÈCHE DE SERVICE (décisions du propriétaire des 14/12 et 15/12/2026) : chaque zone de la barre est rapportée à SA
longueur — une travée à sa portée, une console et un débord à 2 × leur longueur (rdm.poutres.FACTEUR_BOUT_LIBRE, la
source unique de la convention, importée : lot DH, K6.0) — et la flèche rendue est celle du plus petit L/f, toutes zones
et toutes combinaisons de service confondues (``_zones``, ``_fleche_retenue``).

LES EXTRÊMES EXACTS (lot DH, K7.1 ; décision du bureau du 16/12/2026) : les sections à vérifier, la flèche de chaque zone, le
δ de C_mi,0, le plus grand moment d'un tronçon et les enveloppes du dessin se lisent aux points du chercheur d'extrêmes de
rdm/poutres.py (``Recherche``, par ``statique.Combinaison.recherche``) — racines de V, sommets de V, racines de M et de la
rotation —, jamais sur une grille seule.
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple


from acier import materiaux as MA
from rdm.poutres import FACTEUR_BOUT_LIBRE          # (K6.0) une console, un débord : L = 2 × leur longueur — sa source unique

from . import ame as AME
from . import combinaisons as CO
from . import comparaison as CP
from . import dispositions as DI
from . import ec3 as EC
from . import ec3_deversement as DV
from . import ec3_section as ES
from . import entree as EN
from . import historique as HI
from . import mcr as MC
from . import parametres as PA
from . import prs as PR
from . import resultat as RE
from . import section as SE
from . import statique as ST
from .enveloppe import IDS_BARRE, ORDRE, Enveloppe          # noqa: F401 — ORDRE, relu par les tests

POINTS_DIAGRAMME = 40            # points par travée des enveloppes rendues pour le dessin (le tracé ; leurs extrêmes : le chercheur)
EPS = 1e-9
SAUT = 1e-9                      # l'écart relatif entre les lectures de gauche et de droite qui fait un saut de diagramme
# la FLÈCHE DE SERVICE, zone par zone (décisions du propriétaire : le 14/12/2026, « chaque zone est rapportée à sa
# longueur : la travée à sa portée, la console et le débord à 2 × leur longueur » — FACTEUR_BOUT_LIBRE, importé de
# rdm/poutres.py ; le 15/12/2026, « le plus petit L/… »)
EGALITE_FLECHE = 1e-9            # deux L/f égaux à 10⁻⁹ près (relatif) : la lecture la plus à gauche, puis la première combinaison


def _refusee(methode: str, norme: str, message: str, statut: str = RE.NON_COUVERT) -> Dict:
    """Le résultat d'une méthode qui REFUSE la barre (une épaisseur au-delà de 80 mm (domaine du module), une section sans courbe…) :
    « non couvert », avec le motif — l'autre méthode reste rendue. ``statut`` « bloqué » : une valeur à fournir (le ψ₀
    d'une exécution ou de machines, combinaisons.statut_refus) — le verdict l'attend, la raison en une ligne."""
    J = RE.Journal(methode, norme)
    J.verif("E-SECTION" if methode == "ec3" else "H-SIGMA", "Vérification impossible", norme, "", None, None, "", [], statut=statut,
            messages=[J.alerte("a_fournir" if statut == RE.BLOQUE else "refus", "attention", message)])
    r = J.rendre()
    r.update({"combinaison": None, "combinaisons": [], "a_confirmer": [], "refus": message})     # (la comparaison le lit : comparaison.py)
    return r


def _fy_historique(nuance: str, s: Dict) -> Dict:
    """La limite élastique de la méthode ELS : la NOMINALE de la nuance (235, 275, 355 N/mm²), quelle que soit
    l'épaisseur, comme les classeurs du bureau (brief v12 § 6.1, § 13.2 point 5, § 18.3) — l'Eurocode 3 garde la table
    selon l'épaisseur. Au-delà de 80 mm, la méthode se calcule (« hors domaine », brief § 19.1 point 5). Le DOMAINE de
    la doc (AE235 à AE355) se lit sur la nuance : elle est passée avec f_y. {"fy", "nuance", "fy_source", "fy_ref"}."""
    return {"fy": MA.nominale(nuance), "nuance": nuance, "fy_source": HI.SOURCE_NOMINALE, "fy_ref": HI.FY_NOMINALE}


def _deversement_historique(b: Dict, Ld: Optional[float], bout_libre: bool = False, niveau: Optional[str] = None) -> Dict:
    """Le déversement de la méthode ELS : actif ou non, L_d (mm ; None : la longueur de l'axe faible), C_d, la variante
    (classeurs par défaut), le facteur 5,1 de la doc (profil fermé), une classe imposée (None : le tableau 12), le niveau
    des charges (le message de C_d > 1 sous une charge sur la semelle haute : ``niveau`` « haut » dès qu'UNE charge y est
    posée — lot C ; à défaut celui de la barre), et une console à bout libre (hors du domaine de la formule des
    classeurs : historique.verifier le dit)."""
    h = b["historique"]
    return {"actif": h["deversement"], "Lc": Ld, "Cd": h["Cd"], "variante": h["variante"], "facteur_doc": h["facteur_doc"],
            "classe": h["classe_d"], "niveau": niveau or b["niveau"], "bout_libre": bout_libre}


def _C_historique(mode: str, forme: str, psi: float) -> Dict:
    """Le coefficient C d'un axe : 1 (« unite », les classeurs) ou, selon la doc p. 20 et 21 (« norme ») : 0,85 sous des
    charges appliquées sur la barre, √(0,3·(1 + ψ²) + 0,4·ψ) sous des moments d'extrémité seuls."""
    if mode == "unite":
        return {"mode": "unite"}
    if forme in (DV.REPARTI, DV.PONCTUEL, DV.GENERAL):
        return {"mode": "charges"}
    return {"mode": "moments", "psi": 1.0 if forme == DV.CONSTANT else psi}


# une CONSOLE (encastrée – libre) : u = 2,1, la valeur RECOMMANDÉE du tableau d'aide (doc p. 16, brief § 13.3 ; 2 en
# théorie) — sur tout axe où son bout est libre, la longueur de flambement PROPOSÉE (champ L vide) est 2,1 × sa longueur ;
# u reste le multiplicateur saisi (1 par défaut : les notes enregistrées portent u = 1)
U_CONSOLE = 2.1
CONSOLE_LZ = "Console à bout libre : L_cr,z = 2,1·L, maintiens intermédiaires non comptés — À VÉRIFIER."


def _bout_libre(b: Dict, trs: Optional[List[Dict]]) -> bool:
    """Une console dont le bout n'est tenu par aucun maintien complet : son dernier tronçon finit LIBRE (statique.troncons)."""
    return b["modele"] == "console" and bool(trs) and trs[-1]["appuis"][1] == MC.LIBRE


def _longueurs(b: Dict, trs: Optional[List[Dict]]) -> Dict:
    """Les longueurs de flambement (mm) et leur ORIGINE (« portee », « troncon », « console », « saisie ») : celles
    données, sinon la plus grande travée (axe fort) et le plus long tronçon entre sections tenues (axe faible). Une
    CONSOLE flambe sur U_CONSOLE = 2,1 fois sa longueur (brief § 13.3, « encastrée – libre », valeur recommandée) autour
    de l'axe fort, et autour de l'axe faible tant que son bout est libre : il se déplace latéralement comme dans le plan.
    Un maintien complet au bout en fait une section tenue : la plus grande distance entre sections tenues (côté sûr). Des
    maintiens intermédiaires seuls ne raccourcissent rien : la longueur exacte est plus courte (3,77 m pour une console
    de 3 m tenue à mi-longueur, au lieu de 6,30) mais la partie libre ne se prend pas isolément sans justification —
    2,1·L, hypothèse prudente, À VÉRIFIER (CONSOLE_LZ : dite une fois, et seulement sous compression ; l'ingénieur peut
    saisir la longueur). Un DÉBORD (porte-à-faux d'une barre sur appuis, lot C) sur un axe où son bout est libre (y
    toujours ; z sauf maintien complet au bout) : la longueur d'Euler de la barre ENTIÈRE sur ses points tenus (``_L_debord``,
    origine « debord ») quand elle donne plus que les travées — l'appui n'est pas un encastrement : la travée voisine tourne
    avec le débord (4 m + 2,5 m : 7,89 m, et non 2,1 × 2,5 = 5,25 m ; contre-vérification du lot C)."""
    out = {}
    for a in ("y", "z"):
        L, origine = b["flambement"][a]["L"], "saisie"
        if L is None:
            if a == "y":
                L, origine = max(b["travees"]), "portee"
                if b["modele"] == "console":
                    L, origine = round(U_CONSOLE * L, 9), "console"        # une console flambe sur 2,1 fois sa longueur (§ 13.3)
            else:
                L = max(t["x2"] - t["x1"] for t in trs if MC.LIBRE not in t["appuis"]) if any(
                    MC.LIBRE not in t["appuis"] for t in trs) else 0.0
                origine = "portee" if abs(L - max(b["travees"])) < EPS else "troncon"
                if _bout_libre(b, trs):
                    L, origine = round(U_CONSOLE * sum(b["travees"]), 9), "console"    # bout libre : 2,1·L, même avec des maintiens
            Ld = _L_debord(b, trs, a)                        # un débord à bout libre : la barre entière, si elle l'emporte
            if Ld is not None and Ld > L + EPS:
                L, origine = Ld, "debord"
        out[a] = {"L": L * 1e3, "u": b["flambement"][a]["u"], "origine": origine}
    return out


def _debords_libres(b: Dict, trs: Optional[List[Dict]], a: str) -> List[float]:
    """Les débords (m) dont le bout est LIBRE pour le flambement d'axe ``a`` : y toujours (aucun appui au bout) ; z sauf
    maintien complet au bout (statique.troncons). Une console n'en a pas (sa règle : U_CONSOLE)."""
    if b["modele"] == "console" or not trs:
        return []
    g, d = (b.get("debords") or (0.0, 0.0))[:2]
    return [x for k, x in ((0, g), (-1, d)) if x > EPS and (a == "y" or trs[k]["appuis"][0 if k == 0 else 1] == MC.LIBRE)]


def _tenus(b: Dict, trs: List[Dict], a: str) -> Tuple[float, ...]:
    """Les abscisses tenues en déplacement pour le flambement d'axe ``a`` : y — les appuis ; z — les bouts des tronçons
    qui ne sont pas libres (les appuis en fourche ou encastrés, les maintiens complets)."""
    if a == "y":
        return tuple(ST.appuis_x(b))
    return tuple(sorted({t["x1"] for t in trs if t["appuis"][0] != MC.LIBRE} | {t["x2"] for t in trs if t["appuis"][1] != MC.LIBRE}))


def _L_debord(b: Dict, trs: Optional[List[Dict]], a: str) -> Optional[float]:
    """La longueur de flambement d'axe ``a`` (m) d'une barre dont un DÉBORD a son bout libre : la plus grande de la
    longueur d'Euler de la barre entière sur ses points tenus (statique.longueur_euler : E·I et N constants, l'appui
    articulé — la travée voisine tourne avec le débord) et de 2,1 × chaque débord (13.3, la console encastrée, valeur
    recommandée) ; None sans débord libre. Elle sert aussi de L_d au tronçon du débord dans la méthode ELS (axe z)."""
    libres = _debords_libres(b, trs, a)
    if not libres:
        return None
    return max([round(U_CONSOLE * x, 9) for x in libres] + [ST.longueur_euler(round(ST.longueur(b), 9), _tenus(b, trs, a))])


# un débord à bout libre : dit UNE fois (la méthode ELS, qui lit L_d ; à défaut l'Eurocode 3 comprimé)
MOT_DEBORD = "Débord libre : L_cr et L_d de la barre entière (Euler, E·I et N constants), déversement hors domaine — À VÉRIFIER."


def _avis_debord(b: Dict, trs: Optional[List[Dict]]) -> List[Dict]:
    """L'alerte À VÉRIFIER d'une barre à débord libre (``_L_debord``)."""
    if _debords_libres(b, trs, "y") or _debords_libres(b, trs, "z"):
        return [{"code": "debord_libre", "niveau": "attention", "message": MOT_DEBORD}]
    return []


def _avis_longueurs(b: Dict, trs: Optional[List[Dict]]) -> List[Dict]:
    """L'alerte À VÉRIFIER d'une console à bout libre dont L_cr,z automatique ignore des maintiens complets intermédiaires
    (_chargee la donne à la première méthode COMPRIMÉE : sans N > 0, L_cr,z ne change aucun résultat)."""
    if b["flambement"]["z"]["L"] is None and _bout_libre(b, trs) and len(trs) > 1:
        return [{"code": "console_Lz", "niveau": "attention", "message": CONSOLE_LZ}]
    return []


def _longueurs_rendues(b: Dict, axes: Dict) -> Dict:
    """Les longueurs de flambement PRISES, en mètres : {"y": {"L", "u", "auto", "origine"}, "z": …} ; « auto » quand la
    barre ne la donne pas (l'écran l'écrit dans le champ vide) ; « origine » : « portee » (la plus grande travée),
    « troncon » (le plus long tronçon entre sections tenues), « console » (2,1 × la longueur d'une console, brief § 13.3),
    « debord » (la longueur d'Euler de la barre entière avec son débord libre, ``_L_debord``), « saisie » (lot C, C1 point 14 : l'écran écrit « auto · 6,3 », la note « L_cr,z = 2,1 × 3,00 m »)."""
    return {a: {"L": axes[a]["L"] / 1e3, "u": axes[a]["u"], "auto": b["flambement"][a]["L"] is None, "origine": axes[a]["origine"]}
            for a in ("y", "z")}


def _axes_historique(b: Dict, axes: Dict) -> Dict:
    """Les axes de la méthode ELS : ceux de la barre, avec la COURBE du fascicule imposée par axe (``flambement.{y,z}.courbe``
    ; None : celle de la norme — un profil creux formé à froid de plus de 6 mm reste « hors domaine », historique.domaine).
    L'Eurocode 3 garde la courbe de son tableau 6.2 : la courbe saisie est celle du classeur."""
    return {a: dict(axes[a], courbe=b["flambement"][a].get("courbe")) for a in ("y", "z")}


def poids_propre_imposes(position: str, q: float, L: float, angle: Optional[float] = None) -> Dict:
    """Le poids propre d'une barre aux EFFORTS IMPOSÉS, selon sa POSITION (brief § 4.2, § 6.2 point 7) — fonction pure :
    q (kN/m) sur L (m) ; {"N" (kN, compression), "M" (kN·m), "V" (kN)} : horizontale, en flexion (q·L²/8, q·L/2) ;
    verticale, dans N (q·L) ; inclinée d'un angle α sur l'horizontale, q·cos α en flexion et q·L·sin α dans N. Les
    interrupteurs de la barre (``poids_propre_efforts`` : « dans P », « en flexion ») choisissent ce qui est ajouté."""
    fN, fM = ST.repartition(position, angle)
    return {"N": fN * q * L, "M": fM * q * L * L / 8.0, "V": fM * q * L / 2.0}


# le poids propre ajouté aux efforts saisis : la note le dit en une ligne (À VÉRIFIER : compté deux fois s'ils le contiennent)
MOT_POIDS_PROPRE_IMPOSES = "Poids propre ajouté aux efforts saisis (× γ_G,sup à l'ELU) : compté deux fois s'ils le contiennent (À VÉRIFIER)."


def _efforts_avec_poids(b: Dict, s: Dict, gamma: float) -> Tuple[Dict, Dict, bool]:
    """(efforts de service, efforts de calcul, poids propre ajouté ?) : ceux saisis, plus le poids propre que les interrupteurs
    demandent (``poids_propre_imposes`` ; longueur : la plus grande des deux longueurs de flambement, À VÉRIFIER) — tel quel
    en service, × γ_G,sup à l'ELU ; en flexion, il augmente |M| (son sens n'est pas connu : prudent) ; dans P, il augmente |N| :
    en tête d'un tirant suspendu, il s'ajoute à la traction (24/12/2026 : il l'allégeait)."""
    sv, el = dict(b["efforts"]["service"]), dict(b["efforts"]["elu"])
    sw = b.get("poids_propre_efforts") or {}
    if not (sw.get("N") or sw.get("M")):
        return sv, el, False
    # les INTERRUPTEURS décident, comme le classeur : « dans P » → P += q·L (la part d'un poteau) ; « en flexion » → M += q·L²/8,
    # V += q·L/2 (celle d'une poutre) — la barre aux efforts imposés ne garde pas sa position (entree.py : position et angle sont des
    # clés de la barre chargée)
    L = max(b["flambement"]["y"]["L"], b["flambement"]["z"]["L"])
    g = ST.poids_propre(s)
    dans_P, flexion = poids_propre_imposes("verticale", g, L), poids_propre_imposes("horizontale", g, L)
    for e, f in ((sv, 1.0), (el, gamma)):
        if sw.get("N"):
            e["N"] = math.copysign(abs(e["N"]) + f * dans_P["N"], e["N"] or 1.0)
        if sw.get("M"):
            e["My"] = math.copysign(abs(e["My"]) + f * flexion["M"], e["My"] or 1.0)
            e["Vz"] = math.copysign(abs(e["Vz"]) + f * flexion["V"], e["Vz"] or 1.0)
    return sv, el, True


def section_de(b: Dict) -> Dict:
    """La section de la barre relue : un PRS (ses plats, sa nuance — acier/barre/prs.py) ou un profilé du catalogue."""
    if b.get("prs"):
        return PR.section_prs(**b["prs"], nuance=b["nuance"])
    return SE.du_catalogue(b["profil"])


def _torsion(axes: Dict, tenu: Optional[float]) -> Optional[Dict]:
    """La longueur du flambement par TORSION (mm) : la distance entre sections tenues en TORSION — ``tenu`` : L_c en
    efforts imposés (« sections tenues latéralement et en torsion » ; laissée vide, L_z sans u_z : ce que l'écran y écrit en
    « auto » et ce que prend le déversement), le tronçon de M_cr en barre chargée (appuis et maintiens complets) —, jamais
    moins que u_z·L_z (la longueur d'axe faible reste un minimum du côté sûr : L_c = 0, ou plus court qu'elle, ne la
    raccourcit pas). None (``tenu`` nul) : la torsion garde u_z·L_z (ec3.lire). (Audit du 28/11/2026, BSF-01 : la torsion
    prenait toujours u_z·L_z — un poteau tenu sur l'axe faible tous les 2 m, libre en torsion sur 8 m, sortait « ok » à 95 %
    au lieu de 150 % ; second audit du 24/12/2026 : L_c vide, elle le prenait encore.)"""
    if not tenu or not tenu > 0:
        return None
    return {"L": max(axes["z"]["u"] * axes["z"]["L"], tenu), "u": 1.0}


MOT_ELU_NULS = "Efforts de calcul (ELU) nuls, efforts de service saisis : Eurocode 3 non vérifié."
MOT_SERVICE_NULS = "Efforts de service nuls, efforts de calcul (ELU) saisis : méthode ELS non vérifiée."


def bloquer_sans_efforts(r: Dict) -> Dict:
    """(audit du 28/11/2026, F15) Le résultat d'une barre aux efforts imposés, tel que l'écran et la note le MONTRENT
    (``api_web/profil.vue``) : une méthode dont tous les efforts SAISIS sont nuls quand l'autre en a est un OUBLI de saisie, pas
    une barre conforme : elle devient « bloqué », la raison en une ligne, et le statut et la comparaison suivent (une COPIE ;
    avant : 0 vérification, « ok », et la note disait « Conforme »). Le poids propre que les interrupteurs ajoutent n'est pas une
    saisie (24/12/2026 : 600 kN en service, N de calcul oublié, l'Eurocode 3 vérifiait 3,95 kN, le poids propre seul : « conforme »).
    Le moteur rend ses deux méthodes telles quelles (le sélecteur, la relecture des anciennes notes les lisent)."""
    ms, b = r.get("methodes") or {}, r.get("barre") or {}
    if b.get("mode") != "efforts" or set(ms) != {"historique", "ec3"}:
        return r
    mots = {"ec3": (EC.NORME, MOT_ELU_NULS), "historique": (HI.NORME, MOT_SERVICE_NULS)}
    saisis = {"ec3": b["efforts"]["elu"], "historique": b["efforts"]["service"]}
    vides = [k for k, x in ms.items() if not x.get("refus") and not (x["verifications"] and any(saisis[k].values()))]
    if len(vides) != 1 or not ms["historique" if vides[0] == "ec3" else "ec3"]["verifications"]:
        return r
    methodes = dict(ms, **{vides[0]: _refusee(vides[0], *mots[vides[0]], RE.BLOQUE)})
    return dict(r, methodes=methodes, statut=RE.pire_statut([x["statut"] for x in methodes.values()] + [r["ame"]["statut"]]),
                comparaison=CP.comparer(methodes, r["ame"]))


# ------------------------------------------------------------------ l'Ed SAISI (lot DH, étape 4, R10)
# Le moteur NOMME l'Ed d'une vérification qui EST une saisie (« ed_saisi ») : l'écran et la note l'écrivent tel que saisi
# (acier/ecriture.saisie : « N Ed 420,125 ≤ … », jamais « 420,1 » à côté de « N = 420,125 kN ») ; un Ed calculé garde la
# règle d'un résultat. Vrai en EFFORTS IMPOSÉS seulement, quand l'effort n'a pas reçu le poids propre que les
# interrupteurs y ajoutent (« dans P » : N ; « en flexion » : My et Vz) ; jamais en barre chargée (chaque Ed y est
# calculé). L'effort d'une vérification est celui que nomme le premier membre de son critère (le moteur l'écrit) ; une
# RÉSULTANTE (tube rond : « M_Ed », « V_Ed » de deux composantes non nulles) est calculée. (Décision du bureau du
# 19/12/2026 ; la règle « la valeur tombe sur le millième » est refusée : un V_z,Ed calculé de 27,801 y passait.)
ED_EFFORTS = {"N_Ed": ("N",), "P": ("N",), "M_y,Ed": ("My",), "M_z,Ed": ("Mz",), "V_z,Ed": ("Vz",), "V_y,Ed": ("Vy",),
              "M_Ed": ("My", "Mz"), "V_Ed": ("Vz", "Vy")}
UNITES_EFFORT = ("kN", "kN·m")


def efforts_saisis(b: Dict) -> Dict[str, bool]:
    """{effort: vrai s'il entre dans les vérifications TEL QUE SAISI} d'une barre aux efforts imposés : le poids propre
    que les interrupteurs ajoutent (``_efforts_avec_poids``) rend N (« dans P »), My et Vz (« en flexion ») calculés."""
    sw = b.get("poids_propre_efforts") or {}
    return {"N": not sw.get("N"), "My": not sw.get("M"), "Vz": not sw.get("M"), "Mz": True, "Vy": True}


def ed_saisi(v: Dict, efforts: Dict, saisis: Dict[str, bool]) -> bool:
    """L'Ed de la vérification ``v`` est-il un effort tel que saisi ? (``efforts`` : ceux de sa méthode, en kN et kN·m ;
    ``saisis`` : ``efforts_saisis``.) Une vérification sans valeur, sans unité d'effort, ou dont le critère ne nomme pas
    un effort (une contrainte, une force sur l'âme, une somme) : non. Le voilement de l'âme par cisaillement (« A-Vb »,
    « A-Vb-y ») compare V_z ou V_y selon sa direction."""
    if v.get("valeur") is None or v.get("unite") not in UNITES_EFFORT:
        return False
    if str(v.get("id", "")).startswith("A-Vb"):
        cles = ("Vy",) if str(v["id"]).endswith("-y") else ("Vz",)
    else:
        cles = ED_EFFORTS.get((v.get("critere") or "").partition(" ≤ ")[0].strip(), ())
    non_nuls = [k for k in cles if efforts.get(k)]
    if len(non_nuls) != 1:                    # aucun effort nommé, ou la résultante de deux composantes : calculée
        return False
    k = non_nuls[0]
    return bool(saisis.get(k)) and math.isclose(abs(efforts[k]), v["valeur"], rel_tol=1e-9, abs_tol=1e-12)


def nommer_ed_saisi(verifications, efforts: Dict, saisis: Dict[str, bool]) -> None:
    """Pose ``ed_saisi`` (vrai ou faux) sur chaque vérification d'une méthode aux efforts imposés."""
    for v in verifications or ():
        v["ed_saisi"] = ed_saisi(v, efforts, saisis)


# ------------------------------------------------------------------ efforts imposés
def _efforts_imposes(b: Dict, s: Dict) -> Dict:
    axes = _longueurs(b, None)
    Lc = b["Lc"]
    methodes = {}
    P = PA.jeu(b["parametres"])
    service, elu, avec_pp = _efforts_avec_poids(b, s, P["gamma_G_sup"])     # (lot C) le poids propre des interrupteurs

    def historique() -> Dict:
        # (un PRS aux bords des semelles non saisis : historique.verifier bloque le verdict et calcule pour information en larges
        # plats — la seule règle ; intégration du lot B, point 20)
        e, h = service, b["historique"]
        return HI.verifier({"section": s, **_fy_historique(b["nuance"], s), "s": h["s"], "P": e["N"] * 1e3, "My": e["My"] * 1e6, "Mz": e["Mz"] * 1e6,
                         "Vz": e["Vz"] * 1e3, "Vy": e["Vy"] * 1e3, "axes": _axes_historique(b, axes), "tolerance": h["tolerance"],
                         "C": {a: _C_historique(h["C"], b["diagramme"][a]["forme"], b["diagramme"][a]["psi"]) for a in ("y", "z")},
                         "deversement": _deversement_historique(b, None if Lc is None else Lc * 1e3)})

    def ec3() -> Dict:
        e = elu
        donnees = {"section": s, "nuance": b["nuance"], "norme_produit": b.get("norme_produit"), "NEd": e["N"] * 1e3, "MyEd": e["My"] * 1e6, "MzEd": e["Mz"] * 1e6,
                   "VzEd": e["Vz"] * 1e3, "VyEd": e["Vy"] * 1e3, "axes": axes, "parametres": b["parametres"], "voilement": False,
                   "flexion": {a: {"diagramme": b["diagramme"][a]["forme"], "psi": b["diagramme"][a]["psi"]} for a in ("y", "z")},
                   "deversement": {"Lc": None if Lc is None else Lc * 1e3, "niveau": b["niveau"]}, "ouvrage": b["ouvrage"]}
        torsion = _torsion(axes, axes["z"]["L"] if Lc is None else Lc * 1e3)
        if torsion:
            donnees["torsion"] = torsion
        r = EC.verifier(donnees)
        r["a_confirmer"] = r["grandeurs"].get("a_confirmer", [])
        return r

    saisis = efforts_saisis(b)
    for nom, calcul, norme in (("historique", historique, HI.NORME), ("ec3", ec3, EC.NORME)):     # TOUJOURS les deux (brief § 0, § 9)
        try:
            methodes[nom] = calcul()
            if avec_pp:
                methodes[nom]["hypotheses"].append(MOT_POIDS_PROPRE_IMPOSES)
        except RE.Refus as e:
            methodes[nom] = _refusee(nom, norme, str(e))
        # (R10) l'Ed que le moteur nomme saisi : la méthode ELS compare les efforts de service, l'Eurocode 3 ceux de calcul
        nommer_ed_saisi(methodes[nom].get("verifications"), service if nom == "historique" else elu, saisis)
    ame = AME.efforts(dict(b, efforts={"service": service, "elu": elu}), s)
    nommer_ed_saisi(ame.get("verifications"), elu, saisis)
    return {"statique": None, "methodes": methodes, "ame": ame, "longueurs": _longueurs_rendues(b, axes),
            "avec_poids_propre": {"service": service, "elu": elu} if avec_pp else None}


# ------------------------------------------------------------------ barre chargée
def _moments_troncon(comb: ST.Combinaison, tr: Dict, xs: Sequence[float]) -> List[Tuple[float, float, float]]:
    """Le moment de la combinaison là où le plus grand |M| du tronçon peut tomber — ses deux bouts et les sections à vérifier
    qu'il contient (``xs`` : ruptures, racines et sommets de V, racines de M — le chercheur d'extrêmes, statique.sections ;
    lot DH, K7.1) : [(x (m), M à gauche, M à droite (kN·m))], du seul côté du tronçon à ses deux bouts. Entre deux de ces
    points, M est monotone : son plus grand |M| et son signe sont EXACTS."""
    a, b = tr["x1"], tr["x2"]
    out = []
    for x in [a] + [x for x in xs if a < x < b] + [b]:
        e = comb.lire(x)
        g, d = (e["M_g"] if x > a + EPS else e["M_d"]), (e["M_d"] if x < b - EPS else e["M_g"])
        out.append((x, g, d))
    return out


def _moment_max(comb: ST.Combinaison, tr: Dict, xs: Sequence[float]) -> float:
    """Le plus grand |M| de la combinaison sur le tronçon (kN·m) — exact (``_moments_troncon``) : le M_y,Ed de E-Mb, de
    6.61/6.62, et le M_max de M_cr."""
    return abs(_moment_extreme(comb, tr, xs)[0])


def _moment_extreme(comb: ST.Combinaison, tr: Dict, xs: Sequence[float]) -> Tuple[float, float]:
    """(le moment de plus grande valeur absolue du tronçon, AVEC son signe (kN·m ; M > 0 comprime la semelle haute), son
    abscisse (m)) — la semelle comprimée du tronçon s'y lit (``semelle_comprimee``) ; à égalité, le plus à gauche."""
    m, xm = 0.0, tr["x1"]
    for x, g, d in _moments_troncon(comb, tr, xs):
        for v in (g, d):
            if abs(v) > abs(m):
                m, xm = v, x
    return m, xm


def _porte_troncon(comb: ST.Combinaison, tr: Dict, xs: Sequence[float]) -> bool:
    """La combinaison est-elle à vérifier sur le tronçon ? Une disposition des charges d'exploitation (``Combinaison.porte``) :
    quand elle y donne, à son plus grand ou à son plus petit moment, la situation la plus défavorable — les deux, parce que le
    déversement dépend du diagramme entier : un moment d'appui un peu plus faible avec une travée plus fléchie peut gouverner."""
    if comb.ou is None:
        return True
    ms = [(m, x) for x, g, d in _moments_troncon(comb, tr, xs) for m in (g, d)]
    return comb.porte(max(ms)[1]) or comb.porte(min(ms)[1])


def plans_moyens(s: Dict) -> Tuple[float, float]:
    """Les cotes des plans moyens des semelles haute et basse, depuis le centre de GRAVITÉ (mm, z vers le haut)."""
    if s.get("prs"):
        p = s["prs"]
        return s["h"] - p["t1"] / 2.0 - s["z_g"], p["t2"] / 2.0 - s["z_g"]
    demi = ((s.get("h") or 0.0) - (s.get("tf") or s.get("t") or 0.0)) / 2.0
    return demi, -demi


def semelle_comprimee(s: Dict, N: float, M: float) -> Tuple[str, bool]:
    """(la semelle comprimée — « haut » ou « bas » —, est-elle vraiment comprimée ?) sous N (kN, > 0 en compression) et M
    (kN·m) : celle dont σ_x = N/A + M·z/I_y, au plan moyen de la semelle, est la plus comprimée (brief § 18.2, § 8.2) ;
    aucune comprimée (une traction qui l'emporte) : le signe de M (prudent, À VÉRIFIER — MOT_SEMELLE_TRACTION)."""
    zh, zb = plans_moyens(s)
    sh = N * 1e3 / s["A"] + M * 1e6 * zh / s["Iy"]
    sb = N * 1e3 / s["A"] + M * 1e6 * zb / s["Iy"]
    if max(sh, sb) > 0.0:
        return ("haut" if sh >= sb else "bas"), True
    return ("haut" if M >= 0.0 else "bas"), False


MOT_SEMELLE_TRACTION = "Aucune semelle comprimée (traction) : la semelle comprimée suit le signe de M (À VÉRIFIER)."
MOT_POIDS_PROPRE = "Poids propre au centre de gravité."
NIVEAUX_MOTS = {"haut": "sur la semelle haute", "centre": "au centre de cisaillement", "bas": "sous la semelle basse"}
NIVEAUX_COURTS = {"haut": "semelle haute", "centre": "centre de cisaillement", "bas": "semelle basse"}


def _kc_tableau(b: Dict, cas: Sequence[Dict], facteurs: Sequence[float], tr: Dict, C: Optional[ST.Combinaison] = None) -> Optional[float]:
    """k_c du tableau 6.6 quand le tronçon EST un de ses schémas : un tronçon entre deux fourches, sans maintien intérieur
    ni charge dedans — moment linéaire (ec3_deversement.kc_lineaire, ψ lu sur la combinaison ``C``) ; ou une portée seule
    (deux appuis simples, deux encastrements, un encastrement et un appui), tronçon = la portée, sous des charges uniformes
    sur toute la portée ou des charges à mi-portée seulement (ec3_deversement.kc_portee), sans débord. Sinon None (k_c = 1)."""
    L = sum(b["travees"])
    charges = [ch for f, c in zip(facteurs, cas) if f for ch in c.get("charges") or []]
    if C is not None and not tr["maintiens"] and tuple(tr["appuis"]) == (MC.FOURCHE, MC.FOURCHE):
        k = DV.kc_lineaire(charges, tr["x1"], tr["x2"], C.lire(tr["x1"])["M_d"], C.lire(tr["x2"])["M_g"])
        if k is not None:
            return k
    if b["modele"] not in DV.MODELES_KC or tr["maintiens"] or tr["x2"] - tr["x1"] < L - EPS or any(b.get("debords") or ()):
        return None
    return DV.kc_portee(b["modele"], charges, L)


def semelle_els(M: float, seuil: float = 0.0) -> str:
    """La semelle COMPRIMÉE d'une section dans la méthode ELS (« haut », « bas ») : celle que le SIGNE de M comprime de ce
    côté de la section (M ≥ 0 : la haute — décision du bureau du 16/12/2026, lot DH, K7.3) ; l'effort normal ne change pas la
    règle (σ_x = N/A + M·z/I_y : la semelle la PLUS comprimée est toujours celle que M comprime). Un M de l'ordre du bruit
    (|M| ≤ ``seuil`` : NEGLIGEABLE × le plus grand |M| de la combinaison) est nul — la haute : sans effet sur le taux."""
    return "bas" if M < -seuil else "haut"


def points_tenus(tr: Dict, semelle: str) -> List[float]:
    """Les points (m) où la semelle ``semelle`` est TENUE dans le tronçon ``tr`` (statique.troncons) : ses deux bouts — des
    sections tenues — et les maintiens de CETTE semelle (cote z > 0 : la haute ; z < 0 : la basse). Une abscisse qui porte un
    maintien « haut » et un « bas » est tenue pour les deux semelles ; un point d'inflexion (M = 0) N'EST PAS un point tenu."""
    a, haute = tr["x1"], semelle == "haut"
    return sorted({tr["x1"], tr["x2"]} | {round(a + x_mm / 1e3, 9) for x_mm, z in tr["maintiens"] if (z > 0.0 if haute else z < 0.0)})


def _Lc_historique(tr: Dict, x: float, cote: str, M: float, impose: Optional[float] = None, seuil: float = 0.0) -> List[Dict]:
    """Les INTERVALLES de déversement de la méthode ELS qui vérifient le côté ``cote`` (« g », « d » ; « gd » : les deux,
    rien n'y saute) de la section ``x`` du tronçon ``tr``, sous le moment ``M`` de ce côté (kN·m) — section par section
    (lot DH, K7.3 ; décision du bureau du 16/12/2026) : [{"x1", "x2" (m : les deux points tenus de la semelle comprimée qui
    ENCADRENT la section), "semelle" (``semelle_els``), "L_d" (m)}]. L_d = la longueur de cet intervalle, jamais coupé à une
    racine de M (``points_tenus`` : une inflexion n'est pas tenue) ; à un point tenu, ses DEUX côtés — le gauche avec
    l'intervalle de gauche, le droit avec celui de droite (« gd » rend alors les deux intervalles : la section est vérifiée
    deux fois) ; à un bout du tronçon, le seul intervalle qui y touche. Un tronçon à bout LIBRE (``impose``, m —
    ``_libres``) : le bout libre n'est pas une section tenue — la longueur de flambement de son bout libre, maintiens
    intermédiaires non comptés, pour toutes ses sections : hypothèse prudente, À VÉRIFIER (intégration du lot B : le bout
    libre comptait comme un maintien, L_d = la longueur de la console) ; l'intervalle est alors le tronçon entier."""
    semelle = semelle_els(M, seuil)
    if impose is not None:
        return [{"x1": tr["x1"], "x2": tr["x2"], "semelle": semelle, "L_d": impose}]
    pts = points_tenus(tr, semelle)
    paires = list(zip(pts, pts[1:]))
    gauche = next((p for p in paires if p[0] + EPS < x <= p[1] + EPS), paires[0])      # u < x ≤ v (au bout gauche : le premier)
    droite = next((p for p in paires if p[0] - EPS <= x < p[1] - EPS), paires[-1])     # u ≤ x < v (au bout droit : le dernier)
    choix = {"g": [gauche], "d": [droite], "gd": [gauche] if gauche == droite else [gauche, droite]}[cote]
    return [{"x1": u, "x2": v, "semelle": semelle, "L_d": v - u} for u, v in choix]


def _sections_els(xs: Sequence[float], trs: Sequence[Dict]) -> List[float]:
    """Les sections vérifiées par la méthode ELS (m) : celles de la combinaison (``ST.sections`` : ruptures, points demandés,
    racines et sommets de V, racines de M), les BOUTS de chaque tronçon — un maintien qui n'est ni un appui ni un point de
    charge borne deux tronçons, et le plus grand moment d'un tronçon peut tomber à son bout — et les abscisses des maintiens
    d'une seule semelle (lot DH, K7.3) : le plus grand |M| d'un intervalle de déversement tombe souvent sur l'un d'eux."""
    bouts = {tr[k] for tr in trs for k in ("x1", "x2")}
    maintiens = {round(tr["x1"] + x_mm / 1e3, 9) for tr in trs for x_mm, _z in tr["maintiens"]}
    return sorted(set(xs) | bouts | maintiens)


def _echelle_M(C: ST.Combinaison) -> float:
    """Le plus grand |M| de la combinaison sur la barre (kN·m) — exact : lu aux points du chercheur d'extrêmes où M peut être
    extrême (ruptures, des deux côtés, et racines de V ; lot DH, K7.1)."""
    R = C.recherche()
    return max((abs(m) for k in range(len(R.travees)) for m, _x in R.lectures(k, "M")), default=0.0)


def _echelle_V(C: ST.Combinaison) -> float:
    """Le plus grand |V| de la combinaison sur la barre (kN) — exact : lu aux sommets de V du chercheur d'extrêmes (ruptures,
    des deux côtés, et zéros de la densité de charge ; lot DH, K7.1)."""
    R = C.recherche()
    return max((abs(v) for k in range(len(R.travees)) for v, _x in R.lectures(k, "V")), default=0.0)


def _V_cisaille(C: ST.Combinaison, x: float, V: float, seuil_V: float) -> float:
    """L'effort tranchant (kN) avec lequel la méthode ELS vérifie la section ``x`` : NUL quand il l'est pour le moteur. Le sens
    de F4 (audit du 28/11/2026 : un V de bruit numérique n'est pas un cisaillement — sans cela H-EQ se calculait là, au taux
    de H-DEV, 209 % au lieu de 21 %) gardé, avec un seuil RELATIF qui couvre l'arrondi (lot DH, étape 2, décision du chef de
    lot du 17/12/2026) : |V| ≤ |q(x)|·δx + ``seuil_V``. Une racine de V rendue par le chercheur d'extrêmes est arrondie à
    δx = 10⁻⁹ m (``ST.DX_RACINE``) : elle y laisse au plus |q|·δx, la densité de charge |q(x)| lue des deux côtés
    (``Combinaison.densite``) ; ``seuil_V`` = NEGLIGEABLE × le plus grand |V| de la combinaison (``_echelle_V``) couvre le
    bruit de la somme des cas. Le seuil absolu de F4 (10⁻⁹ kN) ne décidait pas ce cas : |q|·δx atteint quelques 10⁻⁹ kN, et
    la ligne H-EQ dépendait du reste d'arrondi (IPE 80 de 6 m, une ponctuelle de quelques grammes de plus : de 61,7 % à
    5 799,6 % — relecture du 17/12/2026). Là où V est nul, H-EQ ne se calcule pas : elle y vaudrait H-SIGMA de la même
    section (τ = 0), publiée exactement."""
    return 0.0 if abs(V) <= C.densite(x) * ST.DX_RACINE + seuil_V else V


def _cotes_historique(e: Dict, x: float, trs: Sequence[Dict]) -> List[Tuple[Dict, str, Tuple[float, float]]]:
    """Les couples (M, V) de la section lue ``e`` (abscisse ``x``), chacun avec le tronçon qui le vérifie dans la méthode
    ELS et son CÔTÉ (« g », « d » ; « gd » : un seul couple pour les deux côtés, rien n'y saute). À la FRONTIÈRE de deux
    tronçons, le côté gauche se vérifie avec le tronçon de gauche et le côté droit avec celui de droite, même quand le moment
    est le même des deux côtés : leurs L_d diffèrent (sinon le taux dépend du sens de dessin de la poutre). Ailleurs, le
    tronçon de la section : un couple par côté quand M ou V y saute (``ST.cotes``), sinon un seul."""
    gauche = next((t for t in trs if t["x1"] + EPS < x <= t["x2"] + EPS), None)
    droite = next((t for t in trs if t["x1"] - EPS <= x < t["x2"] - EPS), None)
    if gauche is not None and droite is not None and gauche is not droite:
        return [(gauche, "g", (e["M_g"], e["V_g"])), (droite, "d", (e["M_d"], e["V_d"]))]
    t = gauche or droite or trs[-1]
    mvs = ST.cotes(e, EPS)
    return [(t, "gd", mvs[0])] if len(mvs) == 1 else [(t, "g", mvs[0]), (t, "d", mvs[1])]


def _N_historique(C: ST.Combinaison, x: float) -> List[float]:
    """Les efforts normaux (kN, > 0 en compression) qui vérifient la section ``x`` dans la méthode ELS : le plus grand
    de la barre (celui du flambement et de la flexion composée, prudent, À VÉRIFIER) ET celui de la section, de chaque
    côté d'un changement (N(x), comme l'Eurocode 3 : une traction plus forte n'est pas vérifiée avec moins de traction —
    contre-vérification du lot C) ; un seul quand N est constant le long de la barre."""
    vus: List[float] = []
    for n in (C.N, C.N_en(x, False), C.N_en(x, True)):
        if all(abs(n - v) > EPS * max(1.0, abs(v)) for v in vus):
            vus.append(n)
    return vus


def _segments(b: Dict) -> List[Tuple[float, float]]:
    """Les morceaux de la barre (m) : le débord gauche, chaque travée, le débord droit."""
    g, d = (b.get("debords") or (0.0, 0.0))[:2]
    segs = [(0.0, g)] if g > EPS else []
    x = g
    for Lt in b["travees"]:
        segs.append((x, x + Lt))
        x += Lt
    if d > EPS:
        segs.append((x, x + d))
    return segs


def _zones(b: Dict) -> List[Dict]:
    """Les ZONES de la barre chargée, de gauche à droite : le débord gauche, chaque travée entre deux appuis, le débord
    droit ; la console entière (encastrée en x = 0). Chacune : ses bornes ``x1``, ``x2`` (m ; celles de ``ST.appuis_x``),
    son ``origine`` (« debord_gauche », « travee », « debord_droit », « console »), son numéro de travée (``travee`` : 1,
    2… ; None hors d'une travée), sa ``longueur`` (m, la saisie), son ``facteur`` (1 ; FACTEUR_BOUT_LIBRE pour un bout
    libre), ``L_ref`` = facteur × longueur (m : le L de « L/… », décision du 14/12/2026) et ``portee`` — vrai quand la
    barre n'a qu'UNE longueur de référence (des travées toutes égales, ni console ni débord) : L est alors LA portée de la
    barre, que la tête de l'écran et le bandeau de la note donnent déjà. Une source : la flèche de service
    (``historique``) et la travée de C_mi,0 (``_travee_de``)."""
    Lt = round(ST.longueur(b), 9)
    if b["modele"] == "console":
        zs = [{"x1": 0.0, "x2": Lt, "origine": "console", "travee": None, "longueur": b["travees"][0], "facteur": FACTEUR_BOUT_LIBRE}]
    else:
        ax = ST.appuis_x(b)
        g, d = (b.get("debords") or (0.0, 0.0))[:2]
        portee = len(set(b["travees"])) == 1 and g <= EPS and d <= EPS
        zs = [{"x1": 0.0, "x2": ax[0], "origine": "debord_gauche", "travee": None, "longueur": g, "facteur": FACTEUR_BOUT_LIBRE}] if g > EPS else []
        zs += [{"x1": u, "x2": v, "origine": "travee", "travee": i + 1, "longueur": b["travees"][i], "facteur": 1, "portee": portee}
               for i, (u, v) in enumerate(zip(ax, ax[1:]))]
        if d > EPS:
            zs.append({"x1": ax[-1], "x2": Lt, "origine": "debord_droit", "travee": None, "longueur": d, "facteur": FACTEUR_BOUT_LIBRE})
    for z in zs:
        z["L_ref"] = z["facteur"] * z["longueur"]
        z.setdefault("portee", False)
    return zs


def _travee_de(b: Dict, tr: Dict) -> Optional[Tuple[float, float]]:
    """La TRAVÉE (entre deux appuis) qui porte le tronçon — celle de la formule générale de C_mi,0, la travée extraite
    du brief § 7.8 ; None pour un débord ou une console : la zone du milieu du tronçon (``_zones`` — une seule définition
    des zones de la barre, lot NA8)."""
    milieu = 0.5 * (tr["x1"] + tr["x2"])
    z = next((z for z in _zones(b) if z["x1"] - EPS <= milieu <= z["x2"] + EPS), None)
    return (z["x1"], z["x2"]) if z is not None and z["origine"] == "travee" else None


def _fleche_retenue(lus: List[tuple]) -> Dict:
    """La flèche de service RENDUE (décisions du propriétaire des 14/12 et 15/12/2026) : parmi les lectures (L/f, x, rang
    de la combinaison, f, nom de la combinaison, zone) de toutes les combinaisons de service — une par zone et par
    combinaison : sa plus grande |f|, EXACTE (le chercheur d'extrêmes, lot DH, K7.1) —, celle du plus petit L/f —
    chaque zone rapportée à SA longueur (``_zones``), la zone la plus proche de sa limite ; à EGALITE_FLECHE près (en
    relatif), la plus à gauche, puis la première combinaison (une barre symétrique ne dépend ni de l'ordre de lecture ni
    du bruit d'arrondi). La valeur en m, signée (> 0 vers le bas) ; la zone nommée : ``origine``, ``travee``,
    ``longueur``, ``facteur``, ``L_ref`` et ``portee``. Sans aucune flèche (des efforts dans l'axe seulement) : la valeur
    0, le reste à None."""
    if not lus:
        return {"valeur": 0.0, "x": None, "combinaison": None, "origine": None, "travee": None, "longueur": None, "facteur": None,
                "L_ref": None, "portee": None}
    r_min = min(c[0] for c in lus)
    _, x, _, f, nom, z = min((c for c in lus if c[0] <= r_min * (1.0 + EGALITE_FLECHE)), key=lambda c: (c[1], c[2]))
    return {"valeur": f, "x": x, "combinaison": nom, **{k: z[k] for k in ("origine", "travee", "longueur", "facteur", "L_ref", "portee")}}


def _niveaux_charges(b: Dict) -> List[str]:
    """Les niveaux d'application des charges SAISIES (le poids propre à part : au centre de gravité), dans l'ordre haut,
    centre, bas."""
    vus = {ch.get("niveau") or b["niveau"] for c in b["cas"] for ch in c.get("charges") or [] if ch.get("type") != "C" and ch.get("v")}
    return [n for n in ("haut", "centre", "bas") if n in vus] or [b["niveau"]]


def _libres(b: Dict, trs: List[Dict]) -> Dict[int, float]:
    """Les tronçons d'un bout LIBRE — une console, un débord — et leur L_d imposée (m), maintiens intermédiaires non
    comptés : une console, 2,1 × sa longueur (13.3) ; un débord, la longueur de flambement d'axe z de la barre entière
    (``_L_debord`` : l'appui n'est pas un encastrement). À VÉRIFIER (hors du domaine de la formule des classeurs)."""
    out: Dict[int, float] = {}
    if not trs:
        return out
    if _bout_libre(b, trs):
        return {i: round(U_CONSOLE * sum(b["travees"]), 9) for i in range(len(trs))}
    g, d = (b.get("debords") or (0.0, 0.0))[:2]
    Lb = ST.longueur(b)
    Ld = _L_debord(b, trs, "z")
    for i, tr in enumerate(trs):
        if g > EPS and trs[0]["appuis"][0] == MC.LIBRE and tr["x2"] <= g + EPS:
            out[i] = Ld
        if d > EPS and trs[-1]["appuis"][1] == MC.LIBRE and tr["x1"] >= Lb - d - EPS:
            out[i] = Ld
    return out


def _chargee(b: Dict, s: Dict) -> Dict:
    P = PA.jeu(b["parametres"])
    entiers = ST.cas_complets(b, s)
    cas, morceaux = DI.couper(b, entiers)                      # chaque charge d'exploitation, travée par travée (24/12/2026)
    EI = P["E"] * s["Iy"] / 1e9                                # kN·m²
    sols = ST.resoudre(b, cas, EI)
    dispositions = DI.chercher(b, cas, sols)
    N_cas = [ST.N_du_cas(c) for c in cas]
    pts = ST.ruptures(sols)
    trs = ST.troncons(b, s)                                    # flambement, L_d de la méthode ELS : TOUS les maintiens
    trs_mcr = ST.troncons(b, s, pour_mcr=True)                 # M_cr : sans les maintiens « négligés dans M_cr » (brief § 7.7)
    axes = _longueurs(b, trs)
    zg = SE.cote(s, b["niveau"])                               # (la cote de la barre : celle d'une charge sans niveau)

    def zg_de(ch: Dict) -> float:
        """La cote d'une charge (mm, au-dessus du centre de cisaillement) : SON niveau, à défaut celui de la barre ; le poids
        propre au centre de GRAVITÉ (z_g = −z_s ; 0 pour un I bisymétrique)."""
        return ST.cote_charge(b, s, ch)

    Lt = ST.longueur(b)
    # les APPUIS de la barre — ceux d'un tronçon « entre appuis » (la variante (0,4 ; 0,75) le lit, ec3_deversement.couple_anb) ;
    # le bout libre d'une console ou d'un débord n'en est pas un (contre-vérification du lot C : une console entière passait
    # « entre appuis », la variante admise)
    bouts = set(ST.appuis_x(b))
    grille = sorted({round(x, 9) for x in pts} | {round(x0 + (x1 - x0) * i / POINTS_DIAGRAMME, 9) for x0, x1 in _segments(b)
                                                  for i in range(POINTS_DIAGRAMME + 1)})
    statique: Dict = {"L": Lt, "x": grille, "troncons": [{"x1": t["x1"], "x2": t["x2"], "appuis": list(t["appuis"]),
                                                           "maintiens": [[t["x1"] + x / 1e3, z] for x, z in t["maintiens"]]} for t in trs],
                      "cas": [{"nom": c["nom"], "nature": c["nature"], "N": c.get("N", 0.0),
                               "reactions": [{"nom": a[0]["nom"], "x": a[0]["x"], "R": sum(y["R"] for y in a), "M": sum(y.get("M", 0.0) for y in a)}
                                             for a in zip(*(sols[i].appuis for i in rangs))]}
                              for c, rangs in zip(entiers, morceaux)], "enveloppes": {}}
    methodes = {}
    comprimee: Dict[str, bool] = {}          # une combinaison de la méthode a-t-elle N > 0 ? (alors elle lit L_cr,z)
    racines: set = set()
    negliges = [m for m in b.get("maintiens") or [] if m.get("neglige")]
    # la variante (0,4 ; 0,75) de l'ANB:2018, 6.3.2.3(1) : demandée quand la barre a des maintiens, TOUS négligés dans M_cr ;
    # ec3_deversement.couple_anb l'admet ou la refuse (hors bâtiment, maintiens comptés…) et le dit
    variante = bool(b.get("maintiens")) and len(negliges) == len(b["maintiens"])
    niveaux = _niveaux_charges(b)
    traction = [False]

    def enveloppe_diagrammes(nom: str, combs: List[ST.Combinaison]) -> None:
        """Les enveloppes de M et de V, avec LEURS abscisses : là où un diagramme saute (un appui, une charge ponctuelle,
        un couple), l'abscisse y est deux fois — la lecture de gauche, puis celle de droite — pour que le saut se trace
        vertical ; aux deux bouts de la barre, seule la lecture du côté de la barre compte (dehors, il n'y a rien). Lues sur
        la grille du tracé ET aux sections de CHAQUE combinaison (ruptures, racines et sommets de V, racines de M : le
        chercheur d'extrêmes, lot DH, K7.1) : le plus grand et le plus petit de chaque enveloppe — ceux que le dessin cote et
        que l'en-tête des vues écrit — sont EXACTS, chacun étant l'extrême d'une combinaison, lu là où il tombe. Une disposition des
        charges d'exploitation se lit là où elle est la plus défavorable (``Combinaison.porte``)."""
        xs, M_max, M_min, V_max, V_min = [], [], [], [], []
        for x in sorted(set(grille).union(*([x for x in ST.sections(b, c, pts) if c.porte(x)] for c in combs))):
            es = [c.lire(x) for c in combs if c.porte(x)]
            cotes = ("d",) if x <= EPS else (("g",) if x >= Lt - EPS else ("g", "d"))
            if len(cotes) == 2 and all(abs(e[k + "_g"] - e[k + "_d"]) <= SAUT * max(1.0, abs(e[k + "_g"]), abs(e[k + "_d"]))
                                       for e in es for k in ("M", "V")):
                cotes = ("d",)                                       # diagrammes continus ici : un seul point
            for cote in cotes:
                xs.append(x)
                M_max.append(max(e["M_" + cote] for e in es))
                M_min.append(min(e["M_" + cote] for e in es))
                V_max.append(max(e["V_" + cote] for e in es))
                V_min.append(min(e["V_" + cote] for e in es))
        statique["enveloppes"][nom] = {"x": xs, "M_max": M_max, "M_min": M_min, "V_max": V_max, "V_min": V_min}

    def ec3() -> Dict:
        env = Enveloppe(EC.METHODE, EC.NORME)
        combs = []
        for co in CO.elu(cas, P, b["combinaisons"], dispositions):
            C = ST.Combinaison(co["nom"], sols, co["facteurs"], N_cas, co["ou"])
            combs.append(C)
            xs = ST.sections(b, C, pts, racines if C.ou is None else None)
            for x in xs:                                         # la SECTION, là où les efforts sont ensemble (N de la section)
                for M, V, N in ST.cotes_n(C, x, EPS) if C.porte(x) else ():
                    if abs(M) < EPS and abs(V) < EPS and abs(N) < EPS:
                        continue
                    r = ES.verifier({"section": s, "nuance": b["nuance"], "norme_produit": b.get("norme_produit"), "NEd": N * 1e3, "MyEd": M * 1e6, "VzEd": V * 1e3,
                                     "parametres": b["parametres"], "voilement": False})
                    env.verser(r, {"combinaison": co["nom"], "x": x})
            for i, tr in enumerate(trs_mcr):                     # la BARRE, tronçon par tronçon (ceux de M_cr)
                Mmax = _moment_max(C, tr, xs)
                if Mmax < EPS and C.N <= EPS:
                    continue
                if not _porte_troncon(C, tr, xs):
                    continue
                rep, pon = ST.charges_du_troncon(cas, co["facteurs"], tr, zg_de)
                a = tr["x1"]
                troncon = {"L": (tr["x2"] - a) * 1e3, "moment": (lambda x, C=C, a=a: C.M(a + x / 1e3) * 1e6), "reparties": rep,
                           "ponctuelles": pon, "appuis": tr["appuis"], "maintiens": tr["maintiens"], "M_max": Mmax * 1e6,
                           # (lot DH, K7.1) le moment aux SECTIONS du tronçon, des deux côtés d'un saut — (x local en mm, M à gauche,
                           # M à droite en N·mm) : la formule (E.1) y lit M_Ed, le signe du moment et l'abscisse de son plus grand
                           # |M|, exacts (ec3_deversement.formule_annexe_e)
                           "sections": [((x - a) * 1e3, g * 1e6, d * 1e6) for x, g, d in _moments_troncon(C, tr, xs)],
                           "entre_appuis": round(tr["x1"], 9) in bouts and round(tr["x2"], 9) in bouts,   # (la variante du couple le lit)
                           # (mise à jour 1, § 1.2) le domaine de la formule de l'annexe E ANB, et ce que ses lignes écrivent
                           "deux_appuis": (b["modele"] == "appuis" and len(b["travees"]) == 1 and not any(b.get("debords") or ())
                                           and round(tr["x1"], 9) in bouts and round(tr["x2"], 9) in bouts),
                           "x0": a, "entier": tr["x1"] <= EPS and tr["x2"] >= Lt - EPS}
                flexion = {"diagramme": DV.CONSTANT}
                tv = _travee_de(b, tr)
                if tv is not None and Mmax > EPS:
                    # tableau A.2 (D.1 ANB), formule générale : la flèche et la portée de la TRAVÉE du tronçon (la travée extraite,
                    # brief § 7.8) ; le M est celui du tronçon, jamais plus grand que celui de la travée : C_mi,0 du côté sûr. La
                    # flèche : la plus grande de la travée sous la combinaison, EXACTE (le chercheur d'extrêmes, lot DH, K7.1 —
                    # la grille, les sections et les racines de la rotation)
                    fl = C.recherche().max_abs("f", tv[0], tv[1], grille)[0]
                    flexion = {"diagramme": DV.GENERAL, "delta": fl * 1e3, "L": (tv[1] - tv[0]) * 1e3}
                kc = _kc_tableau(b, cas, co["facteurs"], tr, C)
                zs = {c_[-1] for c_ in (*rep, *pon)}
                dev = {"troncon": troncon, "kc": kc, "zg": zs.pop() if len(zs) == 1 else zg}
                dans = sum(1 for m in negliges if tr["x1"] - EPS <= m["x"] <= tr["x2"] + EPS)
                if variante:
                    dev.update(couple="variante", maintiens_negliges=dans)
                if b["modele"] == "appuis" and kc is not None:
                    # le diagramme d'un cas des tableaux (annexe E ANB) : la FORME des charges de la portée, lue sur elles
                    # (intégration du lot B : déduite de k_c par une égalité de flottants)
                    dev["diagramme"] = DV.forme_portee([ch for f_, c_ in zip(co["facteurs"], cas) if f_ for ch in c_.get("charges") or []],
                                                       sum(b["travees"]))
                M_ex, x_ex = _moment_extreme(C, tr, xs)
                semelle, vraie = semelle_comprimee(s, C.N_en(x_ex), M_ex)
                traction[0] = traction[0] or (not vraie and PR.monosymetrique(s))
                barre_ec3 = {"section": s, "nuance": b["nuance"], "norme_produit": b.get("norme_produit"), "NEd": C.N * 1e3, "MyEd": Mmax * 1e6, "axes": axes,
                             "flexion": {"y": flexion}, "parametres": b["parametres"], "voilement": False, "console": b["modele"] == "console",
                             "deversement": dev, "ouvrage": b["ouvrage"]}
                # (audit du 28/11/2026, BSF-01) tenue en torsion : le plus long tronçon entre appuis et maintiens complets —
                # ceux « négligés dans M_cr » compris (ils tiennent la torsion) — dans ce tronçon de M_cr
                tenu = max((t["x2"] - t["x1"] for t in trs if tr["x1"] - EPS <= t["x1"] and t["x2"] <= tr["x2"] + EPS), default=tr["x2"] - tr["x1"])
                torsion = _torsion(axes, tenu * 1e3)
                if torsion:
                    barre_ec3["torsion"] = torsion
                if PR.monosymetrique(s) and semelle == "bas":
                    barre_ec3["MyEd"] = -barre_ec3["MyEd"]       # la semelle BASSE est comprimée (PRS monosymétrique)
                r = EC.verifier(barre_ec3)
                env.verser(r, {"combinaison": co["nom"], "troncon": [tr["x1"], tr["x2"]]}, prefixes=IDS_BARRE)
        enveloppe_diagrammes("ec3", combs)
        comprimee["ec3"] = any(C.N > EPS for C in combs)
        r = env.rendre()
        enc = [f"appui {chr(65 + i)}" for i, _ in enumerate(ST.appuis_x(b)) if b["modele"] != "console"
               and ST.torsion_appui(b, i) == MC.ENCASTRE]
        appuis_t = ("appuis en fourche (déplacement latéral et torsion empêchés)" if not enc else
                    f"{', '.join(enc)} encastré{'s' if len(enc) > 1 else ''} en torsion, les autres appuis en fourche")
        if len(niveaux) == 1:
            r["hypotheses"].append(f"Charges appliquées {NIVEAUX_MOTS[niveaux[0]]} ; {appuis_t}.")
        else:                                    # une hypothèse par fait (120 caractères au plus)
            r["hypotheses"].append("Charges appliquées à plusieurs hauteurs : " + ", ".join(NIVEAUX_COURTS[n] for n in niveaux) + ".")
            r["hypotheses"].append(appuis_t[:1].upper() + appuis_t[1:] + ".")
        if any(ch.get("niveau") == ST.GRAVITE for c in cas for ch in c.get("charges") or []):
            r["hypotheses"].append(MOT_POIDS_PROPRE)
        if traction[0]:
            r["hypotheses"].append(MOT_SEMELLE_TRACTION)
        return r

    def historique() -> Dict:
        env = Enveloppe(HI.METHODE, HI.NORME)
        h = b["historique"]
        fy = _fy_historique(b["nuance"], s)
        libres = _libres(b, trs)                         # une console, un débord : le tronçon du bout libre et sa longueur (m)
        axes_h = _axes_historique(b, axes)
        combs = []
        zones = _zones(b)
        lus = []                                         # la flèche de service : (L/f, x, rang de la combinaison, f, son nom, zone)
        hors_libre = []                                  # un tronçon à bout libre hors domaine (H-DEV) : le verdict le garde
        # le message de C_d > 1 sous une charge sur la semelle haute (brief § 6.4) : dès qu'UNE charge y est posée
        niveau_els = "haut" if "haut" in niveaux else niveaux[0]
        for co in CO.service(cas, b["combinaisons"], dispositions):
            C = ST.Combinaison(co["nom"], sols, co["facteurs"], N_cas, co["ou"])
            combs.append(C)
            xs = ST.sections(b, C, pts)
            seuil = ST.NEGLIGEABLE * _echelle_M(C)       # un M de l'ordre du bruit n'a pas de signe (semelle_els)
            seuil_V = ST.NEGLIGEABLE * _echelle_V(C)     # un V de l'ordre du bruit n'est pas un cisaillement (_V_cisaille)
            # (lot DH, K7.3) chaque section avec SON moment et le L_d de SA semelle comprimée : les sections de la combinaison,
            # les bouts des tronçons et les maintiens d'une seule semelle (_sections_els) ; à un point tenu, ses deux côtés
            for x in _sections_els(xs, trs):
                if not C.porte(x):
                    continue
                Ns = _N_historique(C, x)                 # (N par tronçon : la section à SON N, et au plus grand de la barre)
                for tr, cote, (M, V) in _cotes_historique(C.lire(x), x, trs):
                    i = trs.index(tr)
                    for iv in _Lc_historique(tr, x, cote, M, libres.get(i), seuil):
                        for N in Ns:
                            if abs(M) < EPS and abs(V) < EPS and abs(N) < EPS:
                                continue
                            dv = dict(_deversement_historique(b, iv["L_d"] * 1e3, i in libres, niveau_els), semelle=iv["semelle"])
                            # (audit du 28/11/2026, F4 ; son seuil RELATIF, décision du 17/12/2026) un V nul pour le moteur — le
                            # bruit numérique, le reste d'une racine de V arrondie à 10⁻⁹ m — n'est pas un cisaillement : H-EQ ne
                            # s'y calcule pas (elle y vaudrait H-SIGMA de la section, publiée exactement)
                            V = _V_cisaille(C, x, V, seuil_V)
                            r = HI.verifier({"section": s, **fy, "s": h["s"], "P": N * 1e3, "My": M * 1e6, "Vz": V * 1e3, "axes": axes_h,
                                             "C": {"y": _C_historique(h["C"], DV.GENERAL, 1.0)}, "tolerance": h["tolerance"],
                                             "deversement": dv})
                            env.verser(r, {"combinaison": co["nom"], "x": x, "troncon": [tr["x1"], tr["x2"]], "intervalle": dict(iv)})
                            if i in libres and any(v["id"] == "H-DEV" and v["statut"] == RE.HORS_DOMAINE for v in r["verifications"]):
                                hors_libre.append(tr)
            R = C.recherche()
            for k, z in enumerate(zones):                        # la flèche de service, à titre d'information : la plus grande de
                # chaque zone, EXACTE (le chercheur d'extrêmes, lot DH, K7.1 : la grille, les sections et les racines de la rotation,
                # même quand elle s'annule au bout d'un intervalle) ; à égalité, la plus à gauche
                if co["fleche"] is not None and k not in co["fleche"]:      # (une disposition : les zones dont elle donne la flèche)
                    continue
                fz, xz, f = R.max_abs("f", z["x1"], z["x2"], grille)
                if f:                                            # (nulle sur toute la zone : rien à rapporter)
                    lus.append((z["L_ref"] / fz, xz, len(combs), f, co["nom"], z))
        enveloppe_diagrammes("historique", combs)
        comprimee["historique"] = any(C.N > EPS for C in combs)
        fleche = _fleche_retenue(lus)                            # le plus petit L/f, chaque zone à sa longueur
        fleche["valeur"] *= 1e3                                  # mm
        fleche["rapport"] = fleche["L_ref"] * 1e3 / abs(fleche["valeur"]) if fleche["valeur"] else None
        statique["fleche"] = fleche
        res = env.rendre()
        if hors_libre and res["statut"] == RE.OK:
            # (contre-vérification du lot C) le déversement d'un débord hors domaine ne se perd pas quand la travée gouverne
            res["statut"] = RE.HORS_DOMAINE
        return res

    avis = _avis_longueurs(b, trs)               # une donnée commune : dite UNE fois, sous la première méthode qui la lit
    avis_d = _avis_debord(b, trs)                # (la méthode ELS lit L_d du débord ; l'Eurocode 3, L_cr sous compression)
    d_un_bloc = b["combinaisons"]["exploitation_bloc"] and DI.d_un_bloc(b)
    for nom, calcul, norme in (("historique", historique, HI.NORME), ("ec3", ec3, EC.NORME)):     # TOUJOURS les deux (brief § 0, § 9)
        try:
            methodes[nom] = calcul()
            if d_un_bloc:
                methodes[nom]["hypotheses"].append(DI.MOT_BLOC)
            if comprimee[nom]:
                methodes[nom]["alertes"] += avis
                avis = []                        # (l'autre méthode lit la même longueur : pas de redite)
            if avis_d and (nom == "historique" or comprimee[nom]):
                methodes[nom]["alertes"] += avis_d
                avis_d = []
        except RE.Refus as e:                    # (un ψ₀ à fournir : « bloqué », jamais « non couvert » ni une exception)
            methodes[nom] = _refusee(nom, norme, str(e), CO.statut_refus(e))
    # les sections critiques pour le dessin : les points demandés et les racines du moment (combinaisons ELU)
    statique["sections"] = sorted([{"x": x, "genre": "point"} for x in b.get("points") or []]
                                  + [{"x": x, "genre": "racine"} for x in sorted(racines)], key=lambda p_: p_["x"])
    return {"statique": statique, "methodes": methodes, "ame": AME.chargee(b, s, cas, sols, N_cas, pts, dispositions),
            "longueurs": _longueurs_rendues(b, axes)}


def nommer_dimensions_saisies(out: Dict, s: Dict) -> None:
    """(lot DH, étape 4, P11 — vérification du plan, constat C1 ; décision du bureau du 19/12/2026) Le moteur NOMME les
    termes de ses formules qui SONT une dimension saisie d'un PRS (``prs.dimensions_saisies`` : ses plats, sa gorge, sa
    hauteur) : chacun porte les décimales de la saisie (« decimales »), que la fenêtre de l'écran et la note écrivent
    (``ecriture.decimales_terme``) — « A_v,z = η·h_w·t_w = 1,2 × 278,725 × 7,1 », jamais « 278,73 » ni « 278,7 ». En
    mm, et en cm dans les formules de la méthode ELS (la dimension divisée par 10, une décimale de plus). Une section du
    catalogue n'a rien à nommer : ses formules ne changent pas."""
    dims = PR.dimensions_saisies(s)
    if not dims:
        return
    par_unite = {"mm": dims, "cm": {v / 10.0: d + 1 for v, d in dims.items()}}
    for x in list(out["methodes"].values()) + [out["ame"]]:
        for f in x.get("calcul") or ():
            for t in f.get("termes") or ():
                v = t.get("valeur")
                d = par_unite.get(t.get("unite"), {})
                if isinstance(v, (int, float)) and not isinstance(v, bool) and v in d:
                    t["decimales"] = d[v]


def verifier(barre: Dict) -> Dict:
    """La barre vérifiée : {"barre" (relue), "profil", "masse" (kg/m), "poids_propre" (kN/m : celui que la barre chargée
    compte — acier/barre/statique.poids_propre ; l'écran le lit, il ne le recalcule pas), "avec_poids_propre" (efforts imposés
    seulement : les efforts vérifiés, de service et de calcul, quand un interrupteur y ajoute le poids propre ; sinon None),
    "statique" (None en efforts imposés),
    "longueurs" (de flambement, celles qui sont prises), "methodes": {"historique": …, "ec3": …} (la forme de
    acier/barre/resultat.py ; en barre chargée, chaque vérification dit sa combinaison et son lieu), "ame" (la même
    forme : l'âme selon l'EN 1993-1-5, toujours calculée, avec la décision de chaque raidisseur — acier/barre/ame.py),
    "statut" (le plus défavorable des deux méthodes et de l'âme : nok, bloqué, non couvert, hors domaine, ok),
    "comparaison" (acier/barre/comparaison.py)}. Les DEUX méthodes sont toujours calculées (brief § 0 et § 9) :
    ``barre["methodes"]`` (les anciennes notes) ne décide plus du calcul ; ce qu'une note IMPRIME est la clé de la note
    ``impression`` (api_web/profil.py)."""
    MC.oublier()                # (27/12/2026) la mémoire des M_cr ne passe pas d'une barre à l'autre : acier/barre/mcr.oublier
    b = EN.normaliser(barre)
    s = section_de(b)
    out = _efforts_imposes(b, s) if b["mode"] == "efforts" else _chargee(b, s)
    ec = out["methodes"].get("ec3")
    if ec and s.get("forme") == "I" and not AME.AM.est_soude(s):       # brief § 8.3, point 8 : un laminé dont le CISAILLEMENT
        # gouverne — V_pl,Rd ne passe pas (le remède dit), ou E-Vz a le plus fort taux de l'Eurocode 3 et de l'âme (À VÉRIFIER :
        # « gouverne » lu ainsi) — un raidisseur n'y peut rien ; sans force concentrée sur l'âme (aucun lieu), pas de question de
        # raidisseur : rien n'est dit tant qu'il passe
        autres = [x["taux"] for r_ in (ec, out["ame"]) for x in r_["verifications"] if x["id"] != "E-Vz" and x["taux"] is not None]
        for v in ec["verifications"]:
            if v["id"] == "E-Vz" and v["statut"] == RE.NOK:
                v["messages"].append(AME.AM.MOT_CISAILLEMENT)
            elif v["id"] == "E-Vz" and out["ame"]["lieux"] and v["taux"] is not None and v["taux"] >= max(autres, default=0.0):
                v["messages"].append(AME.AM.MOT_CISAILLEMENT_GOUVERNE)
    nommer_dimensions_saisies(out, s)
    statuts = [r["statut"] for r in out["methodes"].values()] + [out["ame"]["statut"]]
    statut = RE.pire_statut(statuts)
    out.update({"barre": b, "profil": s["nom"], "masse": s.get("masse"), "poids_propre": ST.poids_propre(s), "statut": statut,
                "comparaison": CP.comparer(out["methodes"], out["ame"])})
    return out

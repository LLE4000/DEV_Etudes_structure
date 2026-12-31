# -*- coding: utf-8 -*-
"""Pipeline de vérification (§ 8 de l'étude) : charges → répartiteurs →
charges par élément → efforts → taux ; balayage de position ;
dimensionnement d'une filière par parcours du catalogue.

Le résultat est un dictionnaire sérialisable (JSON), ce qui permet de
figer des cas de référence. Chaque vérification porte sa famille, l'objet
vérifié, l'effet E, la résistance R, le taux et la méthode en toutes
lettres. Les statuts : ``ok``, ``attention`` (≥ seuil_attention),
``nok`` (> seuil_defaut), ``info`` (ligne d'information, P-11),
``non_verifie`` (paramètre à transcrire absent), ``refus`` (donnée
manquante ou situation hors périmètre : rien n'est calculé).

Une ligne « non_verifie » qui empêche de conclure (une valeur du fournisseur
que le calcul demande) porte ``a_verifier=True`` ; le résultat les rend sous
``a_verifier`` et le cas n'est plus « ok » tout court (24/12/2026).
"""
import copy
import math
from typing import Dict, List, Optional, Sequence, Tuple

from acier.formats import F, nb

from . import diffusion as DF
from . import ecriture as EC
from . import repartiteurs as RP
from . import repartiteurs_bois as RB
from . import resistances as RS
from .bibliotheque import CLASSES_BOIS
from .modele import (Hourdis, DalleBA, Predalle, Empreinte, ChargeLineaire, ChargeSurfacique,
                     Engin, Plateau, Filiere, EN_TRAVERS, HOURDIS, RD, POSES, TOLERANCE_LARGEUR,
                     KN_PAR_KG, GAMMA_S, CONTACT_MIN)
from .modele import emprise_appui, recouvrement
from .parametres import Parametres, DEFAUT

OK, ATTENTION, NOK, INFO, NON_VERIFIE, REFUS = "ok", "attention", "nok", "info", "non_verifie", "refus"
ORDRE = {OK: 0, INFO: 0, NON_VERIFIE: 1, ATTENTION: 2, NOK: 3, REFUS: 4}
LOCAL_DALLE = ("pression localisée", "poinçonnement", "poinçonnement au nu")      # les effets locaux d'une dalle, dans l'ordre de leurs lignes


class Refus(Exception):
    """Situation hors périmètre ou donnée manquante : le calcul s'arrête
    et le message dit quoi faire."""


# ---------------------------------------------------------------- utilitaires
def _statut(taux: Optional[float], p: Parametres) -> str:
    if taux is None:
        return NON_VERIFIE
    if taux > p.seuil_defaut:
        return NOK
    if taux >= p.seuil_attention:
        return ATTENTION
    return OK


def _verif(famille, objet, E, R, taux, methode, p, statut=None, **extra) -> Dict:
    d = {"famille": famille, "objet": objet, "E": E, "R": R, "taux": taux,
         "statut": statut or _statut(taux, p), "methode": methode}
    d.update(extra)
    return d


def _empreintes(charges: Sequence, p: Parametres) -> List[Empreinte]:
    """Toutes les charges ramenées à des empreintes (les gabarits sans
    charge et les angles non droits sont des refus)."""
    out: List[Empreinte] = []
    for c in charges:
        if isinstance(c, Empreinte):
            out.append(c)
        elif isinstance(c, Engin):
            if not c.gabarit.charges_renseignees():
                manquants = [a.nom for a in c.gabarit.appuis if a.P <= 0]
                raise Refus(f"Engin « {c.ref} » : charge par appui non renseignée ({', '.join(manquants)}) — "
                            "à relire sur le tableau de stabilité du constructeur.")
            out.extend(c.empreintes())
        elif isinstance(c, ChargeLineaire):
            out.extend(c.discretiser(p.pas_lineaire))
        elif isinstance(c, ChargeSurfacique):
            out.extend(c.discretiser(p.pas_surfacique))
        else:
            raise TypeError(f"Charge inconnue : {type(c).__name__}")
    refs = [e.ref for e in out]
    if len(set(refs)) != len(refs):
        raise Refus("Deux charges portent la même référence : " + ", ".join(sorted({r for r in refs if refs.count(r) > 1})))
    return out


def _sur_le_plancher(x: float, y: float, plancher) -> bool:
    """Le point est sur le plancher, bords compris, à 1e-9 m près : un pied en 4,35 + 2,35 m est sur l'appui d'une portée de 6,70 m
    (l'arrondi de la machine le refusait : la dernière position d'un balayage était perdue, 24/12/2026)."""
    return -1e-9 <= x <= plancher.L + 1e-9 and -1e-9 <= y <= plancher.B + 1e-9


def _dans_le_plancher(e: Empreinte, plancher) -> None:
    if not _sur_le_plancher(e.x, e.y, plancher):
        # (27/12/2026, réunion de l'étape 5 — règle du signe) la position par la règle des mètres (``ecriture.metres`` : « x = −20,00 m »)
        raise Refus(f"Charge « {e.ref} » hors du plancher (x = {EC.metres(e.x)} m, y = {EC.metres(e.y)} m).")


def _verifs_bois(famille: str, objet: str, lignes: List[Dict], p: Parametres) -> List[Dict]:
    """Les vérifications propres au bois d'un répartiteur (``repartiteurs_bois`` : écrasement, cisaillement), chacune sous son
    ``critere`` ; sans taux, la ligne dit ce qui n'est pas vérifié."""
    out = []
    for li in lignes:
        E, R = li["E"], li["R"]
        out.append(_verif(famille, objet, E, R, E / R if R else None, p=p, unite="N/mm²", **{k: v for k, v in li.items() if k not in ("E", "R")}))
    return out


# ---------------------------------------------------------------- régime 1 : plateaux
BOIS_MASSIF = "bois massif : c ≤ t dans les deux sens, le sens du fil n'est pas connu"


def _appliquer_plateau(e: Empreinte, pl: Plateau, p: Parametres) -> Tuple[Dict, List[Dict]]:
    """L'empreinte élargie à l'aire efficace du plateau, et les vérifications
    du plateau. Dimensions en m dans la charge, en mm dans la règle c."""
    verifs = []
    a_mm, b_mm = e.a * 1e3, e.b * 1e3
    # Audit du 28/11/2026 (F2, PL-E02) : un plateau décalé (dx, dy) ne déplace PAS la charge — la résultante de la
    # pression qu'il transmet passe sous la semelle (équilibre du plateau, étude § 5.1 « seule la résultante compte ») ;
    # il ne fait qu'offrir moins de tôle d'un côté. L'aire efficace reste centrée sur la semelle, dans la partie du
    # plateau symétrique autour d'elle : A − 2|dx| × Bp − 2|dy|. Une semelle qui sort du plateau est un refus.
    dx_mm, dy_mm = abs(pl.dx) * 1e3, abs(pl.dy) * 1e3
    if pl.A >= a_mm - 1e-9 and pl.Bp >= b_mm - 1e-9 and (dx_mm > (pl.A - a_mm) / 2 + 1e-6 or dy_mm > (pl.Bp - b_mm) / 2 + 1e-6):
        # (lot DH, K5.3c : le décalage SAISI se relit tel que saisi ; la borne, calculée, garde deux décimales)
        raise Refus(f"Plateau « {pl.nom} » sous « {e.ref} » : la semelle sort du plateau décalé (Δx = {EC.saisie(pl.dx, 2)} m, "
                    f"Δy = {EC.saisie(pl.dy, 2)} m ; au plus ±{F((pl.A - a_mm) / 2e3, 2)} m en x et ±{F((pl.Bp - b_mm) / 2e3, 2)} m en y).")
    A_u, B_u = pl.A - 2.0 * dx_mm, pl.Bp - 2.0 * dy_mm
    if pl.rigide_declare:
        a_eff, b_eff = A_u, B_u
        pres = e.P_dyn * 1e3 / (a_eff * b_eff)
        # une plaque déclarée rigide se prend AVEC la pression que son fournisseur publie (étude § 5.1) : sans elle, rien ne dit
        # qu'elle étale la charge — la ligne le dit, le cas n'est pas conforme, et elle n'est pas un répartiteur efficace d'un
        # hourdis (24/12/2026 : elle comptait entière sans un mot, la règle que suivent un madrier ou un panneau sans f)
        detail = {"c": None, "part_efficace": 1.0, "complet": pl.p_adm_declare is not None, "p": pres}
        methode = "plaque déclarée rigide par le fournisseur : aire efficace = plaque entière"
        if pl.p_adm_declare is not None:
            verifs.append(_verif("plateau", f"{pl.nom} sous {e.ref}", pres, pl.p_adm_declare,
                                 pres / pl.p_adm_declare, "pression sous la plaque ≤ pression admissible publiée", p,
                                 unite="N/mm²", R_saisie=True))
        else:
            verifs.append(_verif("plateau", f"{pl.nom} sous {e.ref}", pres, None, None, "pression sous la plaque non vérifiée, "
                                 "valeur du fournisseur à renseigner", p, statut=NON_VERIFIE, unite="N/mm²", a_verifier=True))
    else:
        if pl.f is None:
            raise Refus(f"Plateau « {pl.nom} » : résistance de flexion f absente — à renseigner avec sa source "
                        "(fy/γM0 pour l'acier, f_m,d pour le bois ou l'OSB).")
        # la bande plastique est une vérification ELU de l'acier : pression γQ·P sous l'aire efficace (P-2). Un bois MASSIF ne porte
        # presque pas en travers de son fil, dont le sens n'est pas saisi : c ≤ t dans les deux sens, la diffusion à 45° dans
        # l'épaisseur (24/12/2026 ; la règle de l'acier, égal dans les deux sens, étalait autant partout)
        massif = pl.materiau in CLASSES_BOIS
        ae = RP.aire_efficace(p.gamma_Q * e.P_dyn * 1e3, a_mm, b_mm, A_u, B_u, pl.t, pl.f, c_lim=pl.t if massif else math.inf)
        if dx_mm or dy_mm:
            ae = dict(ae, part_efficace=ae["a_eff"] * ae["b_eff"] / (pl.A * pl.Bp))
        a_eff, b_eff = ae["a_eff"], ae["b_eff"]
        pres = e.P_dyn * 1e3 / (a_eff * b_eff)           # pression de SERVICE sous l'aire efficace (affichage, membrure)
        # P-5 demande un plateau que sa flexion ne limite pas : une tôle qui travaille entière, un bois massif qui étale de toute son
        # épaisseur — le bois qui dépasse a + 2t ne sert à rien, il ne rend pas le plateau moins bon (relecture du 24/12/2026 : un
        # C24 de 300 × 300 × 75 passait, le même de 310 × 310 « exigeait un répartiteur »)
        detail = dict(ae, efficace=ae["c"] >= ae["c_max"] - 1e-9)
        methode = ("bande efficace c = t·√(f/(3·p_Ed)) de chaque côté de l'empreinte (EN 1993-1-8 §6.2.5, "
                   f"distribution plastique, p_Ed = γ_Q·P / aire avec γ_Q = {nb(p.gamma_Q)}) ; aire efficace (a + 2c)·(b + 2c)"
                   + (f" ; {BOIS_MASSIF}" if massif else ""))
        verifs.append(_verif("plateau", f"{pl.nom} sous {e.ref}", ae["c"], ae["c_max"],
                             None, methode, p, statut=INFO, unite="mm", part_efficace=ae["part_efficace"],
                             complet=ae["complet"], a_eff=a_eff, b_eff=b_eff, pression=pres, **({"massif": True} if massif else {})))
        verifs.extend(_verifs_bois("plateau", f"{pl.nom} sous {e.ref}", RB.ecrasement_plateau(pl, a_mm, b_mm, e.P_dyn, p.gamma_Q), p))
    patch = {"ref": e.ref, "x": e.x, "y": e.y, "a": a_eff / 1e3, "b": b_eff / 1e3,
             "P": e.P_dyn, "P_service": e.P, "phi": e.phi, "via": "plateau", "repartiteur": pl.nom,
             "pression": pres, "complet": detail["complet"], "origine": e.origine,
             **({"efficace": True} if detail.get("efficace") and not detail["complet"] else {})}
    return patch, verifs


# ---------------------------------------------------------------- régime 2 : filières
def _appliquer_filiere(fil: Filiere, portees: List[Empreinte], plancher, p: Parametres) -> Tuple[List[Dict], List[Dict], Dict]:
    """Les réactions de la filière deviennent des charges sur les éléments ;
    vérifications de la filière (flexion) et équilibre."""
    els = plancher.elements()
    s0, s1 = fil.axe()
    if s0 < -1e-9 or s1 > (plancher.B if fil.orientation == EN_TRAVERS else plancher.L) + 1e-9:
        raise Refus(f"Filière « {fil.nom} » dépasse le plancher.")
    patches, verifs = [], []
    if fil.orientation == EN_TRAVERS:
        charges = []
        for e in portees:
            if not (s0 - 1e-6 <= e.y <= s1 + 1e-6):
                raise Refus(f"Charge « {e.ref} » hors de la filière « {fil.nom} ».")
            # audit du 28/11/2026 (F1) : la charge doit aussi être SUR la filière en x. Son AXE, pas un bord de sa semelle
            # (24/12/2026) : hors du profilé, l'étançon n'y tient pas, et le taux ne bougeait plus quand la charge s'éloignait
            if abs(e.x - fil.x) > fil.b_semelle / 2 + 1e-6:
                raise Refus(f"Charge « {e.ref} » hors de la filière « {fil.nom} » (charge en x = {EC.saisie(e.x, 2)} m, filière en "
                            f"x = {EC.saisie(fil.x, 2)} m).")
            charges.append((min(max(e.y - s0, 0.0), fil.longueur), e.P_dyn))
        # la résultante des réactions passe sous celle des charges, pas sous l'axe du profilé (relecture du 24/12/2026) : un étançon posé
        # à côté de l'axe charge le plancher LÀ, par la partie de la semelle symétrique autour de lui (la règle d'un plateau décalé)
        total = sum(P for _, P in charges)
        ecart = sum(e.P_dyn * (e.x - fil.x) for e in portees) / total if total > 0 else 0.0
        ecart = ecart if abs(ecart) > 1e-9 else 0.0
        x_R, larg = fil.x + ecart, max(fil.b_semelle - 2 * abs(ecart), CONTACT_MIN)
        appuis, infos = [], []
        for e in els:
            lo, hi = max(s0, e.y0), min(s1, e.y1)
            if hi - lo > 1e-6:
                s = 0.5 * (lo + hi) - s0
                k = plancher.raideur(e.index, x_R)
                appuis.append((s, k))
                infos.append((e, lo, hi))
        res = RP.poutre_sur_ressorts(fil.EI, fil.longueur, appuis, charges)
        for (e, lo, hi), (s, R) in zip(infos, res["reactions"]):
            if R <= 1e-9:
                continue                       # un élément soulevé ne reçoit rien (ressort unilatéral : voir la note)
            patches.append({"ref": f"{fil.nom}→{e.nom}", "x": x_R, "y": 0.5 * (lo + hi), "a": larg,
                            "b": hi - lo, "P": R, "P_service": R, "phi": 1.0, "via": "filiere",
                            "repartiteur": fil.nom, "pression": R * 1e3 / (larg * 1e3 * (hi - lo) * 1e3),
                            "complet": True, "origine": fil.nom})
        methode = ("poutre d'Euler sur appuis élastiques, un ressort par élément k = 3·E·I·L/(a²(L − a)²), "
                   "méthode des déplacements ; les réactions sont les charges des éléments")
        vf = RP.verifier_filiere(res, fil.W_el, fil.fy, fil.gamma_M0, p.gamma_Q)
        # (E est l'effort de CALCUL, γ_Q compris, comme partout : taux = E/R ; la valeur de service, à part — 24/12/2026)
        verifs.append(_verif("filiere", fil.nom, p.gamma_Q * vf["M_Ed_service"], vf["M_Rd"], vf["taux"],
                             f"flexion de la filière (ELU) : γ_Q·M_max ≤ W_el·f_y/γ_M0, γ_Q = {nb(p.gamma_Q)} sur les charges de "
                             "chantier ; poids propre de la filière négligé", p, unite="kN·m", E_service=vf["M_Ed_service"],
                             reactions=[(round(s + s0, 4), R) for s, R in res["reactions"]], souleve=[
                                 e.nom for (e, _, _), (_, R) in zip(infos, res["reactions"]) if R < -1e-9],
                             **({"ecart": ecart, "larg": larg} if ecart else {})))
        if any(R < -1e-9 for _, R in res["reactions"]):
            verifs.append(_verif("filiere", fil.nom, None, None, None,
                                 "un ressort tire (élément soulevé) : le modèle linéaire n'est plus exact, "
                                 "allonger ou raccourcir la filière", p, statut=NON_VERIFIE))
        return patches, verifs, {"nom": fil.nom, "orientation": fil.orientation, "resolution": res, "methode": methode}
    # dans le sens porteur : la charge doit être SUR la filière, par son axe (audit du 28/11/2026, F1 : ni x ni y n'étaient contrôlés, la
    # charge partait en y = fil.y)
    for e in portees:
        if not (s0 - 1e-6 <= e.x <= s1 + 1e-6) or abs(e.y - fil.y) > fil.b_semelle / 2 + 1e-6:
            raise Refus(f"Charge « {e.ref} » hors de la filière « {fil.nom} » (charge en x = {EC.saisie(e.x, 2)}, y = {EC.saisie(e.y, 2)} m ; "
                        f"filière de x = {F(s0, 2)} à {F(s1, 2)} m, en y = {EC.saisie(fil.y, 2)} m).")
    # second audit (24/12/2026, BOIS-02) : chaque charge garde SA place pour la flexion et le tranchant du plancher. L'étaler
    # uniformément sur toute la longueur (l'hypothèse rigide d'avant) supposait que le profilé porte P·l/8 — 54 kN·m pour une
    # IPE 80 qui en vaut 4,7 — et divisait par deux le moment du plancher. La filière n'étale que l'effet LOCAL, sur a + 2c.
    M_Rd = RP.verifier_filiere({"M_max": 0.0}, fil.W_el, fil.fy, fil.gamma_M0, p.gamma_Q)["M_Rd"]
    methode = ("filière dans le sens porteur : elle ne répartit pas la flexion du plancher, la charge garde son abscisse ; elle n'étale que "
               "l'effet local, sur a + 2c (c : la console que porte le profilé, p·c²/2 ≤ W_el·f_y/γ_M0, p = γ_Q·P/(a + 2c))")
    for e in portees:
        demi_a, demi_b = fil.autour(e)              # (ce que la filière porte de la semelle, symétrique autour de l'axe de la charge)
        if min(demi_a, demi_b) <= 1e-6:
            raise Refus(f"Charge « {e.ref} » hors de la filière « {fil.nom} » : son axe (x = {EC.saisie(e.x, 2)}, y = {EC.saisie(e.y, 2)} m) "
                        "n'est pas sur le profilé.")
        c_max = min(e.x - s0, s1 - e.x) - demi_a
        c = min(RP.console_filiere(p.gamma_Q * e.P_dyn, 2 * demi_a, M_Rd), c_max)
        a_eff, b_eff = 2 * (demi_a + c), 2 * demi_b
        patches.append({"ref": f"{fil.nom} ({e.ref})", "x": e.x, "y": e.y, "a": a_eff, "b": b_eff,
                        "P": e.P_dyn, "P_service": e.P, "phi": e.phi, "via": "filiere",
                        "repartiteur": fil.nom, "pression": e.P_dyn * 1e3 / (a_eff * 1e3 * b_eff * 1e3),
                        "complet": True, "origine": fil.nom})
        verifs.append(_verif("filiere", f"{fil.nom} sous {e.ref}", c * 1e3, c_max * 1e3, None, methode, p, statut=INFO, unite="mm",
                             a=2e3 * demi_a, a_eff=1e3 * a_eff, F_d=p.gamma_Q * e.P_dyn, M_Rd=M_Rd))
    return patches, verifs, {"nom": fil.nom, "orientation": fil.orientation, "resolution": None, "methode": methode}


def _sections(L: float, w: float, charges) -> List[float]:
    """Abscisses où le moment est évalué : les appuis, les charges et, entre deux charges, le point où l'effort
    tranchant de la combinaison s'annule (``w`` sa charge uniforme, ``charges`` = [(x, P)] ses charges concentrées) :
    le maximum de M y est EXACT (``DF.abscisses_moment_max``). Le maximum d'une somme de paraboles (charges réparties)
    et de triangles (charges concentrées) tombe ENTRE la charge et la mi-portée : ne regarder que ces deux points
    sous-estimait M_Ed d'environ 1 % pour une roue à 2 m d'un appui de 7,20 m — défaut NON CONSERVATIF trouvé le
    02/11/2026 en préparant la validation croisée ; le pas L/60 qui l'a suivi laissait encore jusqu'à w·(L/120)²/2
    (+0,028 %) entre deux de ses points — remplacé par le zéro de V (lot DH, 16/12/2026)."""
    return DF.abscisses_moment_max(L, w, charges)


# ---------------------------------------------------------------- efforts : hourdis
def _pc(x: float) -> str:
    """Une part en pour cent, écrite à la française (« 70 % »)."""
    return f"{F(x * 100, 0)}\u00a0%"


def _texte_tranchant_p3(ptr: float, n_partage: int, n_entier: int) -> str:
    """Ce que P-3 a fait du tranchant des charges concentrées (méthode des lignes « tranchant »). Une part 1 garde le
    texte d'origine (cas gelés) ; une part < 1 dit ce qui est parti aux voisins, et la charge restée entière faute de
    voisin qui reçoive une part (audit du 28/11/2026, PL-E19 : « sans partage » s'écrivait même quand 30 % partaient)."""
    if ptr >= 1.0:
        return (f" ; tranchant : {_pc(ptr)} de la réaction d'appui de chaque charge concentrée sur l'élément chargé, sans partage "
                "par les joints")
    if n_partage and not n_entier:
        return (f" ; tranchant : {_pc(ptr)} de la réaction d'appui de chaque charge concentrée sur l'élément chargé, les "
                f"{_pc(1 - ptr)} restants aux voisins selon les parts de l'annexe C")
    if n_entier and not n_partage:
        return (f" ; tranchant : part {_pc(ptr)} demandée, mais aucun voisin ne reçoit de part de l'annexe C : la réaction "
                "d'appui de chaque charge concentrée reste entière (100 %) sur l'élément chargé")
    return (f" ; tranchant : {_pc(ptr)} de la réaction d'appui sur l'élément chargé et {_pc(1 - ptr)} aux voisins quand l'annexe C "
            "leur donne une part ; 100 % sur l'élément chargé sinon")


ECART_TORSION = 0.05      # m : sans les âmes du hourdis, l'écart à l'axe au-delà duquel sa torsion est dite « non vérifiée »


def _tranchant_de_torsion(h: Hourdis, T: float) -> float:
    """L'effort tranchant (kN) que la torsion T (kN·m) ajoute dans l'âme extrême d'un hourdis : T·Σb_w/(2·b_w·(b − b_w)), le flux de Bredt
    (EN 1168 §4.3.3.2.2)."""
    b, bw, somme = h.ames["b"], h.ames["b_w"], h.ames["somme"]
    return T * somme / (2.0 * bw * (b - bw))


def _zone_fissuree(h: Hourdis, nom: str, concentrees: Sequence[float], w: float, flexion: List[Tuple[float, float]], tranchant: List[Tuple[float, float]],
                   torsion: List[Tuple[float, float]], res_h: Dict, p: Parametres) -> Optional[Dict]:
    """La ligne « zone fissurée » d'un hourdis (second audit, 24/12/2026, BOIS-03) : V_Rd du catalogue vaut en zone NON fissurée. Sous une charge
    concentrée (``concentrees`` : leurs abscisses) qui fissure l'élément (M_Ed > M_lim) là où l'effort tranchant compte encore (V_Ed > V_lim), il
    faut la valeur du fabricant. ``w``, ``flexion``, ``tranchant``, ``torsion`` : les charges de CALCUL de l'élément, [(x, γP)] et, d'un
    hourdis POSÉ sous une charge hors de son axe, [(x, γP·e)] — sa torsion s'ajoute à V_Ed dans l'âme extrême, ici comme aux appuis (BOIS-08 ;
    V_Ed était lu seul). None : aucune section n'est dans ce cas."""
    M_lim, V_lim = RS.limites_fissuration(res_h)
    pires = []
    for x in sorted(concentrees):
        M_x = DF.moment_uniforme(w, x, h.L) + sum(DF.moment_ponctuel(F_, xj, x, h.L) for xj, F_ in flexion)
        V_x = DF.tranchants_au_droit(w, tranchant, x, h.L)                       # juste avant la charge, juste après
        T_x = DF.tranchants_au_droit(0.0, torsion, x, h.L) if torsion else (0.0, 0.0)
        for V_, T_ in zip(V_x, T_x):
            V_ET = _tranchant_de_torsion(h, abs(T_)) if torsion else 0.0
            if M_x > M_lim and abs(V_) + V_ET > V_lim:
                pires.append((abs(V_) + V_ET, x, M_x, V_ >= 0, V_ET, abs(T_)))
    if not pires:
        return None
    E, x, M_x, vers_A, V_ET, T_x = max(pires)
    return _verif("zone_fissuree", nom, E, None, None, "tranchant en zone fissurée non vérifié, V_Rd,c à demander au fabricant", p, statut=NON_VERIFIE,
                  a_verifier=True, unite="kN", x=x, cote="A" if vers_A else "B", M_Ed=M_x, M_lim=M_lim, V_lim=V_lim,
                  **({"V_ET": V_ET, "T_Ed": T_x} if V_ET > 0 else {}))


def _torsion_posee(h: Hourdis, nom: str, hors_axe: List[Tuple[str, float, float, float, float]], w: float, tranchant: List[Tuple[float, float]],
                   res_h: Dict, p: Parametres) -> Optional[Dict]:
    """La ligne « torsion » d'un hourdis POSÉ (joints non remplis) : une charge hors de l'axe de l'élément le tord, et l'effort
    tranchant de cette torsion s'ajoute à V_Ed dans l'âme extrême — EN 1168 §4.3.3.2.2, V_Ed + T_Ed·Σb_w/(2·b_w·(b − b_w)) ≤ V_Rd
    (le flux de Bredt), b_w l'âme extrême, Σb_w la somme des âmes, b la largeur, à l'axe neutre. ``hors_axe`` : [(ref, x, P, e, γ)],
    e l'écart SIGNÉ (m) à l'axe du centre de ce que l'élément porte, γ le coefficient de cette charge (γQ ; γG pour le poids d'un
    répartiteur) ; ``w``, ``tranchant`` [(x, γP)] : les charges de calcul de V_Ed. Jugée aux appuis ET des deux côtés de chaque charge : entre deux
    charges d'écarts opposés, la torsion est plus forte qu'aux appuis (relecture du 24/12/2026) ; ``x``, ``apres`` : la section, quand ce n'est pas
    un appui. Clavetés ou chapés, les joints reprennent la torsion : pas de ligne. None si rien ne tord l'élément (second audit,
    24/12/2026, BOIS-08)."""
    L, torsion = h.L, [(x, g * P * ec) for _, x, P, ec, g in hors_axe]
    sections = [(0.0, 0), (L, 1)] + [(x, k) for x in sorted({x for x, _ in torsion if 0.0 < x < L}) for k in (0, 1)]        # k : juste avant, juste après
    T = [abs(DF.tranchants_au_droit(0.0, torsion, x, L)[k]) for x, k in sections]
    if h.ames is None:
        # l'écart moyen des charges, chacune comptée pour ce que la section en reçoit
        recu = [sum(abs(DF.tranchants_au_droit(0.0, [(xj, g * P)], x, L)[k]) for _, xj, P, _, g in hors_axe) for x, k in sections]
        ecart = max((t / r for t, r in zip(T, recu) if r > 0), default=0.0)
        if ecart <= ECART_TORSION + 1e-9:
            return None
        return _verif("torsion", nom, None, None, None, "torsion non vérifiée (hourdis posé, charge hors de son axe), épaisseurs des âmes à "
                      "demander au fabricant", p, statut=NON_VERIFIE, a_verifier=True, ecart=ecart)
    if max(T) < 1e-6:
        return None
    V_ = [DF.tranchants_au_droit(w, tranchant, x, L)[k] for x, k in sections]
    V_ET = [_tranchant_de_torsion(h, t) for t in T]
    E = [abs(v) + t for v, t in zip(V_, V_ET)]
    i, pire = 0 if E[0] >= E[1] else 1, max(range(len(E)), key=E.__getitem__)
    i = pire if E[pire] > E[i] * (1.0 + 1e-9) else i                    # (à égalité, l'appui)
    x, k = sections[i]
    return _verif("torsion", nom, E[i], res_h["V_adm"], E[i] / res_h["V_adm"], "tranchant et torsion d'un hourdis posé (EN 1168 §4.3.3.2.2) : "
                  "V_Ed + T_Ed·Σb_w/(2·b_w·(b − b_w)) ≤ V_Rd, aux appuis et de part et d'autre de chaque charge, T_Ed = Σ γ·P·e·(L − x)/L à l'appui, e "
                  "l'écart de la charge à l'axe de l'élément, b_w l'âme extrême et Σb_w la somme des âmes à l'axe neutre", p, unite="kN", R_saisie=True,
                  cote="A" if V_[i] >= 0 else "B", T_Ed=T[i], V_ET=V_ET[i], charges=hors_axe, **({"x": x, "apres": bool(k)} if i > 1 else {}))


def par_filiere_en_travers(pt: Dict, filieres: Sequence[Dict]) -> bool:
    """La charge du morceau ``pt`` passe-t-elle par une filière EN TRAVERS ? La filière l'a alors déjà partagée entre les
    éléments : chacun reçoit sa réaction sans nouvelle répartition, les parts de l'annexe C ne s'y ajoutent pas (étude § 4.2 :
    « Annexe C et filière ne se cumulent pas ») — second audit (24/12/2026, BOIS-20 : le cumul ôtait jusqu'à 18 % à
    l'élément chargé)."""
    return any(f["orientation"] == EN_TRAVERS and f["nom"] == pt["repartiteur"] for f in filieres)


def _poids_filiere(fil: Filiere, pts: List[Dict], plancher, p: Parametres) -> List[Dict]:
    """Le poids d'une filière (masse × longueur) là où elle porte : en travers, réparti sur les éléments qui reçoivent une réaction,
    selon la largeur qu'elle en couvre ; dans le sens porteur, réparti le long du profilé, par morceaux du pas des charges
    linéaires (ce qui dépasse la travée calculée n'y pèse pas)."""
    G, (s0, s1) = fil.masse * KN_PAR_KG * fil.longueur, fil.axe()
    if fil.orientation == EN_TRAVERS:
        # (sans réaction — une charge nulle —, elle pèse sur tout ce qu'elle couvre)
        bandes = [(pt["y"], pt["b"]) for pt in pts] or [(0.5 * (max(s0, e.y0) + min(s1, e.y1)), min(s1, e.y1) - max(s0, e.y0))
                                                        for e in plancher.elements() if min(s1, e.y1) - max(s0, e.y0) > 1e-6]
        couvert = sum(b for _, b in bandes)
        return [{"nom": fil.nom, "x": fil.x, "y": y, "b": b, "G": G * b / couvert} for y, b in bandes]
    n = max(1, math.ceil(fil.longueur / p.pas_lineaire - 1e-9))
    xs = [s0 + (k + 0.5) * fil.longueur / n for k in range(n)]
    return [{"nom": fil.nom, "x": x, "y": fil.y, "b": fil.b_semelle, "G": G / n} for x in xs if 0.0 <= x <= plancher.portee_calcul()]


def _efforts_hourdis(h: Hourdis, patches: List[Dict], p: Parametres, repartis=frozenset(), filieres: Sequence[Dict] = (),
                     poids: Sequence[Dict] = (), groupes: Sequence[Dict] = ()) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Efforts et taux de chaque élément d'un plancher de hourdis. ``repartis`` : les références des charges
    SURFACIQUES (stocks), dont les morceaux ne sont pas des charges locales au sens de P-5 ; ``filieres`` : celles qui
    portent une charge (``_appliquer_filiere``) ; ``poids`` : celui des répartiteurs, une part permanente (γG) qui reste sur
    l'élément qu'ils touchent (second audit, 24/12/2026, BOIS-22 : il n'était jamais compté) ; ``groupes`` : les charges dont les
    pressions sur la membrure se recouvrent (``_groupes``)."""
    els = h.elements()
    n = len(els)
    charges_el: Dict[int, List[Tuple[float, float, str]]] = {e.index: [] for e in els}     # (x, P, origine) flexion
    tranchant_el: Dict[int, List[Tuple[float, float]]] = {e.index: [] for e in els}
    concentrees: Dict[int, set] = {e.index: set() for e in els}       # abscisses des charges concentrées (un stock n'en est pas une)
    hors_axe: Dict[int, List[Tuple[str, float, float, float, float]]] = {e.index: [] for e in els}     # hourdis posés : (ref, x, P, écart à l'axe, γ)
    poids_el: Dict[int, List[Tuple[float, float, str]]] = {e.index: [] for e in els}       # (x, G, répartiteur)
    joints: Dict[int, float] = {}         # joint j (entre j et j+1) : force transmise
    verifs, locaux = [], []
    res_h = RS.resistance_hourdis(h, p.gamma_G, p.gamma_Q)
    gG, gQ = res_h["gamma_G"], res_h["gamma_Q"]

    def ecart_axe(i: int, y: float, b: float) -> float:
        """L'écart signé (m) à l'axe de l'élément ``i`` du centre de ce qu'il porte : la partie de l'empreinte qui le recouvre."""
        centre = 0.5 * (max(els[i].y0, y - b / 2) + min(els[i].y1, y + b / 2)) if b > 0 else y
        return centre - els[i].y_centre
    texte_membrure = ("pression sur la membrure supérieure ≤ pression locale admissible du fabricant"
                      + (" (diffusion à 45° dans la chape)" if h.chape else ""))
    n_partage = n_entier = 0              # P-3 : charges dont une part du tranchant est partie aux voisins, ou non
    for pt in patches:
        parts = DF.parts_levier(pt["y"], pt["b"], els)
        rep = h.repartition_active() and not par_filiere_en_travers(pt, filieres)
        for i, part in parts.items():
            Pi = pt["P"] * part
            if rep:
                shares = DF.parts_voisins(h.parts_annexe_C, i, n)
            else:
                shares = {i: 1.0}
            for j, sh in shares.items():
                charges_el[j].append((pt["x"], Pi * sh, pt["ref"]))
                if j != i:
                    for jj in range(min(i, j), max(i, j)):
                        joints[jj] = joints.get(jj, 0.0) + Pi * sh
            # P-3 : la part (1 − ptr) ne quitte l'élément chargé que vers des voisins qui REÇOIVENT une part de l'annexe C ;
            # sans eux (hourdis posés, parts absentes, « 0:1 », plancher d'un élément, voisins hors du plancher), la
            # réaction reste entière sur l'élément chargé. Audit du 28/11/2026 (F4, PL-E03) : (1 − ptr)·P n'était alors
            # porté par AUCUN élément — Σ réactions = 70 kN pour 100 kN (défaut connu du 07/11/2026, et sa variante).
            partage = any(j != i and sh > 0 for j, sh in shares.items())
            ptr = p.part_tranchant_element if partage else 1.0
            if p.part_tranchant_element < 1.0:
                n_partage, n_entier = n_partage + partage, n_entier + (not partage)
            tranchant_el[i].append((pt["x"], Pi * ptr))
            touches = {i}
            if ptr < 1.0:
                reste = 1.0 - shares.get(i, 0.0)
                for j, sh in shares.items():
                    if j != i and reste > 0:
                        tranchant_el[j].append((pt["x"], Pi * (1.0 - ptr) * sh / reste))
                        touches.add(j)
            if pt["P"] > 0.0 and pt.get("origine") not in repartis:
                for j in touches:
                    concentrees[j].add(pt["x"])
            if h.etat == POSES and Pi > 0.0:
                hors_axe[i].append((pt["ref"], pt["x"], Pi, ecart_axe(i, pt["y"], pt["b"]), gQ))
        # local : pression sur la membrure (P-5), à travers la chape s'il y en a une
        a_mm, b_mm = pt["a"] * 1e3, pt["b"] * 1e3
        if h.chape:
            a_mm += 2 * h.chape.epaisseur * 1e3
            b_mm += 2 * h.chape.epaisseur * 1e3
        pres = pt["P"] * 1e3 / (a_mm * b_mm)
        if h.p_loc_adm is not None:
            locaux.append(_verif("local", f"membrure sous {pt['ref']}", pres, h.p_loc_adm, pres / h.p_loc_adm, texte_membrure, p, unite="N/mm²",
                                 R_saisie=True))
        elif pt["via"] in ("plateau", "filiere") and (pt["complet"] or pt.get("efficace")):
            locaux.append(_verif("local", f"membrure sous {pt['ref']}", pres, None, None,
                                 "pression locale admissible non renseignée : non vérifiable, répartiteur présent",
                                 p, statut=NON_VERIFIE, unite="N/mm²"))
        elif pt["P"] <= 0.0 or pt.get("origine") in repartis:
            # audit du 28/11/2026 (PL-E05) : P-5 vise la charge LOCALE sous une semelle ; un morceau de stock (kN/m²) ou une
            # charge nulle n'exige pas de répartiteur — chaque morceau d'un stock rendait le cas « non conforme »
            pass
        else:
            locaux.append(_verif("local", f"membrure sous {pt['ref']}", pres, None, None,
                                 "pression locale admissible non renseignée et pas de répartiteur efficace : "
                                 "répartiteur exigé", p, statut=NOK, unite="N/mm²"))
    for g in groupes:
        locaux.append(_verif("local", f"membrure sous {g['ref']}", g["pression"], h.p_loc_adm, g["pression"] / h.p_loc_adm, texte_membrure, p,
                             unite="N/mm²", R_saisie=True, groupe=g["groupe"]))
    for g in poids:
        for i, part in DF.parts_levier(g["y"], g["b"], els).items():
            poids_el[i].append((g["x"], g["G"] * part, g["nom"]))
            if h.etat == POSES:
                # (deux tôles de même nom sont deux charges : chacune se nomme par l'appui qu'elle porte)
                dessus = next((pt["ref"] for pt in patches if pt["via"] == "plateau" and (pt["repartiteur"], pt["x"], pt["y"]) == (g["nom"], g["x"], g["y"])), None)
                hors_axe[i].append((f"{g['nom']} sous {dessus}" if dessus else g["nom"], g["x"], g["G"] * part, ecart_axe(i, g["y"], g["b"]), gG))
    elements = []
    for e in els:
        # P-2 : les efforts SOLLICITANTS comptent les poids propres (G : hourdis + chape + répartiteurs) et les
        # charges de chantier (Q : charges présentes + charges concentrées × φ), chacun avec son
        # coefficient — γG et γQ si la résistance est une valeur de calcul, 1 et 1 si elle est
        # une valeur admissible de service
        w_g = h.g_perm() * e.largeur            # kN/m, permanent
        w_q = h.q_presentes * e.largeur         # kN/m, charges déjà présentes (variable)
        g_e = [(x, G) for x, G, _ in poids_el[e.index]]
        # (le zéro de V est celui de la combinaison dont on prend le maximum — ses charges de FLEXION ; le tranchant
        #  vérifié, tranchant_el, porte la part P-3 et n'est pas la dérivée de ce moment)
        xs = _sections(h.L, gG * w_g + gQ * w_q, [(x, gQ * P) for x, P, _ in charges_el[e.index]] + [(x, gG * G) for x, G in g_e])
        M_max, x_M, M_G, M_Q = 0.0, h.L / 2, 0.0, 0.0
        for xs_ in xs:
            mg = DF.moment_uniforme(w_g, xs_, h.L) + sum(DF.moment_ponctuel(G, x, xs_, h.L) for x, G in g_e)
            mq = DF.moment_uniforme(w_q, xs_, h.L) + sum(DF.moment_ponctuel(P, x, xs_, h.L) for x, P, _ in charges_el[e.index])
            m = gG * mg + gQ * mq
            if m > M_max:
                M_max, x_M, M_G, M_Q = m, xs_, mg, mq
        VA, VB = (gG * (DF.tranchant_uniforme(w_g, h.L) + sum(DF.reactions_ponctuelle(G, x, h.L)[k] for x, G in g_e))
                  + gQ * (DF.tranchant_uniforme(w_q, h.L) + sum(DF.reactions_ponctuelle(P, x, h.L)[k] for x, P in tranchant_el[e.index]))
                  for k in (0, 1))
        V_max = max(VA, VB)
        # le moment de SERVICE (coefficients 1 : la fissuration, P-11) a SON maximum, au zéro de SON effort tranchant — pas
        # le moment de service au droit du maximum de calcul (lot DH, 16/12/2026 : M_G + M_Q en x_M ; le maximum de calcul
        # rendu exact l'a montré, 39,0 → 38,9 kN·m sur l'exemple hourdis, quand la grille au pas L/60 le cachait)
        ch_e = [(x, P) for x, P, _ in charges_el[e.index]]
        M_ser, x_ser, M_G_ser, M_Q_ser = 0.0, h.L / 2, 0.0, 0.0
        for xs_ in _sections(h.L, w_g + w_q, ch_e + g_e):
            mg = DF.moment_uniforme(w_g, xs_, h.L) + sum(DF.moment_ponctuel(G, x, xs_, h.L) for x, G in g_e)
            mq = DF.moment_uniforme(w_q, xs_, h.L) + sum(DF.moment_ponctuel(P, x, xs_, h.L) for x, P in ch_e)
            if mg + mq > M_ser:
                M_ser, x_ser, M_G_ser, M_Q_ser = mg + mq, xs_, mg, mq
        tM = M_max / res_h["M_adm"] if res_h["M_adm"] > 0 else math.inf
        tV = V_max / res_h["V_adm"] if res_h["V_adm"] > 0 else math.inf
        gouverne = "flexion" if tM >= tV else "tranchant"
        g_d = [(xj, gG * G) for xj, G in g_e]
        w_d, tranchant_d = gG * w_g + gQ * w_q, [(xj, gQ * P) for xj, P in tranchant_el[e.index]] + g_d          # les charges de calcul de V_Ed
        torsion = _torsion_posee(h, e.nom, hors_axe[e.index], w_d, tranchant_d, res_h, p) if hors_axe[e.index] else None
        if torsion and torsion["taux"] is not None and torsion["taux"] > max(tM, tV):
            gouverne = "torsion"
        elements.append({"nom": e.nom, "index": e.index, "y0": e.y0, "y1": e.y1, "M_max": M_max, "x_M": x_M,
                         "M_G": M_G, "M_Q": M_Q, "gamma_G": gG, "gamma_Q": gQ,
                         "M_ser": M_ser, "x_ser": x_ser, "M_G_ser": M_G_ser, "M_Q_ser": M_Q_ser,
                         "M_adm": res_h["M_adm"], "taux_M": tM, "V_A": VA, "V_B": VB, "V_max": V_max,
                         "V_adm": res_h["V_adm"], "taux_V": tV, "taux": torsion["taux"] if gouverne == "torsion" else max(tM, tV),
                         "gouverne": gouverne,
                         "charges": [(x, P, o) for x, P, o in charges_el[e.index]], "w": w_g + w_q, "w_g": w_g, "w_q": w_q,
                         # (lot DH, K5.3c : le moteur NOMME ce qui est une SAISIE — la résistance du catalogue d'un hourdis,
                         #  M_cr, p_adm du fabricant, une pression publiée — pour que l'écran et la note la relisent telle
                         #  que saisie ; une résistance de dalle, de filière, de joint se calcule)
                         "adm_saisie": True, **({"poids": poids_el[e.index]} if g_e else {})})
        verifs.append(_verif("flexion", e.nom, M_max, res_h["M_adm"], tM, res_h["methode"], p, unite="kN·m",
                             M_G=M_G, M_Q=M_Q, gamma_G=gG, gamma_Q=gQ, R_saisie=True))
        verifs.append(_verif("tranchant", e.nom, V_max, res_h["V_adm"], tV,
                             res_h["methode"] + _texte_tranchant_p3(p.part_tranchant_element, n_partage, n_entier),
                             p, unite="kN", gamma_G=gG, gamma_Q=gQ, R_saisie=True))
        if torsion:
            verifs.append(torsion)
        fissuree = _zone_fissuree(h, e.nom, concentrees[e.index], w_d, [(xj, gQ * P) for xj, P in ch_e] + g_d, tranchant_d,
                                  [(xj, g * P * ec) for _, xj, P, ec, g in hors_axe[e.index]] if h.ames else [], res_h, p)
        if fissuree:
            verifs.append(fissuree)
        if res_h["M_cr"] is not None and M_max > 0:
            verifs.append(_verif("fissuration", e.nom, M_ser, res_h["M_cr"], M_ser / res_h["M_cr"],
                                 "moment de SERVICE (coefficients 1) ≤ moment de fissuration du fabricant (information)", p,
                                 statut=INFO, unite="kN·m", R_saisie=True))
    # joints (P-15)
    for j, Fj in sorted(joints.items()):
        objet, Fd = f"joint {els[j].nom} | {els[j + 1].nom}", p.gamma_Q * Fj
        if p.joint_adm_kN_m is not None and p.joint_longueur_m is not None:
            cap = p.joint_adm_kN_m * p.joint_longueur_m
            verifs.append(_verif("joint", objet, Fd, cap, Fd / cap if cap > 0 else math.inf,
                                 f"effort transmis par le joint (parts annexe C) ≤ résistance admissible × longueur mobilisée, γ_Q = {nb(p.gamma_Q)} sur l'effort",
                                 p, unite="kN", E_service=Fj))
        else:
            verifs.append(_verif("joint", objet, Fd, None, None,
                                 "effort transmis par le joint (parts annexe C) : résistance du joint de l'EN 1168 à transcrire",
                                 p, statut=NON_VERIFIE, unite="kN", E_service=Fj))
    if res_h["note"]:
        verifs.append(_verif("hypothese", h.nom, None, None, None, res_h["note"], p, statut=INFO))
    if n_entier:
        verifs.append(_verif("hypothese", h.nom, None, None, None,
                             f"part du tranchant {_pc(p.part_tranchant_element)} demandée : aucun voisin ne reçoit de part de "
                             "l'annexe C pour " + ("une charge — sa" if n_entier == 1 else f"{n_entier} charges — leur")
                             + " réaction d'appui reste entière (100 %) sur l'élément "
                             "chargé", p, statut=INFO))
    return elements, verifs, locaux


# ---------------------------------------------------------------- efforts : dalle et prédalle
def _largeurs(d: DalleBA, pt: Dict, p: Parametres) -> Tuple[float, float, float, List[str]]:
    """(b_m, b_v,A, b_v,B) d'une charge sur une dalle, avec les plafonds. La portée est celle du CALCUL
    (``portee_calcul`` : l'entraxe des étais d'une prédalle étayée) — audit du 28/11/2026 (F3, PL-E01) : la borne
    0,8·l de t_y, le terme x·(1 − x/l) de b_m et la distance à l'appui B de b_v,B prenaient la portée entière,
    alors que la statique prenait l'entraxe des étais (b_v,B de 2,45 m au lieu de 0,65 m)."""
    notes = []
    L = d.portee_calcul()
    ty = DF.t_y(pt["b"], d.h1, d.h, L)
    if not d.armature_transversale_ok:
        notes.append("armature transversale < 20 % : pas de largeur efficace au-delà de t_y")
    bm = DF.b_m(ty, pt["x"], L, p.k_flexion_heft240 if d.armature_transversale_ok else None, d.B)
    bvA = DF.b_v(ty, pt["x"], d.B) if d.armature_transversale_ok else ty
    bvB = DF.b_v(ty, L - pt["x"], d.B) if d.armature_transversale_ok else ty
    if isinstance(d, Predalle):
        y0, y1 = pt["y"] - pt["b"] / 2, pt["y"] + pt["b"] / 2
        a_cheval = any(y0 < j < y1 for j in d.joints())
        if a_cheval:
            notes.append(f"charge « {pt['ref']} » à cheval sur un joint de prédalle")
        if not d.joints_armes or a_cheval:
            bm, bvA, bvB = min(bm, d.b_predalle), min(bvA, d.b_predalle), min(bvB, d.b_predalle)
            notes.append("largeur efficace plafonnée à la prédalle")
    return bm, bvA, bvB, notes


def geometrie_locale(d: DalleBA, pt: Dict) -> Tuple[float, float, Tuple[float, float]]:
    """(a0, b0, (e1, e2)) en mm de l'aire chargée d'une dalle pour les effets locaux : a0 le long de la portée, b0 en
    travers COUPÉE aux bords libres y = 0 et y = B (une semelle qui déborde de la dalle n'y porte pas), et les distances
    de son nu aux deux bords libres. Audit du 28/11/2026 (F6) : les effets locaux ignoraient la position de la charge."""
    lo_b, hi_b = pt["y"] - pt["b"] / 2, pt["y"] + pt["b"] / 2
    lo, hi = max(0.0, lo_b), min(d.B, hi_b)
    b = pt["b"] if (lo == lo_b and hi == hi_b) else max(hi - lo, 1e-6)
    return pt["a"] * 1e3, b * 1e3, (lo * 1e3, (d.B - hi) * 1e3)


def _aires_mm(d: DalleBA, aires: Sequence[Tuple[float, float, float, float]]) -> List[Tuple[float, float, float, float]]:
    """Des aires chargées (x0, x1, y0, y1) en mm, coupées aux bords libres comme celle d'une charge (``geometrie_locale``)."""
    return [(x0 * 1e3, x1 * 1e3, max(y0, 0.0) * 1e3, min(y1, d.B) * 1e3) for x0, x1, y0, y1 in aires]


def _coins(r: Tuple[float, float, float, float]) -> List[Tuple[float, float]]:
    """Les quatre coins d'une aire (x0, x1, y0, y1)."""
    return [(x, y) for x in r[:2] for y in r[2:]]


def effets_locaux_dalle(d: DalleBA, pt: Dict, p: Parametres) -> Tuple[Dict, Dict]:
    """Pression localisée (§6.7) et poinçonnement (§6.4) d'une charge (``pt`` : un morceau du moteur, ou plusieurs charges voisines
    ensemble, ``_ensemble``) sur une dalle, à l'ELU — la source unique de la ligne du moteur et de la fenêtre « Effets locaux »
    de l'écran."""
    a0, b0, bords = geometrie_locale(d, pt)
    fck = RS.resistance_dalle(d)["fck"]
    aire = contour = None
    if len(pt.get("aires", ())) > 1:
        aires = _aires_mm(d, pt["aires"])
        aire, contour = RS.aire_union(aires), RS.contour_groupe(RS.enveloppe([c for r in aires for c in _coins(r)]), d.d * 1e3, d.B * 1e3)
    pl = RS.pression_localisee_Rd(a0, b0, d.h * 1e3, fck, p.gamma_c, p.alpha_cc, bord_mm=min(bords), aire_mm2=aire)
    pl["borne_bord"] = pl["b1"] < min(3.0 * b0, b0 + d.h * 1e3) - 1e-9
    po = RS.poinconnement(p.gamma_Q * pt["P"], a0, b0, d.d * 1e3, fck, d.rho_l, p.gamma_c, p.alpha_cc,
                          p.beta_poinconnement, p.coef_vrd_max, bords_mm=bords, contour=contour)
    return pl, po


# ---------------------------------------------------------------- effets locaux : les charges voisines, ensemble
def _unites(patches: List[Dict], charges: Sequence) -> List[List[Dict]]:
    """Ce que les effets locaux réunissent : une file d'étais posée sur le plancher, ENTIÈRE (ses morceaux ne sont que son découpage) ;
    chaque autre morceau, seul. Une charge nulle n'en est pas une, ni un stock : charge répartie (P-5), jugée par mètre."""
    files = {c.ref for c in charges if isinstance(c, ChargeLineaire)}
    stocks = {c.ref for c in charges if isinstance(c, ChargeSurfacique)}
    out: Dict[str, List[Dict]] = {}
    for pt in patches:
        if pt["P"] > 0.0 and pt["origine"] not in stocks:
            out.setdefault(pt["origine"] if pt["via"] == "direct" and pt["origine"] in files else pt["ref"], []).append(pt)
    return list(out.values())


def _aire(unite: List[Dict], marge: float = 0.0) -> Tuple[float, float, float, float]:
    """L'aire chargée d'une unité (x0, x1, y0, y1), en m, élargie de ``marge``."""
    return (min(pt["x"] - pt["a"] / 2 for pt in unite) - marge, max(pt["x"] + pt["a"] / 2 for pt in unite) + marge,
            min(pt["y"] - pt["b"] / 2 for pt in unite) - marge, max(pt["y"] + pt["b"] / 2 for pt in unite) + marge)


def _ecart(r: Tuple, s: Tuple) -> float:
    """La distance entre deux aires (x0, x1, y0, y1) ; 0 si elles se touchent ou se recouvrent."""
    return math.hypot(max(r[0] - s[1], s[0] - r[1], 0.0), max(r[2] - s[3], s[2] - r[3], 0.0))


def _ensemble(unites: List[List[Dict]]) -> Dict:
    """Des unités jugées ensemble : Σ P sur leur enveloppe a × b ; ``aires`` celles des semelles."""
    aires = [_aire(u) for u in unites]
    x0, x1, y0, y1 = min(r[0] for r in aires), max(r[1] for r in aires), min(r[2] for r in aires), max(r[3] for r in aires)
    return {"x": (x0 + x1) / 2, "y": (y0 + y1) / 2, "a": x1 - x0, "b": y1 - y0, "P": sum(pt["P"] for u in unites for pt in u), "aires": aires}


def _nommer(unites: List[List[Dict]], patches: List[Dict]) -> Dict:
    """Le nom d'un groupe et les charges qu'il réunit : « T1 + T2 », une file ou une filière par son nom, une partie de filière par ses
    morceaux (« F1 · HEB 140→B4 à B6 »)."""
    noms: Dict[str, List[str]] = {}
    for u in unites:
        for pt in u:
            noms.setdefault(pt["origine"] if len(u) > 1 or "→" in pt["ref"] else pt["ref"], []).append(pt["ref"])
    dits = [o if len(refs) == sum(pt["origine"] == o for pt in patches) or "→" not in refs[0] else
            refs[0] + (f" à {refs[-1].split('→')[-1]}" if len(refs) > 1 else "") for o, refs in noms.items()]
    return {"ref": " + ".join(dits) if len(dits) <= 4 else f"{dits[0]} … {dits[-1]} ({len(dits)} charges)",
            "groupe": [pt["ref"] for u in unites for pt in u]}


def _groupes_voisins(unites: List[List[Dict]], aires: List[Tuple], distance: float, taux) -> List[Tuple[int, List[List[Dict]]]]:
    """Les charges voisines à juger ENSEMBLE (second audit, 24/12/2026, BOIS-23, et le reste de F7 de l'audit du 28/11/2026 : chaque
    morceau avait son contour complet, une charge saisie en deux moitiés voyait son taux divisé par deux). Voisines : leurs ``aires``
    sont à moins de ``distance``. ``taux(Σ P, sommets de l'enveloppe, aire couverte)`` rend le taux de chaque vérification ; pour
    chacune, dans chaque voisinage, le groupe le plus défavorable : (rang de la vérification, unités), s'il dépasse la pire des
    charges seules. On part de chaque charge et on ajoute, à chaque pas, la voisine qui monte le plus le taux (l'essai de tous les
    sous-ensembles, sur 1 515 voisinages de 2 à 7 charges tirés au sort, n'a jamais trouvé pire)."""
    P = [sum(pt["P"] for pt in u) for u in unites]
    pres = [{j for j, s in enumerate(aires) if j != i and _ecart(r, s) < distance} for i, r in enumerate(aires)]
    reste, out = set(range(len(unites))), []
    while reste:
        voisinage = [min(reste)]
        for i in voisinage:
            voisinage += sorted(pres[i] - set(voisinage))
        reste -= set(voisinage)
        if len(voisinage) == 1 and len(unites[voisinage[0]]) == 1:
            continue
        vide, memo = frozenset(), {frozenset(): (None, 0.0, [], 0.0)}      # un groupe : ses taux, Σ P, les sommets de son enveloppe, l'aire couverte

        def avec(g: frozenset, j: int) -> frozenset:
            """Le groupe ``g`` et la charge ``j`` : déduit de ``g``, sans reprendre toutes ses semelles."""
            if (suite := g | {j}) not in memo:
                (_, S, sommets, A), r = memo[g], aires[j]
                communes = [(max(r[0], s[0]), min(r[1], s[1]), max(r[2], s[2]), min(r[3], s[3])) for s in (aires[i] for i in g & pres[j])]
                S, sommets = S + P[j], RS.enveloppe(sommets + _coins(r))
                A += (r[1] - r[0]) * (r[3] - r[2]) - RS.aire_union([c for c in communes if c[0] < c[1] and c[2] < c[3]])
                memo[suite] = (taux(S, sommets, A), S, sommets, A)
            return suite
        seules = [avec(vide, i) for i in voisinage]
        for k in range(len(memo[seules[0]][0])):
            seule = max((memo[g][0][k] for g, i in zip(seules, voisinage) if len(unites[i]) == 1), default=0.0)
            pire, vus = (seule * (1.0 + 1e-9), None), set()
            for g in seules:
                while g not in vus:
                    vus.add(g)
                    if memo[g][0][k] > pire[0]:
                        pire = (memo[g][0][k], g)
                    suites = [avec(g, j) for j in sorted(set().union(*(pres[m] for m in g)) - g)]
                    g = max(suites, key=lambda s: memo[s][0][k]) if suites else g
            if pire[1]:
                out.append((k, [unites[i] for i in sorted(pire[1])]))
    return out


def _groupes(plancher, patches: List[Dict], unites: List[List[Dict]], p: Parametres) -> List[Dict]:
    """Les groupes que jugent les effets locaux, en plus de chaque charge ; ``pour`` : les vérifications dont le groupe est le plus
    défavorable. Dalle : pour le poinçonnement, les semelles à moins de 4d l'une de l'autre, leurs contours à 2d se recouvrent ; pour la
    pression localisée et le nu des semelles, à moins de h, leurs aires de diffusion se recouvrent (§6.7(2)). Hourdis : les aires de
    pression sur la membrure, diffusées dans la chape, qui se recouvrent — Σ P sur l'aire qu'elles couvrent ensemble."""
    if plancher.type == HOURDIS:
        if plancher.p_loc_adm is None:
            return []
        e = plancher.chape.epaisseur if plancher.chape else 0.0
        groupes = [us for _, us in _groupes_voisins(unites, [_aire(u, e) for u in unites], 1e-9, lambda S, sommets, A: (S / A,))]
        return [{**_nommer(us, patches), **(g := _ensemble(us)), "pour": ["membrure"],
                 "pression": g["P"] * 1e-3 / RS.aire_union([_aire(u, e) for u in us])} for us in groupes]
    aires, d, h, B = _aires_mm(plancher, [_aire(u) for u in unites]), plancher.d * 1e3, plancher.h * 1e3, plancher.B * 1e3
    fck = RS.resistance_dalle(plancher)["fck"]

    def au_contour(S, sommets, A):          # v_Ed suit Σ P/u1, tout le reste est commun à la dalle
        return (S / RS.contour_groupe(sommets, d, B)[0],)

    def au_nu(S, sommets, A):               # Σ P/F_Rdu ; v_Ed0 suit Σ P/u0
        xs, ys = [x for x, _ in sommets], [y for _, y in sommets]
        pl = RS.pression_localisee_Rd(max(xs) - min(xs), max(ys) - min(ys), h, fck, p.gamma_c, p.alpha_cc, bord_mm=min(min(ys), B - max(ys)), aire_mm2=A)
        return S / pl["F_Rdu_kN"], 0.0 if p.coef_vrd_max is None else S / RS.tour(sommets)
    out: Dict[str, Dict] = {}
    for familles, distance, taux in ((LOCAL_DALLE[1:2], 4.0 * d, au_contour), (LOCAL_DALLE[::2], h, au_nu)):
        for k, us in _groupes_voisins(unites, aires, distance, taux):
            nom = _nommer(us, patches)
            pour = out.setdefault(" + ".join(nom["groupe"]), {**nom, **_ensemble(us), "pour": []})["pour"]
            pour[:] = sorted([*pour, familles[k]], key=LOCAL_DALLE.index)
    return list(out.values())


def _efforts_dalle(d: DalleBA, patches: List[Dict], p: Parametres, groupes: Sequence[Dict] = (),
                   poids: Sequence[Dict] = ()) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Efforts et taux par mètre d'une dalle, en service. ``groupes`` : les charges voisines que les effets locaux jugent aussi ensemble
    (``_groupes``) ; ``poids`` : celui des répartiteurs, une charge de plus à la place et sur la largeur de ce qu'ils transmettent
    (BOIS-22) — flexion et tranchant ; les effets locaux jugent la charge concentrée seule."""
    res_d = RS.resistance_dalle(d)
    L = d.portee_calcul()
    verifs, locaux, notes_all = [], [], []
    infos = []
    for pt in patches:
        bm, bvA, bvB, notes = _largeurs(d, pt, p)
        notes_all.extend(notes)
        infos.append((pt, bm, bvA, bvB))
    for g in poids:
        pt = {"ref": g["nom"], "x": g["x"], "y": g["y"], "b": g["b"], "P": g["G"]}
        infos.append((pt,) + _largeurs(d, pt, p)[:3])
    w = d.g_total()
    # moment par mètre : M(x) = w·x(L − x)/2 + le maximum sur y des créneaux. Dans chaque BANDE de y où l'ensemble des
    # créneaux présents ne change pas, c'est une poutre sous w et les charges de ses créneaux (chacune divisée par sa
    # largeur) : son maximum est à une charge ou au zéro de SON effort tranchant — pas de celui de la somme des charges
    bandes = DF.bandes_creneaux([(pt["y"], bm, 0.0) for pt, bm, _, _ in infos], 0.0, d.B)
    xs = sorted({x for bande in bandes
                 for x in _sections(L, w, [(infos[j][0]["x"], infos[j][0]["P"] * inv) for j, inv in bande])})
    best = (0.0, L / 2, 0.0)
    for xs_ in xs:
        boites = [(pt["y"], bm, DF.moment_ponctuel(pt["P"], pt["x"], xs_, L)) for pt, bm, _, _ in infos]
        m_pt, y_m = DF.max_creneaux(boites, 0.0, d.B)
        m = DF.moment_uniforme(w, xs_, L) + m_pt
        if m > best[0]:
            best = (m, xs_, y_m)
    M_max, x_M, y_M = best
    boites_A = [(pt["y"], bvA, DF.reactions_ponctuelle(pt["P"], pt["x"], L)[0]) for pt, _, bvA, _ in infos]
    boites_B = [(pt["y"], bvB, DF.reactions_ponctuelle(pt["P"], pt["x"], L)[1]) for pt, _, _, bvB in infos]
    vA, yA = DF.max_creneaux(boites_A, 0.0, d.B)
    vB, yB = DF.max_creneaux(boites_B, 0.0, d.B)
    VA, VB = DF.tranchant_uniforme(w, L) + vA, DF.tranchant_uniforme(w, L) + vB
    V_max, y_V = (VA, yA) if VA >= VB else (VB, yB)
    tM = M_max / res_d["M_adm"] if res_d["M_adm"] > 0 else math.inf
    tV = V_max / res_d["V_adm"] if res_d["V_adm"] > 0 else math.inf
    methode = res_d["methode"] + (" ; largeur efficace Heft 240 : b_v = t_y + 0,5·a ; b_m = t_y"
                                  + (" + k·x(1 − x/l)" if p.k_flexion_heft240 is not None else " (k non transcrit)"))
    verifs.append(_verif("flexion", f"bande gouvernante y = {F(y_M, 2)} m", M_max, res_d["M_adm"], tM, methode, p, unite="kN·m/m",
                         x=x_M, classe=res_d["classe"], gouverne_M=res_d["gouverne_M"]))
    verifs.append(_verif("tranchant", f"appui {'A' if VA >= VB else 'B'}, y = {F(y_V, 2)} m", V_max, res_d["V_adm"], tV,
                         methode, p, unite="kN/m", classe=res_d["classe"]))
    # par bande (pour l'affichage) : maximum du profil dans chaque bande
    elements = []
    for e in d.elements():
        # les créneaux restent tronqués au PLANCHER ; seule la recherche du maximum se limite à la bande
        boites = [(pt["y"], bm, DF.moment_ponctuel(pt["P"], pt["x"], x_M, L)) for pt, bm, _, _ in infos]
        mb, _ = DF.max_creneaux(boites, 0.0, d.B, fenetre=(e.y0, e.y1)) if boites else (0.0, e.y0)
        mb += DF.moment_uniforme(w, x_M, L)
        vbA, _ = DF.max_creneaux(boites_A, 0.0, d.B, fenetre=(e.y0, e.y1)) if boites_A else (0.0, e.y0)
        vbB, _ = DF.max_creneaux(boites_B, 0.0, d.B, fenetre=(e.y0, e.y1)) if boites_B else (0.0, e.y0)
        vb = DF.tranchant_uniforme(w, L) + max(vbA, vbB)
        tMb = mb / res_d["M_adm"] if res_d["M_adm"] > 0 else math.inf
        tVb = vb / res_d["V_adm"] if res_d["V_adm"] > 0 else math.inf
        elements.append({"nom": e.nom, "index": e.index, "y0": e.y0, "y1": e.y1, "M_max": mb, "x_M": x_M,
                         "M_adm": res_d["M_adm"], "taux_M": tMb, "V_max": vb, "V_adm": res_d["V_adm"], "taux_V": tVb,
                         "taux": max(tMb, tVb), "gouverne": "flexion" if tMb >= tVb else "tranchant"})
    # effets locaux EN 1992-1-1 : vérifications ELU, γQ sur la charge concentrée (charge de chantier, P-2 et P-9) ; chaque charge, puis
    # les charges voisines ensemble, pour les vérifications où leur groupe est le plus défavorable
    for pt in [*patches, *groupes]:
        pl, po = effets_locaux_dalle(d, pt, p)
        pour, plus = pt.get("pour", LOCAL_DALLE), {"groupe": pt["groupe"]} if "groupe" in pt else {}
        if "pression localisée" in pour:
            locaux.append(_verif("local", f"pression localisée sous {pt['ref']}", p.gamma_Q * pt["P"], pl["F_Rdu_kN"],
                                 p.gamma_Q * pt["P"] / pl["F_Rdu_kN"], f"EN 1992-1-1 §6.7 (6.63), ELU, γ_Q = {nb(p.gamma_Q)} sur la charge"
                                 + (" ; aire de diffusion bornée par le bord libre" if pl.get("borne_bord") else ""),
                                 p, unite="kN", **plus))
        if "poinçonnement" in pour:
            locaux.append(_verif("local", f"poinçonnement sous {pt['ref']}", po["v_Ed"], po["v_Rd_c"], po["taux"],
                                 f"EN 1992-1-1 §6.4, contour u_1 à 2d, v_Rd,c (6.47) ≥ v_min, ELU, γ_Q = {nb(p.gamma_Q)} sur la charge"
                                 + ("" if po["contour"] == "intérieur" else
                                    f" ; contour de {'bord' if po['contour'] == 'bord' else 'deux bords'}, plus court que l'intérieur (§6.4.2(4))"),
                                 p, unite="N/mm²", **plus))
        if "taux_u0" in po and "poinçonnement au nu" in pour:
            locaux.append(_verif("local", f"poinçonnement au nu sous {pt['ref']}", po["v_Ed0"], po["v_Rd_max"], po["taux_u0"],
                                 "EN 1992-1-1 §6.4.5(3), v_Rd,max = coef·ν·f_cd (coefficient à confirmer sur l'ANB)", p, unite="N/mm²", **plus))
    if d.gamma_s < GAMMA_S - 1e-9:
        # second audit (24/12/2026, CROI-10) : une note enregistrée avec le 1,15 de l'ELU garde sa valeur, mais ne conclut plus seule
        verifs.append(_verif("hypothese", d.nom, None, None, None, f"coefficient acier γ_s = {EC.saisie(d.gamma_s)} sous des moments de service, "
                             f"{nb(GAMMA_S)} dans la méthode", p, statut=ATTENTION, a_verifier=True))
    if d.As_inf < RS.As_min(d) - 1e-9:
        # (relecture du 24/12/2026 : le module Dalles dit la même dalle « non conforme »)
        verifs.append(_verif("hypothese", d.nom, None, None, None, f"A_s = {EC.saisie(d.As_inf)} mm²/m, sous l'armature minimale de {nb(math.ceil(RS.As_min(d)))} "
                             "mm²/m (EN 1992-1-1 §9.3.1.1) : la dalle peut rompre dès qu'elle fissure", p, statut=ATTENTION, a_verifier=True))
    for n_ in sorted(set(notes_all)):
        verifs.append(_verif("hypothese", d.nom, None, None, None, n_, p, statut=INFO))
    if p.k_flexion_heft240 is None and patches:
        verifs.append(_verif("hypothese", d.nom, None, None, None,
                             "coefficient k de la largeur efficace en flexion non transcrit : b_m = t_y, résultat très "
                             "conservatif sous charge concentrée", p, statut=INFO))
    if isinstance(d, Predalle) and d.portee_etayee:
        verifs.append(_verif("hypothese", d.nom, None, None, None,
                             f"étais en place : portée réduite à {EC.saisie(d.portee_etayee, 2)} m ; les charges se reportent sur l'étage inférieur, non modélisé",
                             p, statut=ATTENTION))
    return elements, verifs, locaux


# ---------------------------------------------------------------- pipeline
def verifier(plancher, charges: Sequence, repartiteurs: Optional[Dict[str, object]] = None,
             params: Parametres = DEFAUT, voisines: bool = True) -> Dict:
    """Vérifie un plancher sous ses charges et répartiteurs. Ne lève jamais :
    un refus devient un résultat de statut ``refus`` avec son message.
    ``voisines=False`` : sans les groupes de charges voisines, qui ne font
    qu'ajouter des lignes — le premier tri d'une proposition."""
    p = params
    repartiteurs = dict(repartiteurs or {})
    try:
        if plancher.type == HOURDIS and (plancher.M_Rd <= 0.0 or plancher.V_Rd <= 0.0):
            raise Refus("Hourdis : résistances M_Rd et V_Rd du catalogue à renseigner (étape 1, fiche du fabricant) ; "
                        "aucune vérification n'est possible sans elles.")
        if plancher.type == HOURDIS and plancher.fiche and abs(plancher.b_element - plancher.fiche["largeur"]) > TOLERANCE_LARGEUR:
            # second audit (24/12/2026, BOIS-21) : les résistances de la fiche valent PAR ÉLÉMENT de SA largeur ; scier les hourdis en
            # deux divisait la charge par deux et gardait la résistance entière (« conforme » à 58 % au lieu de 115 %)
            b, f = EC.saisie(plancher.b_element, 2), plancher.fiche
            raise Refus(f"Hourdis de {b} m : {' et '.join(f['valeurs'])} de « {f['nom']} » {'valent' if len(f['valeurs']) > 1 else 'vaut'} pour un "
                        f"élément de {EC.saisie(f['largeur'], 2)} m ; à renseigner pour {b} m (fiche du fabricant).")
        if isinstance(plancher, Predalle) and not plancher.chape_durcie:
            # second audit (24/12/2026, BOIS-01) : avant le durcissement de la chape, seule la prédalle travaille ; un stock, ou
            # aucune charge, était jugé avec la résistance de la dalle FINIE (« conforme » à 42 %) — étude § 3.3 : « pas de calcul »
            raise Refus("Prédalle sans chape durcie : pas de calcul avant le durcissement de la chape. Voir les tables d'étaiement "
                        "du fabricant.")
        empreintes = _empreintes(charges, p)
        for e in empreintes:
            _dans_le_plancher(e, plancher)
        patches, verifs, filieres, poids = [], [], [], []
        par_filiere: Dict[int, Tuple[Filiere, List[Empreinte]]] = {}
        for e in empreintes:
            r = repartiteurs.get(e.ref) or repartiteurs.get(e.origine)
            if isinstance(r, Filiere):
                par_filiere.setdefault(id(r), (r, []))[1].append(e)
            elif isinstance(r, Plateau):
                pt, vs = _appliquer_plateau(e, r, p)
                patches.append(pt)
                verifs.extend(vs)
                poids.append({"nom": r.nom, "x": e.x, "y": e.y, "b": pt["b"], "G": r.masse * KN_PAR_KG})
            else:
                patches.append({"ref": e.ref, "x": e.x, "y": e.y, "a": e.a, "b": e.b, "P": e.P_dyn, "P_service": e.P,
                                "phi": e.phi, "via": "direct", "repartiteur": None,
                                "pression": e.P_dyn * 1e3 / (e.a * 1e3 * e.b * 1e3) if e.a * e.b > 0 else math.inf,
                                "complet": False, "origine": e.origine})
        for fil, portees in par_filiere.values():
            pts, vs, info = _appliquer_filiere(fil, portees, plancher, p)
            patches.extend(pts)
            verifs.extend(vs + _verifs_bois("filiere", fil.nom, RB.filiere(fil, portees, pts, p.gamma_Q), p))
            filieres.append(info)
            poids.extend(_poids_filiere(fil, pts, plancher, p))
        for nom in dict.fromkeys(g["nom"] for g in poids if g["G"] <= 0.0):
            verifs.append(_verif("hypothese", nom, None, None, None, f"poids de « {nom} » non compté : sa fiche ne donne pas de masse", p,
                                 statut=INFO))
        poids = [g for g in poids if g["G"] > 0.0]
        for pt in patches:
            if not _sur_le_plancher(pt["x"], pt["y"], plancher):
                raise Refus(f"Charge « {pt['ref']} » hors du plancher après répartition (x = {F(pt['x'], 2)}, y = {F(pt['y'], 2)}).")
        if isinstance(plancher, Predalle) and plancher.portee_etayee:
            # audit du 28/11/2026 (F3, PL-E01) : la statique prend l'entraxe des étais (P-8) ; une charge AU-DELÀ du
            # premier étai recevait la ligne d'influence d'un porte-à-faux (moment négatif, R_B > P) et le cas
            # paraissait conforme. Seule la travée de A au premier étai est calculée : le reste est un refus nommé.
            L_et = plancher.portee_etayee
            if L_et > plancher.L + 1e-9:
                raise Refus(f"Prédalle étayée : entraxe des étais L_ét = {EC.saisie(L_et, 2)} m plus grand que la portée L = "
                            f"{EC.saisie(plancher.L, 2)} m.")
            for pt in patches:
                if pt["x"] > L_et + 1e-9:
                    raise Refus(f"Charge « {pt['ref']} » en x = {F(pt['x'], 2)} m, au-delà de l'entraxe des étais (L_ét = "
                                f"{EC.saisie(L_et, 2)} m) : seule la travée de l'appui A au premier étai est calculée — y placer "
                                "les charges, ou vérifier chaque travée à part.")
        groupes = _groupes(plancher, patches, _unites(patches, charges), p) if voisines else []
        if plancher.type == HOURDIS:
            repartis = frozenset(c.ref for c in charges if isinstance(c, ChargeSurfacique))
            elements, vs, locaux = _efforts_hourdis(plancher, patches, p, repartis, filieres, poids, groupes)
        else:
            elements, vs, locaux = _efforts_dalle(plancher, patches, p, groupes, poids)
        verifs.extend(vs)
        verifs.extend(locaux)
    except Refus as r:
        return {"statut": REFUS, "message": str(r), "taux_max": None, "gouverne": None, "elements": [],
                "verifications": [], "patches": [], "filieres": [], "hypotheses": _hypotheses(plancher, p)}
    chiffrees = [v for v in verifs if v["taux"] is not None and v["statut"] in (OK, ATTENTION, NOK)]
    pire = max(chiffrees, key=lambda v: v["taux"]) if chiffrees else None
    statut = max((v["statut"] for v in verifs), key=lambda s: ORDRE[s]) if verifs else OK
    if statut in (INFO, NON_VERIFIE):
        statut = OK
    if any(v["statut"] == NOK for v in verifs):
        statut = NOK
    # une ligne « non vérifiée » qui EMPÊCHE DE CONCLURE porte ``a_verifier`` : le cas n'est jamais « ok » tout court (l'écran et
    # la note disent « À vérifier » et nomment la ligne)
    a_verifier = [v for v in verifs if v.get("a_verifier")]
    if a_verifier and statut == OK:
        statut = ATTENTION
    return {"statut": statut, "message": "", "taux_max": pire["taux"] if pire else 0.0,
            "gouverne": {k: pire[k] for k in ("famille", "objet", "taux", "critere") if k in pire} if pire else None,
            "elements": elements, "verifications": verifs, "patches": patches, "filieres": filieres,
            "hypotheses": _hypotheses(plancher, p), "non_verifies": [v for v in verifs if v["statut"] == NON_VERIFIE],
            "a_verifier": a_verifier, **({"poids": poids} if poids else {}), **({"groupes": groupes} if groupes else {})}


def _hypotheses(plancher, p: Parametres) -> List[str]:
    h = []
    if plancher.type == HOURDIS:
        if plancher.nature == RD:
            h.append(f"hourdis, résistances de CALCUL du catalogue (M_Rd, V_Rd) : efforts à l'ELU, M_Ed = γ_G·M_G + γ_Q·M_Q avec "
                     f"γ_G = {nb(p.gamma_G)} sur les poids propres (hourdis, chape, répartiteurs) et γ_Q = {nb(p.gamma_Q)} sur les charges de chantier "
                     "(charges présentes, engins × φ, étais, stocks)")
        else:
            h.append("hourdis, valeurs ADMISSIBLES de service du catalogue : efforts de service, coefficients 1 sur G et Q")
        # (second audit, 24/12/2026, CROI-12 : la note se refait avec ce qu'elle écrit — les parts C.1, k et αcc saisis n'y étaient pas)
        parts = " ; ".join(f"{k} : {nb(v)}" for k, v in sorted((plancher.parts_annexe_C or {}).items()))
        h.append("flexion : " + (f"parts de la figure C.1 de l'EN 1168 fournies par le bureau ({parts} ; joints clavetés ou plancher chapé)"
                                 if plancher.repartition_active() else "aucune répartition entre éléments, l'élément chargé porte tout")
                 + (f" ; tranchant : {_pc(p.part_tranchant_element)} de la réaction d'appui de chaque charge concentrée reste sur "
                    "l'élément chargé, sans partage par les joints — prudent, l'annexe C répartit la flexion à mi-portée, pas "
                    "l'effort tranchant près de l'appui" if p.part_tranchant_element >= 1.0 else
                    f" ; tranchant : {_pc(p.part_tranchant_element)} de la réaction d'appui de chaque charge concentrée reste sur "
                    f"l'élément chargé, les {_pc(1 - p.part_tranchant_element)} restants passent aux voisins qui reçoivent une part "
                    "de l'annexe C ; sans voisin qui en reçoive (hourdis posés, parts absentes, rive), la réaction reste entière "
                    "sur l'élément chargé"))
        if plancher.chape:
            rh = RS.resistance_hourdis(plancher, p.gamma_G, p.gamma_Q)
            quoi = ("valeurs catalogue avec chape" if rh["M_avec_chape"] and rh["V_avec_chape"] else
                    "M_Rd catalogue avec chape, V_Rd nu (valeur avec chape non publiée)" if rh["M_avec_chape"] else
                    "V_Rd catalogue avec chape, M_Rd nu (valeur avec chape non publiée)" if rh["V_avec_chape"] else
                    "valeurs nues, chape en poids")
            h.append(f"couche de compression {EC.saisie(plancher.chape.epaisseur * 1e3)} mm, f_ck(t) = {EC.saisie(plancher.chape.fck_t)} MPa : {quoi}")
        if plancher.etat == POSES and plancher.ames:
            b, bw, somme = (nb(round(plancher.ames[k] * 1e3, 1)) for k in ("b", "b_w", "somme"))
            h.append(f"hourdis posés : torsion d'une charge hors de l'axe, avec les âmes de la coupe du fabricant à l'axe neutre, b = {b} mm, b_w = {bw} mm, "
                     f"Σb_w = {somme} mm")
    else:
        h.append("béton armé : méthode aux contraintes admissibles (α_b, μ, τ_adm,I) sur les charges de SERVICE, "
                 f"coefficients 1 sur G et Q ; effets locaux EN 1992-1-1 §6.4 et §6.7 à l'ELU avec γ_Q = {nb(p.gamma_Q)} sur la charge, "
                 f"γ_c = {nb(p.gamma_c)} et α_cc = {nb(p.alpha_cc)}"
                 + (f" ; largeur efficace en flexion b_m = t_y + k·x·(1 − x/l), k = {nb(p.k_flexion_heft240)}" if p.k_flexion_heft240 is not None else ""))
        if plancher.h1 > 0:
            h.append(f"revêtement h_1 = {EC.saisie(plancher.h1 * 1e3)} mm : compté dans la diffusion (t_y) ET dans le poids propre, à "
                     f"{nb(plancher.gamma_revetement)} kN/m³")
    h.append("charges saisies en valeurs de service ; coefficient dynamique φ par appui (EN 1991-1-1 §6.3.2.3 pour les roues) ; "
             "les poids propres (élément, chape, répartiteurs) entrent dans les efforts sollicitants")
    return h


# ---------------------------------------------------------------- balayage
def balayer(plancher, charges: Sequence, repartiteurs, ref_engin: str, params: Parametres = DEFAUT,
            x_min: Optional[float] = None, x_max: Optional[float] = None) -> Dict:
    """Déplace l'engin ``ref_engin`` le long de la portée de calcul, par pas
    ``pas_balayage``, et rend l'enveloppe (x, taux_max, statut) et la
    position la plus défavorable. Les répartiteurs suivent l'engin : un
    plateau par son décalage relatif, une filière qui ne porte QUE des appuis
    de cet engin translatée avec lui (sa position est absolue) — audit du
    28/11/2026 (PL-E04, F1) : les filières restaient en place, l'enveloppe était
    plate et des positions non conformes étaient dites admissibles. Une filière
    partagée avec une autre charge reste en place ; un pied qui la quitte est
    alors un refus (``_appliquer_filiere``).

    Une position est ADMISSIBLE quand le cas entier y est « ok » ou
    « attention », sans ligne ``a_verifier`` — jamais sur son seul taux : « répartiteur exigé » n'en
    a pas, et une position déclarée non conforme était dite admissible (24/12/2026).
    ``zones`` : les morceaux d'un seul tenant [x0, x1] des positions admissibles, d'un pas à
    l'autre ; ``zones_a_verifier`` : ceux des positions qui le seraient sans une ligne ``a_verifier`` ;
    ``repartiteur_exige`` : à toute position, une charge locale exige un répartiteur."""
    p = params
    repartiteurs = dict(repartiteurs or {})
    engin = next(c for c in charges if isinstance(c, Engin) and c.ref == ref_engin)
    suivent: Dict[int, bool] = {}
    for ref, r in repartiteurs.items():
        if isinstance(r, Filiere):
            a_lui = ref == ref_engin or ref.startswith(ref_engin + ".")
            suivent[id(r)] = suivent.get(id(r), True) and a_lui
    k = (engin.angle // 90) % 4
    offs = []
    for a in engin.gabarit.appuis:
        dx, dy = a.dx, a.dy
        for _ in range(k):
            dx, dy = -dy, dx
        offs.append(dx)
    lo = -min(offs) if x_min is None else x_min
    hi = plancher.portee_calcul() - max(offs) if x_max is None else x_max
    points, pire, exige = [], None, True
    i = 0
    while lo + i * p.pas_balayage <= hi + 1e-9:
        x = round(lo + i * p.pas_balayage, 9)            # (sans cumul d'arrondis : la dernière position reste sur le plancher)
        i += 1
        c2 = [copy.copy(c) for c in charges]
        for c in c2:
            if isinstance(c, Engin) and c.ref == ref_engin:
                c.x = x
        copies: Dict[int, Filiere] = {}
        for r_ in repartiteurs.values():
            if isinstance(r_, Filiere) and suivent.get(id(r_)) and id(r_) not in copies:
                copies[id(r_)] = _translatee(r_, x - engin.x)
        reps_x = {ref: copies.get(id(r_), r_) for ref, r_ in repartiteurs.items()}
        r = verifier(plancher, c2, reps_x, p)
        t = r["taux_max"] if r["statut"] != REFUS else None
        tient = r["statut"] in (OK, ATTENTION)
        points.append({"x": round(x, 4), "taux": t, "statut": r["statut"], "admissible": tient and not r["a_verifier"],
                       "a_verifier": tient and bool(r["a_verifier"])})
        exige = exige and any(v["statut"] == NOK and v["taux"] is None for v in r["verifications"])
        if t is not None and (pire is None or t > pire["taux"]):
            pire = {"x": round(x, 4), "taux": t, "gouverne": r["gouverne"]}
    return {"points": points, "pire": pire, "x_admissibles": [pt["x"] for pt in points if pt["admissible"]],
            "zones": _zones(points, "admissible"), "zones_a_verifier": _zones(points, "a_verifier"),
            "repartiteur_exige": bool(points) and exige, "x_min": lo, "x_max": hi}


def _zones(points: List[Dict], cle: str) -> List[List[float]]:
    """Les morceaux d'un seul tenant [x0, x1] des positions balayées qui portent ``cle`` (« admissible », « a_verifier »), d'un pas à l'autre."""
    zones, avant = [], False
    for pt in points:
        if pt[cle] and avant:
            zones[-1][1] = pt["x"]
        elif pt[cle]:
            zones.append([pt["x"], pt["x"]])
        avant = pt[cle]
    return zones


def _translatee(fil: Filiere, dx: float) -> Filiere:
    """Une copie de la filière, déplacée de ``dx`` le long de la portée."""
    f2 = copy.copy(fil)
    f2.x = fil.x + dx
    return f2


# ---------------------------------------------------------------- dimensionnement d'une filière
def _appuis_libres(charges: Sequence, repartiteurs: Dict) -> Dict[str, Empreinte]:
    """Les étançons et les appuis d'engins qui ne sont pas déjà sur une filière."""
    return {e.ref: e for c in charges if isinstance(c, (Empreinte, Engin)) for e in (c.empreintes() if isinstance(c, Engin) else [c])
            if not isinstance(repartiteurs.get(e.ref), Filiere)}


def _centre(refs: Sequence[str], emp: Dict[str, Empreinte], plancher, longueur: float) -> Tuple[float, float]:
    """Le centre (x, y) d'une filière de cette ``longueur`` au milieu de ses appuis, sans dépasser le plancher."""
    x, y = (sum(getattr(emp[r], c) for r in refs) / len(refs) for c in ("x", "y"))
    return x, min(max(y, longueur / 2), plancher.B - longueur / 2)


def _poser_filieres(groupes, emp: Dict[str, Empreinte], charges: Sequence, repartiteurs: Dict, plancher, longueur: float,
                    fabriquer) -> List[Tuple[List[str], Filiere]]:
    """[(les appuis portés, la filière)] : une filière en travers par groupe, centrée sur ses appuis sans dépasser le plancher.
    ``charges`` (vide : l'écran d'origine, qui pose une filière par appui sans regarder les autres) : deux pièces ne tiennent pas à
    la même place — deux filières qui se recouvriraient n'en font qu'une, et une filière porte aussi l'appui posé sur son
    emprise (24/12/2026)."""
    gs = [list(g) for g in groupes]
    appuis = _appuis_libres(charges, repartiteurs)
    while True:
        fils = [fabriquer(*_centre(refs, emp, plancher, longueur), list(refs)) for refs in gs]
        if not appuis:
            return list(zip(gs, fils))
        n = range(len(gs))
        deux = next(((i, j) for i in n for j in n if i < j and recouvrement(fils[i].emprise(), fils[j].emprise())), None)
        if deux:
            gs[deux[0]] += gs.pop(deux[1])
            continue
        portes = {r for g in gs for r in g}
        un = next(((i, r) for i in n for r, e in appuis.items()
                   if r not in portes and recouvrement(fils[i].emprise(), emprise_appui(e, repartiteurs.get(r)))), None)
        if un is None:
            return list(zip(gs, fils))
        gs[un[0]].append(un[1])


def _cote_a_cote(cibles: Sequence[float], longueur: float, u: float, v: float) -> Optional[List[float]]:
    """Les centres de pièces de même ``longueur`` rangées entre ``u`` et ``v`` sans se recouvrir, au plus près de leurs ``cibles`` (rangées
    aussi ; moindres carrés) ; None si elles n'y tiennent pas."""
    n = len(cibles)
    if v - u < n * longueur - 1e-3:
        return None
    blocs: List[Tuple[float, int]] = []               # des pièces qui se touchent : (Σ de ce que vise la première, leur nombre)
    for k, c in enumerate(cibles):
        blocs.append((c - k * longueur, 1))
        while len(blocs) > 1 and blocs[-2][0] / blocs[-2][1] > blocs[-1][0] / blocs[-1][1]:
            (s1, n1), (s0, n0) = blocs.pop(), blocs.pop()
            blocs.append((s0 + s1, n0 + n1))
    premier = [somme / m for somme, m in blocs for _ in range(m)]
    return [round(min(max(z, u + longueur / 2), v - longueur / 2 - (n - 1) * longueur), 3) + k * longueur for k, z in enumerate(premier)]


def _glisser_filieres(groupes, emp: Dict[str, Empreinte], charges: Sequence, repartiteurs: Dict, en_place: Sequence[Filiere], plancher,
                      longueur: float, fabriquer) -> Optional[List[Tuple[List[str], Filiere]]]:
    """Les mêmes filières, une par groupe, GLISSÉES le long d'elles-mêmes juste assez pour ne recouvrir ni l'une l'autre ni celles qui
    sont en place, chaque semelle restant entière sur la sienne : [(les appuis portés, la filière)] ; None quand il n'y a rien à glisser
    ou que la place manque (relecture du 24/12/2026 : deux filières de 3 m sous des étançons à 2,86 m l'un de l'autre se gênaient de
    14 cm, et la recherche concluait « aucune filière »)."""
    refs = [list(g) for g in groupes]
    centrees = [fabriquer(*_centre(g, emp, plancher, longueur), g) for g in refs]
    bord = [f.emprise()[:2] for f in centrees]
    lignes: List[List[int]] = []                      # celles qui se croisent en x, de proche en proche
    for i in sorted(range(len(refs)), key=bord.__getitem__):
        if lignes and max(bord[j][1] for j in lignes[-1]) - bord[i][0] > 1e-3:
            lignes[-1].append(i)
        else:
            lignes.append([i])
    neuf = [f.y for f in centrees]
    for ligne in lignes:
        libres, u = [], 0.0                           # ce que les filières en place laissent libre sur cette ligne
        for a, b in sorted(f.emprise()[2:] for f in en_place if any(recouvrement(f.emprise(), (*bord[i], -math.inf, math.inf)) for i in ligne)):
            libres.append((u, a))
            u = max(u, b)
        libres.append((u, plancher.B))
        place = {i: next((k for k, (a, b) in enumerate(libres) if a <= emp[refs[i][0]].y <= b), None) for i in ligne}
        if None in place.values():
            return None                               # (un appui déjà sur l'emprise d'une filière en place)
        for k, (a, b) in enumerate(libres):
            ici = sorted((i for i in ligne if place[i] == k), key=neuf.__getitem__)
            centres = _cote_a_cote([neuf[i] for i in ici], longueur, a, b) if ici else []
            if centres is None:
                return None
            for i, y in zip(ici, centres):
                neuf[i] = y

    def entiere(r: str, y: float) -> bool:            # la semelle de ``r``, tout entière sur une filière centrée en ``y``
        return abs(emp[r].y - y) + emp[r].b / 2 <= longueur / 2 + 1e-6
    if all(abs(y - f.y) < 1e-3 for y, f in zip(neuf, centrees)) or not all(entiere(r, y) for g, y in zip(refs, neuf) for r in g):
        return None
    pris = {r for g in refs for r in g}
    for r, e in _appuis_libres(charges, repartiteurs).items():
        sous = [i for i, y in enumerate(neuf) if recouvrement((*bord[i], y - longueur / 2, y + longueur / 2), emprise_appui(e, repartiteurs.get(r)))]
        if sous and r not in pris:                    # (un appui voisin, sur l'emprise de l'une d'elles : elle le porte aussi)
            i = next((i for i in sous if entiere(r, neuf[i])), None)
            if i is None:
                return None
            refs[i].append(r)
    return [(g, fabriquer(f.x, y, list(g))) for g, f, y in zip(refs, centrees, neuf)]


def _reste_exige(res: Dict, charges: Sequence) -> List[str]:
    """Les charges sous lesquelles un répartiteur reste exigé (P-5) ; une file d'étais se nomme entière, pas morceau par morceau."""
    files = {c.ref for c in charges if isinstance(c, ChargeLineaire)}
    origine = {pt["ref"]: pt["origine"] for pt in res["patches"]}
    refs = [v["objet"].split(" sous ", 1)[-1] for v in res["verifications"] if v["statut"] == NOK and v["taux"] is None]
    return list(dict.fromkeys(origine[r] if origine.get(r) in files else r for r in refs))


def dimensionner_filiere(plancher, charges: Sequence, repartiteurs: Dict, groupes: Sequence[Sequence[str]],
                         candidats: Sequence[Tuple[str, float, float]], fabrique, params: Parametres = DEFAUT,
                         n_elements=(2, 3, 4, 5), reunir: bool = False) -> Dict:
    """Parcourt des candidats ``(nom, EI, W_el)`` triés par masse pour UNE
    filière en travers par groupe d'empreintes (``groupes`` : listes de
    refs de même x), de longueur croissante (``n_elements`` éléments) ;
    ``fabrique(nom, longueur, x, y, refs)`` construit une filière ;
    ``reunir`` : jamais deux pièces à la même place (``_poser_filieres``), et une
    filière déjà en place y reste : un candidat qui la recouvrirait est écarté, son
    essai la nomme (``recouvre``). Retient
    le premier candidat dont le système entier est ≤ 1 (P-14) et rend le
    résultat complet, le pire taux du système et les taux qui ont monté.
    Un candidat qui laisse un élément « à vérifier » (zone fissurée) n'est
    rendu que si aucun autre ne lève cette réserve (24/12/2026).

    Avec ``reunir``, deux motifs de refus n'en étaient pas (relecture du
    24/12/2026) : un répartiteur exigé sous un autre appui, que cette filière ne
    porte pas, n'écarte plus un candidat, ``reste`` le nomme ; et quand rien ne
    tient aux places centrées, les filières qui se gênent se glissent l'une à côté
    de l'autre, ou à côté de celle qui est en place (``_glisser_filieres`` ;
    ``decalees`` le dit)."""
    p = params
    avant = verifier(plancher, charges, repartiteurs, p)
    en_place = [f for f in repartiteurs.values() if isinstance(f, Filiere)] if reunir else []
    emp = {e.ref: e for e in _empreintes(charges, p)}
    larg = plancher.elements()[0].largeur
    essais: List[Dict] = []
    noms_el = {e.nom for e in plancher.elements()}

    def tient(res: Dict) -> bool:
        nok = [v for v in res["verifications"] if v["statut"] == NOK]
        return res["statut"] in (OK, ATTENTION) or (reunir and bool(nok) and all(v["taux"] is None for v in nok))

    def chercher(poser) -> Optional[Dict]:
        reserve = None
        for n_el in n_elements:
            longueur = n_el * larg
            for nom, EI, W in candidats:
                poses = poser(longueur, lambda x, y, refs: fabrique(nom, longueur, x, y, refs))
                if poses is None:
                    continue
                rep = dict(repartiteurs)
                for refs, fil in poses:
                    rep.update((r, fil) for r in refs)
                fils = [fil for _, fil in poses]
                gene = next((f.nom for f in en_place if any(recouvrement(f.emprise(), fil.emprise()) for fil in fils)), None)
                if gene:
                    essais.append({"profil": nom, "longueur": longueur, "taux_max": None, "statut": REFUS, "recouvre": gene})
                    continue
                res = verifier(plancher, charges, rep, p, voisines=False)
                if tient(res):                            # (tout le reste tient : les charges voisines, ensemble, aussi ?)
                    res = verifier(plancher, charges, rep, p)
                essais.append({"profil": nom, "longueur": longueur, "taux_max": res["taux_max"], "statut": res["statut"]})
                if tient(res):
                    reste = _reste_exige(res, charges)
                    trouve = {"trouve": True, "filieres": fils, "repartiteurs": rep, "resultat": res,
                              "taux_max": res["taux_max"], "gouverne": res["gouverne"],
                              "taux_montes": _taux_montes(avant, res), "essais": essais, "avant": avant["taux_max"],
                              **({"reste": reste} if reste else {})}
                    if not any(v["objet"] in noms_el for v in res["a_verifier"]):
                        return trouve
                    reserve = reserve or trouve
        return reserve

    trouve = chercher(lambda lon, fab: _poser_filieres(groupes, emp, charges if reunir else (), repartiteurs, plancher, lon, fab))
    if trouve is None and reunir:
        trouve = chercher(lambda lon, fab: _glisser_filieres(groupes, emp, charges, repartiteurs, en_place, plancher, lon, fab))
        if trouve:
            trouve["decalees"] = True
    return trouve or {"trouve": False, "essais": essais, "avant": avant["taux_max"]}


def _taux_montes(avant: Dict, apres: Dict) -> List[Dict]:
    """Les éléments dont le taux a monté entre deux résultats (P-14)."""
    av = {e["nom"]: e["taux"] for e in avant.get("elements", [])}
    out = []
    for e in apres.get("elements", []):
        if e["nom"] in av and e["taux"] > av[e["nom"]] + 1e-9:
            out.append({"nom": e["nom"], "avant": av[e["nom"]], "apres": e["taux"]})
    return out

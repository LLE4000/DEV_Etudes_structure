# -*- coding: utf-8 -*-
"""Soudures (api_web/soudures.py) — CE QU'UN GESTE ÉCRIT dans l'écran « phrase » : une tuile de la feuille des préréglages, un
plat, un tube, une charge, un cordon posé sur la toile deviennent l'état du moteur (des cas).
"""
import copy
import math
from typing import Dict, List, Optional

from acier.profiles import catalogue as CAT
from acier.soudures import configurations as CF
from acier.soudures import controles as CT
from acier.soudures import deux_plats as DP
from acier.soudures import libres as LB
from acier.soudures import referentiel as RF
from acier.soudures import etat as ET
from acier.soudures import personnaliser as PS
from acier.soudures import prereglages as PR
from acier.soudures import topologie as TP

from . import commun as C
from . import soudures_phrase as SP
from . import soudures_mots as SM

# ====================================================================== L'ÉCRAN « PHRASE » (04/12/2026, chantier RS5)
# La disposition « phrase » (site/web/js/soudures.js ; spécification de l'écran, docs/acier/SOUDURES_SITE.md) : la phrase et
# ses éditeurs (api_web/soudures_phrase.py), le dessin (api_web/soudures_dessin.py, la scène acier/soudures/scene.py), la
# carte (api_web/soudures_carte.py). L'état reste celui du moteur (des cas) ; l'écran y ajoute, par cas, ``ecran`` :
# {"neuf" (la feuille des préréglages, sans cas par défaut), "charge_absente" (« charge ? » : la charge n'est pas posée —
# distinct d'une charge nulle), "gorge" (« par_cordon »), "vue" (les réglages de la vue Efforts)}. Les gabarits C1 … C7 et
# les cordons libres gardent leurs champs aux chemins de l'écran Streamlit (la parité des champs est gardée).


NOUVEAUX_CHEMINS = ("prereglage", "deux_plats", "bords", "dims", "passes", "angles", "a", "gorge", "plats", "position", "R", "profil",
                    "pose", "soudure", "arcs", "vue", "doublons", "referentiel", "charge", "recouvrement")
EFFORTS_CHANTIER = ("FX", "FY", "FZ", "MX", "MY", "MZ")
EFFORTS_ZERO = {"N": 0.0, "Vx": 0.0, "Vy": 0.0, "Mx": 0.0, "My": 0.0, "Mz": 0.0}
DIM_MIN = 20.0                   # mm : la plus petite dimension d'un plat de préréglage


def cas_neuf(nom: str, methode: Optional[Dict] = None) -> Dict:
    """Un cas NEUF : la feuille des préréglages s'ouvre, aucun cordon, aucune charge (décision § 18.2 : sans cas par défaut)."""
    c = ET.nouveau_cas("C8", nom)
    c["params"] = {"elements": [], "xR": 0.0, "yR": 0.0, "zR": 0.0, "nuance_A": "S235", "nuance_B": "S235"}
    c["efforts"] = dict(EFFORTS_ZERO)
    c["ecran"] = {"neuf": True, "charge_absente": True}
    if methode:
        c["methode"] = copy.deepcopy(methode)
    return c


def _ecran(cas: Dict) -> Dict:
    return cas.setdefault("ecran", {})


def controler_ecran(cas: Dict) -> None:
    """Ce que l'écran garde dans un cas (``ecran``) : des cases et des choix connus ; sinon la note est refusée."""
    ec = cas.get("ecran")
    if ec is None:
        return
    if not isinstance(ec, dict):
        raise ValueError(f"{cas.get('nom')} : réglages de l'écran illisibles")
    for k in ("neuf", "charge_absente"):
        if k in ec and not isinstance(ec[k], bool):
            raise ValueError(f"{cas.get('nom')} : {k} = « {SM._lu(ec[k])} » (oui ou non)")
    v = ec.get("vue")
    if v is not None and (not isinstance(v, dict) or v.get("piece", "ame") not in ("ame", "plat") or v.get("observateur", "+z") not in ("+z", "-z")):
        raise ValueError(f"{cas.get('nom')} : réglages de la vue des efforts illisibles")


def _ecran_coherent(cas: Dict) -> None:
    """(07/12/2026) Les réglages de l'écran rendus cohérents avec le cas : « neuf » ne vaut que pour un cas C8 sans aucun
    cordon (la feuille des préréglages) ; « charge à poser » ne vaut que si toutes les composantes sont nulles. Une note
    venue d'un autre chemin que l'écran (un gabarit posé par le moteur, un fichier retouché) ne reste pas « neuve » avec
    ses cordons, ni « sans charge » avec ses efforts — l'écran disait alors « Pièce à choisir » sur une console calculable."""
    ec = cas.get("ecran")
    if not isinstance(ec, dict):
        return
    if ec.get("charge_absente") and not ec.get("neuf") and cas.get("efforts") == CF.EFFORTS_DEFAUT.get(cas.get("config")):
        # (une note enregistrée avant le 24/12/2026, CROI-07 : une tuile, puis un gabarit, et la charge d'exemple que personne n'a saisie)
        cas["efforts"] = {k: 0.0 for k in cas["efforts"]}
    if ec.get("neuf") and (cas.get("config") != "C8" or (cas.get("params") or {}).get("elements")):
        ec.pop("neuf")
    if ec.get("charge_absente"):
        efforts = [cas.get("efforts") or {}] + [pl.get("efforts") or {} for pl in ((cas.get("params") or {}).get("deux_plats") or {}).get("plats") or []]
        if any(isinstance(v, (int, float)) and not isinstance(v, bool) and v != 0 for e in efforts for v in e.values()):
            ec["charge_absente"] = False


def _regenerer(cas: Dict, dims: Optional[Dict] = None) -> None:
    """Les bords du préréglage refaits (les dimensions ``dims`` changées), l'état de chacun gardé (``prereglages``)."""
    p = cas["params"]
    nv = PR.regenerer(p, dims or {})
    p["elements"], p["prereglage"] = nv["elements"], nv["prereglage"]
    for k in ("tB", "produit_B"):
        if k in nv:
            p[k] = nv[k]


def _en_cordons_libres(cas: Dict) -> Dict:
    """Un cas (un gabarit, un préréglage) en cordons libres, mêmes cordons et même charge (``personnaliser``)."""
    c = PS.personnaliser(cas)
    if (c["params"].get("repere") or "") == "chantier":
        # (un montant posé : ses efforts du chantier ramenés au joint — les cordons libres n'ont pas de pose)
        try:
            eff, ref = PS.efforts_c8(cas)
            c["efforts"] = eff
            c["params"].update(ref)
        except (ValueError, KeyError):
            pass
        for k in ("repere", "pose", "inclinaison", "base"):
            c["params"].pop(k, None)
    c["params"].pop("prereglage", None)
    # (le bord NON SOUDÉ d'une tuile ne devient pas un cordon : relecture du 24/12/2026 — il gardait une carte et une gorge sans effet)
    c["params"]["elements"] = [el for el in c["params"].get("elements") or [] if LB.est_actif(el)]
    for el in c["params"]["elements"]:
        el.pop("arete", None)
        el.pop("portion", None)
    c["ecran"] = {"charge_absente": SP.charge_absente(cas)}
    return c


def _lire_deux_plats(etat: Dict) -> None:
    """Une note d'avant le 24/12/2026 : « Personnaliser » deux plats laissait leur partage CACHÉ dans les cordons libres, la
    charge montrée n'était pas la charge calculée (SOUD-19). Relue, elle dit ce que ses cordons portent (``deux_plats.
    separer``) : même calcul, un cas par plat différent, ouvert sur celui qui gouverne. Un partage refusé reste « à
    corriger » : la carte propose les efforts de chaque plat."""
    for cas in list(etat["cas"]):
        if DP.reglage(cas) and SP.sorte(cas) != "plat":
            try:
                _remplacer(etat, cas, *DP.separer(cas))
            except (ValueError, KeyError):
                continue


def _poser_tuile(etat: Dict, cas: Dict, tuile: str) -> None:
    """Une tuile de « Où sont les cordons » : la pièce et ses cordons, aux valeurs par défaut des générateurs du moteur ;
    la charge (le torseur du joint) et la méthode du cas sont gardées ; une note neuve n'a aucune charge."""
    if tuile == "perso":
        s = SP.sorte(cas)
        if s == "neuf":
            c = ET.nouveau_cas("C8", cas.get("nom"))
            c["methode"] = copy.deepcopy(cas["methode"])
            c["efforts"] = dict(EFFORTS_ZERO)
            c["ecran"] = {"charge_absente": True}
            cs = [c]
        else:
            try:
                cs = [_en_cordons_libres(x) for x in DP.separer(cas)]      # (deux plats : un cas par plat différent)
            except ValueError as e:
                raise SM._Refus(f"Personnaliser : {e}") from None
        for c in cs:
            c.setdefault("referentiel", copy.deepcopy(cas.get("referentiel") or RF.defaut()))
        _remplacer(etat, cas, *cs)
        return
    if tuile not in SP.TUILE_MOTEUR:
        raise SM._Refus(f"Préréglage inconnu : « {tuile} »")
    nom = SP.TUILE_MOTEUR[tuile]
    avant = SP.sorte(cas)
    p0 = cas.get("params") or {}
    dims = None
    if nom in PR.PLATS:
        d0 = (p0.get("prereglage") or {}).get("dims") or {}
        dims = {"e": d0.get("e", PR.E_DEFAUT) if avant == "plat" else PR.E_DEFAUT, "dy": d0.get("dy", 0.0) if avant == "plat" else 0.0}
    try:
        c = PR.appliquer(cas if avant != "neuf" else dict(cas, config="C8"), nom, dims)
    except ValueError as e:
        raise SM._Refus(str(e)) from None
    c["nom"] = cas.get("nom") or c.get("nom")
    p = c["params"]
    absente = SP.charge_absente(cas) or avant == "neuf"
    if nom in PR.PLATS:
        p["xR"], p["yR"] = 0.0, 0.0
        if avant == "plat" and p0.get("deux_plats"):
            p["deux_plats"] = copy.deepcopy(p0["deux_plats"])
        c["efforts"] = dict(EFFORTS_ZERO, **{k: float(v or 0.0) for k, v in (c.get("efforts") or {}).items() if k in EFFORTS_ZERO})
    else:
        p.update({"repere": "chantier", "pose": p0.get("pose", "debout") if avant in ("tube", "profil") else "debout", "xR": 0.0, "yR": 0.0})
        if avant in ("tube", "profil"):
            for k in ("inclinaison", "base", "zR", "efforts_en"):
                if k in p0:
                    p[k] = copy.deepcopy(p0[k])
            c["efforts"] = dict(EFFORTS_ZERO, **{k: float((cas.get("efforts") or {}).get(k, 0.0) or 0.0) for k in EFFORTS_CHANTIER})
        else:
            p["zR"] = 0.0
            p.pop("efforts_en", None)
            c["efforts"] = dict(EFFORTS_ZERO, **{k: 0.0 for k in EFFORTS_CHANTIER})
            absente = True
    for k in ("nuance_A", "nuance_B"):
        p.setdefault(k, p0.get(k, "S235"))
    c["ecran"] = {"charge_absente": bool(absente), "vue": copy.deepcopy(_ecran(cas).get("vue") or {})}
    _remplacer(etat, cas, c)


def _remplacer(etat: Dict, cas: Dict, *neufs: Dict) -> None:
    """Le cas remplacé par un autre, ou par deux (un par plat) : ouvert, c'est alors celui qui gouverne qui s'ouvre."""
    i = next(k for k, c in enumerate(etat["cas"]) if c is cas)
    for neuf in neufs:
        for k in ("origine",):
            if k in cas and k not in neuf:
                neuf[k] = copy.deepcopy(cas[k])
    etat["cas"][i:i + 1] = list(neufs)
    if len(neufs) > 1:
        if etat["actif"] == i:
            etat["actif"] = i + DP.gouvernant([ET.verifier(c, False) for c in neufs])
        elif etat["actif"] > i:
            etat["actif"] += len(neufs) - 1


def _el_par_id(cas: Dict, ident: str) -> Dict:
    for el in cas["params"].get("elements") or []:
        if str(el.get("id")) == str(ident):
            return el
    raise SM._Refus(f"Bord inconnu : « {ident} »")


def _info_bord(cas: Dict, ident: str, on: bool) -> C.Info:
    """La notice brève d'un bord soudé ou décoché : « Cordon droit décoché (gardé) → dessus et dessous, 22,7 % »."""
    nom = SP.NOMS_BORDS.get(ident, ident)
    forme = SP.nom_forme_plat(cas)
    if SP.charge_absente(cas):
        fin = "charge à poser"
    else:
        r = ET.verifier(cas)
        fin = r.get("taux_texte") or CT.LIBELLES.get(r.get("statut"), "")
    return C.Info(f"Cordon {nom} {'soudé' if on else 'décoché (gardé)'} → {forme}, {fin}")


def _ecrire_phrase(etat: Dict, chemin: List, valeur) -> Optional[C.Info]:
    """Les saisies de l'écran « phrase » (``NOUVEAUX_CHEMINS``) : un chemin, une valeur — le moteur relit, recalcule."""
    cas = SM._cas(etat)
    t = chemin[0]
    if t == "prereglage":
        avant, plats = None, SP.deux_plats(cas)
        if str(valeur) == "perso" and SP.sorte(cas) not in ("neuf", "libre") and not SP.charge_absente(cas):
            avant = ET.verifier(cas).get("taux_texte")
        _poser_tuile(etat, cas, str(valeur))
        if avant:
            # (spécification § 8.5) la notice de « Personnaliser » : les cordons repris et le taux, celui du moteur avant et
            # après — « identique » se lit sur les deux textes, rien n'est recalculé ici
            neuf = SM._cas(etat)
            n = sum(1 for el in neuf["params"].get("elements") or [] if LB.est_actif(el))
            apres = ET.verifier(neuf).get("taux_texte")
            return C.Info(f"Personnalisé : {n} cordon{'s' if n > 1 else ''} repris, taux {apres or '—'}"
                          + (" (identique)" if apres == avant else f" (avant {avant})")
                          + {DP.SYMETRIE: ", sous la charge d'un plat", DP.PAR_PLAT: ", un cas par plat"}.get(plats, ""))
        return None
    s = SP.sorte(cas)
    p = cas["params"]
    ec = _ecran(cas)
    if t == "vue" and len(chemin) == 2:
        v = ec.setdefault("vue", {})
        k = chemin[1]
        if k == "piece":
            v["piece"] = "plat" if v.get("piece", "ame") == "ame" else "ame"
        elif k == "observateur":
            v["observateur"] = "-z" if v.get("observateur", "+z") == "+z" else "+z"
        elif k in ("direct", "moment"):
            v[k] = str(valeur) == "1"
        else:
            raise SM._Refus(f"Réglage de vue inconnu : {k}")
        return None
    if t == "referentiel" and chemin[1:] == ["edition"]:
        if str(valeur) not in RF.EDITIONS:
            raise SM._Refus(f"Édition inconnue : « {valeur} »")
        cas.setdefault("referentiel", RF.defaut())["edition"] = str(valeur)
        return None
    if t == "doublons" and len(chemin) == 3:
        _corriger_doublon(cas, int(chemin[1]), chemin[2])
        return None
    if t == "recouvrement" and len(chemin) == 1:
        # (D8) la réponse à la question du moteur sur un cordon long (``controles.joint_long``), oui ou non — rien d'autre
        # (24/12/2026, SOUD-05 : la longueur et la gorge du moment y étaient écrites, et βLw ne les quittait plus)
        on = C.lire_bool(valeur)
        if on is None or cas.get("config") != "C8" or s == "neuf":
            raise SM._Refus("Recouvrement : oui ou non (cordons libres)")
        if on and not (ET.verifier(cas).get("pieces") or {}).get("longs"):
            raise SM._Refus("Aucun cordon plus long que 150·a : la question du recouvrement ne se pose pas")
        p["recouvrement"] = bool(on)
        return None
    if t == "charge" and chemin[1:] == ["enG"]:
        if s == "neuf":
            raise SM._Refus("Choisir d'abord où sont les cordons")
        on = C.lire_bool(valeur)
        if on is None:
            raise SM._Refus("Charge en un point ou réduite en G")
        if on:
            p["efforts_en"] = "G"
        elif p.get("efforts_en") == "G":
            p["efforts_en"] = "R"                  # (absent ou « R » : la charge en un point, le défaut — rien ne change)
        return None
    if t == "a" and len(chemin) == 1:
        a = SM._nombre(valeur, 3.0, unite="mm")
        ec.pop("gorge", None)
        if s == "tube" or s == "profil":
            d = p["prereglage"]["dims"]
            d["a"] = a
            for ar in d.get("arcs") or []:
                ar["a"] = a
            _regenerer(cas)
        elif s == "plat":
            d = p["prereglage"]["dims"]
            for k in ("a", "a_haut", "a_vert", "a_bas"):
                if k in d:
                    d[k] = a
            for el in p["elements"]:
                el["a"] = a
        else:
            if not p.get("elements"):
                raise SM._Refus("Aucun cordon")
            if not SM._a_gorge(p):
                raise SM._Refus(SM.SANS_GORGE)
            for el in SM._a_gorge(p):
                el["a"] = a
        return None
    if t == "gorge" and chemin[1:] == ["mode"]:
        if valeur == "par_cordon":
            ec["gorge"] = "par_cordon"
        else:
            ec.pop("gorge", None)
            soudes = [el for el in SM._a_gorge(p) if LB.est_actif(el)]
            if soudes:
                a = float(soudes[0]["a"])
                if s in ("tube", "profil"):
                    # (07/12/2026) la gorge d'un tube ou d'un profilé est une DIMENSION (``prereglages.ETAT_BORD_TUBE``)
                    d = p["prereglage"]["dims"]
                    d["a"] = a
                    for ar in d.get("arcs") or []:
                        ar["a"] = a
                    _regenerer(cas)
                else:
                    for el in SM._a_gorge(p):
                        el["a"] = a
        return None
    if s == "plat":
        return _ecrire_plat(cas, chemin, valeur)
    if s in ("tube", "profil"):
        return _ecrire_tube(cas, chemin, valeur)
    if t == "deux_plats" and chemin[1:] == ["mode"] and valeur == DP.PAR_PLAT and DP.reglage(cas):
        # (la carte d'un partage refusé, dans une note d'avant : un cas par plat, sous les efforts que le moteur propose)
        p["deux_plats"] = {"mode": DP.PAR_PLAT, "plats": DP.proposer_par_plat(cas)}
        _remplacer(etat, cas, *DP.separer(cas))
        return C.Info("Un cas par plat : " + " et ".join(DP.NOMS) + ", leurs efforts à compléter")
    if s == "libre" and t == "R":                 # (le point de charge glissé sur le dessin : ses x et y dans le plan du joint)
        try:
            p["xR"], p["yR"] = float(valeur[0]), float(valeur[1])
        except (TypeError, ValueError, IndexError, KeyError):
            raise SM._Refus("Point de charge illisible") from None
        return None
    if s == "libre" and t == "position":
        raise SM._Refus("Le point de charge des cordons libres : x, y et z de R")
    raise SM._Refus(f"Champ inconnu pour ce cas : {'/'.join(str(c) for c in chemin)}")


def _ecrire_plat(cas: Dict, chemin: List, valeur) -> Optional[C.Info]:
    p = cas["params"]
    d = p["prereglage"]["dims"]
    nom = p["prereglage"]["nom"]
    t = chemin[0]
    if t == "bords" and len(chemin) == 3:
        el = _el_par_id(cas, chemin[1])
        k = chemin[2]
        if k == "actif":
            on = C.lire_bool(valeur)
            if on is None:
                raise SM._Refus("Soudé : oui ou non")
            el["actif"] = bool(on)
            if not on:
                # (un angle avec un bord décoché n'existe plus : la passe de ses voisins est refaite)
                TP.toutes_passes(p, all(a["continu"] for a in TP.angles(p)) and bool(TP.angles(p)))
            _regenerer(cas)
            return _info_bord(cas, chemin[1], bool(on))
        if k == "a":
            el["a"] = SM._nombre(valeur, 3.0, unite="mm")
            _ecran(cas)["gorge"] = "par_cordon"
            return None
        if k in ("longueur", "debut"):
            if valeur in (None, "") and k == "longueur":
                el.pop("portion", None)
                el.pop("arete", None)
            else:
                ar = el.get("arete") or el
                Lb = math.hypot(float(ar["x2"]) - float(ar["x1"]), float(ar["y2"]) - float(ar["y1"]))
                po = el.setdefault("portion", {})
                v = SM._nombre(valeur, 0.0 if k == "debut" else 1.0, unite="mm", maxi=round(Lb, 6))      # (au plus l'arête : ce qui est écrit est déposé)
                po[k] = v
                if k == "longueur":
                    po.pop("debut", None)
            _regenerer(cas)
            return None
    if t == "dims" and len(chemin) == 2 and chemin[1] in ("l_haut", "l_bas", "h", "b"):
        if chemin[1] in ("l_haut", "l_bas") and nom not in ("c_gauche", "c_droit") or chemin[1] == "b" and nom in ("c_gauche", "c_droit"):
            raise SM._Refus(f"Dimension inconnue pour ce plat : {chemin[1]}")
        _regenerer(cas, {chemin[1]: SM._nombre(valeur, DIM_MIN, unite="mm")})
        return None
    if t == "passes":
        if valeur not in ("separees", "continue"):
            raise SM._Refus("Passes : séparées ou continue")
        TP.toutes_passes(p, valeur == "continue")
        return None
    if t == "angles" and len(chemin) == 2:
        a = next((x for x in TP.angles(p) if x["id"] == chemin[1]), None)
        if a is None:
            raise SM._Refus(f"Angle inconnu : « {chemin[1]} »")
        TP.basculer_angle(p, *a["elements"])
        return None
    if t == "position" and len(chemin) == 2:
        if chemin[1] == "e":
            _regenerer(cas, {"e": SM._nombre(valeur, unite="mm")})
        elif chemin[1] == "dy":
            _regenerer(cas, {"dy": 0.0 if valeur in (None, "") else SM._nombre(valeur, unite="mm")})
        elif chemin[1] == "z":
            p["zR"] = 0.0 if valeur in (None, "") else SM._nombre(valeur, unite="mm")
        else:
            raise SM._Refus(f"Position inconnue : {chemin[1]}")
        return None
    if t == "R":
        try:
            x, y = float(valeur[0]), float(valeur[1])
        except (TypeError, ValueError, IndexError, KeyError):
            raise SM._Refus("Point de charge illisible") from None
        sg = 1.0 if nom == "c_droit" else -1.0
        _regenerer(cas, {"e": round(float(d.get("e", 0.0)) + sg * x, 4), "dy": round(float(d.get("dy", 0.0) or 0.0) + y, 4)})
        return None
    if t == "deux_plats" and chemin[1:] == ["mode"]:
        if valeur == "un":
            p.pop("deux_plats", None)
        elif valeur == "symetrie":
            p["deux_plats"] = {"mode": DP.SYMETRIE, "symetrie_etablie": True}
        elif valeur == "par_plat":
            base = copy.deepcopy(cas)
            base["params"].pop("deux_plats", None)
            p["deux_plats"] = {"mode": DP.PAR_PLAT, "plats": DP.proposer_par_plat(base)}
            _ecran(cas)["charge_absente"] = False
        else:
            raise SM._Refus(f"Deux plats : « {valeur} » inconnu")
        return None
    if t == "plats" and len(chemin) == 3:
        dp = p.get("deux_plats") or {}
        plats = dp.get("plats") or []
        i = int(chemin[1])
        if dp.get("mode") != DP.PAR_PLAT or not 0 <= i < len(plats) or chemin[2] not in EFFORTS_ZERO:
            raise SM._Refus("Efforts d'un plat : inconnu")
        plats[i]["efforts"][chemin[2]] = 0.0 if valeur in (None, "") else SM._nombre(valeur)
        return None
    raise SM._Refus(f"Champ inconnu pour un plat : {'/'.join(str(c) for c in chemin)}")


def _ecrire_tube(cas: Dict, chemin: List, valeur) -> Optional[C.Info]:
    p = cas["params"]
    d = p["prereglage"]["dims"]
    nom = p["prereglage"]["nom"]
    t = chemin[0]
    if t == "profil":
        rec = CAT.par_nom().get(str(valeur))
        fams = SP.FAMILLES_TUBE if nom == "tube" else SP.FAMILLES_PROFIL
        if rec is None or rec["famille"] not in fams:
            raise SM._Refus(f"Profilé inconnu ici : « {valeur} »")
        if d.get("arcs") and not PR.est_rond(str(valeur)):
            _regenerer(cas, {"profil": str(valeur), "arcs": None, "opposes": False})
            return C.Info(f"{SP.nom_profil(str(valeur))} : soudé tout autour (des arcs : un tube rond seulement)")
        _regenerer(cas, {"profil": str(valeur)})
        return None
    if t == "pose":
        if len(chemin) == 1:
            if valeur == "incline":
                p["pose"] = "debout"
                p["inclinaison"] = {"axe": "Y", "angle": float((p.get("inclinaison") or {}).get("angle") or 30.0)}
                p.pop("base", None)
            elif valeur in ("debout", "paroi", "sous_face"):
                p["pose"] = valeur
                p.pop("inclinaison", None)
                p.pop("base", None)
            elif valeur == "perso":
                # (07/12/2026, cahier § 3) l'orientation libre : on part de l'axe de la pose d'avant ; la base est celle que
                # le moteur construit sur l'axe (``configurations.base_depuis_axe``) — l'axe saisi est gardé pour l'écran
                try:
                    axe = [round(x, 6) + 0.0 for x in CF.base_joint(p)["n"]]
                except ValueError:
                    axe = [0.0, 0.0, 1.0]
                p["pose"] = "perso"
                p["base"] = dict(CF.base_depuis_axe(axe), axe=axe)
                p.pop("inclinaison", None)
            else:
                raise SM._Refus(f"Pose inconnue : « {valeur} »")
            return None
        if chemin[1:] == ["angle"]:
            p["inclinaison"] = {"axe": "Y", "angle": SM._nombre(valeur, -90.0, maxi=90.0)}
            return None
        if len(chemin) == 3 and chemin[1] == "axe" and chemin[2] in ("X", "Y", "Z"):
            if p.get("pose") != "perso":
                raise SM._Refus("L'axe se règle en orientation libre")
            axe = [float(x) for x in ((p.get("base") or {}).get("axe") or (p.get("base") or {}).get("n") or [0.0, 0.0, 1.0])]
            axe["XYZ".index(chemin[2])] = 0.0 if valeur in (None, "") else SM._nombre(valeur)
            try:
                p["base"] = dict(CF.base_depuis_axe(axe), axe=axe)
            except ValueError as e:
                raise SM._Refus(str(e)) from None
            return None
    if t == "position" and chemin[1:] == ["z"]:
        p["zR"] = SM._nombre(valeur, 0.0, unite="mm")
        return None
    if t == "soudure" and nom == "tube":
        if valeur == "tout":
            d["arcs"], d["opposes"] = None, False
        elif valeur == "arc":
            a0 = (d.get("arcs") or [{"centre": 90.0, "longueur": 40.0}])[0]
            d["arcs"], d["opposes"] = [dict(a0)], False
        elif valeur == "deux":
            a0 = (d.get("arcs") or [{"centre": 90.0, "longueur": 40.0}])[0]
            d["arcs"], d["opposes"] = [dict(a0)], True
        elif valeur == "repartis":
            # (07/12/2026, cahier § 3 : « n arcs répartis ») trois arcs comme le premier, à 120° ; le nombre se règle ensuite
            a0 = (d.get("arcs") or [{"centre": 90.0, "longueur": 40.0}])[0]
            d["arcs"], d["opposes"] = _repartis(a0, max(3, len(d.get("arcs") or []))), False
        else:
            raise SM._Refus(f"Soudure : « {valeur} » inconnue")
        _regenerer(cas)
        return None
    if t == "arcs" and nom == "tube":
        arcs = d.get("arcs") or []
        rec = CAT.par_nom().get(str(d.get("profil")))
        r = (rec or {}).get("d", 100.0) / 2.0
        if chemin[1:] == ["+"]:
            # un arc posé au dessin ({debut, fin} en degrés : l'appui long sur le pourtour) ; ou, au clavier (« + arc »),
            # un arc comme le dernier, au milieu de la plus grande partie libre du pourtour
            if isinstance(valeur, dict):
                try:
                    deb, fin = float(valeur["debut"]), float(valeur["fin"])
                except (TypeError, ValueError, KeyError):
                    raise SM._Refus("Arc illisible") from None
                if fin <= deb:
                    raise SM._Refus("Arc trop court")
                neuf = {"centre": (((deb + fin) / 2.0) % 360.0 + 360.0) % 360.0, "longueur": round(math.radians(fin - deb) * r, 1)}
            else:
                modele = dict(arcs[-1]) if arcs else {"longueur": 40.0}
                neuf = {k: v for k, v in modele.items() if k in ("longueur", "balayage", "a")}
                neuf["centre"] = _centre_libre(_arcs_poses(d), r) if arcs else 90.0
            arcs = _arcs_poses(d)                     # (l'opposé d'un arc « × 2 » devient un arc à lui : il reste soudé)
            arcs.append(neuf)
            d["arcs"], d["opposes"] = arcs, False
            _regenerer(cas)
            return None
        if chemin[1:] == ["n"]:
            n = int(SM._nombre(valeur, 1.0, entier=True, maxi=float(N_ARCS_MAX)))
            a0 = arcs[0] if arcs else {"centre": 90.0, "longueur": 40.0}
            d["arcs"], d["opposes"] = _repartis(a0, n), False
            _regenerer(cas)
            return None
        i = int(chemin[1])
        if not 0 <= i < len(arcs):
            raise SM._Refus("Arc inconnu")
        a = arcs[i]
        k = chemin[2]
        if k == "longueur":
            a["longueur"] = SM._nombre(valeur, 1.0, unite="mm")
            a.pop("balayage", None)
        elif k in ("balayage", "depart"):
            # (07/12/2026) l'arc dit par son départ et son balayage (le repli de l'éditeur, à 0,1° près) : la valeur
            # affichée, reprise telle quelle, ne change rien — l'arc n'est pas déplacé d'un arrondi
            bal = PR.balayage_arc(a, r)
            dep = (float(a.get("centre", 0.0) or 0.0) - bal / 2.0) % 360.0
            v = SM._nombre(valeur, 1.0 if k == "balayage" else None, maxi=360.0 if k == "balayage" else None, unite="°")
            if abs(v - round(bal if k == "balayage" else dep, 1)) < 1e-9:
                return None
            if k == "balayage":
                a["balayage"] = v
                a.pop("longueur", None)
                a["centre"] = ((dep + v / 2.0) % 360.0 + 360.0) % 360.0      # (le départ reste où il est)
            else:
                a["centre"] = ((v + bal / 2.0) % 360.0 + 360.0) % 360.0
        elif k == "centre":
            a["centre"] = ((SM._nombre(valeur) % 360.0) + 360.0) % 360.0
        elif k in ("debut", "fin"):
            demi = PR.balayage_arc(a, r) / 2.0
            c0 = float(a.get("centre", 0.0))
            autre = c0 + demi if k == "debut" else c0 - demi
            v = SM._nombre(valeur)
            bal = ((autre - v) if k == "debut" else (v - autre)) % 360.0
            if bal < 1.0:
                raise SM._Refus("Arc trop court")
            a["longueur"] = round(math.radians(bal) * r, 1)
            a.pop("balayage", None)                         # (l'arc se dit d'une seule façon, SOUD-15)
            a["centre"] = (((v + bal / 2.0) if k == "debut" else (autre + bal / 2.0)) % 360.0 + 360.0) % 360.0
        elif k == "a":
            a["a"] = SM._nombre(valeur, 3.0, unite="mm")
        elif k == "retirer":
            del arcs[i]
            if not arcs:
                d["arcs"], d["opposes"] = None, False
        else:
            raise SM._Refus(f"Champ d'arc inconnu : {k}")
        _regenerer(cas)
        return None
    raise SM._Refus(f"Champ inconnu pour un tube : {'/'.join(str(c) for c in chemin)}")


N_ARCS_MAX = 12                  # arcs répartis : au plus (au-delà, « tout autour » ou des tronçons)


def _repartis(a0: Dict, n: int) -> List[Dict]:
    """n arcs comme ``a0`` (sa longueur ou son balayage, sa gorge), répartis à 360/n degrés à partir de son centre."""
    base = {k: v for k, v in a0.items() if k in ("longueur", "balayage", "a")}
    c0 = float(a0.get("centre", 90.0) or 0.0)
    return [dict(base, centre=round((c0 + k * 360.0 / n) % 360.0, 6)) for k in range(n)]


def _arcs_poses(d: Dict) -> List[Dict]:
    """Les arcs d'un tube tels qu'ils sont soudés : « × 2 opposés » donne à chaque arc son opposé, explicite."""
    arcs = [dict(a) for a in d.get("arcs") or []]
    if d.get("opposes"):
        arcs += [dict(a, centre=(float(a.get("centre", 0.0) or 0.0) + 180.0) % 360.0) for a in arcs]
    return arcs


def _centre_libre(arcs: List[Dict], r: float) -> float:
    """Le milieu (degrés) de la plus grande partie LIBRE du pourtour, entre les arcs posés : où poser un arc de plus."""
    bornes = []
    for a in arcs:
        bal = PR.balayage_arc(a, r)
        c = float(a.get("centre", 0.0) or 0.0)
        bornes.append(((c - bal / 2.0) % 360.0, bal))
    bornes.sort()
    meilleur, centre = -1.0, 90.0
    for k, (deb, bal) in enumerate(bornes):
        fin = deb + bal
        suivant = bornes[(k + 1) % len(bornes)][0] + (360.0 if k == len(bornes) - 1 else 0.0)
        libre = suivant - fin
        if libre > meilleur:
            meilleur, centre = libre, (fin + libre / 2.0) % 360.0
    return round(centre, 1)


def _corriger_doublon(cas: Dict, i: int, quoi: str) -> None:
    """« Garder un », « Fusionner », « Oui, deux faces » : la proposition que le MOTEUR a calculée, appliquée."""
    res = ET.verifier(cas)
    ds = [x for x in res.get("doublons") or []]
    if not 0 <= i < len(ds):
        raise SM._Refus("Doublon inconnu")
    d = ds[i]
    els = cas["params"]["elements"]
    if quoi == "garder":
        j = (d.get("garder_un") or {}).get("retire", d["elements"][1])
        del els[j]
    elif quoi == "fusionner":
        fu = d.get("fusion") or {}
        if not fu.get("possible"):
            raise SM._Refus(f"Fusion impossible : {fu.get('raison') or 'non proposée'}")
        a, b = d["elements"]
        els[a] = copy.deepcopy(fu["element"])
        del els[b]
    elif quoi == "deux_faces":
        df = d.get("deux_faces") or {}
        if not df:
            raise SM._Refus("Deux faces : la question n'est pas posée")
        a, b = d["elements"]
        els[a]["paire"] = els[b]["paire"] = df["paire"]
    else:
        raise SM._Refus(f"Correction inconnue : {quoi}")

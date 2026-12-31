# -*- coding: utf-8 -*-
"""Charges sur plancher (api_web/plancher.py) — LE CADRE RÉSULTAT : le verdict, les alertes, une ligne par famille de
vérifications, un bloc par engin (chaque appui, son répartiteur), le conseil, et les vues du centre.
"""
from typing import Dict, List, Optional, Tuple

from plancher.charges import ecriture as EC
from plancher.charges import etat as ET
from plancher.charges import operations as OP
from plancher.charges.modele import GAMMA_S

from . import commun as C
from . import dessin_plancher as DP
from . import plancher_fenetres as PF
from . import plancher_saisie as PS

CLASSES_BLOC = {"p": "ok", "f": "warn", "r": "nok", "v": "warn"}


def _niveau(res: Dict) -> str:
    """La couleur d'un cas : celle du taux (C.niveau) ; rouge dès que le moteur le déclare non conforme ; « à vérifier » quand
    une ligne non vérifiée empêche de conclure (``a_verifier``)."""
    if not res or res.get("statut") is None:
        return "x"
    if res["statut"] == "refus":
        return "c"
    return "r" if res["statut"] == "nok" else "v" if res.get("a_verifier") else C.niveau(res["taux_max"])


def _piece_famille(vs: List[Dict], noms=()) -> str:
    """La « pièce » d'une ligne de famille : l'objet gouvernant, et le nombre d'autres lignes."""
    g = vs[0]
    autres = len(vs) - 1
    o = PS._txt(g["objet"]).replace("bande gouvernante ", "")
    if " sous " in o:
        o = "sous " + o.split(" sous ", 1)[1]
    elif g["famille"] == "filiere":
        o = o.replace(" · ", " ")
    return C.phrase(PS._court(o), noms=noms) + (f" +{autres}" if autres else "")          # (``o`` est déjà écrit à la française : ``_txt``)


def _cle_famille(v: Dict):
    """L'ordre des lignes d'une famille, la plus défavorable d'abord : non conforme, puis à vérifier, puis taux, puis non vérifiée."""
    return (v["statut"] == "nok", bool(v.get("a_verifier")), v["taux"] if v["taux"] is not None and v["statut"] in PF.CHIFFRES + ("info",) else -1.0,
            v["statut"] == "non_verifie")


def _calcul_de(fam: str, v: Dict, calc: Dict) -> str:
    """La fenêtre qu'ouvre une ligne : l'élément (hourdis), la dalle, ou la famille."""
    if fam in ("flexion", "tranchant") + PF.FAM_ELEMENT:
        if calc["plancher"].type == "hourdis":
            el = next((e for e in calc["res"]["elements"] if e["nom"] == v["objet"]), None)
            return f"el-{el['index']}" if el else ""
        return "dalle"
    return {"local": "local", "plateau": "plateau", "filiere": "filiere", "joint": "joint"}.get(fam, "")


def _lignes_familles(calc: Dict) -> Tuple[str, List[str]]:
    """Une ligne par famille de vérifications (les barres de l'écran d'origine), la plus défavorable de chacune : l'objet
    qui gouverne, son taux, ce qu'elle compare."""
    res = calc["res"]
    g = res.get("gouverne") or {}
    nature, gQ = getattr(calc["plancher"], "nature", "service"), calc["params"].gamma_Q
    out, fenetres = "", []
    for fam in PF.ORDRE_FAM:
        vs = sorted((v for v in res["verifications"] if v["famille"] == fam), key=_cle_famille, reverse=True)
        if not vs:
            continue
        v = vs[0]
        cal = _calcul_de(fam, v, calc)
        fenetres.append(cal)
        texte = PF._texte_taux(v)
        gov = not texte and fam == g.get("famille") and v["objet"] == g.get("objet")
        # (25/12/2026, lot 3) le CRITÈRE que le moteur nomme (un répartiteur en bois : « écrasement », « cisaillement ») se lit sur la
        # ligne, devant ce qu'elle compare — comme les lignes des assemblages (« pression diamétrale – âme : … ») : le cadre de ce
        # qui gouverne, qui le disait seul, ne se redit plus au-dessus du tableau
        quoi = PF._quoi(v, nature, gQ)
        if v.get("critere") and quoi:
            quoi = f"{C.esc(v['critere'])} : {quoi}"
        out += PF._ligne(PF.LIB_FAM[fam], quoi, _piece_famille(vs, calc["noms"]), C.pct(v["taux"]) if not texte else None, PF._niv(v), calcul=cal, gov=gov,
                      texte=texte)
    return out, fenetres


GRAVITE = "cpfvr"                        # de la moins grave à la plus grave : sans taux, conforme, attention, à vérifier, non conforme
MOTS_APPUI = {"local": "effet local", "plateau": "plateau", "filiere": "filière"}


def _pire_appui(res: Dict, cas: Dict, ref: str, el: Dict) -> Optional[Dict]:
    """La vérification qu'un appui sollicite quand elle est plus GRAVE que le taux de l'élément qui le porte : un autre élément
    que chargent ses morceaux, l'effet local, son plateau ou sa filière. None : le taux de l'élément dit l'état de l'appui (24/12/2026 :
    « Conforme · 29 % » à côté de « répartiteur exigé »)."""
    els, lignes = _cible(res, cas, ref=ref)
    noms = [e["nom"] for e in els]
    vs = [{"famille": "element", "objet": e["nom"], "taux": e["taux"], "statut": "ok"} for e in els] + lignes + [
        v for v in res["verifications"] if v["objet"] in noms]
    if not vs:
        return None
    pire = max(vs, key=lambda v: (GRAVITE.index(PF._niv(v)), v["taux"] or 0.0))
    return pire if GRAVITE.index(PF._niv(pire)) > GRAVITE.index(C.niveau(el["taux"])) else None


def _blocs_appuis(etat: Dict, cas: Dict, calc: Dict) -> List[Tuple[str, str, Optional[float], str, str, str]]:
    """Par engin, puis pour les étançons : (titre du bloc, ses lignes, son taux le plus fort, la fenêtre de son bouton, ce
    qu'il porte, sa couleur) — chaque appui, sa charge, son répartiteur (un clic ouvre le sélecteur), l'élément qui le porte
    et le taux de cet élément : le tableau « Appuis de E1 » de l'écran d'origine. Une vérification de l'appui plus grave que
    ce taux prend sa place (``_pire_appui``), et le bloc a l'état de sa pire ligne."""
    res, index = calc["res"], calc["index"]
    refs = list(index["empreintes"])
    out = []

    def ligne(ref, nom, P, phi, el):
        rp = cas["repartiteurs"].get(ref)
        piece = PS.SANS if not rp else (PS._court(rp["nom"]) if rp["type"] == "plateau" else f"Filière {rp['id']}")
        taux = el["taux"] if el else None
        niv, porte, texte, cal = C.niveau(taux), f"porté par {C.esc(el['nom'])}" if el else "", "", ""
        if el:
            cal = _calcul_de("flexion", {"objet": el["nom"]}, calc)
            v = _pire_appui(res, cas, ref, el)
            if v and v["famille"] == "element":
                niv, taux, porte, cal = PF._niv(v), v["taux"], f"{porte}, {C.esc(v['objet'])}", _calcul_de("flexion", v, calc)
            elif v and v["taux"] is None and v["objet"] in [e["nom"] for e in res["elements"]]:
                niv = PF._niv(v)                       # une réserve sur l'élément lui-même : son taux reste, l'état la dit
            elif v:
                niv, texte, cal = PF._niv(v), PF._texte_taux(v), _calcul_de(v["famille"], v, calc)
                taux = taux if texte else v["taux"]
                porte += "" if v["statut"] == "nok" and texte else f" · {MOTS_APPUI.get(v['famille'], PF.LIB_FAM.get(v['famille'], '').lower())}"
        # (lot DH, K5.3c) la charge P·φ : la saisie P relue telle que saisie quand φ = 1, le produit sinon (un résultat)
        return (PF._ligne(f"{nom} · {EC.charge(P, phi)}{C.NBSP}kN", porte, C.esc(piece), C.pct(taux) if taux is not None else None, niv, calcul=cal,
                       pk=f"rep-{refs.index(ref)}", texte=texte if taux is not None else "—"), cal, taux, niv)

    def bloc(titre, ls, quoi):
        ts = [t for _, _, t, _ in ls if t is not None]
        out.append((titre, "".join(h for h, _, _, _ in ls), max(ts) if ts else None, next((k for _, k, _, _ in ls if k), ""), quoi,
                    max((n for _, _, _, n in ls), key=GRAVITE.index)))
    gabs = ET.gabarits(etat)
    els = {e["nom"]: e for e in res.get("elements", [])}
    for c in cas["charges"]:
        if c["type"] != "engin" or c["ref"] not in index["engins"]:
            continue
        nom_engin = gabs[c["gabarit"]]["nom"].split(" · ")[0].split(" (")[0] if c.get("gabarit") in gabs else ""
        bloc(f"Appuis de {c['ref']}", [ligne(li["ref"], li["appui"], li["P"], li["phi"], els.get(li["element"]))
                                       for li in OP.appuis_engin(cas, res, calc["plancher"], index, c["ref"])], C.esc(PS._court(nom_engin)))
    tours = [index["empreintes"][c["ref"]] for c in cas["charges"] if c["type"] == "ponctuel" and c["ref"] in index["empreintes"]]
    if tours:
        bloc("Étançons", [ligne(e.ref, e.ref, e.P, e.phi, OP.element_porteur(res, calc["plancher"], e.y)) for e in tours],
             f"{len(tours)} étançon{'s' if len(tours) > 1 else ''}")
    return out


def _verdict(calc: Dict) -> str:
    """Ce qui se dit sous la tête, AVANT le tableau, et que le tableau ne dit pas : la raison d'un refus (en rouge, charte
    E19), un répartiteur exigé sans p_adm, « aucune charge posée ». Rien quand une vérification gouverne : sa ligne est
    dans le premier bloc, sous le filet bleu (charte E26)."""
    res = calc.get("res")
    if not res or res["statut"] == "refus":
        titre, txt = (("Vérification impossible", "aucun calcul n'est fait : voir ci-dessous") if res else
                      ("Valeur à corriger", "aucun calcul tant qu'elle n'est pas corrigée : voir ci-dessous") if calc.get("a_corriger") else
                      ("Calcul impossible", "ce cas n'a pas pu être calculé : voir ci-dessous"))
        # (25/12/2026) le verdict est un MOT, dans la tête (``resultat``) ; ici sa raison, en rouge, sous lui (charte E19)
        return C.avis(f"<b>{titre}</b> — {txt}", grave=True)
    t = res["taux_max"]
    niv = _niveau(res)
    sans = sorted((v for v in res["verifications"] if v["statut"] == "nok" and v["taux"] is None), key=lambda v: v["objet"])
    if sans and t <= 1:
        v = sans[0]
        return C.gouverne(f'{PF.LIB_FAM.get(v["famille"], v["famille"])} · {C.esc(v["objet"])}', "répartiteur exigé : p<sub>adm</sub> non renseignée"
                          + (f" · {len(sans)} charges concernées" if len(sans) > 1 else ""), C.pct(t), niv)
    if not res.get("gouverne"):
        # (sans taux : un « 0 % » à côté de « aucune charge » ne dit rien)
        return C.gouverne("Aucune charge posée", "poids propre et charges présentes seulement", None, "p")
    # la vérification qui gouverne est une LIGNE du premier bloc, « Vérifications », sous le filet bleu : elle ne se redit pas
    # au-dessus de lui (charte d'ergonomie E26 ; le propriétaire, 26/11/2026 : « ça ne sert à rien de l'afficher alors qu'en
    # dessous on le voit »). Ne se dit ici que ce que le tableau ne dit PAS : un refus, un répartiteur exigé, aucune charge.
    return ""


OU_COMPLETER = [  # (morceau du message du moteur, où le site le règle) — les messages parlent des étapes de l'écran d'origine
    ("résistances M_Rd et V_Rd du catalogue", "Section 2 « Hourdis » : choisir un type du catalogue, ou saisir M<sub>Rd</sub> et V<sub>Rd</sub> de "
                                              "la fiche du fabricant."),
    ("pour un élément de", "Section 2 « Hourdis » : la largeur d'élément de la fiche, ou M<sub>Rd</sub> et V<sub>Rd</sub> du fabricant pour celle-ci."),
    ("charge par appui non renseignée", "Section 3 « Charges » : la charge de chaque appui de l'engin (tableau de stabilité du constructeur)."),
    ("Prédalle sans chape durcie", "Section 2 « Prédalle » : cocher « Chape durcie » une fois la chape durcie."),
    ("hors du plancher", "Section 3 « Charges » : la position x, y de la charge, ou section 1 la portée ; un plateau décalé (Δx, Δy) "
                         "peut aussi sortir du plancher."),
    ("hors de la filière", "Section 4 « Répartiteurs » : la position ou la longueur de la filière, ou les appuis qu'elle porte ; "
                           "section 3 la position de la charge (une filière ne suit pas la charge qu'on déplace)."),
    ("la semelle sort du plateau", "Section 3 « Charges » : le décalage Δx, Δy du plateau sous cet appui (la semelle reste sur le plateau)."),
    ("au-delà de l'entraxe des étais", "Section 3 : la position de la charge, dans la travée de l'appui A au premier étai ; ou section 2 "
                                       "l'entraxe des étais (vide : sans étais)."),
    ("plus grand que la portée", "Section 2 « Prédalle » : l'entraxe des étais, au plus la portée L."),
    ("dépasse le plancher", "Section 4 « Répartiteurs » : la position, la longueur ou l'orientation de la filière."),
    ("résistance f absente (fy/γM0", "Section 4 : un autre élément pour cette filière, ou section 5 une fiche de filière avec sa résistance f."),
    ("module E absent", "Section 4 : un autre élément pour cette filière, ou section 5 une fiche de filière avec son module E."),
    ("MPa enregistré, ", "Section 5 « Bibliothèque et fiches » : une nouvelle fiche de cet élément (E suit le matériau), ou garder E s'il a été "
                         "saisi à dessein."),
    ("résistance de flexion f absente","Section 3 : un autre répartiteur sous cet appui, ou section 5 une fiche de plateau avec sa résistance f."),
    ("valeur du fournisseur à renseigner", "Section 5 « Bibliothèque et fiches » : une fiche de cette plaque, déclarée rigide, avec sa "
                                           "pression admissible publiée."),
    ("à la même place", "Section 4 « Répartiteurs » : une seule filière sous ces appuis (« appuis portés »), ou des filières qui ne se "
                        "touchent pas ; section 3, des plateaux plus petits."),
    ("sans classe de résistance", "Section 5 « Bibliothèque et fiches » : une fiche en Bois C24 ou en Azobé si c'est l'un d'eux ; sinon, à "
                                  "vérifier à part."),
    ("n'est pas une pièce de bois", "Section 5 « Bibliothèque et fiches » : une fiche avec le matériau de ce profilé, ou une section en "
                                    "rectangle b × h."),
    ("Empreinte plus grande que le plateau", "Section 3 : un plateau plus grand que la semelle de l'appui."),
    ("même référence", "Section 3 : deux charges portent la même référence (fichier modifié à la main) : en retirer une."),
    ("torsion non vérifiée", "Section 3 « Charges » : la charge sur l'axe d'un hourdis ; ou section 2 « Hourdis » : un type du catalogue, dont "
                             "les âmes sont connues."),
    ("zone fissurée", "Section 2 « Hourdis » : M<sub>cr</sub> du fabricant ; ou section 3, la charge plus loin de l'appui ; ou section 4, "
                      "une filière en travers."),
    ("sous l'armature minimale", "Section 2 : A<sub>s</sub>, l'armature inférieure dans le sens porteur ; sinon, la dalle à vérifier à part."),
    # (réunion de l'étape 5 : le moteur écrit le symbole avec son indice, « γ_s » — le morceau suit, sinon la ligne « Où compléter » se tait)
    ("coefficient acier γ_s", f"Section 2 : γ<sub>s</sub> = {C.nb(GAMMA_S)}, comme aux Dalles et aux Poutres."),
    ("enregistré ; pour", "Section 5 « Bibliothèque et fiches » : une nouvelle fiche de cet élément, f vide (la f<sub>y</sub> de son "
                          "épaisseur est lue dans la table), ou garder f s'il a été saisi à dessein."),
    # la variante « hors table » du même avis (etat.avis_f_enregistre : « … enregistré ; S235 laminé de 300 mm : le tableau
    # 3.3 ANB s'arrête à 250 mm (f_y) : à vérifier. ») — là, un f vide serait refusé : la table ne donne rien
    ("(f_y) : à vérifier", "Section 5 « Bibliothèque et fiches » : la table s'arrête avant cette épaisseur (elle ne donne pas "
                           "f<sub>y</sub>) : garder f s'il a été saisi à dessein, sinon une nouvelle fiche de cet élément avec le f "
                           "du fournisseur."),
]


def _ou_completer(msg: str) -> str:
    """Où, sur le site, régler ce que le message du moteur demande."""
    return "".join(f'<span class="chp-ou"><b>Où compléter</b> · {t}</span>' for k, t in OU_COMPLETER if k in (msg or ""))


def _alertes(etat: Dict, cas: Dict, calc: Dict) -> str:
    """Ce qui doit se lire AVANT les lignes du résultat, sous le verdict : ce qui empêche de conclure (``a_verifier``), les fiches
    d'acier dont le f enregistré dépasse la table (``etat.avis_materiau``), une nature contraire à celle du catalogue (F11) et les
    hypothèses que le moteur déclare « attention » (P-8 : étais en place, report sur l'étage inférieur non modélisé)."""
    res = calc.get("res")
    if not res or res["statut"] == "refus":
        return ""
    avis = "".join(C.message(PS._html(a, calc["noms"]) + _ou_completer(a), grave=True)
                   for a in [f"À vérifier — {x}" for x in OP.a_verifier(res)] + calc.get("avis", []))
    return avis + _alerte_nature(etat, cas, calc) + "".join(C.message(PS._html(v["methode"], calc["noms"]), grave=True) for v in res["verifications"]
                                                 if v["famille"] == "hypothese" and v["statut"] == "attention" and not v.get("a_verifier"))


def _alerte_nature(etat: Dict, cas: Dict, calc: Dict) -> str:
    """Audit du 28/11/2026 (F11) : la nature « service » choisie sur un type du catalogue d'un fabricant qui publie des
    valeurs de CALCUL (Ergon : Rd) retire les coefficients γ en silence — le site le dit en rouge."""
    pl = calc.get("plancher")
    if pl is None or pl.type != "hourdis":
        return ""
    fiche = ET.types_hourdis(etat).get(cas["plancher"]["hourdis"].get("type_cat"))
    if not fiche or fiche.get("generique") or fiche.get("nature") in (None, pl.nature) or not fiche.get("catalogue"):
        return ""
    return C.message(f"<b>Nature des valeurs</b> : le type « {C.esc(fiche['nom'])} » du catalogue publie des valeurs "
                     f"{'de CALCUL (R<sub>d</sub>)' if fiche['nature'] == 'Rd' else 'ADMISSIBLES de service'} ; la nature « "
                     f"{'service' if pl.nature == 'service' else 'R<sub>d</sub>'} » choisie (section 2) n'est pas la sienne.", grave=True)


def _conseil(cas: Dict, res: Dict, groupes: List[List[str]]) -> str:
    """Quoi faire d'un cas non conforme, selon ce qui l'est (HTML) : des actions possibles à l'écran, elles seules. ``groupes`` : les appuis sous
    lesquels une filière peut se proposer (``operations.groupes_en_defaut``) ; aucun, le conseil ne l'offre pas. Un répartiteur exigé
    sous un appui, ou qui ne tient pas lui-même, se règle là : aucune position de l'engin ni aucune filière proposée n'y change rien
    (24/12/2026 : le message envoyait au balayage). Une file d'étais n'est pas un appui : rien ne se pose dessous (24/12/2026 : le
    message l'exigeait)."""
    nok = [v for v in res["verifications"] if v["statut"] == "nok"]
    types = {c["type"] for c in cas["charges"]}
    files = {c["ref"] for c in cas["charges"] if c["type"] == "lineaire"}
    exiges = {v["objet"].split(" sous ", 1)[-1] for v in nok if v["taux"] is None}
    sous_file = {pt["ref"] for pt in res["patches"] if pt["origine"] in files} & exiges
    fams = {v["famille"] for v in nok if v["taux"] is not None}
    etai = "File d'étais : décrire chaque étai comme un étançon (section 3 « Charges »)"
    out = ["Section 3 « Charges » : un plateau ou une filière sous chaque appui (répartiteur exigé)"] if exiges - sous_file else []
    if sous_file:
        out.append(etai + ", ou saisir p<sub>adm</sub> de la membrure (section 2 « Hourdis »)")
    if "plateau" in fams:
        out.append("Section 3 « Charges » : un autre plateau sous l'appui")
    if "filiere" in fams:
        out.append("Section 4 « Répartiteurs » : un autre élément pour la filière")
    if fams - {"plateau", "filiere"}:
        if groupes:
            out.append("Section 4 « Répartiteurs » : proposer une filière sous les appuis en défaut")
        elif cas["filieres"] and types & {"engin", "ponctuel"}:
            out.append("Section 4 « Répartiteurs » : une filière plus longue ou plus raide, ou à une autre place")
        elif files and not sous_file:
            out.append(etai + ", puis proposer une filière dessous")
        elif "surfacique" in types and not files:
            out.append("Section 3 « Charges » : un stock plus léger, ou à une autre place")
        if not exiges and "engin" in types:
            out.append("vue « Balayage » : les positions admissibles de l'engin")
    return " ; ".join(out) + "." if out else ""


def _messages(cas: Dict, calc: Dict) -> str:
    res = calc.get("res")
    out = ""
    if not res:
        return C.message(C.symb_math(calc.get("erreur", "Calcul impossible")) + _ou_completer(calc.get("erreur", "")), grave=True)
    if res["statut"] == "refus":
        return C.message(C.symb_math(res["message"]) + _ou_completer(res["message"]), grave=True)
    nv = [v for v in OP.non_verifies(res) if not v.get("a_verifier")]          # (celles-là se lisent déjà sous le verdict)
    if nv:
        out += C.message(f"{C.compte(len(nv), 'ligne non vérifiée', 'lignes non vérifiées')} : paramètre à transcrire ou donnée absente — voir le détail.")
    for v in res["verifications"]:
        if v["famille"] == "hypothese" and v["statut"] != "attention":
            out += C.message(PS._html(v["methode"], calc["noms"]))
    conseil = _conseil(cas, res, OP.groupes_en_defaut(cas, res, calc["plancher"], calc["index"])) if res["statut"] == "nok" else ""
    if conseil:
        out += C.message(conseil)
    prop = cas["site"].get("proposition")
    if prop and prop.get("empreinte") == PS._empreinte(cas):
        if not prop["trouve"] and not prop.get("essais"):
            # audit du 28/11/2026 (PL-E15) : « … sous 100 % (0 essais) » quand aucun appui n'était en défaut
            out += C.message("Aucun appui en défaut : rien à proposer.")
        else:
            out += C.message(C.esc(OP.phrase_proposition(prop)), grave=not prop["trouve"])
    return out


def _fenetres(cas: Dict, calc: Dict) -> str:
    res = calc.get("res")
    if not res or res["statut"] == "refus":
        return ""
    out = ""
    if calc["plancher"].type == "hourdis":
        out += "".join(PF._fen_element(cas, calc, e) for e in res["elements"])
    else:
        out += PF._fen_dalle(cas, calc)
    fams = {v["famille"] for v in res["verifications"]}
    for fam, f in (("local", PF._fen_local), ("plateau", PF._fen_plateau), ("filiere", PF._fen_filiere), ("joint", PF._fen_joint)):
        if fam in fams:
            out += f(cas, calc)
    return out


def _vues(etat: Dict, cas: Dict, calc: Dict) -> List[Dict]:
    """Les vues de la toile : le plan à l'échelle, la coupe sous un appui, le balayage de l'engin, le détail des
    vérifications, la méthode et la bibliothèque (tableaux)."""
    vues = []
    res = calc.get("res")
    i = etat["actif"]
    if "index" in calc and not calc.get("sans_dessin"):
        res_d = res or {"elements": [], "patches": []}
        ctx = ET.contexte_dessin(etat, cas, res_d, calc["plancher"], calc["index"])
        B = calc["plancher"].B
        # (lot DH, K5.3c : la portée et la largeur d'une dalle SAISIES, relues telles que saisies ; la largeur d'un plancher
        #  de hourdis, n × b, un produit)
        pl_ = cas["plancher"]
        B_txt = C.fr(B, 2) if pl_["type"] == "hourdis" else C.saisie(pl_[pl_["type"]]["largeur"], 2, 3)
        vues.append({"cle": "plan", "titre": "Plan du plancher", "court": "Plan", "svg": DP.plan(ctx, f"chp{i}p"),
                     "legende": f"{C.saisie(pl_['L'], 2, 3)} × {B_txt} m"})
        refs = list(calc["index"]["empreintes"])
        if refs:
            cas_c = dict(cas, selection=PS._appui_coupe(cas, refs))
            cc = ET.contexte_coupe(etat, cas_c, res_d, calc["plancher"], calc["index"])
            ref = cas_c["selection"].split(":", 1)[1]
            vues.append({"cle": "coupe", "titre": f"Coupe sous {ref}", "court": "Coupe", "svg": DP.coupe(cc, f"chp{i}c"),
                         "legende": f"élément {cc['nom_element']} · {EC.charge(cc['P_saisi'], cc['phi'])} kN · éléments voisins, couche de compression, diffusion"})
        ref_b = PS._balaye(cas)
        if ref_b and res and res["statut"] != "refus":
            b = OP.balayage(etat, cas, res, ref_b)
            if b:
                bb = b["balayage"]
                vues.append({"cle": "balayage", "titre": f"Balayage de {ref_b}", "court": "Balayage",
                             "svg": DP.vue_balayage(bb, b["x_actuel"], b["L"], OP.legende_balayage(bb), DP.plan(ctx, f"chp{i}b", DP.SOUS_BANDEAU), f"chp{i}s"),
                             "legende": "taux du plancher entier selon la position x du centre de l'engin"})
    if res and res["statut"] != "refus" and res["verifications"]:
        vues.append({"cle": "detail", "titre": "Détail des vérifications", "court": "Détail", "svg": DP.vue_detail(res, calc["plancher"].type, getattr(calc["plancher"], "nature", "service")),
                     "legende": "par élément, puis chaque vérification avec sa méthode"})
    vues.append({"cle": "methode", "titre": "Méthode et bibliothèque", "court": "Méthode",
                 "svg": DP.vue_methode(ET.gabarits(etat), ET.repartiteurs_disponibles(etat), ET.types_hourdis(etat), calc.get("params")),
                 "legende": "les mêmes textes que la note · engins, plateaux, hourdis, profilés et leurs sources"})
    return vues


def _etat_bloc(t: Optional[float], niv: str, seul: bool = False) -> str:
    """L'état d'un bloc (du texte) : son MOT (« Conforme ») quand le résultat en a plusieurs — chacun dit le sien ; RIEN
    pour un bloc ``seul``, dont le mot est celui de la tête ; sans taux, « — ». Jamais le taux : il se lit sur les lignes
    du bloc, juste dessous (charte d'ergonomie E26)."""
    if t is None:
        return "—"
    return "" if seul else C.STATUTS[niv][1]


def _cible(res: Dict, cas: Dict, ref: Optional[str] = None, fid: Optional[str] = None) -> Tuple[List[Dict], List[Dict]]:
    """Ce que l'appui ``ref`` (ou la filière ``fid``) sollicite, lu dans le résultat du moteur : (les éléments que chargent ses
    charges après répartition, les lignes de l'effet local sous ces charges puis celles du plateau ou de la filière)."""
    if ref is not None:
        rp = cas["repartiteurs"].get(ref) or {}
        fid = rp.get("id") if rp.get("type") == "filiere" else None
    if fid is not None:
        f = next((x for x in cas.get("filieres", []) if x["id"] == fid), None)
        nom = f"{fid} · {f['nom']}" if f else ""
        pts = [pt for pt in res.get("patches", []) if pt.get("origine") == nom]
        propres = [v for v in res["verifications"] if v["famille"] == "filiere" and v["objet"] == nom]
    else:
        pts = [pt for pt in res.get("patches", []) if pt["ref"] == ref]
        propres = [v for v in res["verifications"] if v["famille"] == "plateau" and v["objet"].endswith(" sous " + str(ref))]
    refs = {pt["ref"] for pt in pts}
    els = {}
    for pt in pts:
        for e in res.get("elements", []):
            if min(e["y1"], pt["y"] + pt["b"] / 2) - max(e["y0"], pt["y"] - pt["b"] / 2) > 1e-9 or e["y0"] <= pt["y"] < e["y1"]:
                els[e["nom"]] = e
    locaux = [v for v in res["verifications"] if v["famille"] == "local" and (v["objet"].split(" sous ", 1)[-1] in refs or refs & set(v.get("groupe", ())))]
    return list(els.values()), locaux + propres

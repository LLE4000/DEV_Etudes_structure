# -*- coding: utf-8 -*-
"""Prédalle en béton armé — le JOINT entre deux prédalles et ses BARRES DE COUTURE (lot 5 ; décisions du propriétaire
du 13/11/2026, docs/site/DALLES_FUSION.md § 10).

LE JOINT. Les prédalles portent dans la direction PRINCIPALE ; deux prédalles voisines se touchent par un joint
parallèle à cette direction. Au joint, la peau est coupée : la base SECONDAIRE, posée dans la peau en usine, s'y
interrompt. La continuité de la direction secondaire est rendue par des BARRES DE COUTURE posées SUR les prédalles, au
chantier, à cheval sur le joint ; elles recouvrent la base secondaire de chaque côté.

La direction secondaire est donc VÉRIFIÉE DEUX FOIS : en pleine prédalle (les deux faces secondaires du moteur des
dalles) et AU JOINT (ici) — les MÊMES formules (beton/dalle/moteur.py, une seule copie), une autre section :
- face INFÉRIEURE (M⁺ : le bas tendu) : les barres de couture à la place de la base secondaire, posées sur la prédalle, les
  renforts secondaires gardés tels quels ;
- face SUPÉRIEURE (M⁻ : le haut tendu, le bas comprimé ; audit du 23/12/2026, BETO-01) : les mêmes armatures, mais la
  compression ne passe pas d'une peau à l'autre — seul le béton coulé en place porte, une section de h − h_p.

LES RÈGLES
- la couture d'une section, ``section["couture"]`` : ``None`` — AUTOMATIQUE, la base secondaire inférieure de la
  section reprise en barres (un treillis Øl/Øt/el/et donne ses porteurs : Øl tous les el, le Ø relevé au premier Ø du
  moteur qui ne soit pas plus petit, si le fil n'en est pas un ; des barres Ø/e ou « n barres » sont reprises telles
  quelles) — ou ``{"d": Ø, "esp": e}``, des barres Ø/e saisies ;
- leur position RÉELLE : sur la prédalle, h_p + Ø/2 (beton/position.py), ou POSÉES SUR ce qu'elles couperaient sinon — les
  barres principales inférieures qu'elles croisent (la direction secondaire sur la principale, la règle du site : leur d en
  est plus petit, le côté sûr) : un renfort posé sur la prédalle, h_p + Ø_principal + Ø/2 ; un renfort monté ou saisi plus
  haut, « posé » + Ø_principal/2 + Ø/2 (audit du 23/12/2026, BETO-02 : une flèche ▲ laissait la couture redescendre au
  travers du renfort) ; la base principale quand elle sort d'une peau très mince (audit du 28/11/2026, DE-12 :
  c + Ø_principal + Ø/2). Un renfort assez haut pour qu'elles passent dessous les laisse sur la prédalle : elles sont à la
  plus BASSE place où elles ne coupent aucune barre principale ; l'axe de calcul, ⌈réel + jeu de pose⌉ au pas d'arrondi,
  comme toute couche ;
- au joint, la face inférieure secondaire = la couture + les renforts secondaires (à leur position) ; un y_G IMPOSÉ à
  la face décrit la pleine prédalle : au joint, y_G est calculé ;
- au joint, la face supérieure secondaire, quand un moment la tend : d = h − h_p − y_G (y_G : celui de la face, calculé ou
  imposé — ce sont les mêmes armatures), A_s,req = M / (f_yd·0,9·d) ; la vérification « joint_sup » n'existe pas sans ce
  moment. Les JOINTS REMPLIS (``predalle["joint_rempli"]``, éteint par défaut) — au moins 40 mm de large, pleins de béton
  coulé en place — transmettent la compression : l'épaisseur totale vaut, la pleine prédalle suffit. Sources : EN 1992-1-1
  §6.1 (l'équilibre de la section) ; CPT Planchers titre II, cahier CSTB 2892_V2 (la hauteur réduite au droit des joints,
  les moments transversaux repris par la partie coulée en œuvre) ; agréments DIBt Z-15.1-38 et Z-15.1-93 (l'épaisseur
  totale en zone de moment négatif : joints de 40 mm au moins, remplis) ;
- la HAUTEUR : le joint est une famille de plus de h_min = h_u,min(M) + y_G — pour sa face supérieure, à tenir dans le seul
  coulé en place, h − h_p ; la plus exigeante est retenue (la ligne « Hauteur » le dit : « famille joint X », « joint
  sup. X ») ;
- le calcul de PLEINE PRÉDALLE (celui de l'écran Streamlit et de la note PDF, que leurs tests de parité comparent) est
  GARDÉ : les grandeurs du moteur des dalles ne changent pas (``h_min``, ``etat_hauteur``… restent celles de la pleine
  prédalle ; le joint a ses clés, ``h_min_joint``, ``etat_joint``…) et ``section["pleine_predalle"]`` /
  ``r["pleine_predalle"]`` gardent le statut, le taux et le gouvernant d'avant le joint, et la vérification de hauteur ;
- la LONGUEUR de chaque barre : la longueur de RECOUVREMENT l₀ (EN 1992-1-1 §8.7.3, beton/bibliotheque/ancrages :
  bonnes conditions d'adhérence, barre droite tendue, σ_sd = f_yd, ρ1 = 100 % des barres recouvertes dans la même
  section, d'où α6 = 1,5), ARRONDIE au 5 cm SUPÉRIEUR de chaque côté du joint (Ø10, C30/37, B500 : l₀ = 536,1 mm →
  55 cm, 110 cm en tout) — le propriétaire vérifiera la norme (« la longueur de recouvrement par défaut »). La plus grande
  des DEUX barres qui se recouvrent (audit du 23/12/2026, BETO-04) : elles passent la même force, et une base plus grosse
  et plus espacée que la couture saisie a moins de périmètre pour l'ancrer — l₀ de la base à σ_sd = f_yd·min(A_s,couture ;
  A_s,base) / A_s,base (base 12/12/150/150, couture Ø10/100 : 643 mm → 65 cm, et non 55). La couture automatique, du même Ø
  que la base, ne change pas.

API
---
    couche_couture(section, secondaire) -> dict      la couture de la section, couche du moteur des dalles (sans axe)
    reglage_couture(section, secondaire, b) -> dict  la même dite en barres Ø/e, {d, esp} (ce que l'écran règle)
    normaliser_couture(x, chemin) -> None | dict     la saisie contrôlée (ValueError en français)
    lire_pas(x, chemin) -> float                     le pas d'arrondi de la longueur, contrôlé (l'un de PAS_COUTURE)
    longueur(d, classe, fyk, pas, base) -> dict      l₀ (mm, non arrondie), le côté arrondi au pas (cm), le total (cm), la
                                                     barre qui la demande (couture ou base), les termes
    joints(p, figee, r, formule_axe) -> None         ajoute au calcul ``r`` de la prédalle ``p`` (normalisée ; ``figee`` :
                                                     la dalle que le moteur des dalles a calculée ; ``formule_axe`` : la
                                                     formule de l'axe d'une couche, celle du moteur prédalle) la
                                                     vérification du joint de chaque section, la hauteur du joint, les
                                                     statuts et le gouvernant recalculés, les avertissements du joint
"""
import copy
import math

from beton import refus as RF
from beton import position as P
from beton import treillis as TR
from beton.bibliotheque import ancrages as AN
from beton.dalle import entree as ED
from beton.dalle import moteur as MD

CLE = "joint"
CLE_SUP = "joint_sup"        # sa face SUPÉRIEURE, sous un moment qui la tend (audit du 23/12/2026, BETO-01)
# la longueur de chaque côté arrondie au PAS supérieur : 5 cm par défaut (décision du propriétaire du 13/11/2026 :
# « Ø10 : 53,6 → 55 cm, 110 cm en tout ») ; depuis le lot 6 (14/11/2026), une OPTION de la note (« pas_couture »,
# beton/predalle/entree.py) — le gabarit du bureau peut la fixer à 10 cm (« au 5 cm près ou à 10 cm près ») ou à 1 cm
PAS_COUTURE = (1.0, 5.0, 10.0)
PAS_LONGUEUR = 5.0
RHO1 = 100.0                 # % : toutes les barres de couture recouvertes dans la même section (α6 = 1,5)
TOL = 1e-6                   # cm : deux barres au contact exact ne se coupent pas (les arrondis des flottants, rien de plus)
CLES_COUTURE = ("d", "esp")


def titre(secondaire: str) -> str:
    return f"Joint des prédalles — dir. {secondaire.upper()} (barres de couture)"


def titre_sup(secondaire: str) -> str:
    return f"Joint des prédalles — dir. {secondaire.upper()}, face supérieure (béton coulé en place seul)"


# ============================================================ la couture d'une section
def _diametre_au_moins(d: float) -> int:
    """Le premier Ø du moteur qui ne soit pas plus petit que ``d`` (un fil de treillis de 5 mm donne des barres Ø6)."""
    return next((x for x in ED.DIAMETRES if x >= d - 1e-9), ED.DIAMETRES[-1])


def couche_couture(section: dict, secondaire: str) -> dict:
    """La couture de la section, couche du moteur des dalles (``dist`` : None — joints() la pose sur la prédalle) :
    saisie (barres Ø/e), sinon AUTOMATIQUE — la base secondaire inférieure reprise en barres (en-tête du module)."""
    c = section.get("couture")
    if c is not None:
        return {"type": "barres", "treillis": TR.TREILLIS_DEFAUT, "d": int(c["d"]), "esp": int(c["esp"]), "n": 3, "dist": None}
    base = section["faces"][f"inf_{secondaire}"]["couches"][0]
    if base["type"] == "treillis":
        t = TR.parse_designation(base["treillis"])
        return {"type": "barres", "treillis": base["treillis"], "d": _diametre_au_moins(t[0]), "esp": int(t[2]),
                "n": base["n"], "dist": None}
    return {"type": base["type"], "treillis": base["treillis"], "d": base["d"], "esp": base["esp"], "n": base["n"], "dist": None}


def reglage_couture(section: dict, secondaire: str, b: float) -> dict:
    """La couture de la section dite en barres Ø/e — ce que l'écran règle : la saisie, ou l'automatique (« n barres » :
    l'espacement de n barres dans la bande b, arrondi au mm et borné aux espacements admis — l'écran l'affiche ; le calcul
    garde les n barres)."""
    c = couche_couture(section, secondaire)
    esp = c["esp"]
    if c["type"] == "n_barres":
        esp = min(ED.ESP_MAX, max(ED.ESP_MIN, int(round(float(b) * 10.0 / max(1, c["n"])))))
    return {"d": int(c["d"]), "esp": int(esp)}


def normaliser_couture(x, chemin: str = "couture"):
    """La couture saisie, contrôlée : ``None`` (automatique) ou ``{"d", "esp"}`` — un Ø du moteur, un espacement entier
    de 25 à 500 mm. Une autre clé, un autre type : ValueError (le chemin du champ dans le message)."""
    if x is None:
        return None
    if not isinstance(x, dict):
        raise ValueError(f"{chemin} : null (automatique) ou {{\"d\": Ø, \"esp\": e}} attendu (reçu {RF.repete(x)})")
    inconnues = sorted(str(k) for k in x if k not in CLES_COUTURE)
    if inconnues:
        raise ValueError(f"{chemin} : clé(s) inconnue(s) {', '.join(inconnues)} — clés admises : d, esp")
    d, esp = x.get("d"), x.get("esp")
    if isinstance(d, bool) or not isinstance(d, (int, float)) or d not in ED.DIAMETRES:
        raise ValueError(f"{chemin}.d : un Ø parmi {', '.join(str(v) for v in ED.DIAMETRES)} attendu (reçu {RF.repete(d)})")
    if (isinstance(esp, bool) or not isinstance(esp, (int, float)) or esp != esp or esp != int(esp)
            or not ED.ESP_MIN <= esp <= ED.ESP_MAX):
        raise ValueError(f"{chemin}.esp : un espacement entier de {ED.ESP_MIN} à {ED.ESP_MAX} mm attendu (reçu {RF.repete(esp)})")
    return {"d": int(d), "esp": int(esp)}


# ============================================================ la longueur des barres
def lire_pas(x, chemin: str = "pas_couture") -> float:
    """Le pas d'arrondi de la longueur des barres de couture (cm), CONTRÔLÉ : l'un de PAS_COUTURE (1, 5 ou 10 cm) ; un
    nombre (pas un booléen), sinon ValueError avec le chemin du champ — jamais de substitution silencieuse."""
    vs = [f"{v:g}" for v in PAS_COUTURE]
    permis = f"{', '.join(vs[:-1])} ou {vs[-1]}"
    if isinstance(x, bool) or not isinstance(x, (int, float)) or x != x or float(x) not in PAS_COUTURE:
        raise ValueError(f"{chemin} : le pas d'arrondi de la longueur des barres de couture vaut {permis} cm (reçu {RF.repete(x)})")
    return float(x)


def longueur(d: float, classe: str, fyk: int, pas: float = PAS_LONGUEUR, base=None) -> dict:
    """La longueur d'une barre de couture : le recouvrement l₀ (mm, beton/bibliotheque/ancrages, non arrondi), le côté
    arrondi au PAS supérieur (cm ; 5 cm par défaut, ``pas_couture`` de la note), le total des deux côtés (cm), les termes
    du calcul et ses avertissements. ``base`` = (Ø, A_s de la base secondaire qu'elle recouvre, A_s de la couture, mm²/m) :
    l₀ est le plus grand des recouvrements des DEUX barres — la couture à f_yd, la base à la contrainte de la force
    commune, f_yd·min(A_s,couture ; A_s,base) / A_s,base ; ``barre`` dit laquelle le demande, ``d`` est son Ø."""
    pas = lire_pas(pas, "pas")
    entree = {"classe": classe, "fyk": int(fyk), "rho1": RHO1}
    res = couture = AN.calculer(dict(entree, phi=float(d)))
    barre, phi, aciers = "couture", float(d), {}
    if base is not None and base[0] > d:                         # (une base plus fine, à f_yd au plus, demande toujours moins)
        d_b, As_b, As_c = (float(x) for x in base)
        rb = AN.calculer(dict(entree, phi=d_b, taux=min(As_c, As_b) / As_b))
        if rb["l0"]["valeur"] > couture["l0"]["valeur"] + 1e-9:
            res, barre, phi, aciers = rb, "base", d_b, {"As_couture": As_c, "As_base": As_b}
    l0 = res["l0"]["valeur"]
    cote = math.ceil(l0 / 10.0 / pas - 1e-9) * pas
    return {"l0": l0, "cote": cote, "total": 2.0 * cote, "pas": pas, "barre": barre, "d": phi, "lb_rqd": res["lb_rqd"],
            "fbd": res["adherence"]["fbd"], "fyd": res["fyd"], "sigma_sd": res["sigma_sd"], "alpha6": res["l0"]["alpha6"],
            "brut": res["l0"]["brut"], "min": res["l0"]["min"], "gouverne_min": res["l0"]["gouverne_min"], "rho1": RHO1,
            "avertissements": couture["avertissements"], **aciers}


def formules_longueur(lg: dict) -> list:
    """Les formules de la longueur, chacune recalculable depuis ses seuls termes : l_b,rqd = Ø/4 · σ_sd / f_bd ;
    l₀ = max(α6 · l_b,rqd ; l₀,min), l₀,min = max(0,3 · α6 · l_b,rqd ; 15 Ø ; 200 mm) — les α1, α2, α3, α5 valent 1 (barre
    droite, enrobage non compté, ni cadre ni pression) ; le côté = ⌈l₀⌉ au pas (cm), le total = 2 côtés. Quand la base
    recouverte demande plus que la couture, ce sont les siennes (``barre`` : « base »), précédées de sa contrainte si la
    couture, plus faible, ne lui apporte pas f_yd."""
    de = {"barre": "base", "d": lg["d"]} if lg["barre"] == "base" else {}
    sigma = ([_f("sigma_base", [_t("fyd", lg["fyd"], "N/mm²"), _t("As_couture", lg["As_couture"], "mm²/m"), _t("As_base", lg["As_base"], "mm²/m")],
                 lg["sigma_sd"], "N/mm²", **de)] if de and lg["As_couture"] < lg["As_base"] else [])
    return sigma + [
        _f("lb_rqd", [_t("phi", lg["d"], "mm"), _t("sigma_sd", lg["sigma_sd"], "N/mm²"), _t("fbd", lg["fbd"], "N/mm²")], lg["lb_rqd"], "mm", **de),
        _f("l0", [_t("phi", lg["d"], "mm"), _t("alpha6", lg["alpha6"]), _t("lb_rqd", lg["lb_rqd"], "mm"), _t("l0_min", lg["min"], "mm")],
           lg["l0"], "mm", **de),
        _f("l_couture", [_t("l0", lg["l0"], "mm"), _t("pas", lg["pas"], "cm")], lg["cote"], "cm", total=lg["total"])]


def _t(symbole: str, valeur, unite: str = "") -> dict:
    return {"symbole": symbole, "valeur": valeur, "unite": unite}


def _f(cle: str, termes: list, resultat, unite: str, **plus) -> dict:
    out = {"cle": cle, "termes": termes, "resultat": resultat, "unite": unite}
    out.update(plus)
    return out


# ============================================================ la vérification du joint
def joints(p: dict, figee: dict, r: dict, formule_axe) -> None:
    """Ajoute à ``r`` la vérification du JOINT de chaque section (en-tête du module) : la clé « joint », placée après la
    face inférieure secondaire, et « joint_sup » après la supérieure quand un moment la tend ; la hauteur du joint quand
    elle gouverne ; ``section["joint"]`` (la couture, sa géométrie, sa longueur ; « sup » : la face supérieure, ou None) ;
    les statuts, taux et gouvernants de chaque section et de la prédalle recalculés — ceux de la pleine prédalle gardés à
    part ; les avertissements du joint."""
    pr = p["dir_principale"].lower()
    sec = MD.direction_secondaire(pr)
    f = f"inf_{sec}"
    jd = copy.deepcopy(figee)
    poses = []
    for s_j, s_p, s_r in zip(jd["sections"], p["sections"], r["sections"]):
        c = couche_couture(s_p, sec)
        t, appui = poser(s_r["faces"][f"inf_{pr}"]["couches"], p["h_pre"], MD.couche_diametre(c), pr)
        c["dist"] = sum(v for _, v in t)                # sur la prédalle (h_p + Ø/2), ou sur les barres principales qu'elle croise
        face = s_j["faces"][f]
        face["couches"] = [c] + face["couches"][1:]
        face["yG"] = None
        # la face supérieure : la peau comprimée est coupée, d = h − h_p − y_G — dit au moteur des dalles par le centre de
        # gravité, compté depuis le parement à travers la peau (y_G + h_p) : ses formules, une seule copie
        if not p.get("joint_rempli"):
            s_j["faces"][f"sup_{sec}"]["yG"] = s_r["grandeurs"][f"yG_sup_{sec}"] + p["h_pre"]
        poses.append((t, appui))
    r["pleine_predalle"] = {"statut": r["statut"], "taux_max": r["taux_max"], "gouvernant": dict(r["gouvernant"])}
    rj = MD.verifier(jd)
    for s, sj, s_p, (t, appui) in zip(r["sections"], rj["sections"], p["sections"], poses):
        g, gj = s["grandeurs"], sj["grandeurs"]
        kh = next(n for n, x in enumerate(s["verifications"]) if x["cle"] == "hauteur")
        s["pleine_predalle"] = {"statut": s["statut"], "taux_max": s["taux_max"], "gouvernant": s["gouvernant"],
                                "hauteur": s["verifications"][kh]}
        geo = sj["faces"][f]
        c0 = geo["couches"][0]
        c0.update(auto=True, pose="sur_predalle", couture=True, reel_auto=c0["e_reel"], e_auto=c0["e"],
                  detail=P.detail(t, p["jeu_premier_lit"], p["arrondi"]), appui=appui,
                  pose_sur="predalle" if appui is None else "renfort" if appui else "base")
        # les renforts : les mêmes couches, aux mêmes positions qu'en pleine prédalle — leur lecture par le moteur prédalle
        for x, x_p in zip(geo["couches"][1:], s["faces"][f]["couches"][1:]):
            x.update({k: x_p[k] for k in ("auto", "reel_auto", "e_auto", "pose", "detail") if k in x_p})
        base = s["faces"][f]["couches"][0]                # la base secondaire, dans la peau : la barre que la couture recouvre
        lg = longueur(c0["d"], p["beton"], p["fyk"], p.get("pas_couture", PAS_LONGUEUR), (base["d"], base["As_pm"], c0["As_pm"]))
        vf = next(v for v in sj["verifications"] if v["cle"] == f)
        axes = [dict(formule_axe(x, j), couture=j == 0, **({"pose_sur": c0["pose_sur"]} if j == 0 else {}))
                for j, x in enumerate(geo["couches"])]
        v = dict(vf, cle=CLE, titre=titre(sec), formules=axes + vf["formules"] + formules_longueur(lg), face="inf",
                 direction=sec, principale=False, joint=True)
        s["joint"] = {"face": f, "direction": sec, "auto": s_p.get("couture") is None, "couture": c0, "geometrie": geo,
                      "As": gj[f"As_{f}"], "As_pm": geo["As_pm"], "yG": gj[f"yG_{f}"], "d": gj[f"d_{f}"],
                      "As_req": gj[f"As_req_{f}"], "As_min": gj[f"As_min_{f}"], "As_min_terme": gj[f"As_min_terme_{f}"],
                      "besoin": gj[f"besoin_{f}"], "etat": gj[f"etat_{f}"], "longueur": lg, "rempli": bool(p.get("joint_rempli")), "sup": None}
        k = next(n for n, x in enumerate(s["verifications"]) if x["cle"] == f)
        s["verifications"].insert(k + 1, v)
        # la HAUTEUR du joint : sa famille (le moment de la face, y_G du joint) — la ligne « Hauteur » la prend quand elle
        # excède celle de la pleine prédalle ; les grandeurs de la pleine prédalle ne changent pas
        M_j = gj[f"M_{f}"]
        hu_j = MD._hu_min(M_j, gj["alpha_b"], gj["b"], gj["mu"])
        h_j = hu_j + gj[f"yG_{f}"]
        g.update({"M_joint": M_j, "yG_joint": gj[f"yG_{f}"], "d_joint": gj[f"d_{f}"], "As_joint": gj[f"As_{f}"],
                  "As_req_joint": gj[f"As_req_{f}"], "As_min_joint": gj[f"As_min_{f}"], "besoin_joint": gj[f"besoin_{f}"],
                  "etat_joint": gj[f"etat_{f}"], "hu_min_joint": hu_j, "h_min_joint": h_j,
                  "etat_hauteur_joint": MD.OK if h_j <= g["h"] else MD.NOK})
        if M_j > 0 and h_j > s["verifications"][kh]["valeur"] + 1e-12:
            hv = s["verifications"][kh]
            s["verifications"][kh] = dict(hv, valeur=h_j, taux=h_j / hv["limite"], etat=g["etat_hauteur_joint"],
                                          motifs=[] if h_j <= g["h"] else ["hauteur_insuffisante"], face=CLE, joint=True,
                                          formules=[_f("hu_min", [_t("M", M_j, "kN·m"), _t("alpha_b", gj["alpha_b"], "N/mm²"),
                                                                 _t("b", gj["b"] * 10.0, "mm"), _t("mu", gj["mu"])], hu_j, "cm"),
                                                    _f("h_min", [_t("hu_min", hu_j, "cm"), _t("yG", gj[f"yG_{f}"], "cm")], h_j, "cm")])
        _face_superieure(p, s, sj, sec)
        s["statut"] = MD.fusion_statuts(*(x["etat"] for x in s["verifications"]))
        gouv = max(s["verifications"], key=lambda x: x["taux"])
        s["taux_max"], s["gouvernant"] = gouv["taux"], gouv["cle"]
    i_g, v_g = max(((i, v) for i, sec_ in enumerate(r["sections"]) for v in sec_["verifications"]), key=lambda x: x[1]["taux"])
    r["taux_max"] = v_g["taux"]
    r["statut"] = MD.fusion_statuts(*(s["statut"] for s in r["sections"]))
    r["gouvernant"] = {"section": i_g, "nom": r["sections"][i_g]["nom"], "cle": v_g["cle"], "titre": v_g["titre"], "taux": v_g["taux"]}
    r["avertissements"] += _avertissements(p, r)


def _face_superieure(p: dict, s: dict, sj: dict, sec: str) -> None:
    """La face SUPÉRIEURE secondaire au joint (BETO-01), ajoutée à la section ``s`` : la vérification « joint_sup » —
    d = h − h_p − y_G, puis les formules du moteur des dalles, lues dans ``sj`` (la section calculée au joint) — et sa
    hauteur, h_u,min(M) + y_G ≤ h − h_p, quand elle est la plus chargée. Rien sans moment qui tende la face, ni quand les
    joints sont remplis (``joint_rempli`` : l'épaisseur totale, la vérification de la pleine prédalle)."""
    f = f"sup_{sec}"
    g, gj = s["grandeurs"], sj["grandeurs"]
    M = gj[f"M_{f}"]
    if p.get("joint_rempli") or not M > 0:
        return
    h_c, yG = p["h"] - p["h_pre"], g[f"yG_{f}"]
    k = next(n for n, x in enumerate(s["verifications"]) if x["cle"] == f)
    vj = next(x for x in sj["verifications"] if x["cle"] == f)
    pleine = s["verifications"][k]["formules"]               # (les axes des couches et leur centre de gravité : les mêmes)
    d = _f("d_joint", [_t("h", g["h"], "cm"), _t("h_pre", p["h_pre"], "cm"), _t("yG", yG, "cm")], gj[f"d_{f}"], "cm")
    s["verifications"].insert(k + 1, dict(
        vj, cle=CLE_SUP, titre=titre_sup(sec), joint=True,
        formules=[x for x in pleine if x["cle"] == "e"] + [d] + [x for x in pleine if x["cle"] == "yG"]
        + [x for x in vj["formules"] if x["cle"] != "d"]))
    hu = MD._hu_min(M, gj["alpha_b"], gj["b"], gj["mu"])
    h_min = hu + yG
    etat_h = MD.OK if h_min <= h_c else MD.NOK
    s["joint"]["sup"] = {"face": f, "h": h_c, "M": M, "As": gj[f"As_{f}"], "As_pm": gj[f"As_pm_{f}"], "yG": yG, "d": gj[f"d_{f}"],
                         "As_req": gj[f"As_req_{f}"], "As_min": gj[f"As_min_{f}"], "As_min_terme": gj[f"As_min_terme_{f}"],
                         "besoin": gj[f"besoin_{f}"], "etat": gj[f"etat_{f}"], "hu_min": hu, "h_min": h_min, "etat_hauteur": etat_h}
    g.update({"M_joint_sup": M, "yG_joint_sup": yG, "d_joint_sup": gj[f"d_{f}"], "As_joint_sup": gj[f"As_{f}"],
              "As_req_joint_sup": gj[f"As_req_{f}"], "As_min_joint_sup": gj[f"As_min_{f}"], "besoin_joint_sup": gj[f"besoin_{f}"],
              "etat_joint_sup": gj[f"etat_{f}"], "hu_min_joint_sup": hu, "h_min_joint_sup": h_min, "etat_hauteur_joint_sup": etat_h})
    # la HAUTEUR : sa limite n'est pas h mais h − h_p — la plus CHARGÉE des familles porte la ligne « Hauteur »
    kh = next(n for n, x in enumerate(s["verifications"]) if x["cle"] == "hauteur")
    hv = s["verifications"][kh]
    if h_min / h_c > hv["taux"] + 1e-12:
        s["verifications"][kh] = dict(
            hv, valeur=h_min, limite=h_c, taux=h_min / h_c, etat=etat_h,
            motifs=[] if etat_h == MD.OK else ["hauteur_insuffisante"], face=CLE_SUP, joint=True,
            formules=[_f("hu_min", [_t("M", M, "kN·m"), _t("alpha_b", gj["alpha_b"], "N/mm²"), _t("b", gj["b"] * 10.0, "mm"),
                                    _t("mu", gj["mu"])], hu, "cm"),
                      _f("h_min", [_t("hu_min", hu, "cm"), _t("yG", yG, "cm")], h_min, "cm"),
                      _f("h_coule", [_t("h", g["h"], "cm"), _t("h_pre", p["h_pre"], "cm")], h_c, "cm")])


def poser(principales: list, h_pre: float, d: float, pr: str) -> tuple:
    """Où la couture (Ø ``d``) se POSE : (sa position réelle en termes, le rang de la couche principale qui la porte — 0, la
    base ; None, la prédalle). ``principales`` : les couches de la face inférieure principale du calcul de pleine prédalle
    (positions réelles, Ø, ``detail``). Partie de la prédalle, [(« h_p », h_p), (« Ø/2 », Ø/20)], elle monte sur le dessus
    de la plus haute des barres principales qu'elle couperait, et l'on recommence tant qu'elle en coupe une : c'est la plus
    basse place libre. Ses termes sont ceux du dessus de cette couche (``_dessus``), puis Ø/2."""
    bas, sous, appui = float(h_pre), [("h_p", float(h_pre))], None
    while True:
        coupees = [(P.dessus(x["e_reel"], x["d"]), k) for k, x in enumerate(principales)
                   if P.dessus(x["e_reel"], x["d"]) > bas + TOL and x["e_reel"] - x["d"] / 20.0 < bas + float(d) / 10.0 - TOL]
        if not coupees:
            return sous + [("Ø/2", float(d) / 20.0)], appui
        bas, appui = max(coupees)
        sous = _dessus(principales[appui], pr)


def _dessus(x: dict, pr: str) -> list:
    """Le DESSUS d'une couche principale en termes : ceux de sa position (``detail`` : « c » ou « h_p » + « Ø/2 » pour une
    couche automatique, « posé » pour une couche saisie), son demi-Ø devenu son Ø entier (« c + Ø_Y », « posé + Ø_Y/2 ») —
    l'écriture de dalle_positions.termes pour une couche posée sur une autre."""
    sous = [(t["symbole"], float(t["valeur"])) for t in x["detail"]["termes"]]
    q = pr.upper()
    return sous[:-1] + [(f"Ø_{q}", float(x["d"]) / 10.0)] if sous[-1][0] == "Ø/2" else sous + [(f"Ø_{q}/2", float(x["d"]) / 20.0)]


def _fr(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


ECART_LIBRE_MAX = 50.0       # mm : EN 1992-1-1 §8.7.2(3), « 4 Ø ou 50 mm » — l'avertissement prend le plus petit des deux


def ecart_libre(s: dict) -> tuple:
    """(distance libre, seuil), en mm, entre les barres de couture et la base secondaire qu'elles recouvrent (la face
    inférieure secondaire de la PLEINE prédalle, dans la peau) : le dessous de la couture moins le dessus de la base, aux
    positions réelles ; le seuil min(4 Ø ; 50 mm), Ø celui de la couture (audit du 28/11/2026, DF-09)."""
    j = s["joint"]
    c0, b = j["couture"], s["faces"][j["face"]]["couches"][0]
    a = 10.0 * ((float(c0["e_reel"]) - float(c0["d"]) / 20.0) - (float(b["e_reel"]) + float(b["d"]) / 20.0))
    return a, min(4.0 * float(c0["d"]), ECART_LIBRE_MAX)


def _avertissements(p: dict, r: dict) -> list:
    """Ce que le joint ajoute : la couture hors de l'épaisseur (d ≤ 0), une barre de gros diamètre (§8.8 : le
    recouvrement n'y est pas admis sans précaution), et (DF-09, audit du 28/11/2026) une couture ÉCARTÉE de la base
    qu'elle recouvre de plus de 4 Ø ou 50 mm (§8.7.2(3) : le recouvrement s'allonge alors ; la longueur l₀ du §8.7.3 ne le
    fait pas — sa lecture et son application à un écart vertical sont à trancher par le bureau : l'avertissement le dit,
    aucun chiffre ne change). (Une barre principale inférieure ne la coupe pas : elle est posée dessus — ``poser``.)"""
    out = []
    for i, s in enumerate(r["sections"]):
        j = s["joint"]
        c0 = j["couture"]
        v = next(x for x in s["verifications"] if x["cle"] == CLE)
        if "d_utile_negatif" in v["motifs"]:
            out.append({"code": "joint_d_utile_negatif", "section": i,
                        "message": f"{s['titre']} · joint des prédalles : les barres de couture, posées sur la prédalle à "
                                   f"{_fr(c0['e_reel'])} cm, sont hors de l'épaisseur (d utile ≤ 0)."})
        for a in j["longueur"]["avertissements"]:
            out.append({"code": f"joint_{a['code']}", "section": i, "message": f"{s['titre']} · barres de couture : {a['message']}"})
        ecart, seuil = ecart_libre(s)
        j["ecart_libre"], j["seuil_ecart"] = ecart, seuil
        if ecart > seuil + 1e-9:
            out.append({"code": "joint_recouvrement_ecarte", "section": i, "ecart": ecart, "seuil": seuil,
                        "message": f"{s['titre']} · barres de couture : {_fr(ecart, 0)} mm de distance libre entre elles et la "
                                   f"base {j['direction'].upper()} qu'elles recouvrent, plus de 4 Ø = {_fr(4.0 * c0['d'], 0)} mm "
                                   f"ou 50 mm — l'EN 1992-1-1 §8.7.2(3) allonge alors le recouvrement ; la longueur affichée "
                                   f"(l₀ = {_fr(j['longueur']['l0'], 0)} mm, §8.7.3) ne le fait pas : à vérifier."})
    return out

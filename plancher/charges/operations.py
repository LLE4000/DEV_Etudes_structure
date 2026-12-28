# -*- coding: utf-8 -*-
"""Les OPÉRATIONS que l'écran d'origine (modules/charges_plancher.py) faisait lui-même, extraites sans écran.

L'écran d'origine ne calcule presque rien : l'état, la construction des objets, la vérification et les dessins vivent
déjà dans ce paquet (etat.py, verification.py, dessin.py). Restaient dans la vue quelques opérations qui décident d'un
résultat ou d'une donnée — on les EXTRAIT ici, mot pour mot, pour que le site « Stab Méthodes » (api_web/plancher.py)
fasse exactement ce que fait l'écran d'origine :

- ``proposer_filiere`` / ``appliquer_proposition`` : « Proposer une filière sous les appuis en défaut » (``_proposer``
  et le bouton « Appliquer la proposition » de ``_carte_resultat``) ;
- ``fiche_engin`` : la fiche d'engin du formulaire « Nouvelle fiche d'engin » (``_dialogue_bibliotheque``) ;
- ``fiche_repartiteur`` : la fiche du formulaire « Nouvel élément de répartition » (``_nouvel_element``) ;
- ``lire_parts_annexe_c`` / ``texte_parts_annexe_c`` : le champ « Parts annexe C » (``_parts_annexe_c``), ÉCART NOMMÉ
  avec l'écran d'origine : le site l'écrit et le lit à la française (« 0:0,5 ; 1:0,25 », lot DH, K4.2) ;
- ``resume_plancher``, ``barres``, ``non_verifies``, ``total_charges``, ``appuis_engin``, ``balayage`` : les résumés
  et les tableaux que l'écran compose (``_resume_plancher``, ``_carte_resultat``, ``_etape_charges``, ``_balayage``).

La PARITÉ est gardée par tests/test_charges_plancher_parite.py : jusqu'au retrait de l'écran d'origine (27/12/2026),
il était exécuté avec un faux module d'écran qui enregistrait au lieu d'afficher, sur de nombreux cas, et chaque sortie
était comparée à celle d'ici au bit près ; ces sorties sont gelées (tests/parite_gelee), et des mutations de ce fichier
font toujours rougir le test. Les défauts de l'écran d'origine sont REPRODUITS ici (on
extrait, on ne réécrit pas) et écrits dans docs/plancher/CHARGES_PLANCHER_SITE.md ; c'est au site de refuser une
saisie que l'écran d'origine ramenait en silence à une valeur fausse.

Module PUR : bibliothèque standard et ce paquet (numpy par le moteur).
"""
import re
from typing import Dict, List, Optional, Sequence, Tuple

from acier.formats import nb

from . import bibliotheque as BIB
from . import ecriture as EC
from . import etat as ET
from . import verification as V

# les libellés de l'écran d'origine (mêmes textes)
TYPES = {"hourdis": "Hourdis", "dalle": "Dalle BA", "predalle": "Prédalle"}
ETATS_H = {"poses": "Posés", "clavetes": "Clavetés", "chapes": "Chapés"}
FAMILLES = [("flexion", "Flexion"), ("tranchant", "Tranchant"), ("local", "Local"), ("plateau", "Plateaux"),
            ("filiere", "Filières"), ("joint", "Joints")]
# les familles du site et de la note, dans leur ordre : celles de l'écran d'origine, et celles du second audit (24/12/2026)
FAMILLES_SITE = FAMILLES[:2] + [("torsion", "Torsion"), ("zone_fissuree", "Zone fissurée")] + FAMILLES[2:]
RECTANGLE = "— rectangle b × h —"
MATERIAUX = ["S235", "S355", "Bois C24", "Azobé", "OSB", "Autre"]
# les aciers du menu : leur f_y se lit selon l'épaisseur (``fy_materiau``) — l'écran d'origine écrivait {"S235": 235.0,
# "S355": 355.0} sans épaisseur (le tableau 3.1 de l'EN) ; ÉCART NOMMÉ avec lui, tenu par tests/test_charges_plancher_parite.py
ACIERS_MATERIAU = ("S235", "S355")
TYPES_APPUIS = {"pieds": "stabilisateurs", "roues": "roues", "chenilles": "chenilles + stabilisateurs"}
# les appuis par défaut du formulaire « Nouvelle fiche d'engin » (le tableau de départ de l'écran d'origine)
APPUIS_FICHE_DEFAUT = [
    {"nom": "P1", "dx": 2.3, "dy": -2.3, "a": 0.30, "b": 0.30, "P": 0.0, "phi": 1.0},
    {"nom": "P2", "dx": 2.3, "dy": 2.3, "a": 0.30, "b": 0.30, "P": 0.0, "phi": 1.0},
    {"nom": "P3", "dx": -2.3, "dy": -2.3, "a": 0.30, "b": 0.30, "P": 0.0, "phi": 1.0},
    {"nom": "P4", "dx": -2.3, "dy": 2.3, "a": 0.30, "b": 0.30, "P": 0.0, "phi": 1.0}]
FICHE_ENGIN_DEFAUT = {"longueur": 5.0, "largeur": 2.4, "fleche": 3.0}
# (le E du tableau de départ est celui de SON matériau ; sur le site, il suit le matériau choisi : BIB.module_E, 24/12/2026)
FICHE_REP_DEFAUT = {"type": "plateau", "nom": "", "materiau": "S235", "f": 0.0, "E": BIB.E_ACIER, "masse": 0.0, "source": "",
                    "A": 600.0, "B": 600.0, "t": 20.0, "profil": RECTANGLE, "rigide_declare": False, "p_adm_declare": None}


def fmt(x, nd=2) -> str:
    """Le format des nombres de l'écran d'origine (``_fmt``) : les milliers à l'espace fine, virgule décimale, le signe
    « − » (``ecriture.resultat`` — lot DH, étape 4, reliquats 16 et 38)."""
    return EC.resultat(x, nd)


# ---------------------------------------------------------------- résumés et barres
def resume_plancher(cas: Dict) -> str:
    """La ligne de résumé de l'étape Plancher (``_resume_plancher``). ÉCART NOMMÉ avec l'écran d'origine (lot DH, K5.3c) :
    chaque valeur SAISIE s'y relit telle que saisie (``ecriture.saisie`` — « L 7,325 m » et non « L 7,33 m ») ; une valeur
    ronde garde les octets de l'écran (« L 7,20 m », « h 200 mm »)."""
    pl = cas["plancher"]
    if pl["type"] == "hourdis":
        h = pl["hourdis"]
        ch = f" + couche de compression {EC.saisie(h['chape']['epaisseur'] * 1e3)} mm" if h.get("chape", {}).get("oui") else ""
        typ = (h.get("type_cat") or "").split(" · ")[0] or "Hourdis"
        if not typ.lower().startswith("hourdis"):
            typ = "Hourdis " + typ
        return (f"{typ}{ch} · L {EC.saisie(pl['L'], 2)} m · {h['n_elements']}{EC.NBSP}×{EC.NBSP}{EC.saisie(h['b_element'], 2)}{EC.NBSP}m · "
                f"{ETATS_H.get(h.get('etat'), '')}")
    d = pl[pl["type"]]
    return (f"{TYPES[pl['type']]} · L {EC.saisie(pl['L'], 2)} m · largeur {EC.saisie(d['largeur'], 2)} m · "
            f"h {EC.saisie(d['h'] * 1e3)} mm · {d['beton']}")


def barres(res: Dict) -> List[Tuple[str, str, float]]:
    """Les barres de la carte Résultat : par famille, le plus grand taux CHIFFRÉ (statuts ok, attention, nok)."""
    out = []
    for fam, lab in FAMILLES:
        ts = [v["taux"] for v in res.get("verifications", []) if v["famille"] == fam and v["taux"] is not None
              and v["statut"] in ("ok", "attention", "nok")]
        if not ts:
            continue
        out.append((fam, lab, max(ts)))
    return out


def non_verifies(res: Dict) -> List[Dict]:
    """Les lignes « non vérifiées » (paramètre à transcrire ou donnée absente) que la carte Résultat compte."""
    return [v for v in res.get("verifications", []) if v["statut"] == "non_verifie"]


def a_verifier(res: Dict) -> List[str]:
    """Ce qui empêche de conclure (``verification.verifier`` : ``a_verifier``), une phrase par motif, ses objets d'abord :
    « H4, H5 : <motif> », « <plaque> sous E1.P1, E1.P2 : <motif> » — lue par l'écran (sous le verdict) et par la
    conclusion de la note."""
    motifs: Dict[str, Dict[str, List[str]]] = {}
    for v in res.get("a_verifier") or []:
        tete, _, ref = v["objet"].partition(" sous ")
        refs = motifs.setdefault(v["methode"], {}).setdefault(tete, [])
        if ref and ref not in refs:
            refs.append(ref)
    return [", ".join(tete + (" sous " + ", ".join(refs) if refs else "") for tete, refs in objets.items()) + f" : {m}."
            for m, objets in motifs.items()]


def total_charges(cas: Dict) -> float:
    """Le total de l'en-tête de l'étape Charges, TEL QUE l'écran d'origine le calcule : la somme des charges par appui
    des engins et des charges des étançons. Les charges linéaires (p, kN/m) et surfaciques (q, kN/m²) n'ont pas de
    clé « P » et n'y entrent pas (défaut de l'écran d'origine : l'en-tête dit « kN au total »)."""
    return sum(sum((c.get("P") or {}).values()) if c["type"] == "engin" else c.get("P", 0.0) for c in cas["charges"])


def element_porteur(res: Dict, plancher, y: float) -> Optional[Dict]:
    """L'élément du RÉSULTAT qui porte une charge posée en ``y``, le bord y = B compris (``plancher.element_de``)."""
    el = plancher.element_de(y)
    return next((x for x in res.get("elements", []) if el is not None and x["index"] == el.index), None)


def appuis_engin(cas: Dict, res: Dict, plancher, index: Dict, ref_engin: str) -> List[Dict]:
    """Le tableau « Appuis de E1 » de l'étape Charges : par appui, la charge P·φ (et ses deux facteurs, P saisi et φ :
    l'écran relit P tel que saisi quand φ = 1, ``ecriture.charge``), le répartiteur, l'élément qui le porte et son taux.
    ÉCART NOMMÉ avec l'écran d'origine (24/12/2026) : il cherche l'élément par y0 ≤ y < y1, et un pied posé sur le bord y = B
    n'y a ni élément ni taux ; tenu par tests/test_charges_plancher_parite.py."""
    lignes = []
    for e in index["engins"][ref_engin].empreintes():
        el = element_porteur(res, plancher, e.y)
        rp = cas["repartiteurs"].get(e.ref)
        rtxt = "—" if not rp else (rp["nom"] if rp["type"] == "plateau" else f"filière {rp['id']}")
        lignes.append({"ref": e.ref, "appui": e.ref.split(".")[-1], "charge": e.P * e.phi, "P": e.P, "phi": e.phi, "repartiteur": rtxt,
                       "element": el["nom"] if el else None, "taux": el["taux"] if el else None})
    return lignes


# ---------------------------------------------------------------- balayage
def balayage(etat: Dict, cas: Dict, res: Dict, ref: str) -> Optional[Dict]:
    """La vue Balayage (``_balayage``) : l'enveloppe du taux quand l'engin ``ref`` parcourt la portée, sa position
    actuelle et les positions admissibles ; None si le calcul est refusé (l'écran montre alors le message)."""
    plancher, charges, reps, params, _ = ET.construire(etat, cas)
    if res["statut"] == "refus":
        return None
    b = V.balayer(plancher, charges, reps, ref, params)
    x_act = next(c["x"] for c in cas["charges"] if c["ref"] == ref)
    return {"balayage": b, "x_actuel": x_act, "L": plancher.L}


def legende_balayage(b: Dict) -> str:
    """La phrase des positions admissibles, la SEULE : l'écran l'écrit sous le bandeau, la note sous le sien. Chaque zone d'un
    seul tenant (``verification.balayer`` : ``zones``) : « de 0,00 à 1,00 m et de 6,20 à 7,20 m ». ÉCART NOMMÉ avec l'écran
    d'origine (24/12/2026), qui écrit le minimum et le maximum de positions en plusieurs morceaux — le milieu de la portée,
    où l'engin ne passe pas, y est dit admissible —, et qui ne dit ni quand un répartiteur est exigé partout, ni les positions « à
    vérifier » (une ligne non vérifiée empêche de conclure : elles ne sont pas admissibles, le bandeau les peint en ocre) ; s'il n'y a
    qu'elles, la phrase commence par elles (relecture du 24/12/2026 : « Aucune position admissible » sous 42 % au plus) ; une seule
    zone, sans elles, garde ses octets. Tenu par tests/test_charges_plancher_parite.py."""
    def ou(zones) -> str:
        morceaux = [f"de {fmt(x0)} à {fmt(x1)} m" if x1 > x0 else f"à {fmt(x0)} m" for x0, x1 in zones]
        return morceaux[0] if len(morceaux) == 1 else ", ".join(morceaux[:-1]) + " et " + morceaux[-1]

    def par_pas(n: int) -> str:
        return f"par pas de 10 cm ({n} position{'s' if n > 1 else ''} sur {len(b['points'])})"
    reserve = b.get("zones_a_verifier")
    if b["zones"]:
        return (f"Positions admissibles du centre de l'engin : {ou(b['zones'])} {par_pas(len(b['x_admissibles']))}"
                + (f" ; à vérifier : {ou(reserve)}." if reserve else "."))
    if b["repartiteur_exige"]:
        return "Aucune position admissible : répartiteur exigé."
    if reserve:
        return (f"Positions à vérifier du centre de l'engin : {ou(reserve)} {par_pas(sum(p['a_verifier'] for p in b['points']))} ; aucune n'est "
                "admissible telle quelle.")
    return "Aucune position admissible le long de la portée avec les charges et répartiteurs actuels."


# ---------------------------------------------------------------- parts de l'annexe C
# le champ « Parts C.1 » du site (lot DH, K4.2 ; décision du bureau du 16/12/2026 : les nombres à la française) : des
# couples « rang:part » séparés par « ; », la part écrite à la virgule — « 0:0,5 ; 1:0,25 ». L'écran d'origine écrivait et
# lisait « 0:0.5, 1:0.25 » (couples séparés par « , », parts au point), et lisait « 0:0,5 » comme {0: 0} — la virgule
# décimale coupait le couple, en silence : ÉCART NOMMÉ, tenu par tests/test_charges_plancher_parite.py
_COUPLE = re.compile(r"(\d+)\s*:\s*(-?\d+(?:[.,]\d+)?)")
_ENTRE_COUPLES = re.compile(r",(?=\s*\d+\s*:)")          # l'ancienne écriture : « , » avant le couple suivant


def lire_parts_annexe_c(s: str) -> Optional[Dict[int, float]]:
    """Le champ « Parts C.1 » lu : couples « rang:part » séparés par « ; », chaque part écrite avec « , » ou « . » comme
    virgule décimale (« 0:0,5 ; 1:0,25 », « 0:0.5 ; 1:0.25 ») ; l'ANCIENNE écriture (« 0:0.5, 1:0.25 », couples séparés
    par « , » — celle de l'écran d'origine et des notes enregistrées avant) reste lue, à l'identique. Un couple illisible
    (sans « : » ou avec deux, un rang ou une part qui n'est pas un nombre) lève ValueError ; un champ vide rend None."""
    s = s.strip()
    morceaux = s.split(";") if ";" in s else _ENTRE_COUPLES.split(s)
    parts = {}
    for morceau in (m.strip() for m in morceaux):
        if not morceau:
            continue
        m = _COUPLE.fullmatch(morceau)
        if not m:
            raise ValueError(f"« {morceau} » n'est pas un couple « rang:part »")
        parts[int(m.group(1))] = float(m.group(2).replace(",", "."))
    return parts or None


def texte_parts_annexe_c(parts: Optional[Dict]) -> str:
    """Le texte du champ : « 0:0,5 ; 1:0,25 » — chaque part telle que l'état la garde (``acier.formats.nb``, jusqu'à six
    décimales, comme un champ numérique : jamais moins que la valeur gardée)."""
    return " ; ".join(f"{k}:{nb(v, 6)}" for k, v in (parts or {}).items())


# ---------------------------------------------------------------- fiches ajoutées
def fiche_engin(nom: str, typ: str, longueur: float, largeur: float, fleche: float, appuis: Sequence[Dict],
                source: str) -> Dict:
    """La fiche d'engin du formulaire « Nouvelle fiche d'engin » ; un nom vide lève ValueError (« Un nom est
    nécessaire. »)."""
    if not nom.strip():
        raise ValueError("Un nom est nécessaire.")
    return {"nom": nom.strip(), "type_appuis": typ, "generique": False, "source": source,
            "silhouette": {"longueur": float(longueur), "largeur": float(largeur), "fleche": float(fleche)},
            "appuis": [{"nom": str(r["nom"]), "dx": float(r["dx"]), "dy": float(r["dy"]), "a": float(r["a"]), "b": float(r["b"]),
                        "P": float(r["P"]), "phi": float(r["phi"])} for r in appuis]}


def fy_materiau(materiau: str, typ: str, A: float, B: float, t: float, profil: str) -> Optional[float]:
    """f_y d'un acier du menu (S235, S355) à l'épaisseur qui la fixe (NBN EN 1993-1-1 ANB:2018 3.2.1(1), option a ;
    tableau 3.3 ANB, acier/materiaux.py) : plateau, son épaisseur t ; filière d'un profilé du catalogue, sa paroi la plus
    épaisse max(t_f, t_w) ; rectangle b × h, sa plus petite dimension. None pour un autre matériau (à renseigner)."""
    if materiau not in ACIERS_MATERIAU:
        return None
    if typ == "plateau":
        ep = float(t)
    elif profil != RECTANGLE:
        ep = BIB.paroi_profil(BIB.profils()[profil])
    else:
        ep = min(float(A), float(B))
    return BIB.fy_piece(materiau, ep)


def fiche_repartiteur(typ: str, nom: str, materiau: str, f: float, E: float, masse: float, source: str, A: float, B: float,
                      t: float, profil: str, rigide_declare: bool = False, p_adm_declare: Optional[float] = None) -> Dict:
    """La fiche du formulaire « Nouvel élément de répartition » : f = f saisi, sinon fy de la nuance S235/S355 à
    l'épaisseur de l'élément (``fy_materiau``), sinon None (à renseigner) ; E tel quel, None s'il est vide (sans effet pour un
    plateau ; une filière le demande : ``etat.module_filiere``) ; plateau : t, A, Bp ; filière : un profilé du catalogue
    ou un rectangle b × h sur champ. Un plateau que son fournisseur déclare rigide n'a pas de f : il a la pression admissible
    publiée (N/mm² ; deux champs du site, 24/12/2026)."""
    if not nom.strip():
        raise ValueError("Un nom est nécessaire.")
    rigide = typ == "plateau" and rigide_declare
    fy = None if f else fy_materiau(materiau, typ, A, B, t, profil)
    fiche = {"nom": nom.strip(), "type": typ, "materiau": materiau, "f": (f or fy or None), "E": float(E) if E else None, "masse": float(masse),
             "source": source}
    if rigide:
        fiche.update({"f": None, "rigide_declare": True, "p_adm_declare": p_adm_declare or None})
    if typ == "plateau":
        fiche.update({"t": float(t), "A": float(A), "Bp": float(B)})
    else:
        fiche["section"] = {"profil": profil} if profil != RECTANGLE else {"b": float(A), "h": float(B)}
    return fiche


def resistance_plateau(d: Dict, ecrire_f) -> str:
    """Ce qui fait la résistance d'une fiche de plateau, en mots — le sélecteur, la bibliothèque de l'écran et la note : « f = 225 MPa »
    (``ecrire_f``), « déclarée rigide, pression admissible 0,10 N/mm² », ou ce qui reste à renseigner."""
    if d.get("rigide_declare"):
        p = d.get("p_adm_declare")
        return "déclarée rigide, pression admissible " + (f"{EC.saisie(p, 2)}{EC.NBSP}N/mm²" if p else "à renseigner")
    return ecrire_f(d["f"]) if d.get("f") else "f à renseigner"


# ---------------------------------------------------------------- proposition d'une filière
def groupes_en_defaut(cas: Dict, res: Dict, plancher, index: Dict) -> List[List[str]]:
    """Les appuis sous lesquels proposer une filière, un groupe par appui : ceux d'un élément en défaut (taux > 1) sans répartiteur, ou
    sur un plateau (la condition de l'écran d'origine). ÉCART NOMMÉ avec lui (relecture du 24/12/2026) : ceux aussi dont l'effet local ou le
    plateau dépasse 100 % ; et, quand rien ne dépasse, ceux qui exigent un répartiteur — le conseil et le bouton y envoyaient pour rien
    (« Aucun appui en défaut : rien à proposer »). Tenu par tests/test_charges_plancher_parite.py."""
    defauts = {e["nom"] for e in res["elements"] if e["taux"] > 1.0}
    en_defaut, exiges = set(), set()
    for v in res["verifications"]:
        if v["statut"] == "nok" and v["famille"] in ("local", "plateau"):
            (exiges if v["taux"] is None else en_defaut).update(v.get("groupe") or [v["objet"].rsplit(" sous ", 1)[-1]])
    groupes, sans = [], []
    for ref, e in index["empreintes"].items():
        el = plancher.element_de(e.y)
        libre = ref not in cas["repartiteurs"] or cas["repartiteurs"].get(ref, {}).get("type") == "plateau"
        if libre and (el and el.nom in defauts or ref in en_defaut):
            groupes.append([ref])
        elif libre and ref in exiges:
            sans.append([ref])
    return groupes or sans


def proposer_filiere(etat: Dict, cas: Dict, res: Dict, plancher, index: Dict) -> Dict:
    """« Proposer une filière sous les appuis en défaut » : une filière en travers par appui en défaut, le premier
    profilé du catalogue (par masse croissante, longueur de 2 à 5 éléments) qui ramène TOUT le système sous 100 %
    (verification.dimensionner_filiere, P-14). Rend la proposition telle que l'écran d'origine la garde. ÉCART NOMMÉ avec lui
    (24/12/2026) : il en pose une par appui, même deux au même endroit ; ici, une seule porte les appuis qu'elle rencontre
    (``reunir``), sans jamais prendre la place d'une filière déjà posée, et le texte les nomme tous. Tenu par
    tests/test_charges_plancher_parite.py."""
    _, charges, reps, params, _ = ET.construire(etat, cas)
    groupes = groupes_en_defaut(cas, res, plancher, index)
    if not groupes:
        return {"cas": cas["nom"], "trouve": False, "essais": []}
    cands = [(n, 210000e3 * BIB.profils()[n]["Iy"] * 1e-8, BIB.profils()[n]["Wel"]) for n in BIB.candidats_filieres(3.6)]
    d = V.dimensionner_filiere(plancher, charges, reps, groupes, cands,
                               lambda n, l, x, y, refs: BIB.filiere_profil(n, l, x, y, refs=refs), params, reunir=True)
    if not d["trouve"]:
        return {"cas": cas["nom"], "trouve": False, "essais": d["essais"]}
    fils, rep = [], {}
    for fil in d["filieres"]:
        refs = fil.refs
        fid = ET.ref_libre(cas, "F") + f"p{len(fils)}"
        nom = fil.nom.split(" · ")[0]
        fils.append({"id": fid, "nom": nom, "longueur": round(fil.longueur, 3), "orientation": "y", "x": round(fil.x, 3), "y": round(fil.y, 3)})
        for r in refs:
            rep[r] = {"type": "filiere", "id": fid}
    return {"cas": cas["nom"], "trouve": True, "filieres": fils, "repartiteurs": rep,
            "taux_max": d["taux_max"], "gouverne": d["gouverne"], "taux_montes": d["taux_montes"], **({"reste": d["reste"]} if d.get("reste") else {}),
            "texte": f"{fils[0]['nom']}{EC.NBSP}×{EC.NBSP}{fmt(fils[0]['longueur'])}{EC.NBSP}m sous " + ", ".join(" + ".join(f.refs) for f in d["filieres"])
                     + (DECALEE[len(fils) > 1] if d.get("decalees") else "")}


DECALEE = (", décalée pour ne rien recouvrir", ", décalées pour ne rien recouvrir")          # (une filière, plusieurs)


def phrase_proposition(prop: Dict) -> str:
    """Le texte de la proposition (textes de l'écran d'origine) ; sans proposition, la filière déjà en place qui en a écarté."""
    if prop["trouve"]:
        montes = ", ".join(f"{m['nom']} {m['avant'] * 100:.0f} → {m['apres'] * 100:.0f} %" for m in prop["taux_montes"]) or "aucun"
        return (f"Proposition : {prop['texte']} → pire taux du système {prop['taux_max'] * 100:.0f} % "
                f"({prop['gouverne']['objet']}). Taux montés chez les voisins : {montes}."
                + (f" Reste : répartiteur exigé sous {', '.join(prop['reste'])}." if prop.get("reste") else ""))
    genes = " ou ".join(dict.fromkeys(e["recouvre"] for e in prop["essais"] if e.get("recouvre")))
    return (f"Aucune filière du catalogue ne ramène tout le système sous 100 %{f' sans recouvrir {genes}' if genes else ''} "
            f"({len(prop['essais'])} essais).")


def appliquer_proposition(cas: Dict, prop: Dict) -> None:
    """« Appliquer la proposition » : les filières proposées rejoignent le cas, leurs appuis y sont liés."""
    for f in prop["filieres"]:
        cas.setdefault("filieres", []).append(f)
    for r, rp in prop["repartiteurs"].items():
        cas["repartiteurs"][r] = rp

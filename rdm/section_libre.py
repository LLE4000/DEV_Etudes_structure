# -*- coding: utf-8 -*-
"""SECTION QUELCONQUE — le calcul : document v2 (rdm/section_document.py) → matière RÉELLEMENT présente → frontière
exacte → caractéristiques. Le dessin, le calcul et la note exploitent la même géométrie.

    from rdm import section_libre as SL
    r = SL.calculer(document)          # un dictionnaire : r["ok"], r["A"], r["fibres"]["haut"]…, r["frontiere"]…

LA MATIÈRE, dans l'ordre de l'historique : chaque PIÈCE (objet « plein », et chacune de ses copies) garde sa matière
moins les outils (« trou », « coupe ») venus APRÈS elle qui la ciblent ; la section est la RÉUNION des pièces. D'où :
une zone commune à deux pièces compte UNE fois ; un outil qui déborde n'enlève que son intersection avec ses cibles ;
deux trous confondus n'enlèvent qu'une fois ; une pièce posée après un trou n'est pas percée par lui.

LE RÉSULTAT (longueurs en mm, aires mm², inerties mm⁴, modules mm³ ; voir rdm/section_caracteristiques.py) :
  ok (bool) ; signalements [{code, niveau, message, objet, zone (point [y, z] à marquer, ou None), …}] — niveau
  « bloquant » (la note attend qu'on corrige), « attention » ou « information » (``NIVEAUX``) ; note_possible (bool) ;
  A, yG, zG, Iy, Iz, Iyz, convention_Iyz, I1, I2, alpha, alpha_deg, isotrope, Ip (= Ip,G), iy, iz, i1, i2,
  rho (kg/m³), g (m/s²), masse (kg/m), poids (kN/m), boite [y_min, y_max, z_min, z_max] ;
  fibres {haut, bas, droite, gauche, 1+, 1-, 2+, 2-} : {direction, point, points, v, inertie, W} ;
  Wel_y_haut, Wel_y_bas, Wel_z_droite, Wel_z_gauche, Wel_1_pos, Wel_1_neg, Wel_2_pos, Wel_2_neg, Wel_y, Wel_z, Wel_1, Wel_2 ;
  Wpl_y, z_pl, Wpl_z, y_pl, plastique_y, plastique_z (détail des deux moitiés) ;
  frontiere {boucles: [{aretes, A, sens, ouverte}], composantes: [{exterieur, trous, A}]} ;
  instances [{objet, copie, role, contours, demi_plan, info}] (les formes placées, pour le dessin) ;
  tolerance {relative, longueur} ; unite ;
  operations [une ligne par objet de l'historique : effet RÉEL, aire signée, centre, inerties propres, transferts, et
  ses copies] et somme_operations (rdm/section_operations.py) ; torsion {cas, domaine, It, Iw, centre_cisaillement,
  Av_y, Av_z, phrase, pieces} (rdm/section_torsion.py).
  Pour l'éditeur et la note : chaque fibre porte aussi ``origine`` {point, points, v, W, ecart} et ``enlevee_par``
  [{objet, copie}] (rdm/section_fibres.py : « avant : 550 · enlevée par ② ») ; ``liens`` : les liens résolus
  (rdm/section_liens.py) ; ``controle`` : le contrôle indépendant (rdm/section_controle.py), SEULEMENT si on le demande
  (``calculer(document, controle=True)``, pour la note) — jamais à chaque calcul de l'éditeur (79 à 127 ms par cas).
Une arête : {"type": "segment", "de", "a"} ou {"type": "arc", "de", "a", "centre", "rayon", "debut", "balayage" (degrés,
signé), "bulge"}.

``calculer_modele(document)`` rend (résultat, modèle) : le modèle (``Modele``, sa géométrie arrangée, son document lu —
liens résolus, c'est le document normalisé de l'éditeur) sert aux cotes, aux accroches, aux propositions et à la scène
(rdm/section_cotes.py, section_suggestions.py, section_scene.py) sans rien recalculer.
"""
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import geometrie_frontiere as GF
from . import geometrie_plane as GP
from . import section_caracteristiques as SC
from . import section_document as SD
from . import section_fibres as SFI
from . import section_formes as SF
from . import section_liens as SLI
from . import section_operations as SO
from . import section_plastique as SPL
from . import section_torsion as ST

# le NIVEAU de chaque signalement : « bloquant » — la section ne peut pas partir en note tant qu'il reste (section vide,
# forme impossible, contour qui se recoupe, objet illisible, frontière ouverte) ; « attention » — le calcul est fait,
# mais l'intention est douteuse (cible absente, outil ou pièce sans effet, donnée remplacée) ; « information » — dit ce
# que le calcul a fait (une zone commune comptée une fois)
NIVEAUX = {"section_vide": "bloquant", "forme_invalide": "bloquant", "objet_illisible": "bloquant", "frontiere_ouverte": "bloquant",
           "donnee_invalide": "attention", "cible_absente": "attention", "outil_sans_effet": "attention",
           "piece_sans_effet": "attention", "lien_rompu": "attention", "lien_indefini": "attention",
           "recouvrement": "information"}


def _signal(code: str, message: str, objet=None, zone=None) -> Dict:
    return {"code": code, "message": message, "objet": objet, "zone": list(zone) if zone is not None else None}


def _niveler(signalements: List[Dict]) -> bool:
    """Pose le niveau de chaque signalement ; vrai si aucun n'est bloquant (la note est possible)."""
    for s in signalements:
        s.setdefault("niveau", NIVEAUX.get(s["code"], "attention"))
    return not any(s["niveau"] == "bloquant" for s in signalements)


class Modele:
    """Le document lu et sa géométrie ARRANGÉE une fois : chaque instance valide a sa région ; la matière se classe
    pour l'historique entier ou pour ses premières opérations (``frontiere(jusqu_a=rang)``)."""

    def __init__(self, document: Dict):
        self.document, self.signalements = SD.lire(document)
        par_id = {o["id"]: o for o in self.document["objets"]}
        self.instances: List[Dict] = []
        regions: List[GF.Region] = []
        for inst in SD.instances(self.document):
            objet, forme, p = inst["objet"], inst["forme"], inst["placement"]
            hote = None
            if forme.get("type") == "entaille":
                hote, raison = SD.hote_entaille(par_id[objet], par_id)
                if hote is None:
                    if inst["copie"] == 0:
                        self.signalements.append(_signal("forme_invalide", raison, objet, p.point((0.0, 0.0))))
                    continue
            try:
                loc = SF.contours_forme(forme, hote)
            except SF.ErreurForme as e:
                if inst["copie"] == 0:
                    self.signalements.append(_signal("forme_invalide", str(e), objet, p.point(e.zone) if e.zone else p.point((0.0, 0.0))))
                continue
            if loc["demi_plan"] is not None and inst["role"] == "plein":
                if inst["copie"] == 0:
                    self.signalements.append(_signal("forme_invalide", "un demi-plan ne peut pas être une pièce pleine", objet))
                continue
            contours = [GP.contour_placer(c, p) for c in loc["contours"]]
            demi = None
            if loc["demi_plan"] is not None:
                q, d = loc["demi_plan"]
                d = p.vecteur(d)
                demi = (p.point(q), (-d[0], -d[1]) if p.miroir else d)       # le miroir échange gauche et droite
            inst = dict(inst, region=len(regions), contours=contours, demi_plan=demi, info=loc["info"])
            regions.append(GF.Region(contours, demi))
            self.instances.append(inst)
        self.regions = regions
        self._pieces = self._lier(par_id)
        self.arrangement = GF.Arrangement(regions)

    def _lier(self, par_id: Dict[int, Dict]) -> List[Dict]:
        """Chaque pièce (région d'un plein) et les outils qui la visent, venus après elle."""
        rang_de = {o["id"]: k for k, o in enumerate(self.document["objets"])}
        pieces = [{"region": i["region"], "objet": i["objet"], "rang": i["rang"], "outils": []}
                  for i in self.instances if i["role"] == "plein"]
        signales = set()
        for t in self.instances:
            if t["role"] == "plein":
                continue
            cibles = t["cibles"]
            if cibles is not None:
                for c in sorted(cibles):
                    o = par_id.get(c)
                    if (o is None or o["role"] != "plein" or rang_de[c] >= t["rang"]) and (t["objet"], c) not in signales:
                        signales.add((t["objet"], c))
                        raison = ("absente" if o is None else "n'est pas une pièce pleine" if o["role"] != "plein"
                                  else "posée après l'outil dans l'historique")
                        self.signalements.append(_signal("cible_absente", f"cible {c} de l'objet {t['objet']} : {raison}", t["objet"],
                                                         t["placement"].point((0.0, 0.0))))
            for p in pieces:
                if p["rang"] < t["rang"] and (cibles is None or p["objet"] in cibles):
                    p["outils"].append(t["region"])
        return pieces

    @property
    def pieces(self) -> List[Dict]:
        """Les pièces (régions des pleins) et, pour chacune, les régions des outils qui la visent, venus après elle."""
        return self._pieces

    def expression(self, jusqu_a: Optional[int] = None) -> Callable[[Sequence[bool]], bool]:
        """La matière en fonction des appartenances aux régions, après les opérations de rang ≤ ``jusqu_a`` (toutes par
        défaut)."""
        rang = {i["region"]: i["rang"] for i in self.instances}
        lim = float("inf") if jusqu_a is None else jusqu_a
        pieces = [(p["region"], [t for t in p["outils"] if rang[t] <= lim]) for p in self._pieces if p["rang"] <= lim]

        def matiere(app: Sequence[bool]) -> bool:
            for r, outils in pieces:
                if app[r] and not any(app[t] for t in outils):
                    return True
            return False
        return matiere

    def frontiere(self, jusqu_a: Optional[int] = None) -> Dict:
        """{"morceaux", "boucles", "composantes"} de la matière (voir rdm/geometrie_frontiere.Arrangement.evaluer)."""
        return self.arrangement.evaluer(self.expression(jusqu_a))


def _boucle_vers_dict(b: Dict) -> Dict:
    return {"aretes": [GP.vers_dict(e) for e in b["aretes"]], "A": b["A"], "sens": "exterieur" if b["A"] > 0.0 else "trou",
            "ouverte": b["ouverte"]}


def _instance_vers_dict(i: Dict) -> Dict:
    info = {k: v for k, v in i["info"].items() if k != "fiche"}
    if "fiche" in i["info"]:
        info["profil"] = i["info"]["fiche"]["nom"]
    return {"objet": i["objet"], "copie": i["copie"], "role": i["role"],
            "contours": [[GP.vers_dict(e) for e in c] for c in i["contours"]],
            "demi_plan": None if i["demi_plan"] is None else {"point": list(i["demi_plan"][0]), "direction": list(i["demi_plan"][1])},
            "info": info}


def calculer(document: Dict, controle: bool = False) -> Dict:
    """Les caractéristiques de la matière réellement présente (voir l'en-tête pour les clés et les unités).
    ``controle`` : ajoute le contrôle indépendant (``controle``, rdm/section_controle.py) — pour la note seulement."""
    out, _ = calculer_modele(document)
    if controle and out["ok"]:
        from . import section_controle as SCO              # (import ici : section_controle s'appuie sur ce module)
        out["controle"] = SCO.controler(document, out)
    return out


def calculer_modele(document: Dict) -> Tuple[Dict, Modele]:
    """(résultat de ``calculer``, sans contrôle indépendant ; le modèle : document lu, instances placées, arrangement)."""
    m = Modele(document)
    return _calculer(m), m


def _calculer(m: Modele) -> Dict:
    f = m.frontiere()
    arr = m.arrangement
    out = {"ok": False, "signalements": m.signalements, "unite": m.document["unite"],
           "tolerance": {"relative": GF.TOLERANCE_RELATIVE, "longueur": arr.tol},
           "frontiere": {"boucles": [_boucle_vers_dict(b) for b in f["boucles"]], "composantes": f["composantes"]},
           "instances": [_instance_vers_dict(i) for i in m.instances], "liens": SLI.liens(m.document)}
    aire = GP.integrales(f["morceaux"], (0.5 * (arr.boite_modele[0] + arr.boite_modele[1]),
                                          0.5 * (arr.boite_modele[2] + arr.boite_modele[3])))[0] if f["morceaux"] else 0.0
    if not aire > (arr.tol ** 2):
        vide = _signal("section_vide", "la section est vide : aucune matière ne reste")
        out["signalements"].append(vide)
        if m.instances:
            tab = SO.tableau(m)
            out["operations"] = tab["operations"]
            out["signalements"].extend(tab["signalements"])
            # le dernier outil qui a enlevé de la matière est celui qui a tout vidé : c'est lui qu'on marque
            dernier = next((li for op in reversed(tab["operations"]) for li in reversed(op["copies"])
                            if li["role"] != "plein" and li["effet"] == "enleve"), None)
            if dernier is not None:
                vide.update({"objet": dernier["objet"], "zone": dernier["zone_objet"],
                             "message": f"la section est vide : l'outil {dernier['objet']} enlève la dernière matière"})
        _niveler(out["signalements"])
        out["note_possible"] = False
        return out
    if any(b["ouverte"] for b in f["boucles"]):
        out["signalements"].append(_signal("frontiere_ouverte", "une boucle de la frontière ne se referme pas (tolérance dépassée ?)"))
    car = SC.caracteristiques(f["morceaux"], m.document["rho"], m.document["g"], arr.tol)
    SFI.origines(m, car, arr.tol)
    out.update(car)
    out.update(SPL.modules_plastiques(f["morceaux"]))
    tab = SO.tableau(m, car)
    out["operations"], out["somme_operations"] = tab["operations"], tab["somme"]
    out["signalements"].extend(tab["signalements"])
    out["torsion"] = ST.torsion(m, tab["operations"], f["composantes"])
    out["ok"] = True
    out["note_possible"] = _niveler(out["signalements"])
    return out

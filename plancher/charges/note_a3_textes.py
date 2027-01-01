# -*- coding: utf-8 -*-
"""La note de calcul A3 « Charges sur plancher » — la PAGE d'un cas (une responsabilité : ce que la note dit d'un plancher, composé
pour le gabarit partagé des notes acier, ``acier/note_a3``).

À gauche, la colonne grise : le plan (le taux de chaque élément), la coupe sous l'appui sélectionné, puis les hypothèses. À droite : les
charges, le matériel et ses sources, puis UN CHAPITRE PAR FAMILLE de vérifications, la règle du moteur (``methode``) sous son titre ;
le balayage de l'engin ; le récapitulatif (la pire ligne de chaque famille) et la conclusion (le verdict et les réserves ouvertes).

(01/01/2027, le propriétaire : « passer la note en A3, le texte est trop petit » ; « retirer les explications de méthode » — la note
d'avant, deux pages A4 paysage en caractères de 5 à 7 pt, la seconde de méthode : la méthode se lit à l'écran, ce que le calcul ne
couvre pas reste ici, en une hypothèse.)"""
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from acier.note_a3 import cartouche as CAR
from acier.note_a3 import composer as CO
from acier.note_a3 import recapitulatif as RC
from acier.note_a3.conclusion import Conclusion, dessin as dessin_conclusion
from acier.note_a3.page import Bloc, Figure, Groupe, Ligne, Page, Tableau

from . import ecriture as EC
from . import etat as ET
from . import methode as ME
from . import note_a3_vues as VU
from . import operations as OP
from . import resistances as RS
from . import verification as V

TITRE = "Charges de chantier sur plancher"
STATUTS = {V.OK: ("CONFORME", "ok"), V.ATTENTION: ("CONFORME · ATTENTION", "att"), V.NOK: ("NON CONFORME", "ko"),
           V.REFUS: ("DONNÉES MANQUANTES", "mut")}
HORS_PERIMETRE = ("HORS PÉRIMÈTRE", "mut")
A_VERIFIER = ("À VÉRIFIER", "att")
A_RENSEIGNER = "à renseigner"        # (lot DH, étape 4, reliquat 50) l'UNE écriture d'une donnée absente dans les fiches de la note
_MANQUE = (A_RENSEIGNER, "non renseignée", "absente", "Donnée manquante")
REFERENCES = "Références : " + " · ".join(ME.REFERENCES).replace("_", "") + "."
NOTATIONS = ("Notations : MEd, VEd : efforts sollicitants ; MRd, VRd : résistances ; γG, γQ : coefficients partiels ; P : charge de service par appui, "
             "φ : coefficient dynamique ; c : bande du plateau qui travaille autour de la semelle.")
NON_COUVERTS = ("Non couverts : continuité et porte-à-faux (deux appuis seulement), tranchant et déversement d'une filière en acier, chaîne "
                "d'étaiement entre étages, poinçonnement d'un hourdis (sa membrure se juge sur la donnée du fabricant).")
# les chapitres, par groupe ; « flexion » porte aussi le tranchant : les deux se lisent ensemble, un élément par ligne
GROUPES = (("Éléments du plancher", ("flexion", "torsion", "zone_fissuree", "fissuration", "joint")),
           ("Sous les charges", ("local", "plateau", "filiere")))
FAMILLES = {**dict(OP.FAMILLES_SITE), "zone_fissuree": "Tranchant en zone fissurée", "local": "Effets locaux", "joint": "Effort dans les joints",
            "fissuration": "Fissuration"}
MONTRES = 12                         # au plus, les éléments d'un plancher : les plus chargés, les autres en une ligne
_CHIFFREES = (V.OK, V.ATTENTION, V.NOK)
_ORDRE = {V.NOK: 4, V.NON_VERIFIE: 3, V.ATTENTION: 2, V.OK: 1, V.INFO: 0}


def ecrit(texte) -> str:
    """Un texte du moteur : ses nombres à la française, ses indices en ligne comme dans toutes les notes A3 (« M_Rd » → « MRd »)."""
    return ME.a_la_francaise(texte).replace("_", "")


def _capitale(t: str) -> str:
    return t[:1].upper() + t[1:]


def libelle_statut(res: Dict) -> Tuple[str, str]:
    """(libellé, couleur) de la pastille : un refus pour une donnée absente (M_Rd et V_Rd, charge par appui, f d'une
    fiche) dit « DONNÉES MANQUANTES » ; un refus d'une situation hors du modèle (prédalle sans chape durcie P-7, charge
    hors du plancher, de sa filière, au-delà des étais…) dit « HORS PÉRIMÈTRE » (audit du 28/11/2026, PL-E14)."""
    if res["statut"] == V.REFUS and not any(m in (res.get("message") or "") for m in _MANQUE):
        return HORS_PERIMETRE
    if res["statut"] != V.NOK and res.get("a_verifier"):
        return A_VERIFIER                # une ligne non vérifiée empêche de conclure : jamais « CONFORME »
    return STATUTS[res["statut"]]


class Calcul:
    """Ce que la note imprime d'un cas, calculé une fois : le moteur, les contextes de ses dessins, le balayage du premier engin."""

    def __init__(self, etat: Dict, cas: Dict):
        self.etat, self.cas = etat, cas
        self.plancher, self.charges, self.reps, self.params, self.index = ET.construire(etat, cas)
        self.res = V.verifier(self.plancher, self.charges, self.reps, self.params)
        self.avis = ET.avis(etat, cas, self.index)   # fiches d'acier au f enregistré au-dessus de la table, pièces à la même place
        # (sans poignées ni invites de clic, sans halo de sélection)
        self.ctx = {**ET.contexte_dessin(etat, cas, self.res, self.plancher, self.index), "impression": True}
        self.ctx_coupe = ET.contexte_coupe(etat, cas, self.res, self.plancher, self.index) if self.index["empreintes"] else None
        self.engin = next((c for c in cas["charges"] if c["type"] == "engin"), None)
        self.balayage = (V.balayer(self.plancher, self.charges, self.reps, self.engin["ref"], self.params)
                         if self.engin and self.res["statut"] != V.REFUS else None)

    def titre(self) -> str:
        return f"{self.cas['nom']} — {OP.resume_plancher(self.cas)}"

    def hypotheses(self, statut: str) -> List[str]:
        """Les lignes « hypothèse » du moteur : celles à savoir (``info``), celles qui appellent une attention (les étais en place)."""
        return [v["methode"] for v in self.res["verifications"] if v["famille"] == "hypothese" and v["statut"] == statut]

    def gouvernant(self) -> str:
        """Ce qui dimensionne : « tranchant · H2 »."""
        g = self.res.get("gouverne")
        return f"{FAMILLES[g['famille']].lower()} · {ME.nom_ligne(g)}" if g else ""

    def eta_max(self) -> str:
        return CO.taux(self.res["taux_max"], self.res["taux_max"] <= 1.0) if self.res.get("gouverne") else ""

    def nature(self) -> str:
        if self.plancher.type != "hourdis":
            return "Contraintes admissibles, en service"
        return "Résistances de calcul (ELU)" if self.plancher.nature == "Rd" else "Valeurs admissibles de service"

    def ligne_plancher(self) -> str:
        """Le plancher en une ligne : ses cotes, ses résistances, ses charges permanentes."""
        pl, p = self.cas["plancher"], self.plancher
        if pl["type"] == "hourdis":
            h = pl["hourdis"]
            ch = f" · couche de compression : fck(t) = {EC.saisie(h['chape']['fck_t'])} MPa" if h.get("chape", {}).get("oui") else ""
            # les résistances RETENUES par le calcul (avec chape si elle est admise, P-17) et leurs noms selon la nature
            # (audit du 28/11/2026, F12 : la note imprimait M_Rd nu quand le calcul retenait M_Rd avec chape)
            rh = RS.resistance_hourdis(p, self.params.gamma_G, self.params.gamma_Q)
            _, lm, _, lv = (ecrit(x) for x in ME.libelles_efforts("hourdis", rh["nature"]))
            avec = (" (avec chape)" if rh["M_avec_chape"] and rh["V_avec_chape"] else " (M avec chape, V nu)" if rh["M_avec_chape"]
                    else " (V avec chape, M nu)" if rh["V_avec_chape"] else "")
            return (f"h = {EC.saisie(h['h'] * 1e3)} mm{ch} · par élément : {lm} = {EC.saisie(rh['M_Rd'], 1)} kN·m, "
                    f"{lv} = {EC.saisie(rh['V_Rd'], 1)} kN{avec} · "
                    f"poids propre {EC.saisie(h['g'], 2)} kN/m², charges présentes {EC.saisie(pl['q_presentes'], 2)} kN/m²")
        d = pl[pl["type"]]
        extra = f" · prédalle {EC.saisie(d['b_predalle'], 2)} m, joints {'armés' if d.get('joints_armes') else 'non armés'}" if pl["type"] == "predalle" else ""
        return (f"d = {EC.saisie(d['d'] * 1e3)} mm" + (f" · fck(t) = {EC.saisie(d['fck_t'])} MPa" if d.get("fck_t") else "")
                + f" · As = {EC.saisie(d['As_inf'])} mm²/m, fyk = {EC.saisie(d['fyk'])} MPa, γs = {EC.saisie(d['gamma_s'])} "
                  f"(fyd = {EC.resultat(RS.fyd(p.fyk, p.gamma_s), 1)} MPa)"
                + extra + f" · charges présentes {EC.saisie(pl['q_presentes'], 2)} kN/m²")


# ------------------------------------------------------------------ les lignes de vérification
def _val(x, saisie: bool = False) -> str:
    """Un nombre d'une ligne de vérification : deux décimales sous 10, une au-delà ; une valeur SAISIE (``saisie``, que le
    moteur nomme : la résistance du catalogue, M_cr, p_adm) au moins à cette précision, telle que l'état la garde."""
    if x is None:
        return "—"
    if isinstance(x, float) and not math.isfinite(x):
        return "∞"
    nd = 2 if abs(x) < 10 else 1
    return EC.saisie(x, nd) if saisie else EC.resultat(x, nd)


def _rang(v: Dict) -> Tuple:
    """Ce qui fait la PIRE ligne : son statut, puis son taux, à défaut son effet."""
    return _ORDRE[v["statut"]], v["taux"] if v["taux"] is not None else -1.0, v["E"] or 0.0


def _charge_de(ref: str) -> str:
    """La charge (ou la filière) d'une empreinte : « S1.3.7 » → « S1 », « F1→H2 » → « F1 »."""
    return re.sub(r"(\.\d+)+$", "", ref).split("→")[0]


def reunir(verifs: Sequence[Dict]) -> List[Tuple[Dict, str]]:
    """[(vérification, son objet)] : les empreintes d'une charge linéaire ou d'un stock, les éléments sous une filière, en UNE ligne, la
    pire — un stock de 32 empreintes en écrivait 96 — ; puis les appuis où tout ce qui s'imprime est le même (« sous E1.P1, E1.P2 »)."""
    groupes: Dict[Tuple, List[Dict]] = {}
    for v in verifs:
        tete, sous, ref = v["objet"].partition(" sous ")
        # (sans « sous », chaque ligne est une vérification distincte : la flexion d'une filière ET son ressort qui tire)
        groupes.setdefault((tete, v.get("critere"), _charge_de(ref) if sous else v["methode"], bool(sous)), []).append(v)
    lignes: Dict[Tuple, Tuple[Dict, List[str]]] = {}
    for (tete, critere, ref, sous), vs in groupes.items():
        pire = max(vs, key=_rang)
        cle = (tete, critere, *cellules(pire), pire["methode"] if not sous else "")
        lignes.setdefault(cle, (pire, []))[1].extend([ref + (f" (la pire de{EC.NBSP}{len(vs)})" if len(vs) > 1 else "")] if sous else [])
    return [(v, ecrit(cle[0]) + (f" · {cle[1]}" if cle[1] else "") + (" sous " + ", ".join(refs) if refs else "")) for cle, (v, refs) in lignes.items()]


def cellules(v: Dict) -> Tuple[str, str, str, str]:
    """(l'effet, la résistance, le taux, le mot) d'une vérification."""
    u = " " + v["unite"] if v.get("unite") else ""
    effet = _val(v["E"]) + (u if v["E"] is not None else "")
    resistance = _val(v["R"], v.get("R_saisie", False)) + (u if v["R"] is not None else "")
    if v["statut"] in _CHIFFREES and v["taux"] is not None:
        return effet, resistance, CO.taux(v["taux"], v["taux"] <= 1.0), "OK" if v["taux"] <= 1.0 else "NON OK"
    return effet, ME.SANS_TAUX["nok"] if v["statut"] == V.NOK else resistance, "", "NON OK" if v["statut"] == V.NOK else ME.SANS_TAUX[v["statut"]]


def _pleine(texte: str) -> Ligne:
    return Ligne(texte, pleine=True)


def _sans_verdict(cle: str, titre: str, lignes: List, ou: str = "", ref: str = "") -> Bloc:
    return Bloc(cle=cle, titre=titre, ref=ref, eta=None, ok=None, ou=ou, lignes=lignes)


# ------------------------------------------------------------------ les données
def charges(C: Calcul) -> Bloc:
    """Les charges posées, l'une sous l'autre : sa place, sa valeur de service, son répartiteur ; d'un engin, chacun de ses appuis."""
    def repartiteur(ref: str) -> str:
        rp = C.cas["repartiteurs"].get(ref)
        return "—" if not rp else rp["nom"] if rp["type"] == "plateau" else f"filière {rp['id']}"

    def place(x, y) -> str:
        return f"{EC.metres(x)} · {EC.metres(y)}"

    rows = []
    for c in C.cas["charges"]:
        if c["type"] == "engin":
            rows.append([c["ref"], f"{c['gabarit'].split(' · ')[0]}, à {c.get('angle', 0)}°", place(c["x"], c["y"]),
                         EC.resultat(sum((c.get("P") or {}).values()), 0), ""])
            rows += [[e.ref, f"semelle {EC.dimension((e.a * 1e3, e.b * 1e3), 'mm')}, φ = {EC.saisie(e.phi)}", place(e.x, e.y),
                      EC.saisie(e.P), repartiteur(e.ref)] for e in C.index["engins"][c["ref"]].empreintes()]
        elif c["type"] == "ponctuel":
            rows.append([c["ref"], f"étançon, semelle {EC.dimension((c['a'] * 1e3, c['b'] * 1e3), 'mm')}, φ = {EC.saisie(c.get('phi', 1.0))}",
                         place(c["x"], c["y"]), EC.saisie(c["P"]), repartiteur(c["ref"])])
        elif c["type"] == "lineaire":
            sens = "en travers" if c.get("orientation", "y") == "y" else "dans le sens porteur"
            rows.append([c["ref"], f"file d'étais, {EC.saisie(c['p'], 1)} kN/m sur {EC.saisie(c['longueur'], 2)} m, {sens}", place(c["x"], c["y"]),
                         EC.resultat(c["p"] * c["longueur"], 0), "—"])
        else:
            rows.append([c["ref"], f"stock, {EC.saisie(c['q'], 1)} kN/m² sur {EC.dimension((c['lx'], c['ly']), 'm', 2)}", place(c["x0"], c["y0"]),
                         EC.resultat(c["q"] * c["lx"] * c["ly"], 0), "—"])
    lignes = [Tableau(["Réf.", "Charge", "x · y (m)", "P (kN)", "Répartiteur"], rows, droite=(2, 3), largeurs=[0.08, 0.40, 0.14, 0.09, 0.29])]
    return _sans_verdict("charges", "Charges", lignes if rows else [_pleine("Aucune charge posée.")], ref="valeurs de service")


def _source(s) -> str:
    """Une source citée, sans son point final ni l'avertissement de l'écran de saisie (« P = 0 bloque le calcul ») ; absente : « à
    renseigner » ; le gabarit livré sans valeur de fabricant ne fait pas une source."""
    t = str(s or "").strip()
    if t.startswith("GABARIT"):
        return "valeurs saisies, sans fiche de fabricant"
    return ecrit(re.sub(r"(,? \(?P = 0| — f absent) bloque le calcul\)?", "", t).rstrip(".") or A_RENSEIGNER)


def _resistance(x) -> str:
    """« f = 225 N/mm² » ; une valeur absente ou illisible : « à renseigner », SANS l'unité ; un nombre écrit en texte est relu comme un nombre."""
    try:
        v = float(str(x).strip().replace(",", "."))
    except ValueError:
        v = math.nan
    return f"f = {EC.saisie(v)} MPa" if math.isfinite(v) and not isinstance(x, bool) else f"f {A_RENSEIGNER}"


def materiel(C: Calcul) -> Optional[Bloc]:
    """Le hourdis, les engins, les plateaux et les filières : ce que le calcul prend de leur fiche, et sa source."""
    def masse(d: Dict, unite: str) -> str:              # (celle d'un profilé du catalogue, 33,722 kg/m, s'arrondit ; une saisie se relit)
        return f"{EC.resultat(d['masse'], 1) if d.get('origine') == 'catalogue' else EC.saisie(d['masse'])} {unite}" if d.get("masse") else ""

    def ligne(nom: str, donnees: List[str], source) -> List[str]:
        # (une cote, une nuance que le nom dit déjà — « Tôle acier S235 · 600 × 600 × 20 » — ne s'écrit pas deux fois)
        dit = nom.replace(EC.NBSP, " ")
        dits = [x for x in donnees if x and x.replace(EC.NBSP, " ").removesuffix(" mm") not in dit]
        return [nom, ". ".join(CO.majuscule(x) for x in (", ".join(dits), _source(source)) if x) + "."]

    pl, gabarits, fiches = C.cas["plancher"], ET.gabarits(C.etat), ET.repartiteurs_disponibles(C.etat)
    rows = [ligne(pl["hourdis"].get("type_cat") or "Hourdis", [], pl["hourdis"].get("source"))] if pl["type"] == "hourdis" else []
    for nom in dict.fromkeys(c["gabarit"] for c in C.cas["charges"] if c["type"] == "engin"):
        g = gabarits[nom]
        rows.append(ligne(g["nom"], ["Gabarit générique"] if g.get("generique") else [], g.get("source")))
    for nom in dict.fromkeys(rp["nom"] for rp in C.cas["repartiteurs"].values() if rp["type"] == "plateau"):
        d = fiches.get(nom, {})
        cotes = EC.dimension((d.get("A", 0), d.get("Bp", 0), d.get("t", 0)), "mm")
        rows.append(ligne(nom, [cotes, d.get("materiau") or "", OP.resistance_plateau(d, _resistance), masse(d, "kg")], d.get("source")))
    for f in C.cas.get("filieres", []):
        d, calc = fiches.get(f["nom"], {}), C.index["filieres"].get(f["id"])
        sec = d.get("section", {})
        cotes = f"profilé {sec['profil']}" if sec.get("profil") else f"rectangle {EC.dimension((sec.get('b', 0), sec.get('h', 0)), 'mm')} sur champ"
        # (f : celle du calcul, la limite d'élasticité de la nuance à l'épaisseur d'un profilé — la note d'avant la disait « à renseigner »)
        donnees = ["" if sec.get("profil") == f["nom"] else cotes, f"{EC.saisie(f['longueur'], 2)} m", d.get("materiau") or "",
                   _resistance(calc.fy if calc else d.get("f")), f"E = {EC.saisie(ET.module_filiere(d))} MPa" if d else "", masse(d, "kg/m")]
        rows.append(ligne(f"{f['id']} : {f['nom']}", donnees, d.get("source")))
    return _sans_verdict("materiel", "Matériel et sources", [Tableau(["Matériel", "Données et source"], rows, largeurs=[0.30, 0.70])]) if rows else None


def hypotheses(C: Calcul) -> List[str]:
    """Celles du moteur, sans leur justification ; la règle des combinaisons d'un hourdis, que son chapitre donne, n'y est pas ; ce que la
    note ne couvre pas. Une filière en travers a déjà partagé sa charge : les parts C.1 ne la partagent plus (la méthode de l'écran)."""
    hourdis = C.plancher.type == "hourdis"
    dites = C.res["hypotheses"][1:] if hourdis and C.res["elements"] else list(C.res["hypotheses"])
    if hourdis and C.plancher.repartition_active() and any(v["famille"] == "filiere" for v in C.res["verifications"]):
        dites.insert(1, "les parts C.1 ne s'appliquent pas aux charges posées sur une filière en travers, qui les a déjà partagées")
    return [_capitale(ecrit(t.partition(" — prudent")[0])) + "." for t in dict.fromkeys(dites + C.hypotheses(V.INFO))] + [NON_COUVERTS]


# ------------------------------------------------------------------ les chapitres
def _suites(lignes: Sequence[Tuple[str, List[str]]]) -> List[List[str]]:
    """Un tableau d'éléments : ceux qui se suivent et disent la même chose tiennent sur une ligne (« H11 à H20 »)."""
    rangs: List[Tuple[List[str], List[str]]] = []
    for nom, donnees in lignes:
        if rangs and rangs[-1][1] == donnees:
            rangs[-1][0].append(nom)
        else:
            rangs.append(([nom], donnees))
    return [[" à ".join((noms[0], noms[-1])[:len(noms)])] + donnees for noms, donnees in rangs]


def _tableau_elements(C: Calcul) -> List:
    """Les éléments (un hourdis, une bande d'un mètre de dalle) : moment et effort tranchant, l'un à côté de l'autre ; d'un plancher de
    plus de ``MONTRES`` + 1 éléments différents, les ``MONTRES`` plus chargés."""
    def ligne(e: Dict) -> Tuple[str, List[str]]:
        # (la résistance du catalogue d'un hourdis est la SAISIE, que le moteur nomme ``adm_saisie`` ; celle d'une bande se calcule)
        adm = EC.saisie if e.get("adm_saisie") else EC.resultat
        return e["nom"], [EC.resultat(e["M_max"], 1), adm(e["M_adm"], 1), CO.taux(e["taux_M"], e["taux_M"] <= 1.0), EC.resultat(e["V_max"], 1),
                          adm(e["V_adm"], 1), CO.taux(e["taux_V"], e["taux_V"] <= 1.0), "OK" if e["taux"] <= 1.0 else "NON OK"]
    els, reste = C.res["elements"], []
    rows = _suites([ligne(e) for e in els])
    if len(rows) > MONTRES + 1:
        tri = sorted(els, key=lambda e: -e["taux"])
        reste = tri[MONTRES:]
        rows = _suites([ligne(e) for e in sorted(tri[:MONTRES], key=lambda e: e["index"])])
    M, M_R, V_, V_R = (ecrit(x) for x in ME.libelles_efforts(C.plancher.type, getattr(C.plancher, "nature", "service")))
    nom, par = ("Élément", "") if C.plancher.type == "hourdis" else ("Bande de 1 m", "/m")
    lignes = [Tableau([nom, f"{M} (kN·m{par})", M_R, "taux", f"{V_} (kN{par})", V_R, "taux", ""], rows, droite=(1, 2, 3, 4, 5, 6),
                      largeurs=[0.15, 0.15, 0.11, 0.11, 0.14, 0.11, 0.11, 0.12], etat=[r[-1] == "OK" for r in rows])]
    if reste:
        pire = max(e["taux"] for e in reste)
        lignes.append(Ligne(f"+ {EC.compte(len(reste), 'élément non montré', 'éléments non montrés')}, au plus à {CO.taux(pire, pire <= 1.0)}.", note=True))
    if C.plancher.type != "hourdis":                       # (où une dalle est la plus chargée : sa bande, son appui)
        lignes.append(_pleine("Les plus chargés — " + " ; ".join(f"{v['famille']} : {ecrit(v['objet'])}" for v in C.res["verifications"]
                                                                if v["famille"] in ("flexion", "tranchant")) + "."))
    return lignes


def _tableau(vus: List[Tuple[Dict, str]]) -> List:
    """Les lignes qui ont une résistance, ou qu'un répartiteur est exigé : l'effet, la résistance, le taux."""
    rows = [(v, [_capitale(objet), *cellules(v)]) for v, objet in vus if v["statut"] in _CHIFFREES]
    return [Tableau(["Vérification", "effet", "résistance", "taux", ""], [r for _v, r in rows], droite=(1, 2, 3),
                    largeurs=[0.44, 0.16, 0.18, 0.10, 0.12], etat=[v["statut"] != V.NOK for v, _r in rows])] if rows else []


def _information(vus: List[Tuple[Dict, str]]) -> List:
    """Ce que le moteur donne sans le juger : ce qu'un plateau ou une filière étale ; le moment d'un élément face à celui de fissuration."""
    out = [_pleine(f"{objet} : c = {EC.resultat(v['E'], 0)} mm, la charge s'étale sur "
                   f"{EC.dimension([round(v[k]) for k in ('a_eff', 'b_eff') if v.get(k)], 'mm')}.")
           for v, objet in vus if v["statut"] == V.INFO and v.get("a_eff")]
    rows = _suites([(objet, [*cellules(v)[:2], CO.taux(v["taux"], v["taux"] <= 1.0)]) for v, objet in vus if v["statut"] == V.INFO and v["taux"] is not None])
    return out + ([Tableau(["Élément", "M (service)", "Mcr", "rapport"], rows, droite=(1, 2, 3), largeurs=[0.28, 0.24, 0.24, 0.24])] if rows else [])


def _restant(v: Dict, objet: str) -> str:
    """Une ligne non vérifiée, nommée ; sans effet à montrer, avec ce qui empêche de juger (« F1 · HEB 140, un ressort tire »)."""
    return objet.removeprefix("joint ") + ("" if v["E"] is not None else ", " + re.split(r" : | \(", ecrit(v["methode"]))[0])


def _non_verifies(vus: List[Tuple[Dict, str]]) -> List:
    """Les lignes sans verdict, en une phrase, leur effet quand il est connu (les réserves disent ce qui manque)."""
    dits = [_restant(v, objet) + (f" ({cellules(v)[0]})" if v["E"] is not None else "") for v, objet in vus if v["statut"] == V.NON_VERIFIE]
    return [_pleine("Non vérifié : " + " ; ".join(dits) + ".")] if dits else []


def _methodes(vus: List[Tuple[Dict, str]]) -> str:
    """La règle du moteur, une fois ; celles des effets locaux d'une dalle, chacune sous le nom de ce qu'elle vérifie (les autres le disent)."""
    regles: Dict[str, str] = {}
    for v, objet in vus:
        if v["statut"] != V.NON_VERIFIE:
            regles.setdefault(v["methode"], objet.split(" sous ")[0] + " : " if v["famille"] == "local" else "")
    return _capitale(" ; ".join(ecrit((nom if len(regles) > 1 else "") + m) for m, nom in regles.items()))


def chapitre(C: Calcul, cle: str, vus: List[Tuple[Dict, str]]) -> Bloc:
    """Le chapitre d'une famille : la règle, les lignes jugées, celles en information, celles qui restent à vérifier."""
    flexion = cle == "flexion"
    lignes = (_tableau_elements(C) if flexion else _tableau(vus)) + _information(vus) + _non_verifies(vus)
    titre, ou = ("Flexion et tranchant" if flexion else FAMILLES[cle]), _methodes([x for x in vus if x[0]["famille"] == cle])
    torsions = [v for v, _o in vus if cle == "torsion" and v["taux"] is not None]
    lignes += [_pleine(_capitale(ecrit(ME.phrase_torsion(max(torsions, key=_rang)))) + ".")] if torsions else []
    juges = [v for v, _o in vus if v["statut"] in _CHIFFREES]
    if not juges:
        mot = ME.SANS_TAUX[V.NON_VERIFIE if any(v["statut"] == V.NON_VERIFIE for v, _o in vus) else V.INFO]
        return Bloc(cle=cle, titre=titre, ref="", eta=None, ok=False, ou=ou, lignes=lignes, verdict=False, mot=mot)
    pire, gouverne = max(juges, key=_rang), (C.res["gouverne"] or {}).get("famille")
    return Bloc(cle=cle, titre=titre, ref="", eta=pire["taux"], ok=pire["statut"] != V.NOK, taux=cellules(pire)[2], ou=ou, lignes=lignes,
                gouverne=gouverne == cle or (flexion and gouverne == "tranchant"))


def chapitres(C: Calcul) -> Tuple[List[Groupe], List[Tuple[str, Bloc, List]]]:
    """(les groupes de chapitres, [(famille, son chapitre, ses lignes)] pour le récapitulatif)."""
    par_famille: Dict[str, List[Dict]] = {}
    for v in C.res["verifications"]:
        par_famille.setdefault(v["famille"], []).append(v)
    groupes, suite = [], []
    for titre, familles in GROUPES:
        blocs = []
        for cle in familles:
            cles = (cle, "tranchant") if cle == "flexion" else (cle,)
            vus = {k: reunir(par_famille[k]) for k in cles if k in par_famille}
            if vus:
                blocs.append(chapitre(C, cle, [x for lignes in vus.values() for x in lignes]))
                suite += [(k, blocs[-1], lignes) for k, lignes in vus.items()]
        groupes += [Groupe(titre, blocs)] if blocs else []
    return groupes, suite


def balayage(C: Calcul) -> Optional[Groupe]:
    """Le taux du cas selon la place du premier engin le long de la portée."""
    if not C.balayage:
        return None
    b = _sans_verdict("balayage", f"Balayage de l'engin {C.engin['ref']}",
                      [Figure(VU.balayage(C.balayage, C.engin["x"], C.plancher.L), VU.DESSINATEUR, 120.0), _pleine(ecrit(OP.legende_balayage(C.balayage)))])
    return Groupe("Position de l'engin", [b])


def recapitulatif(suite: List[Tuple[str, Bloc, List]]) -> Groupe:
    """La pire ligne jugée de chaque famille, et une ligne « non vérifié » quand elle en a."""
    def bloc(cle: str, b: Bloc, v: Dict, objet: str, **plus) -> Bloc:
        effet, resistance, taux, _mot = cellules(v)
        return Bloc(cle=cle, titre=f"{FAMILLES[cle]} · {objet}", ref="", eta=v["taux"], ok=v["statut"] != V.NOK, taux=taux, ed=effet, rd=resistance,
                    numero=b.numero, **plus)
    blocs = []
    for cle, b, vus in suite:
        juges = [x for x in vus if x[0]["statut"] in _CHIFFREES]
        if juges:
            v, objet = max(juges, key=lambda x: _rang(x[0]))
            blocs.append(bloc(cle, b, v, objet))
        restent = [x for x in vus if x[0]["statut"] == V.NON_VERIFIE]
        if restent:
            v = max((x[0] for x in restent), key=lambda v: v["E"] if v["E"] is not None else -1.0)
            blocs.append(bloc(cle, b, v, ", ".join(_restant(*x) for x in restent), verdict=False, mot=ME.SANS_TAUX[V.NON_VERIFIE]))
    return Groupe("", blocs)


# ------------------------------------------------------------------ la conclusion
def reserves(C: Calcul) -> List[Tuple[str, bool]]:
    """Ce qui reste ouvert, une phrase par motif : ce qui empêche de conclure, puis les autres lignes non vérifiées, ce qui appelle une
    attention (les étais en place) et les avis du cas."""
    bloque = C.res.get("a_verifier") or []
    autres = [v for v in C.res.get("non_verifies") or [] if not v.get("a_verifier")]
    return ([("À vérifier : " + ecrit(t), False) for t in OP.a_verifier({"a_verifier": bloque})]
            + [(_capitale(ecrit(t)), False) for t in OP.a_verifier({"a_verifier": autres}) + C.hypotheses(V.ATTENTION) + C.avis])


def conclusion(C: Calcul) -> Conclusion:
    """Le verdict et les réserves ouvertes ; il ne nomme que ce que le cas porte : sans charge, son poids propre et les charges présentes."""
    res, (mot, couleur) = C.res, libelle_statut(C.res)
    if res["statut"] == V.REFUS:
        return Conclusion(f"{mot} — {ecrit(res['message'])}", "ko", reserves(C))
    posees = bool(C.cas["charges"])
    quoi = "les charges posées" if posees else "son poids propre et les charges présentes"
    if res["statut"] == V.NOK:
        suite = "répartiteur, filière, déplacement de l'engin ou réduction de charge à étudier" if posees else "portée ou élément à revoir"
        return Conclusion(f"NON CONFORME — le plancher ne porte pas {quoi} en l'état : {suite}.", "ko", reserves(C))
    avec = ", avec les répartiteurs décrits" if C.cas["repartiteurs"] else ""
    if res.get("a_verifier"):
        return Conclusion(f"À VÉRIFIER — ce qui est calculé du plancher porte {quoi}{avec} ; les réserves sont à lever avant de conclure.", "att", reserves(C))
    return Conclusion(f"CONFORME — le plancher porte {quoi}{avec}.", "ok" if couleur == "ok" and not reserves(C) else "att", reserves(C))


# ------------------------------------------------------------------ le récapitulatif d'un document de plusieurs planchers
COLONNES_RECAP = (RC.Colonne("REPÈRE", 60), RC.Colonne("PLANCHER", 120, gras=False))


def ligne_recap(C: Calcul) -> RC.Element:
    mot, couleur = libelle_statut(C.res)
    return RC.Element([str(C.cas.get("nom") or "—"), OP.resume_plancher(C.cas)], C.eta_max() or None, mot, couleur, "", C.gouvernant())


# ------------------------------------------------------------------ la page
def page(C: Calcul, doc: Dict) -> Page:
    """La ``Page`` A3 d'un plancher."""
    donnees = [b for b in (charges(C), materiel(C)) if b]
    groupes, suite = chapitres(C)
    groupes += [g for g in (balayage(C),) if g]
    n_recap = CO.numeroter(donnees, groupes)
    mot, couleur = libelle_statut(C.res)
    eta, gouverne = C.eta_max(), C.gouvernant()
    vues = [VU.plan(C.ctx)] + ([VU.coupe(C.ctx_coupe)] if C.ctx_coupe else [])
    return Page(titre=f"{TITRE} — {C.cas['nom']}", bandeau=CAR.bandeau(doc, C.titre(), mot, couleur, eta, gouverne, C.nature(), (C.ligne_plancher(),)),
                conclusion=dessin_conclusion(conclusion(C)), vues=vues, dessinateur=VU.DESSINATEUR, hypotheses=hypotheses(C), chapitres=donnees,
                groupes=groupes, recap=CO.recap([recapitulatif(suite)], False),
                recap_fin=[(f"Taux maximal {eta} — dimensionnant : {gouverne}", C.res["taux_max"] <= 1.0)] if eta else [],
                pied=[REFERENCES, NOTATIONS], num_recap=n_recap, doc=doc)

# -*- coding: utf-8 -*-
"""La note de calcul A3 des garde-corps — la PAGE d'un cas (une responsabilité : ce que la note dit d'un garde-corps, composé
pour le gabarit partagé des notes acier, ``acier/note_a3``).

À gauche, la colonne grise : l'élévation, la vue en plan, la coupe A-A et les cordons, la platine et sa coupe, puis les hypothèses.
À droite : les limites, les charges, puis UN CHAPITRE PAR ÉLÉMENT — le moteur en garde le pire cas de charge, les autres par leur
taux —, sa dernière ligne étant le taux qui le dimensionne ; les montants un à un ; le récapitulatif et la conclusion (le verdict et
les réserves ouvertes). Les lignes de calcul sont celles de l'écran (``formules.py``) : la note n'y change que l'écriture des indices,
comme toutes les notes A3 (« σ_adm » → « σadm »).

(01/01/2027, le propriétaire : « passer la note en A3, le texte est trop petit » ; « retirer les explications de méthode » — la note
d'avant, deux pages A4 paysage en caractères de 5 à 6 pt et une colonne de méthode : la méthode s'en va, ce que le calcul ne couvre
pas reste, en une hypothèse.)"""
import math
import re
from dataclasses import replace
from typing import Dict, List, Optional, Tuple

from acier import ecriture as EC
from acier.barre.longueurs import metres
from acier.formats import F
from acier.note_a3 import cartouche as CAR
from acier.note_a3 import composer as CO
from acier.note_a3 import recapitulatif as RC
from acier.note_a3.conclusion import Conclusion, dessin as dessin_conclusion
from acier.note_a3.developpement import Developpement, Fin, Limite, Sub, SubEcart, SubFixe, Taux, saisie, valeur
from acier.note_a3.page import Bloc, Groupe, Ligne, Page, Tableau
from acier.profiles.designation import ecrite
from acier.soudures import affichage as AF

from . import bibliotheque as BI
from . import charges as CH
from . import etat as ET
from . import fixation as FX
from . import formules as FO
from . import membres as ME
from . import note_a3_vues as VU
from . import types as TY

TITRE = "Garde-corps"
STATUTS = {ET.OK: ("CONFORME", "ok"), ET.ATTENTION: ("CONFORME · ATTENTION", "att"), ET.NOK: ("NON CONFORME", "ko"),
           ET.REFUS: ("CALCUL IMPOSSIBLE", "mut")}
A_VERIFIER = ("À VÉRIFIER", "att")       # (second audit, 23/12/2026) le moteur nomme ce qui empêche de conclure (``a_verifier``)
MODES = {ME.ELS: "Vérification à l'ELS", ME.EUROCODE: "Eurocode (ELU)"}
REFERENCES = ("Références : EN 1991-1-1 §6.4, Tab. 6.12 et son ANB · NBN B 03-004 (garde-corps de bâtiments) · EN 1993-1-1 §6.2, §6.3.2 · "
              "EN 1993-1-8 §4.5.3, §6.2.4, §6.2.6.5, Tab. 3.4 et 6.6 · EN 1992-4 §7.2.2, §7.2.3")
USAGE = " · usage du bureau, en service : σadm = fy/1,5, τadm = σadm/√3, k = 100 kg/(mm·cm)"          # (d'une vérification à l'ELS)
# (les charges, qh à qr, sont nommées par leur tableau)
NOTATIONS = ("Notations : strib : longueur tributaire ; Z, Ft, Fv : traction de la rangée, traction et cisaillement d'un ancrage ; ex, ey : entraxes "
             "des ancrages ; x : diviseur de la limite de flèche.")
NON_COUVERTS = ("Non couverts : béton sous la platine et ruines du béton d'ancrage, chocs, fatigue, flambement et déversement du montant, vent sur un "
                "remplissage plein, hauteur et ouvertures réglementaires.")
# la hauteur des rangées de la colonne grise (pt, au plus) : l'élévation et le plan, puis les coupes et les détails
H_VUE, H_COUPES = 230.0, 180.0
GROUPES = {"montant": "Montants", "console": "Consoles", "lisse": "Main courante", "barreau": "Remplissage", "lisse_inter": "Remplissage",
           "soudure": "Fixation", "ancrage": "Fixation", "platine": "Fixation"}
BLOCS = {"montant": "montant", "console": "console", "lisse": "lisse", "barreau": "barre", "lisse_inter": "barre"}
LIMITES = ("σ_adm", "τ_adm", "σ_lim", "τ_lim")   # (le chapitre 1 les donne ; la soudure a la sienne, k·g/10)
AU_DESSUS = {"scellee": "du scellement", "soudee": "du plat existant"}        # (d'où la hauteur se mesure ; sinon, de la platine)
_MESSAGES_DITS = ("Refus", "Hauteur non saisie", "Sans montant", ET.A_VERIFIER)     # (la conclusion ; l'hypothèse de la hauteur)
_A_JUSTIFIER = ("Remplissage en panneau", "Ancrage de la main courante dans le mur")


_NOMS = {"lim_c": "σc,lim", "lim_⊥": "σ⊥,lim"}


def ecrit(texte: str) -> str:
    """Un texte du moteur, ses indices en ligne comme dans toutes les notes A3 (« N_Rd » → « NRd »)."""
    return _NOMS.get(texte) or str(texte).replace("_", "")


class Calcul:
    """Ce que la note imprime d'un garde-corps, calculé une fois : le résultat du moteur, ses formules, les scènes de l'écran."""

    def __init__(self, etat: Dict, cas: Dict):
        from . import schemas as SC
        self.etat, self.cas = etat, ET.normaliser_cas(cas)
        self.res = ET.verifier(self.cas)
        self.vues = {cle: d for cle, _t, d in SC.vues(self.res, SC.options_schemas(lvl=1))}
        self.fo = FO.toutes(self.res)
        geo = self.res["geometrie"]
        self.sans_montant = bool(geo.get("sans_montant"))
        self.mur = self.cas["geometrie"].get("systeme", "montants") == "mur"

    def titre(self) -> str:
        """« G1 — Barreaudage vertical · droit : 3,60 m en 4 travées de 0,90 m · 5 montants »."""
        return f"{self.cas['nom']} — {TY.TYPES[TY.type_de(self.cas)]['libelle']} · {self.res['geometrie']['phrase']}"

    def statut(self) -> Tuple[str, str]:
        """(le mot du verdict, sa couleur) : « À VÉRIFIER », jamais « CONFORME » tout court, quand le moteur nomme ce qui empêche de
        conclure (``a_verifier``) ; « NON CONFORME » et « CALCUL IMPOSSIBLE » passent devant."""
        s = self.res["statut"]
        return A_VERIFIER if s in (ET.OK, ET.ATTENTION) and self.res.get("a_verifier") else STATUTS[s]

    def gouvernant(self) -> str:
        """Ce qui dimensionne : « Montant principal M2 · RHS 50×30×3 · flèche · cas 1 · qh seule » ; rien quand le calcul est refusé."""
        g = self.res.get("gouvernant")
        if not g or self.res["statut"] == ET.REFUS:
            return ""
        e = next(x for x in self.res["elements"] if x["cle"] == g["cle"])
        crit = ME.critere_texte(g["critere"]) if g["cle"] in BLOCS else g["critere"]
        return ecrit(" · ".join([x for x in (nom_element(e), crit, cas_de(e["detail"])) if x]))

    def eta_max(self) -> str:
        """Le taux maximal ; rien quand le calcul est refusé : les pièces calculées gardent le leur, l'ouvrage n'en a pas."""
        t = self.res.get("taux_max")
        return "" if t is None or self.res["statut"] == ET.REFUS else CO.taux(t, t <= 1.0)


def nom_element(e: Dict) -> str:
    """Le nom d'un élément et sa section (« Main courante · RHS 50×30×3 »), sans sa portée ni son critère, que son chapitre écrit."""
    lib = [x for x in e["libelle"].split(" · ") if x]
    return lib[0] if e["cle"] == "platine" else " · ".join(lib[:2])


def cas_de(d: Dict) -> str:
    """Le cas de charge d'un résultat (« cas 1 · qh seule »), vide quand il n'en a pas."""
    c = d.get("cas_charge") if isinstance(d, dict) else None
    return ecrit(CH.CAS_LIBELLES.get(c, c or ""))


def _cas_court(d: Dict) -> str:
    """Le cas de charge dans une colonne étroite : « 1 + 2 », « 1 · Q » (le chapitre des charges nomme les numéros)."""
    return cas_de(d).replace("cas ", "").replace(" · qh et qv cumulées", "").replace(" seule", "")


def _trib(t: float) -> str:
    """Une longueur tributaire (mm) : telle qu'elle se déduit des entraxes saisis ; au millimètre quand la division ne tombe pas sur le
    millième (7 200 / 7 : « 1 029 », pas « 1 028,571 »)."""
    return EC.saisie(t if AF.est_saisie(t) else round(t))


# ------------------------------------------------------------------ les lignes de calcul
def ligne_calcul(s: Sub) -> Sub:
    """Une substitution de l'écran, écrite pour la note : ses indices en ligne, son résultat aux mêmes décimales ; sans décimales imposées
    (une flèche admissible saisie, 10,1234 mm), les quatre chiffres du terme qui la reprend."""
    vals = {k: (ecrit(v[0]), *v[1:]) for k, v in (s.vals or {}).items()}
    if s.nd == -1:
        return Taux(ecrit(s.nom), s.template, vals, s.res, "", -1, s.res <= 1.0)
    if s.nd is None:
        return Sub(ecrit(s.nom), s.template, vals, s.res, s.unit)
    return SubEcart(ecrit(s.nom), s.template, vals, s.res, s.unit, s.nd, decimales=EC.decimales_utiles(s.res, s.nd or 0))


def _membre(s: Sub, expression: str, unite: str) -> Sub:
    """Un membre du quotient d'un taux : ses symboles joints (« χLT·σadm »), leur produit ; un terme seul, à ses propres décimales (la flèche
    admissible saisie, 10,125 mm)."""
    cles = [k for k in s.vals if re.search(rf"\b{k}\b", expression)]
    v = math.prod(s.vals[k][1] for k in cles)
    if len(cles) == 1 and len(s.vals[cles[0]]) > 2:
        return saisie(s.vals[cles[0]][0], v, unite, s.vals[cles[0]][2])
    return valeur("·".join(s.vals[k][0] for k in cles), max(v, 0.0) if expression.startswith("max(") else v, unite)


def developper(cle: str, ou: str, subs: List[Sub]) -> Developpement:
    """Les lignes d'un élément et sa DERNIÈRE : le taux qui le dimensionne, le plus grand des siens — son sollicitant et son résistant vont
    au récapitulatif. Ni la ligne « η = max(…) » de l'écran, qui répéterait ce taux, ni les limites du chapitre 1 ; ni la comparaison du k du
    bureau à l'Eurocode, qui ne vérifie rien."""
    lignes = [ligne_calcul(s) for s in subs if (cle == "soudure" or s.nom not in LIMITES) and not s.nom.startswith("k équivalent")
              and not (s.nom == "η" and s.template.startswith("max("))]
    pire = max((s for s in lignes if s.nd == -1), key=lambda s: s.res)
    a, sep, b = (pire.template or "").partition("/")
    if sep and " + " not in pire.template:
        symbole = next(v[0] for k, v in pire.vals.items() if re.search(rf"\b{k}\b", a))
        unite = next((s.unit for s in lignes if s.nom == symbole), "")
        ed, rd = _membre(pire, a, unite), _membre(pire, b, unite)
    else:                                        # une interaction : sa somme, comparée à 1
        ed, rd = valeur("Σ", pire.res, "", 3), valeur("", 1, "", 0)
    return Developpement(cle, ou, [s for s in lignes if s is not pire], Fin("", ed, rd, pire))


# ------------------------------------------------------------------ les hypothèses
def hypotheses(C: Calcul) -> List[str]:
    """Ce qui est saisi, en quelques lignes : la hauteur, les sections, l'acier, la fixation ; les remarques du moteur ; ce que la note ne
    couvre pas."""
    res, geo, rp, mm = C.res, C.res["geometrie"], C.res.get("remplissage") or {}, EC.saisie
    H = f"Hauteur : H = {mm(geo['H'])} mm" + (" (champ vide : valeur par défaut)" if geo.get("H_defaut") else "")
    montant = res.get("section_montant")                    # (aucune : un calcul refusé avant les sections)
    pieces = [f"montants {ecrite(montant['nom'])}"] if montant and not C.sans_montant and not C.mur else []
    if C.sans_montant:
        out = [f"{H} au-dessus de la dalle ; aucun montant, la main courante porte de mur à mur."]
    elif C.mur:
        out, c = [f"{H} au-dessus du sol."], res.get("console") or {}
        pieces = [f"consoles {ecrite(c['section']['nom'])} à e = {mm(c['e'])} mm du mur"] if c.get("section") else []
    elif geo.get("laterale"):
        out = [f"{H} au-dessus de la dalle ; les montants descendent de dh = {mm(geo['d_h'])} mm jusqu'au haut de la platine."]
    else:
        out = [f"{H} au-dessus {AU_DESSUS.get(C.cas['fixation'].get('type'), 'de la platine')}."]
    if (res.get("lisse") or {}).get("section"):
        pieces.append(f"main courante {ecrite(res['lisse']['section']['nom'])}")
    if rp.get("type") == "barreaux" and rp.get("section"):
        pieces.append(f"barreaux {ecrite(rp['section']['nom'])} tous les {mm(rp['entraxe'])} mm, à hbas = {mm(rp['h_bas'])} mm")
    elif rp.get("type") == "lisses" and rp.get("section"):
        pieces.append(f"{rp.get('n', 1)} lisses intermédiaires {ecrite(rp['section']['nom'])} tous les {mm(rp['entraxe'])} mm")
    elif rp.get("type") == "panneau":
        pieces.append("panneau (verre, tôle)")
    elif rp.get("type") in ("barreaux", "lisses"):
        pieces.append(f"remplissage : {(rp.get('libelle') or ET.REMPLISSAGES[rp['type']]).lower()}")      # (GC-E21) calcul refusé : celui du type
    if rp.get("section_basse"):
        pieces.append(f"lisse basse {ecrite(rp['section_basse']['nom'])}, non calculée")
    out += ["Sections : " + " ; ".join(pieces) + "."] if pieces else []
    ac = res["acier"]
    if ac.get("fy") is not None:
        out.append(f"Acier {ac['nuance']} : fy = {mm(ac['fy'])} N/mm²{ET.origine_retenue(ac)}, fu = {mm(ac['fu'])} N/mm², "
                   f"E = {mm(float(res['methode'].get('E') or ME.E_ACIER))} N/mm².")
    out.append(fixation(C))
    hyp = FX.hypothese_soudure(res.get("fixation"))
    if hyp:
        out.append(f"Soudure : {ecrit(hyp)}.")
    reste = (res.get("fixation") or {}).get("reste")
    out += [ecrit(m).rstrip(".") + "." for m in res["messages"] if m != reste and not m.startswith(_MESSAGES_DITS + _A_JUSTIFIER)]
    if res.get("masse"):
        out.append(f"Masse indicative de l'acier : {kilos(res['masse'])} kg{plus_legere(C)}.")
    return out + [NON_COUVERTS]


def fixation(C: Calcul) -> str:
    """La fixation, telle que saisie : la platine, la soudure, les ancrages et leurs entraxes."""
    fx = C.cas["fixation"]
    typ = fx.get("type", "platine")
    if C.sans_montant:
        return "Fixation : la main courante est ancrée dans les murs."
    if typ == "scellee":
        return ET.piece_fixee("Montant scellé, sa fixation n'est pas vérifiée.", "mur" if C.mur else "montants")
    soudure = f"soudure {FX.texte_soudure(fx['soudure'])}"
    if typ == "soudee":
        return ecrit(ET.piece_fixee(f"Montant soudé sur un plat existant : {soudure}.", "mur" if C.mur else "montants"))
    anc = fx["ancrage"]
    platine = FX.texte_platine(dict(fx, type="platine") if C.mur else fx)
    return ecrit(f"Fixation : {platine} ; {soudure} ; {FX.texte_ancrage(anc)}, ex = {EC.saisie(anc['ex'])} mm, ey = {EC.saisie(anc['ey'])} mm.")


# ------------------------------------------------------------------ les chapitres sans verdict
def _sans_verdict(cle: str, titre: str, lignes: List, ou: str = "", ref: str = "") -> Bloc:
    return Bloc(cle=cle, titre=titre, ref=ref, eta=None, ok=None, ou=ou, lignes=lignes)


def _pleine(texte: str) -> Ligne:
    return Ligne(texte, pleine=True)


def limites(C: Calcul) -> Optional[Bloc]:
    """« 1 Limites » : σadm et τadm (à l'ELS) ou σlim et τlim (Eurocode) de chaque pièce, à l'acier de SON épaisseur — une seule fois : un
    chapitre ne les récrit pas."""
    res, els, lims = C.res, C.res["methode"]["mode"] == ME.ELS, []
    barreaux = (res.get("remplissage") or {}).get("type") == "barreaux"
    pieces = [(nom, (res.get(cle) or {}).get("verif")) for nom, cle in (("Montants", "montant"), ("Consoles", "console"), ("Main courante", "lisse"),
                                                                       ("Barreaux" if barreaux else "Lisses", "remplissage"))]
    for nom, v in pieces + [("Platine", (res.get("fixation") or {}).get("flexion"))]:
        if not (v and v.get("fy") and v.get("lim_sigma")):
            continue
        lim = ME.limites(res["methode"], v["fy"])
        c = lim["coef"]
        vals = {"fy": ("fy", v["fy"], EC.decimales(v["fy"])), "c": (EC.saisie(c) if els else "γM0", c, EC.decimales(c) if els else max(2, EC.decimales(c)))}
        sigma = SubFixe("σadm" if els else "σlim", "fy/c", vals, lim["sigma"], "N/mm²", 1)
        tau = SubFixe("τadm" if els else "τlim", "s/sqrt(3)", {"s": (sigma.nom, lim["sigma"], 1)}, lim["tau"], "N/mm²", 1)
        lims += [Limite(nom, "flexion, σeq", sigma), Limite(nom, "cisaillement", tau)]
    if not lims:
        return None
    b = CO.chapitre_limites(lims)
    b.ref = f"{res['acier']['nuance']}, à l'épaisseur de chaque pièce"
    return b


def charges(C: Calcul) -> Bloc:
    """Les charges, une à une : leur valeur, leur origine ; puis ce que chaque élément reçoit."""
    res = C.res
    remplissage = (res.get("remplissage") or {}).get("type") in ("barreaux", "lisses", "panneau")
    rows = [[str(c["n"]), f"{ecrit(c['symbole'])} — {c['nom']}", f"{EC.saisie(c['valeur'], 2)} {c['unite']}", ecrit(c["norme"])]
            for c in res["charges_tableau"] if remplissage or c["n"] not in (3, 4)]
    cumul = bool(res["charges"].get("cumul"))
    ou = ("qh et qv agissent ensemble (cas 1 + 2)" if cumul else "Chaque charge agit seule : un cas par charge") + " ; le pire gouverne"
    if remplissage:
        ou += ". Qr (cas 3) charge le remplissage seul ; qr (cas 4), le remplissage, puis la main courante"
        ou += "" if C.sans_montant else ", les montants et leur fixation"
    if res["methode"]["mode"] != ME.ELS:
        ou += f" ; charges × γQ = {EC.saisie(res['methode'].get('gamma_Q', 1.5))}, flèche sous charges de service"
    lignes = [Tableau(["N°", "Charge", "Valeur", "Origine"], rows, droite=(0, 2), largeurs=[0.06, 0.46, 0.14, 0.34])]
    return _sans_verdict("charges", "Charges", lignes, ou + ".", res["limites"]["nature"].split(" (")[0] if res.get("limites") else "")


def montants(C: Calcul) -> Optional[Bloc]:
    """Les montants (ou les consoles) un à un : abscisse, longueur tributaire, charges, cas, taux ; ceux qui se suivent et portent la même chose
    tiennent sur une ligne (« M2 à M4 »)."""
    liste = C.res.get("montants") or C.res.get("consoles") or []
    if len(liste) < 2:
        return None
    rangs: List[Tuple[List[Dict], List[str]]] = []
    for v in liste:
        p2 = " + " + AF.effort(v["P2"] / 1e3, 2) if v["P2"] > 0 else ""
        donnees = [_trib(v["trib1"] + v["trib2"]), AF.effort(v["P1"] / 1e3, 2) + p2, AF.effort(v["N"] / 1e3, 2), _cas_court(v),
                   CO.taux(v["taux_max"], v["taux_max"] <= 1.0), "OK" if v["taux_max"] <= 1.0 else "NON OK"]
        if rangs and rangs[-1][1] == donnees and not v["coin"] and not rangs[-1][0][0]["coin"]:
            rangs[-1][0].append(v)
        else:
            rangs.append(([v], donnees))
    rows = [[" à ".join(x["nom"] for x in (vs[0], vs[-1])[:len(vs)]) + (" · angle" if vs[0]["coin"] else ""),
             " à ".join(metres(x["x"] / 1000) for x in (vs[0], vs[-1])[:len(vs)])] + donnees for vs, donnees in rangs]
    nom = "Console" if C.mur else "Montant"
    t = Tableau([nom, "x (m)", "strib (mm)", "P (kN)", "N (kN)", "Cas", "taux", ""], rows, droite=(1, 2, 3, 4, 6),
                largeurs=[0.14, 0.15, 0.12, 0.13, 0.09, 0.19, 0.09, 0.09], etat=[vs[0]["taux_max"] <= 1.0 for vs, _d in rangs])
    return _sans_verdict("un_a_un", "Consoles une à une" if C.mur else "Montants un à un", [t])


def kilos(x: float, nd: int = 0) -> str:
    """Une masse écrite comme à l'écran : au kilogramme (« 24 », et non « 23,597 »), au centième par mètre de profilé."""
    return EC.milliers(F(x, nd))


def plus_legere(C: Calcul) -> str:
    """La section la plus légère de la bibliothèque qui tient à la place de l'élément principal, quand ce n'est pas la retenue."""
    sec = C.res.get("section_montant") or {}
    role = "lisse" if C.mur or C.sans_montant else "montant"
    groupe = BI.groupe_de(sec) if sec else "creux"
    best = ET.plus_leger([c for c in ET.candidats(C.cas, role, [groupe], 15.0) if c["soudable"]])
    if not best or best["section"]["nom"] == sec.get("nom"):
        return ""
    return (f" ; la section la plus légère qui tient, comme {ET.ROLES[role]} : {ecrite(best['section']['nom'])} ({kilos(best['section']['masse'], 2)} kg/m, "
            f"{CO.taux(best['taux'], True)})")


# ------------------------------------------------------------------ les éléments
def _ou_section(C: Calcul, e: Dict, bloc: Dict) -> str:
    """La ligne « où » d'une section : le cas qui gouverne, les autres par leur taux, puis ses données."""
    res, cle = C.res, e["cle"]
    autres = ", ".join(f"{ecrit(lib)} {CO.taux(t, t <= 1.0)}" for lib, t in bloc.get("cas_taux", []))
    tete = ecrit(bloc.get("cas") or "") + (f" (autres cas : {autres})" if autres else "")
    if cle in ("montant", "console"):
        v = e["detail"]
        long_ = f"e = {EC.saisie(res['console']['e'])} mm" if cle == "console" else (
            f"H + dh = {EC.saisie(res['geometrie']['H'])} + {EC.saisie(res['geometrie']['d_h'])} = {EC.saisie(v['H'])} mm" if FO.hauteur_console(res, v)[0] != "H"
            else f"H = {EC.saisie(v['H'])} mm")
        donnees = f"{long_}, {tributaires(v)}, console encastrée {'dans le mur' if cle == 'console' else 'en pied'}"
        if v["coin"]:
            tourne = cle == "console" or res["geometrie"].get("laterale") or abs(res["montant"]["section"]["Wel_y"] - res["montant"]["section"]["Wel_z"]) > 1e-9
            donnees += " ; à l'angle, " + (f"vérifié{'e' if cle == 'console' else ''} dans les deux orientations" if tourne else "deux directions")
    elif cle == "lisse":
        li, v = res["lisse"], e["detail"]
        cont = li["appuis"] == "continue" and li["n_travees"] >= 2
        donnees = f"L = {EC.saisie(v['L'])} mm" + (" de mur à mur" if C.sans_montant else " (le tronçon qui gouverne)" if cont else " (l'entraxe le plus grand)")
        donnees += f", {ME.APPUIS['continue' if cont else 'deux']}"
        if cont and v.get("kM"):
            donnees += f" : {li['n_travees']} travées, les plus défavorables chargées, kM = {EC.saisie(v['kM'], 0, 6)}, kV = {EC.saisie(v['kV'], 0, 6)}"
            donnees += f", kf = {EC.saisie(v['kf'], 0, 6)}" if v.get("kf") is not None else " ; flèche comme sur deux appuis (montants souples)"
    else:
        rp = res["remplissage"]
        donnees = f"L = {EC.saisie(e['detail']['L'])} mm, {'eb' if cle == 'barreau' else 'el'} = {EC.saisie(rp['entraxe'])} mm, sur deux appuis ; Qr à mi-portée, ou qr × entraxe"
    return f"{tete} ; {donnees}." if tete else donnees[:1].upper() + donnees[1:] + "."


def tributaires(v: Dict) -> str:
    """La longueur tributaire d'un montant ou d'une console, avec la réaction kR·L qu'une main courante continue lui donne ; à l'angle, une
    par direction, dans l'orientation retenue."""
    if v["coin"]:
        s1, s2 = (v["trib2"], v["trib1"]) if v.get("orientation_inversee") else (v["trib1"], v["trib2"])
        return f"strib,1 = {_trib(s1)} mm, strib,2 = {_trib(s2)} mm"
    t = f"strib = {_trib(v.get('trib1_geo', v['trib1']) + v['trib2'])} mm"
    if v.get("kR"):
        t += f" (main courante continue : réaction kR·{ecrit(v['kR_sym']) if v['kR_sym'] == 'L' else 'strib'} = {EC.saisie(v['kR'])} × {EC.saisie(v['L_cont'])} mm)"
    return t


def _ou_fixation(C: Calcul, r: Dict) -> str:
    """Où et sous quel cas une pièce de la fixation gouverne, ses efforts."""
    ou = "à la platine de la console" if C.mur else "au centre de la platine" if (C.res["fixation"].get("type") == FX.LATERALE) else "en pied du montant"
    return f"{cas_de(r)} ; {ou}{' ' + r['element'] if r.get('element') else ''} : {ecrit(r.get('efforts_txt', ''))}."


def chapitre(C: Calcul, e: Dict) -> Bloc:
    """Le chapitre d'un élément vérifié."""
    cle, r, els = e["cle"], e["detail"], C.res["methode"]["mode"] == ME.ELS
    if cle in BLOCS:
        b = C.fo[BLOCS[cle]]
        subs, ou = [s for _lib, g in b["groupes"] for s in g], _ou_section(C, e, b)
        ref = "EN 1993-1-1 §6.2" + (", §6.3.2" if "deversement" in r["taux"] else "") if not els or "deversement" in r["taux"] else ""
    elif cle == "soudure":
        fo = C.fo["soudure"]
        subs = fo["groupe"] + fo["point"] + fo["critere"]
        ou = _ou_fixation(C, r) + (f" Point critique : {ecrit(r['position'])}." if r.get("position") else "")
        ref = "k = 100 kg/(mm·cm), en service" if els else "EN 1993-1-8 §4.5.3"
    else:
        groupes_ = C.fo["platine"]["groupes"]
        ancrages = [g for lib, g in groupes_ if not lib.startswith(FO.PLATINE_FLEXION)]
        subs = [s for g in (ancrages if cle == "ancrage" else [g for lib, g in groupes_ if lib.startswith(FO.PLATINE_FLEXION)]) for s in g]
        ou = _ou_fixation(C, r)
        ref = ("EN 1993-1-8 Tab. 3.4" if "As" in r else "EN 1992-4 §7.2") if cle == "ancrage" else "EN 1993-1-8 §6.2"
    if not any(s.nd == -1 for s in subs):                  # (la platine sans flexion : des boulons au nu du montant)
        return _sans_verdict(cle, nom_element(e), CO.lignes(Developpement(cle, "", [ligne_calcul(s) for s in subs], None), False), CO.majuscule(ou), ref)
    return CO.bloc(developper(cle, ou, subs), cle, nom_element(e), ref, e["taux"], e["taux"] <= 1.0, False, gouverne=bool(C.gouvernant()) and cle == C.res["gouvernant"]["cle"])


def groupes(C: Calcul) -> List[Groupe]:
    """Un groupe par partie de l'ouvrage, un chapitre par élément vérifié ; les montants un à un après le pire."""
    out: List[Groupe] = []
    for e in C.res["elements"]:
        titre = GROUPES[e["cle"]]
        if not out or out[-1].titre != titre:
            out.append(Groupe(titre, []))
        out[-1].blocs.append(chapitre(C, e))
        if e["cle"] in ("montant", "console"):
            out[-1].blocs += [b for b in (montants(C),) if b]
    return out


# ------------------------------------------------------------------ la conclusion
def reserves(C: Calcul) -> List[Tuple[str, bool]]:
    """Ce qui reste à vérifier ou à justifier : chaque point que le moteur nomme ; (texte, bloquante)."""
    res = C.res
    out = [(ecrit(m), True) for m in res["messages"] if m.startswith("Refus")][1 if res["statut"] == ET.REFUS else 0:]
    out += [("À vérifier : " + ecrit(x), False) for x in res.get("a_verifier") or []]
    reste = (res.get("fixation") or {}).get("reste")
    out += [(ecrit(m), False) for m in res["messages"] if m == reste or m.startswith(_A_JUSTIFIER)]
    out += [(ET.LISSE_BASSE_MURS, False)] if any(ET.LISSE_BASSE_MURS in m for m in res["messages"]) else []
    return [(t[:1].upper() + t[1:] + ("" if t.endswith(".") else "."), b) for t, b in out]


def conclusion(C: Calcul) -> Conclusion:
    """Le verdict — ce qui est vérifié, sous quelle méthode — et les réserves ouvertes."""
    res = C.res
    mot, couleur = C.statut()
    if res["statut"] == ET.REFUS or not res.get("gouvernant"):
        return Conclusion(f"{mot} — {ecrit((res['messages'] or ['—'])[0])}", "ko", reserves(C))
    if res["statut"] == ET.NOK:
        return Conclusion("GARDE-CORPS NON CONFORME — section, entraxe, hauteur ou ancrage à revoir.", "ko", reserves(C))
    noms = {"montant": "montants", "console": "consoles", "lisse": "main courante", "barreau": "barreaux", "lisse_inter": "lisses", "soudure": "soudure",
            "ancrage": "ancrages", "platine": "platine"}
    vus = [noms[e["cle"]] for e in res["elements"]]
    quoi = ", ".join(vus[:-1]) + " et " + vus[-1] if len(vus) > 1 else vus[0]
    etat = "à l'ELS" if res["methode"]["mode"] == ME.ELS else "à l'ELU selon l'Eurocode"
    return Conclusion(f"GARDE-CORPS {'CONFORME' if mot != A_VERIFIER[0] else 'À VÉRIFIER'} — {quoi} sous 100 %, {etat}.",
                      "ok" if couleur == "ok" and not reserves(C) else "att", reserves(C))


# ------------------------------------------------------------------ le récapitulatif d'un document de plusieurs garde-corps
COLONNES_RECAP = (RC.Colonne("REPÈRE", 30), RC.Colonne("GARDE-CORPS", 120, gras=False))


def ligne_recap(C: Calcul) -> RC.Element:
    nom = str(C.cas.get("nom") or "—")
    mot, couleur = C.statut()
    return RC.Element([nom, C.titre().split(" — ", 1)[1]], C.eta_max() or None, mot, couleur, "", C.gouvernant())


# ------------------------------------------------------------------ la page
def vues(C: Calcul) -> List:
    """La colonne grise : l'élévation, la vue en plan (à plusieurs tronçons : droit, elle répète l'élévation), la coupe A-A et les cordons (la
    section, sans eux : une fixation scellée, une soudure refusée avant son calcul, une platine latérale, dont la vue de face les montre), la
    platine et sa coupe."""
    troncons = [e for e in C.res["geometrie"]["entraxes"] if e]
    soudure = ((C.res.get("fixation") or {}).get("soudure") or {}).get("res") or {}
    seconde = "cordons" if "efforts" in soudure and "pieces" in soudure and soudure["config"] != "C8" else "section"
    plan = VU.du_cas(C.res, C.vues, "Vue en plan", [("plan", 1.0)], H_VUE) if len(troncons) > 1 else []
    return (VU.du_cas(C.res, C.vues, "Élévation" + (" développée" if len(troncons) > 1 else ""), [("elevation", 1.0)], H_VUE) + plan
            + VU.du_cas(C.res, C.vues, f"Coupe A-A et {seconde}", [("coupe", 0.58), (seconde, 0.42)], H_COUPES)
            + VU.du_cas(C.res, C.vues, "Fixation", [("platine", 0.46), ("pied", 0.54)], H_COUPES))


def page(C: Calcul, doc: Dict) -> Page:
    """La ``Page`` A3 d'un garde-corps."""
    chapitres = [b for b in (limites(C), charges(C)) if b]
    gr = groupes(C)
    n_recap = CO.numeroter(chapitres, gr)
    verifies = [replace(g, blocs=[b for b in g.blocs if b.ok is not None]) for g in gr]
    mot, couleur = C.statut()
    eta, gouverne, mode = C.eta_max(), C.gouvernant(), C.res["methode"]["mode"]
    fin = [(f"Taux maximal {eta} — dimensionnant : {gouverne}", C.res["taux_max"] <= 1.0)] if eta else []
    return Page(titre=f"{TITRE} — {C.cas['nom']}", bandeau=CAR.bandeau(doc, C.titre(), mot, couleur, eta, gouverne, MODES[mode]),
                conclusion=dessin_conclusion(conclusion(C)), vues=vues(C), dessinateur=VU.DESSINATEUR, hypotheses=hypotheses(C), chapitres=chapitres,
                groupes=gr, recap=CO.recap(verifies, False), recap_fin=fin,
                pied=[REFERENCES + (USAGE if mode == ME.ELS else "") + ".", NOTATIONS], num_recap=n_recap, doc=doc)

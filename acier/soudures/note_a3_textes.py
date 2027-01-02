# -*- coding: utf-8 -*-
"""La note de calcul A3 des soudures — la PAGE d'un cas (une responsabilité : ce que la note dit d'un cas, composé pour
le gabarit partagé des notes acier, ``acier/note_a3``).

Décisions du propriétaire du 12/12/2026, les mêmes que pour toutes les notes du module acier, et du 02/01/2027 (« améliore un peu les
3 moins bonnes notes » : la première page qui suffit, ``acier/note_a3/synthese.py``) : le bandeau (un titre court ; le statut et le
taux du moteur) ; à gauche, la colonne grise de la pièce, du croquis et de la coupe (``note_a3_vues``), les DONNÉES en tableau — les
mots de la phrase de l'écran, la provenance des efforts, la norme —, puis les hypothèses courtes ; « 1 Limites » en tête de la
deuxième colonne ; les cordons, le groupe, le transport en G, le flux et les contraintes au point qui gouverne (des chapitres sans
verdict) ; le tableau des vérifications, fermé par les dispositions ; celle qui décide en grand, avec le plan de gorge ; la conclusion :
le verdict et toutes les réserves ouvertes. Les lignes de calcul sont celles du moteur (``developpement.py``) ; les mots sont ceux de
l'écran (``note_calcul.py`` : la phrase, le statut, la provenance des efforts, les réserves).

Les autres LECTURES de la même soudure (EC3 simplifiée, règle du bureau, ``fvw,d/γF``) restent à l'écran : leurs 155,8 % et 110,3 %
« en information » faisaient douter d'une note conforme à 60,7 % (02/01/2027)."""
from dataclasses import replace
from types import SimpleNamespace
from typing import Dict, List

from acier.note_a3 import cartouche as CAR
from acier.note_a3 import composer as CO
from acier.note_a3 import recapitulatif as RC
from acier.note_a3 import sans_taux as ST
from acier.note_a3.conclusion import Conclusion, dessin as dessin_conclusion
from acier.note_a3.developpement import Texte, fmt
from acier.note_a3.page import Bloc, Groupe, Page, Tableau

from . import controles as CT
from . import developpement as DV
from . import etat as ET
from . import methode as ME
from . import migration as MG
from . import note_calcul as NC
from . import note_a3_vues as VU
from .affichage import taux_texte

TITRE = "Soudures"
REFERENCES = "Références : " + " · ".join(ME.REFERENCES)
NOTATIONS = ("Notations : x, y : coordonnées dans le plan du joint, z sa normale ; G : centre des gorges ; xm, ym : milieu "
             "d'un cordon ; X, Y : coordonnées depuis G (X1, Y1, X2, Y2 : ses deux bouts) ; q : force par mm de cordon ; n, t, e : la normale au plan de gorge, la perpendiculaire au cordon dans "
             "ce plan, la direction du cordon (EN 1993-1-8 fig. 4.5) ; Ed, Rd : sollicitation et résistance.")
COULEURS = {"ok": "ok", "att": "att", "ko": "ko", "mut": "mut"}
TITRES_CHAPITRES = {"cordons": ("Cordons", "EN 1993-1-8 §4.5.1"), DV.CLE_GROUPE: ("Groupe de cordons", ""),
                    DV.CLE_TRANSPORT: ("Transport en G", ""), DV.CLE_FLUX: ("Force par mm au point qui gouverne", ""),
                    DV.CLE_GORGE: ("Contraintes dans le plan de gorge", "EN 1993-1-8 fig. 4.5")}
GROUPES = {"directionnelle": "Gorge — EC3 directionnelle", "simplifiee": "Gorge — EC3 simplifiée",
           "els": "Gorge — règle du bureau, efforts de service", "pleine": "Pièce à pleine pénétration",
           "pleine_els": "Pièce à pleine pénétration, efforts de service"}
# les données (``donnees``) : le mot de la phrase de l'écran → son libellé
LIBELLES = {"pose": "Pose", "forme": "Cordons", "dims": "Dimensions", "passes": "Passes", "gorge": "Gorge", "charge": "Charge"}


# ------------------------------------------------------------------ le bandeau
def methode_texte(cas: Dict) -> str:
    """La méthode du cas, le mot de l'écran (« EC3 directionnelle », « Bureau k 100 (service) »)."""
    SP, _ = NC.site()
    from . import criteres as K
    return SP.METHODES[SP.methode_cle(cas)][0].format(k=SP.nb((cas.get("methode") or {}).get("k", K.K_BUREAU)))


def referentiel(res: Dict) -> str:
    """L'édition et l'annexe (les coefficients sont aux limites), puis d'où viennent les efforts (``note_calcul.actions``)."""
    rf = res.get("referentiel") or {}
    morceaux = []
    if rf.get("texte_edition"):
        morceaux.append(rf["texte_edition"] + (f", {rf['annexe']}" if rf.get("annexe") else ""))
    return " · ".join(morceaux)


def _mots(cas: Dict, res: Dict) -> Dict[str, str]:
    """Les mots de la phrase de l'écran (``soudures_phrase.mots``), dans son ordre : {mot: son texte}."""
    SP, _ = NC.site()
    return {w["mot"]: w["texte"] + (f" {w['sous']}" if w.get("sous") else "") for w in SP.mots(cas, res, "")[0][1:]}


def titre_note(cas: Dict, res: Dict) -> str:
    """« Soudure — S1 · Console fléchie » (02/01/2027 : « les données sont dans le titre » ; la phrase entière reste au sommaire)."""
    SP, _ = NC.site()
    nom, quoi = str(cas.get("nom") or ""), "" if SP.sorte(cas) == "neuf" else _mots(cas, res)["piece"].removesuffix(f" {cas.get('config')}")
    return "Soudure" + "".join(f" {sep} {t}" for sep, t in zip("—·", [t for t in (nom, "" if quoi in nom else quoi) if t]))


def donnees(cas: Dict, res: Dict) -> List[tuple]:
    """Les données du cas, en tableau sous le dessin : les mots de la phrase de l'écran, d'où viennent les efforts, la méthode et sa
    norme, l'acier."""
    m = _mots(cas, res)
    if "position" in m and "charge" in m:
        m["charge"] += " " + m["position"]
    return [(LIBELLES[k], v) for k, v in m.items() if k in LIBELLES] + [(lib, v) for lib, v in (
        ("Efforts", NC.actions(cas, res) if "charge" in m else ""), ("Méthode", m.get("methode", "")), ("Norme", referentiel(res)),
        ("Acier", m.get("acier", ""))) if v]


def dimensionnant(R: DV.Resultat) -> str:
    """La vérification qui gouverne et son point, écrits comme les autres notes acier (NA4 7/7 : la capitale, puis « · »
    devant le lieu — « Contrainte de comparaison · haut, gauche, bout libre », comme « Section 3 · aile verticale, pied
    du congé » des cornières)."""
    if not R.checks:
        return ""
    c = max(R.checks, key=lambda v: v.eta)
    lieu = (R.critique or {}).get("nom") or f"{R.g['cordon']}, {R.g['position']}"
    return f"{c.titre} · {lieu}"


def bandeau(R: DV.Resultat, doc: Dict, sans: bool):
    """Le bandeau de la page 1 (le contrat de ``page.Page.bandeau`` : ``(d) → y``)."""
    cas, res = R.cas, R.res
    mot, _taux, coul = NC.statut(cas, res)
    droite = methode_texte(cas) + (" · ELS" if R.cle in ("els", "pleine_els") else " · ELU") if res.get("methode") is not None else ""
    return CAR.bandeau(doc, titre_note(cas, res), mot, coul, taux_texte(max(v.eta for v in R.checks)) if R.checks and not sans else "",
                       dimensionnant(R), droite)


# ------------------------------------------------------------------ le récapitulatif d'un document de plusieurs cas
# (décision du 13/12/2026 : le kit, ``recapitulatif`` ; un seul cas : son bandeau suffit) — le cas, sa phrase ; sa
# dimensionnante dessous
COLONNES_RECAP = (RC.Colonne("CAS", 30), RC.Colonne("ASSEMBLAGE SOUDÉ", 90, gras=False))


def ligne_recap(cas: Dict, res: Dict, sans: bool) -> RC.Element:
    """Un cas au récapitulatif du document (``recapitulatif.Element``) : les mots de son bandeau — le statut de l'écran,
    « η max » par la règle de l'écran des soudures (``affichage.taux_texte``), la dimensionnante."""
    R = DV.resultat(cas, res, NC.charge_posee(cas))
    mot, _taux, coul = NC.statut(cas, res)
    nom = str(cas.get("nom") or "")
    SP, _ = NC.site()
    taux = None if sans or not R.checks else taux_texte(max(R.checks, key=lambda v: v.eta).eta)
    return RC.Element([nom or "—", SP.texte(cas, res, nom)], taux, mot, coul, "", dimensionnant(R) if R.checks else "")


# ------------------------------------------------------------------ les hypothèses
def hypotheses(R: DV.Resultat) -> List[str]:
    """Les hypothèses INDISPENSABLES (réponse du propriétaire du 13/12/2026 : « juste les hypothèses indispensables ») :
    ce que la note couvre (la portée, le hors domaine), la pièce dont l'acier fait la limite et ce qui n'en est pas
    saisi, une note d'avant recalculée ; le reste s'en va, l'écran le garde : la répartition élastique (les références et les
    chapitres du groupe ; « pièces rigides » : le hors domaine), la lecture indicative de service."""
    res, cas = R.res, R.cas
    out = []
    if res.get("portee"):
        out.append(res["portee"])
    ac = res.get("acier")
    if ac:
        hyp = ET.texte_hypothese(ac)
        out.append(f"Acier de référence {ac['nuance_ref']}, la pièce la plus faible ({ET.texte_fu(ac)})" + (f" ; {hyp}" if hyp else "") + ".")
    rf = res.get("referentiel") or {}
    # (NA4 7/7) les points « à confirmer » du référentiel sont du MODULE, pas du cas : le plafond de σ⊥ ne borne que la
    # traction — la ligne « où » de son chapitre le dit (« la traction seule »), sans ce chapitre il ne s'applique pas ;
    # l'édition 2024 — les données nomment l'édition du calcul, et choisie, la réserve du moteur va à la conclusion
    # (``referentiel.controles``)
    if rf.get("hors_domaine"):
        out.append("Hors domaine : " + " ; ".join(rf["hors_domaine"]) + ".")
    o = res.get("origine") or cas.get("origine")
    if o and o.get("version") == 1:
        # (lot DH, étape 3, P7) seules les conventions de CALCUL de la version 1 (``migration.NATURE``) : le statut lu sur le
        # taux (« dès 85 % »), son écriture et le nom d'une clé du fichier ne changent aucun chiffre — la carte les garde
        conv = MG.de_calcul(o.get("conventions"))
        out.append("Note d'avant (version 1), recalculée selon la version 2"
                   + ("" if not conv else " ; conventions d'origine : " + " ; ".join(conv)) + ".")
    return out


# ------------------------------------------------------------------ les chapitres
def _sans_verdict(cle: str, ou: str, lignes: List, sans: bool) -> Bloc:
    """Un chapitre de calcul sans verdict à droite de son titre."""
    titre, ref = TITRES_CHAPITRES[cle]
    return Bloc(cle=cle, titre=titre, ref=ref, eta=None, ok=None, ou=ST.masquer(CO.majuscule(ou), sans) if ou else "",
                lignes=CO.lignes(SimpleNamespace(lignes=lignes), sans))


def longueur_utile(l, leff, a) -> str:
    """« 150 − 2 × 5 = 140 » : la longueur utile d'un cordon écrite avec son calcul — une gorge de moins par bout libre (§4.5.1) ; sa
    valeur seule quand rien n'est retiré (un pourtour, un retour d'angle) ou que son calcul est ailleurs (un arc compté en partie)."""
    if leff is None:
        return "—"
    n = (l - leff) / a if l and a else 0.0
    return fmt(leff) if round(n) < 1 or abs(n - round(n)) > 1e-6 else f"{fmt(l)} − {round(n)} × {fmt(a)} = {fmt(leff)}"


def tableau_cordons(R: DV.Resultat, sans: bool) -> Tableau:
    """Les cordons tels que l'utilisateur les nomme (``note_calcul.cordons``) : L déposée, Leff et son calcul, a, passe, et le taux de
    chaque cordon à son point le plus chargé (aucun sans les taux) ; la ligne Σ. Trop de tronçons pour une colonne
    (``Resultat.forme``) : ceux d'un cordon sur une ligne."""
    rows, tot = NC.cordons(R.cas, R.res)
    rows = NC.par_cordon(rows) if R.forme >= 2 else rows
    lignes = []
    for nom, l, leff, a, passe, taux, mot in rows:
        ligne = [nom, fmt(l) if l else "—", longueur_utile(l, leff, a), fmt(a) if a is not None else "—",
                 str(passe) if passe else "—"]
        if not sans:
            ligne.append(taux_texte(taux) if taux is not None else (mot or "—"))
        elif mot:
            ligne[0] += f" ({mot})"
        lignes.append(ligne)
    if tot and len(rows) > 1:
        lignes.append(["Σ", fmt(tot[1]), fmt(tot[2]), "", ""] + ([] if sans else [""]))
    entetes = ["Cordon", "L (mm)", "Leff (mm)", "a (mm)", "passe"] + ([] if sans else ["η"])
    larg = [0.28, 0.12, 0.27, 0.11, 0.09] + ([] if sans else [0.13])
    return Tableau(entetes, lignes, droite=tuple(range(1, len(entetes))), largeurs=larg)


def chapitres(R: DV.Resultat, sans: bool) -> List[Bloc]:
    """« 1 Limites », les cordons et leur groupe, puis — un cas calculé — le transport en G, la force par mm et les
    contraintes au point qui gouverne (des chapitres sans verdict). Une note sans charge garde ses cordons et leur groupe."""
    out = []
    lims = DV.limites(R)
    if lims:
        out.append(CO.chapitre_limites(lims))
    rows, _tot = NC.cordons(R.cas, R.res)
    if rows:
        t, ref = TITRES_CHAPITRES["cordons"]
        notes = CO.lignes(SimpleNamespace(lignes=[Texte(NC.ecrire(n)) for n in DV.notes_construction(R)]), sans)
        out.append(Bloc(cle="cordons", titre=t, ref=ref, eta=None, ok=None, lignes=[tableau_cordons(R, sans)] + notes))
    groupe = DV.lignes_groupe(R) if (R.checks or NC.charge_posee(R.cas) is False) and DV.calcule(R.res) else []
    if groupe:
        out.append(_sans_verdict(DV.CLE_GROUPE, DV.ou_groupe(R), groupe, sans))
    if not R.checks:
        return out
    SP, CA = NC.site()
    tr = DV.lignes_transport(R)
    if tr:
        out.append(_sans_verdict(DV.CLE_TRANSPORT, DV.ou_transport(R), tr, sans))
    out.append(_sans_verdict(DV.CLE_FLUX, CA.texte_point(R.cas, R.res), DV.lignes_flux(R), sans))
    out.append(_sans_verdict(DV.CLE_GORGE, DV.ou_gorge(R), DV.lignes_gorge(R), sans))
    return out


def groupes(R: DV.Resultat, sans: bool) -> List[Groupe]:
    """Les vérifications de la méthode du point qui gouverne (un groupe)."""
    if not R.checks:
        return []
    gov = max(R.checks, key=lambda v: v.eta).key
    blocs = []
    for c in R.checks:
        b = CO.bloc(DV.developpement(R, c), c.key, c.titre, c.ref, c.eta, c.ok, sans, gouverne=c.key == gov)
        if not sans:
            b.taux = taux_texte(c.eta)          # (la règle de l'écran des soudures, comme la dernière ligne : ``TauxLit``)
        if c.key == gov and VU.a_une_gorge(R):
            b.lignes.insert(0, VU.figure_gorge(R))
        blocs.append(b)
    return [Groupe(GROUPES[R.cle], blocs)]


# ------------------------------------------------------------------ le récapitulatif et la conclusion
def au_recap(c: Dict) -> bool:
    """Un contrôle du moteur que le récapitulatif porte, avec son verdict (OK, NON OK) : une disposition vérifiée. La
    résistance et la pièce ont leurs chapitres ; une donnée qui interrompt le verdict, le verdict la dit ; une réserve
    OUVERTE (à vérifier, à confirmer) va à la conclusion seule — une information, une place."""
    return (c["famille"] not in (CT.RESISTANCE, CT.PIECE) and not (c["famille"] == CT.DONNEES and c["etat"] == CT.DEPASSE)
            and c["etat"] in (CT.OK, CT.DEPASSE))


def recap_fin(R: DV.Resultat, sans: bool) -> List[tuple]:
    """Les dispositions vérifiées (les contrôles du moteur, chacun avec son verdict), sous les vérifications."""
    textes = [(NC.ecrire(NC.avec_ref(c)), c["etat"] == CT.OK) for c in R.res.get("controles") or [] if au_recap(c)]
    return [(ST.masquer(t[:1].upper() + t[1:], sans), ok) for t, ok in textes]


def conclusion(R: DV.Resultat, sans: bool):
    """La conclusion dessinée (``conclusion_donnees``)."""
    return dessin_conclusion(conclusion_donnees(R, sans))


def conclusion_donnees(R: DV.Resultat, sans: bool) -> Conclusion:
    """La conclusion : le verdict (le statut du moteur, la méthode) et chaque réserve ouverte, nommée."""
    cas, res = R.cas, R.res
    mot, taux, coul = NC.statut(cas, res)
    etat = {"ok": "ok", "att": "att", "ko": "ko"}.get(coul, "att")
    reserves = []
    if mot in (NC.PIECE_A_CHOISIR[0], NC.SANS_CHARGE[0]):
        verdict = mot + (" : la note n'a encore ni cordon ni charge." if mot == NC.PIECE_A_CHOISIR[0] else " : aucun effort saisi.")
    elif not R.checks:
        verdict = f"{mot} : {NC.ecrire(NC.raison(res))}"
        _SP, CA = NC.site()
        p = CA.propositions(res, taux=not sans)
        if p:
            reserves.append((ST.masquer(NC._sans_html(p), sans), False))
    else:
        par = ""
        dp = res.get("deux_plats") or {}
        if dp and not dp.get("refus"):
            par = " · par plat" if dp.get("mode") == "symetrie" else f" · {dp.get('gouverne')} gouverne"
        pluriel = {"CONFORME": "CONFORMES", "NON CONFORME": "NON CONFORMES"}.get(mot, mot)
        verdict = f"CORDONS {pluriel} — {methode_texte(cas)}{par}." if R.cle not in ("pleine", "pleine_els") \
            else f"SOUDURE {mot} — la pièce, EN 1993-1-8 §4.7.1{par}."
    for c in CT.reserves(res.get("controles") or []):
        if c["famille"] == CT.RESISTANCE or (c["famille"] == CT.PIECE and R.checks) or au_recap(c):
            continue
        if not R.checks and c["famille"] == CT.DONNEES and c["texte"] == NC.raison(res):
            continue
        reserves.append((ST.masquer(NC.ecrire(NC.ligne_reserve(c)), sans), c["etat"] == CT.DEPASSE))
    for msg in res.get("messages") or []:
        if "morceaux non contigus" in msg:
            reserves.append((NC.ecrire(msg[:1].upper() + msg[1:]), False))
    if etat == "ok" and reserves:
        etat = "att"
    return Conclusion(ST.masquer(verdict, sans), etat, reserves)


# les formes du groupe et du tableau des cordons, de la plus développée à la plus courte (``Resultat.forme``), et le nombre de lignes de gorge
# au-delà duquel une forme ne tient dans aucune colonne (740 pt : 28 pt au moins par ligne développée, 5 sans les inerties)
FORMES = ((0, 40), (1, 160), (2, None))
LIGNES_TABLEAU = 40            # les lignes d'un tableau des cordons par colonne, dans la forme la plus courte


def formes(res: Dict) -> List[int]:
    """Les formes à essayer, dans l'ordre : ``note._document`` prend la première qui tient dans la mise en page."""
    n = len(DV._cordons(res))
    return [f for f, n_max in FORMES if n_max is None or n <= n_max]


def _couper(b: Bloc) -> List[Bloc]:
    """Le chapitre dont le tableau a plus de ``LIGNES_TABLEAU`` lignes, en plusieurs (« Cordons (suite) ») : le kit ne coupe pas un
    chapitre."""
    t = b.lignes[0] if b.lignes else None
    if not isinstance(t, Tableau) or len(t.lignes) <= LIGNES_TABLEAU:
        return [b]
    parts = [t.lignes[k:k + LIGNES_TABLEAU] for k in range(0, len(t.lignes), LIGNES_TABLEAU)]
    return [replace(b, titre=b.titre + (" (suite)" if k else ""), lignes=[replace(t, lignes=x)] + (list(b.lignes[1:]) if k == len(parts) - 1 else []))
            for k, x in enumerate(parts)]


# ------------------------------------------------------------------ la page
def page(cas: Dict, res: Dict, sc: Dict, doc_meta: Dict, forme: int = 0) -> Page:
    """La ``Page`` A3 d'un cas (``res`` : ``etat.verifier`` ; ``sc`` : la scène commune à l'écran et à la note), sous l'une des ``formes``."""
    sans = ST.sans_taux(doc_meta)
    if forme >= 2:
        res = dict(res, controles=NC.reunir(res.get("controles") or []))
    R = replace(DV.resultat(cas, res, NC.charge_posee(cas)), forme=forme)
    gr = groupes(R, sans)
    ch = [x for b in chapitres(R, sans) for x in (_couper(b) if forme >= 2 else [b])]
    CO.numeroter(ch, gr, synthese=True)
    CO.renvoyer(ch, gr)
    nom = str(cas.get("nom") or "")
    return Page(
        titre=f"{TITRE} — {nom}" if nom else TITRE, bandeau=bandeau(R, doc_meta, sans), conclusion=conclusion(R, sans),
        vues=VU.vues(sc, not sans, R), dessinateur=VU.dessinateur(), hypotheses=[ST.masquer(h, sans) for h in hypotheses(R)], chapitres=ch,
        groupes=gr, recap=CO.recap(gr, sans, synthese=True), recap_fin=recap_fin(R, sans), pied=[REFERENCES, NOTATIONS], doc=doc_meta,
        synthese=True, donnees=[(lib, ST.masquer(v, sans)) for lib, v in donnees(cas, res)])

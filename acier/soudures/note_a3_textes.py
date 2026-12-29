# -*- coding: utf-8 -*-
"""La note de calcul A3 des soudures — la PAGE d'un cas (une responsabilité : ce que la note dit d'un cas, composé pour
le gabarit partagé des notes acier, ``acier/note_a3``).

Décisions du propriétaire du 12/12/2026, les mêmes que pour toutes les notes du module acier : le bandeau (la PHRASE de
l'écran pour titre, R2 ; le statut et le taux du moteur ; le référentiel et la provenance des efforts) ; à gauche, la
colonne grise du croquis et de l'élévation ou de la coupe (``note_a3_vues``), puis les hypothèses courtes ; « 1 Limites
» en tête de la deuxième colonne ; les cordons, le groupe, le transport en G, le flux et les contraintes au point qui
gouverne (des chapitres sans verdict) ; puis les vérifications numérotées de la méthode de ce point ; le récapitulatif,
fermé par « Taux maximal … — dimensionnant : … » ; la conclusion : le verdict et toutes les réserves ouvertes. Les
lignes de calcul sont celles du moteur (``developpement.py``) ; les mots sont ceux de l'écran (``note_calcul.py`` :
la phrase, le statut, la provenance des efforts, les réserves).

La note A4 « à la main » du 07/12/2026 (une feuille et ses annexes) devient : A1 (tous les points) — le taux de chaque
cordon reste au tableau des cordons, le point qui gouverne est développé ; A2 (méthode, clauses, sources) — les
hypothèses et le pied ; A3 (les quatre lectures) — une ligne « en information » du récapitulatif ; A4 (les autres cas)
— le sommaire de la garde (``note.py``)."""
from dataclasses import replace
from types import SimpleNamespace
from typing import Dict, List

from ndc_pdf.kit import chip, mix
from ndc_pdf.styles import Encre
from ndc_pdf import charte as CHARTE
from acier.note_a3 import composer as CO
from acier.note_a3 import recapitulatif as RC
from acier.note_a3 import sans_taux as ST
from acier.note_a3.conclusion import Conclusion, dessin as dessin_conclusion
from acier.note_a3.developpement import Texte, fmt
from acier.note_a3.feuille import M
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
BOLD = CHARTE.GRAS
REFERENCES = "Références : " + " · ".join(ME.REFERENCES)
NOTATIONS = ("Notations : x, y : coordonnées dans le plan du joint, z sa normale ; G : centre des gorges ; X, Y : coordonnées "
             "depuis G ; q : force par mm de cordon ; n, t, e : la normale au plan de gorge, la perpendiculaire au cordon dans "
             "ce plan, la direction du cordon (EN 1993-1-8 fig. 4.5) ; Ed, Rd : sollicitation et résistance.")
COULEURS = {"ok": "ok", "att": "att", "ko": "ko", "mut": "mut"}
TITRES_CHAPITRES = {"cordons": ("Cordons", "EN 1993-1-8 §4.5.1"), DV.CLE_GROUPE: ("Groupe de cordons", ""),
                    DV.CLE_TRANSPORT: ("Transport en G", ""), DV.CLE_FLUX: ("Force par mm au point qui gouverne", ""),
                    DV.CLE_GORGE: ("Contraintes dans le plan de gorge", "EN 1993-1-8 fig. 4.5")}
GROUPES = {"directionnelle": "Gorge — EC3 directionnelle", "simplifiee": "Gorge — EC3 simplifiée",
           "els": "Gorge — règle du bureau, efforts de service", "pleine": "Pièce à pleine pénétration",
           "pleine_els": "Pièce à pleine pénétration, efforts de service"}
LECTURES = NC.LECTURES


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
    S = Encre()
    cas, res = R.cas, R.res
    mot, _taux, coul = NC.statut(cas, res)
    titre = NC.titre(cas, res)

    def dessiner(d):
        W, H = d.W, d.H
        y = H - M - 4
        d.t(M, y, doc.get("bureau", ""), S.f_v, 8.0, S.acc, track=1.4)
        d.t(W - M, y, "Note de calcul · " + doc.get("date", "") + " · indice " + str(doc.get("indice", "")), S.f_b, 8, S.mut,
            "right")
        y -= 15
        ident = " · ".join(str(x) for x in (doc.get("projet"), doc.get("partie")) if x)
        d.t(W - M, y, d.fit(ident, S.f_b, 8, 300), S.f_b, 8, S.ink, "right")
        larg = W - 2 * M - min(d.w(ident, S.f_b, 8), 300) - 24
        taille = 12.5
        lignes = d.wrap(titre, S.f_h, taille, larg)
        while len(lignes) > 2 and taille > 9.5:
            taille -= 0.5
            lignes = d.wrap(titre, S.f_h, taille, larg)
        for i, ln in enumerate(lignes[:2]):
            d.t(M, y, d.fit(ln, S.f_h, taille, larg) if i == 1 and len(lignes) > 2 else ln, S.f_h, taille, S.ink)
            y -= taille * 1.22
        y += taille * 1.22 - 8
        d.line(M, y, W - M, y, S.ink, 1.0)
        y -= 15
        col = {"ok": S.ok, "att": S.att, "ko": S.ko}.get(coul, S.mut)
        x = M + chip(d, M, y - 3.2, mot, S.f_v, 6.6, "#FFFFFF", col) + 8
        if R.checks and not sans:
            c = max(R.checks, key=lambda v: v.eta)
            t1 = "η max " + taux_texte(c.eta)
            d.t(x, y, t1, BOLD, 8.6, col)
            x += d.w(t1, BOLD, 8.6) + 5
        t3 = methode_texte(cas) + (" · ELS" if res.get("methode") is not None and R.cle in ("els", "pleine_els") else " · ELU") \
            if res.get("methode") is not None else ""
        xr = W - M - d.w(t3, BOLD, 7.6)
        if R.checks:
            d.t(x, y, d.fit("— dimensionnant : " + dimensionnant(R), S.f_b, 8, xr - x - 8), S.f_b, 8, S.ink)
        d.t(xr, y, t3, BOLD, 7.6, S.acc)
        y -= 12
        for ligne in (referentiel(res), NC.actions(cas, res)):
            if ligne:
                d.t(M, y, d.fit(ligne, S.f_b, 7.2, W - 2 * M), S.f_b, 7.2, S.ink)
                y -= 9.4
        y += 3
        d.line(M, y, W - M, y, mix(S.rule, S.ink, 0.3), 0.6)
        return y - 4
    return dessiner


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
INDICATIF = dict(NC.LECTURES)["bureau_equiv"]  # la lecture du récapitulatif qui nomme γF : « fvw,d/γF (indicatif) »


def hypotheses(R: DV.Resultat) -> List[str]:
    """Les hypothèses INDISPENSABLES (réponse du propriétaire du 13/12/2026 : « juste les hypothèses indispensables ») :
    ce que la note couvre (la portée, le hors domaine), la pièce dont l'acier fait la limite et ce qui n'en est pas
    saisi, une note d'avant recalculée, la valeur de γF quand le récapitulatif imprime la lecture indicative de service
    (« fvw,d/γF ») ; le reste s'en va, l'écran le garde : la répartition élastique (les références et les chapitres du
    groupe ; « pièces rigides » : le hors domaine), le commentaire de la lecture indicative."""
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
    # l'édition 2024 — le bandeau nomme l'édition du calcul, et choisie, la réserve du moteur va à la conclusion
    # (``referentiel.controles``). (13/12/2026) La lecture indicative de service n'est plus une hypothèse : le
    # récapitulatif l'imprime en information, marquée « (indicatif) ». (NA5 4/4, la batterie : « fvw,d/γF (indicatif) »
    # y nomme γF sans sa valeur, que rien d'autre n'écrit — la source d'un coefficient imprimé sans elle reste : la
    # première phrase de la lecture du moteur, « … : fvw,d/γF (γF = 1,5) », quand le récapitulatif l'imprime)
    if rf.get("lecture_indicative") and INDICATIF in lectures(R):
        li = NC._INDICE.sub("", str(rf["lecture_indicative"])).split(" — ")[0]
        out.append(li[:1].upper() + li[1:] + ".")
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


def tableau_cordons(R: DV.Resultat, sans: bool) -> Tableau:
    """Les cordons tels que l'utilisateur les nomme (``note_calcul.cordons``) : L déposée, Leff, a, passe, et le taux de
    chaque cordon à son point le plus chargé (aucun sans les taux) ; la ligne Σ. Trop de tronçons pour une colonne
    (``Resultat.forme``) : ceux d'un cordon sur une ligne."""
    rows, tot = NC.cordons(R.cas, R.res)
    rows = NC.par_cordon(rows) if R.forme >= 2 else rows
    lignes = []
    for nom, l, leff, a, passe, taux, mot in rows:
        ligne = [nom, fmt(l) if l else "—", fmt(leff) if leff is not None else "—", fmt(a) if a is not None else "—",
                 str(passe) if passe else "—"]
        if not sans:
            ligne.append(taux_texte(taux) if taux is not None else (mot or "—"))
        elif mot:
            ligne[0] += f" ({mot})"
        lignes.append(ligne)
    if tot and len(rows) > 1:
        lignes.append(["Σ", fmt(tot[1]), fmt(tot[2]), "", ""] + ([] if sans else [""]))
    entetes = ["Cordon", "L (mm)", "Leff (mm)", "a (mm)", "passe"] + ([] if sans else ["η"])
    larg = [0.36, 0.14, 0.15, 0.11, 0.10] + ([] if sans else [0.14])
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
        blocs.append(b)
    return [Groupe(GROUPES[R.cle], blocs)]


# ------------------------------------------------------------------ le récapitulatif et la conclusion
def lectures(R: DV.Resultat) -> str:
    """Les autres lectures de la même soudure sous les mêmes efforts, chacune à son point (``note_calcul.a3_lectures``) :
    une ligne en information (aucune sans les taux)."""
    lect = [x for x in NC.a3_lectures(R.cas, R.res) if not x[3]]
    if not lect:
        return ""
    return "En information, les autres lectures : " + " · ".join(f"{lib} {taux_texte(t)} ({ou})" for lib, t, ou, _ch in lect)


def au_recap(c: Dict) -> bool:
    """Un contrôle du moteur que le récapitulatif porte, avec son verdict (OK, NON OK) : une disposition vérifiée. La
    résistance et la pièce ont leurs chapitres ; une donnée qui interrompt le verdict, le verdict la dit ; une réserve
    OUVERTE (à vérifier, à confirmer) va à la conclusion seule — une information, une place."""
    return (c["famille"] not in (CT.RESISTANCE, CT.PIECE) and not (c["famille"] == CT.DONNEES and c["etat"] == CT.DEPASSE)
            and c["etat"] in (CT.OK, CT.DEPASSE))


def recap_fin(R: DV.Resultat, sans: bool) -> List[tuple]:
    """Les dispositions vérifiées (les contrôles du moteur, chacun avec son verdict), les autres lectures (en information),
    puis « Taux maximal … — dimensionnant : … »."""
    out = []
    for c in R.res.get("controles") or []:
        if au_recap(c):
            t = NC.ecrire(NC.avec_ref(c))
            out.append((ST.masquer(t[:1].upper() + t[1:], sans), c["etat"] == CT.OK))
    if not R.checks:
        return out
    if not sans:
        li = lectures(R)
        if li:
            out.append((li, None))
    c = max(R.checks, key=lambda v: v.eta)
    # (le verdict des cordons : OK, NON OK — et rien pour « à vérifier », que la conclusion dit avec sa réserve : un
    # « NON OK » à côté d'un taux de 46,5 % dirait faux)
    out.append((("Dimensionnant : " if sans else "Taux maximal " + taux_texte(c.eta) + " — dimensionnant : ") + dimensionnant(R),
                {CT.CONFORME: True, CT.NON_CONFORME: False}.get(R.res.get("statut"))))
    return out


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
    n_recap = CO.numeroter(ch, gr)
    CO.renvoyer(ch, gr)
    nom = str(cas.get("nom") or "")
    return Page(
        titre=f"{TITRE} — {nom}" if nom else TITRE, bandeau=bandeau(R, doc_meta, sans), conclusion=conclusion(R, sans),
        vues=VU.vues(sc, not sans, R), dessinateur=VU.dessinateur(), hypotheses=[ST.masquer(h, sans) for h in hypotheses(R)], chapitres=ch,
        groupes=gr, recap=CO.recap(gr, sans), recap_fin=recap_fin(R, sans), pied=[REFERENCES, NOTATIONS], num_recap=n_recap,
        doc=doc_meta)

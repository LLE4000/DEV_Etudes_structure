# -*- coding: utf-8 -*-
"""La note de calcul A3 PAYSAGE des cornières d'appui — les TEXTES (une responsabilité : composer la page d'une
cornière au gabarit A3 des notes acier, ``acier/note_a3``).

Les cornières sont un CLIENT du gabarit partagé (décisions du propriétaire du 10/12/2026 et du 12/12/2026, pour toutes
les notes du module acier). Depuis le résultat du moteur (``moteur.verifier``) et le DÉVELOPPEMENT qu'écrit son côté
moteur (``developpement.py``), ce module compose la ``Page`` du gabarit ; il CHOISIT, COMPOSE et FORMATE :

- le BANDEAU : le statut (« CONFORME » / « NON CONFORME », les mots de l'écran), η max par la règle de l'écran du site
  (une décimale, ``taux.pct_vu`` ; aucun sans les taux), la vérification dimensionnante et sa combinaison (nommées
  par le moteur), la pose, le mode et l'état limite ; puis les données en trois lignes : la cornière, l'ancrage, la
  charge ;
- la colonne grise : la COUPE et l'ÉLÉVATION de l'écran, cotées (``note_a3_plan``), puis les hypothèses courtes —
  elles ne répètent ni une limite, ni une donnée du bandeau, ni une valeur du calcul ;
- les chapitres : « 1 Limites » (``developpement.limites``), la LARGEUR EFFICACE quand la largeur d'appui est donnée
  (sans verdict), le groupe « Sections » — DEUX TABLEAUX, l'aile horizontale et l'aile verticale, une ligne par coupe
  (sections, maximum du congé, section nette en B), et la carte de von Mises de l'écran aux nombres des tableaux
  (NA5, 13/12/2026 : ``note_a3_sections.py``) —, puis les EFFORTS PAR ANCRAGE (groupe « Ancrages », sans verdict : les
  chevilles ne sont pas vérifiées) ;
- le récapitulatif (une ligne par vérification, son titre celui de l'écran : ``titre``), puis « Taux maximal … —
  dimensionnant : … » ; la CONCLUSION : le verdict et TOUTES les réserves ouvertes — chaque avertissement du moteur,
  nommé (``acier/note_a3/conclusion.py``) ;
- le pied : les références, les notations.

Sans les taux (``infos["sans_taux"]``) : aucun pourcentage (``sans_pourcentage``)."""
import re
from types import SimpleNamespace

from acier.formats import F, f0
from acier.assemblages import ed_saisi as ES
from acier.note_a3 import composer as CO
from acier.note_a3 import recapitulatif as RC
from acier.note_a3 import sans_taux as ST
from acier.note_a3.conclusion import Conclusion, dessin as dessin_conclusion
from acier.note_a3.feuille import M
from acier.note_a3.page import Bloc, Groupe, Page
from acier.note_a3.taux import pct_vu
from ndc_pdf.kit import chip, mix
from ndc_pdf.styles import Encre
from ndc_pdf import charte as CHARTE
from . import developpement as DV
from . import entree as E
from . import moteur as MO
from . import note_a3_plan as PL
from . import note_a3_sections as SE
from . import developpement_sections as TB
from .statique import HORIZONTALE, VERTICALE

TITRE = "Cornière d'appui"
STATUTS = {MO.OK: ("CONFORME", "ok"), MO.NOK: ("NON CONFORME", "ko")}
# le titre d'une vérification : les mots de l'écran — COPIE NOMMÉE de ``api_web/corniere.COURTS`` et ``AILES`` (la note
# ne lit pas l'écran ; tests/test_note_corniere.py les lie)
COURTS = {"S1": "Section 1", "S2": "Section 2", "S3": "Section 3", "S4": "Section 4", "max_h": "Max. du congé",
          "max_v": "Max. du congé", "nette": "Section nette"}
AILES = {HORIZONTALE: "aile horizontale", VERTICALE: "aile verticale"}
GROUPE_ANCRAGES = "Ancrages"
TITRE_LARGEUR, REF_LARGEUR = "Largeur efficace de l'aile horizontale", "diffusion à 45°"
TITRE_ANCRAGES, REF_ANCRAGES = "Efforts par ancrage", "chevilles non vérifiées : N et V pour Hilti PROFIS"
REFERENCES = ("Références : méthode historique du bureau (cornière d'appui) · EN 10056-1 (cornières) · "
              "NBN EN 1993-1-1 ANB:2018 3.2.1(1), tableaux 3.3 ANB et 3.4 ANB (fy selon l'épaisseur) · EN 1993-1-1 "
              "§ 6.2.1(5) (critère de von Mises) · EN 1993-1-8 Tab. 3.3 (s ≥ 2,4·d0, e1 ≥ 1,2·d0) · EN 1992-4 (chevilles, "
              "Hilti PROFIS).")
NOTATIONS = ("Notations : s : distance au dos de l'autre aile ; t, b : épaisseur et largeur de la coupe (b = L, Leff ou "
             "bnet) ; X, Y : charge et axe d'ancrage, Δx, Δy les jeux de la combinaison (± dx, ± dy), X′, Y′ leurs positions ; "
             "H : traction totale des ancrages = C, compression du mur ; M > 0 : face du congé tendue ; coupe : sections "
             "1 à 4 en orange, R la réaction (X ± dx en tirets).")
BOLD = CHARTE.GRAS


def titre(v):
    """Le titre d'une vérification, celui de l'écran : « Section 3 · aile verticale »."""
    return f"{COURTS[v['cle']]} · {AILES[v['aile']]}"


# ------------------------------------------------------------------ les textes du moteur, au propre
# sans les taux : un pourcentage dans une parenthèse (« (elles donneraient −18 % sur M3) ») ou une comparaison de deux
# taux (« : 80,1 % contre 76,3 % ») — les avertissements du moteur
_PARENTHESE_PCT = re.compile(r"\s*\([^()]*%[^()]*\)")
_DEUX_TAUX = re.compile(r"\s*:\s*[−-]?\d+(?:,\d+)?\s*%\s*contre\s*[−-]?\d+(?:,\d+)?\s*%")


def texte(t):
    """Un texte du moteur tel que la note l'imprime : l'indice en ligne (« R_ELU » → « RELU ») ; ses nombres sont déjà
    écrits à la virgule (``entree._f``), ses références gardent leur point (« tableau 3.3 ANB ») ; le mot du code
    « (auto) » s'écrit « (par défaut) » (NA4 7/7 : aucun mot interne dans la note)."""
    return DV.notation(str(t)).replace(" (auto)", " (par défaut)")


def sans_pourcentage(t, sans):
    """Sans les taux : le texte sans aucun pourcentage (``sans_taux.masquer``, puis les comparaisons de taux des
    avertissements du moteur) ; avec les taux, tel quel."""
    if not sans:
        return t
    return _DEUX_TAUX.sub("", _PARENTHESE_PCT.sub("", ST.masquer(t, True)))


# ------------------------------------------------------------------ le bandeau
def donnees(res):
    """Les trois lignes de données du bandeau : la cornière, l'ancrage, la charge."""
    sec, g, anc, c, mat = res["section"], res["geometrie"], res["ancrages"], res["corniere"], res["materiau"]
    source = f"{sec['norme']}, {F(sec['masse'], 1)} kg/m" if sec["source"] == "catalogue" else f"saisie libre, {F(sec['masse'], 1)} kg/m"
    l1 = [f"Cornière {sec['designation']} {mat['nuance']} ({source})",
          f"aile horizontale {ES.saisie(sec['larg'])} (aile {sec['aile_horizontale']} du nom) · verticale {ES.saisie(sec['haut'])}",
          f"e = {ES.saisie(g['e'])} · r = {ES.saisie(g['r'])} mm"]
    prof = (f"épaisseur traversée {ES.saisie(g['profondeur'])} mm" if g["type_ancrage"] == "traversant"
            else f"hef = {ES.saisie(g['profondeur'])} mm")
    rd = g["rondelle"]
    rondelles = {0: E.LIBELLES_RONDELLES[0],
                 1: f"une rondelle ISO 7089 (Ø{f0(rd['normale'][0])} × {f0(rd['normale'][1])})",
                 2: f"rondelle large ISO 7093-1 contre l'aile (Ø{f0(rd['large'][0])} × {f0(rd['large'][1])}), ISO 7089 sous "
                    f"l'écrou (Ø{f0(rd['normale'][0])} × {f0(rd['normale'][1])})"}[g["rondelles"]]
    jy = f" ± {ES.saisie(c['dy'])}" if c["dy"] > 0 else ""
    if g["support"] == E.POUTRE:
        support = (f"poutre en béton : {ES.saisie(g['support_haut'])} mm au-dessus, {ES.saisie(g['support_bas'])} mm au-dessous de la face "
                   "extérieure de l'aile horizontale")
    else:
        support = E.LIBELLES_SUPPORT[g["support"]]
    l2 = [f"{anc['n']} × {E.LIBELLES_TYPE_ANCRAGE[g['type_ancrage']]} Ø{ES.saisie(anc['d'])} (trou d0 = {ES.saisie(anc['d0'])} mm) · {prof} · "
          f"{rondelles}", f"Y = {ES.saisie(c['Y'])}{jy} mm",
          f"s = {f0(anc['entraxe']) if g['entraxe_auto'] else ES.saisie(anc['entraxe'])} mm ({'L/n' if g['entraxe_auto'] else 'saisi'}) · e1 = {f0(anc['distance_bout'])} mm", support]
    jx = f" ± {ES.saisie(c['dx'])}" if c["dx"] > 0 else ""
    l3 = [f"R = {ES.saisie(res['efforts']['R'], 2)} kN ({mat['etat_limite']})", f"L = {ES.saisie(g['L'])} mm", f"X = {ES.saisie(c['X'])}{jx} mm",
          f"a = {ES.saisie(g['a'])} mm" if g["a"] is not None else "a = L"]
    return ["   |   ".join(x) for x in (l1, l2, l3)]


def bandeau(res, doc, sans):
    """Le bandeau de la page 1 (le contrat de ``page.Page.bandeau`` : ``(d) → y``)."""
    S = Encre()
    gv = res["gouvernant"]
    v_gov = next(v for v in res["verifications"] if v["cle"] == gv["cle"])

    def dessiner(d):
        W, H = d.W, d.H
        y = H - M - 4
        d.t(M, y, doc.get("bureau", ""), S.f_v, 8.0, S.acc, track=1.4)
        d.t(W - M, y, "Note de calcul · " + doc.get("date", "") + " · indice " + str(doc.get("indice", "")), S.f_b, 8, S.mut,
            "right")
        y -= 15
        d.t(M, y, d.fit(f"{TITRE} — {res['corniere'].get('nom') or 'Cornière'}", S.f_h, 12.5, W - 2 * M - 320), S.f_h, 12.5, S.ink)
        ident = " · ".join(str(x) for x in (doc.get("projet"), doc.get("partie")) if x)
        d.t(W - M, y, d.fit(ident, S.f_b, 8, 300), S.f_b, 8, S.ink, "right")
        y -= 8
        d.line(M, y, W - M, y, S.ink, 1.0)
        y -= 15
        libelle, cle = STATUTS[res["statut"]]
        col = S.ok if cle == "ok" else S.ko
        x = M + chip(d, M, y - 3.2, libelle, S.f_v, 6.6, "#FFFFFF", col) + 8
        if not sans:
            t1 = "η max " + pct_vu(res["taux_max"], v_gov["ok"])
            d.t(x, y, t1, BOLD, 8.6, col)
            x += d.w(t1, BOLD, 8.6) + 5
        t3 = f"Configuration {res['configuration']} · {E.LIBELLES_MODE[res['mode']]} · {res['materiau']['etat_limite']}"
        xr = W - M - d.w(t3, BOLD, 7.6)
        d.t(x, y, d.fit(f"— dimensionnant : {gv['nom']} · {gv['combinaison']['libelle']}", S.f_b, 8, xr - x - 8), S.f_b, 8, S.ink)
        d.t(xr, y, t3, BOLD, 7.6, S.acc)
        y -= 12
        for ligne in donnees(res):
            d.t(M, y, d.fit(ligne, S.f_b, 7.2, W - 2 * M), S.f_b, 7.2, S.ink)
            y -= 9.4
        y += 3
        d.line(M, y, W - M, y, mix(S.rule, S.ink, 0.3), 0.6)
        return y - 4
    return dessiner


# ------------------------------------------------------------------ les hypothèses
def hypotheses(res):
    """Les hypothèses INDISPENSABLES (réponse du propriétaire du 13/12/2026 : « juste les hypothèses indispensables ») :
    ce que la note couvre (des contraintes admissibles, pas une justification EC3 aux états limites ; ou l'ELU), et la
    prémisse de l'équilibre en configuration A que ni le bandeau ni un chapitre ne disent (le mur sans frottement). Le
    reste s'en va, l'écran le garde : la configuration et la méthode (le bandeau), la tranche (« b = L » sur chaque
    tableau, « a = L » au bandeau), τ = R/(b·t) et le pivot (les en-têtes, YH = Y − e/2, « bras = Y′ − yc »), les
    maxima du congé hors verdict (leurs lignes), le contact au bout libre de la configuration B (« bras = ya − c » et sa
    réserve), la combinaison de chaque vérification (son tableau), le partage entre les ancrages (« Efforts par
    ancrage »), la source de fy (les limites : la nuance et e)."""
    out = ["Contraintes admissibles sur les efforts ELS non majorés : pas une justification EC3 aux états limites."
           if res["materiau"]["etat_limite"] == E.ELS else "ELU : la réaction R est saisie à l'ELU (critère de von Mises)."]
    if res["configuration"] != "B" and res["mode"] != E.HISTORIQUE:
        out.append("Équilibre : frottement nul au mur.")
    return out


# ------------------------------------------------------------------ les chapitres
def _sans_verdict(cle, titre_, ref, ou, lignes, sans):
    """Un chapitre de données, sans verdict à droite de son titre (la largeur efficace, les efforts par ancrage)."""
    return Bloc(cle=cle, titre=titre_, ref=ref, eta=None, ok=None, ou=ST.masquer(CO.majuscule(ou), sans),
                lignes=CO.lignes(SimpleNamespace(lignes=lignes), sans))


def chapitres(R, sans):
    """« 1 Limites », puis la largeur efficace quand la largeur d'appui est donnée."""
    out = [CO.chapitre_limites(DV.limites(R))]
    lignes = DV.lignes_largeur(R)
    if lignes:
        out.append(_sans_verdict(DV.CLE_LARGEUR, TITRE_LARGEUR, REF_LARGEUR, DV.ou_largeur(R), lignes, sans))
    return out


def groupes(R, ailes, sans):
    """Les sections (groupe « Sections » : les deux tableaux des ailes, ``note_a3_sections``), les efforts par ancrage
    (groupe « Ancrages »), puis la carte de von Mises (groupe « Maillage ») : en tête de la dernière colonne, en face des
    tableaux qu'elle montre."""
    ancrages = Groupe(GROUPE_ANCRAGES, [_sans_verdict(DV.CLE_ANCRAGES, TITRE_ANCRAGES, REF_ANCRAGES, DV.ou_ancrages(R),
                                                      DV.lignes_ancrages(R), sans)])
    carte = SE.groupe_carte(R, ailes, sans)
    return [SE.groupe(R, ailes, sans), ancrages] + ([carte] if carte is not None else [])


def recap_fin(res, sans):
    """La ligne qui ferme le récapitulatif : « Taux maximal … — dimensionnant : … » avec le verdict de la cornière. Le
    taux de l'AUTRE mode de la configuration A (``res["comparaison"]``, que l'écran montre pour voir l'écart) n'est pas
    imprimé (NA4 7/7) : la note ne développe pas ce calcul, ce serait une valeur nue, nommée autrement que les chapitres ;
    la garde « équilibre P1 » dépassée reste une réserve rouge (``moteur`` : ``equilibre_plus_severe``)."""
    out = []
    gv = res["gouvernant"]
    v_gov = next(v for v in res["verifications"] if v["cle"] == gv["cle"])
    out.append((("Dimensionnant : " if sans else "Taux maximal " + pct_vu(res["taux_max"], v_gov["ok"]) + " — dimensionnant : ")
                + gv["nom"], res["statut"] == MO.OK))
    return out


# le récapitulatif d'un document de PLUSIEURS cornières (décision du 13/12/2026 : le kit, ``recapitulatif``) : la
# cornière, son profil et son acier, sa configuration ; la réaction et la tranche, et la dimensionnante dessous
COLONNES_RECAP = (RC.Colonne("CORNIÈRE", 30), RC.Colonne("PROFIL", 190), RC.Colonne("CONFIGURATION", 400, gras=False))


def ligne_recap(res, sans):
    """Une cornière au récapitulatif du document (``recapitulatif.Element``) : les mots et le taux de son bandeau (le
    verdict, « η max » à une décimale, la dimensionnante et sa combinaison)."""
    gv = res["gouvernant"]
    v_gov = next(v for v in res["verifications"] if v["cle"] == gv["cle"])
    libelle, cle = STATUTS[res["statut"]]
    g = res["geometrie"]
    return RC.Element([res["corniere"].get("nom") or "Cornière", f"{res['section']['designation']} {res['materiau']['nuance']}",
                       f"Configuration {res['configuration']} · {E.LIBELLES_MODE[res['mode']]} · {res['materiau']['etat_limite']}"],
                      None if sans else pct_vu(res["taux_max"], v_gov["ok"]), libelle, cle,
                      f"R = {ES.saisie(res['efforts']['R'], 2)} kN ({res['materiau']['etat_limite']}) · L = {ES.saisie(g['L'])} mm",
                      f"{gv['nom']} · {gv['combinaison']['libelle']}")


def conclusion(res, sans):
    """La conclusion : le verdict, puis chaque avertissement du moteur, nommé (rouge : bloquant)."""
    ok = res["statut"] == MO.OK
    if res["materiau"]["etat_limite"] == E.ELS:
        critere = "aux contraintes admissibles (ELS)"
    else:
        critere = "à l'ELU (critère de von Mises, EN 1993-1-1 § 6.2.1(5))"
    verdict = (f"CORNIÈRE CONFORME {critere}." if ok else
               f"CORNIÈRE NON CONFORME {critere} : section, position de la charge ou de l'ancrage à revoir.")
    reserves = [(sans_pourcentage(texte(a["message"]), sans), a["niveau"] == MO.ROUGE) for a in res["avertissements"]]
    etat = "ko" if not ok else ("att" if any(b for _t, b in reserves) else "ok")
    return dessin_conclusion(Conclusion(verdict, etat, reserves))


def page(res, doc_meta):
    """La ``Page`` A3 d'une cornière (``res`` : la sortie de ``moteur.verifier``)."""
    sans = ST.sans_taux(doc_meta)
    R = DV.resultat(res)
    ailes = TB.ailes(R)
    gr = groupes(R, ailes, sans)
    ch = chapitres(R, sans)
    n_recap = CO.numeroter(ch, gr)
    CO.renvoyer(ch, gr)
    recap = CO.recap([Groupe("", SE.lignes_recap(ailes, gr[0].blocs, sans, titre))], sans)
    return Page(
        titre=f"{TITRE} — {res['corniere'].get('nom') or 'Cornière'}", bandeau=bandeau(res, doc_meta, sans),
        conclusion=conclusion(res, sans), vues=PL.vues(res), dessinateur=PL.dessinateur(),
        hypotheses=[sans_pourcentage(h, sans) for h in hypotheses(res)], chapitres=ch, groupes=gr,
        recap=recap, recap_fin=recap_fin(res, sans), pied=[REFERENCES, NOTATIONS], num_recap=n_recap,
        doc=doc_meta)

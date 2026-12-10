# -*- coding: utf-8 -*-
"""La note de calcul A3 PAYSAGE des assemblages — les TEXTES (une responsabilité : composer la page).

Depuis le résultat du moteur ``R`` et le DÉVELOPPEMENT que le moteur de chaque type écrit
(``<type>/developpement.py``, contrat : ``acier/assemblages/developpement.py``), ce module compose la ``Page`` que
``note_a3_page`` dessine. Il CHOISIT, COMPOSE et FORMATE ; il ne recalcule rien :

- chaque ligne de calcul est ``developpement.colonnes(s)`` TEL QUEL — « symbole = formule » | « = valeurs
  remplacées » | « = résultat unité », le texte que tests/test_note_a3_substitutions.py ÉVALUE ; la note n'en
  sépare que l'unité, pour l'aligner dans sa colonne ;
- les limites (« fy/γM0 = 355/1,00 = 355,0 ») sont celles que le moteur calcule et nomme (``developpement.limites``) ;
- la dernière ligne : le taux (« η = FEd/FRd = 66,7/188,2 = 35,4 % ») ou, SANS les taux, le sollicitant et le
  résistant nommés — aucun pourcentage, pas même un seuil (« HEd > 0,1·VEd », ``masquer``) ;
- chaque taux (titre, dernière ligne, bandeau, récapitulatif) s'écrit comme l'écran du site l'affiche, à une décimale
  (``developpement.pct_vu``) ; le récapitulatif reprend les Ed et Rd de la dernière ligne de chaque bloc, tels quels ;
- les vérifications sont GROUPÉES par élément physique (``c.grp``, dans l'ordre de ``synthese.ELEMENTS``), dans
  l'ordre du moteur, et NUMÉROTÉES (1 : les limites ; le récapitulatif ferme la liste) ; titres courts : ceux de la
  synthèse de l'écran (``synthese.court``) ;
- les dessins de la colonne de gauche SITUENT l'assemblage : ceux de l'écran sans leurs cotes (``lvl`` 0 : les
  profilés, la pièce d'attache, les boulons, les cordons et le nom des profilés), refaits à la taille de texte que la
  mise en page demande (``fs_force`` : rien sous 6 pt). Les cotes sont au plan de principe, à 2,4 mm : dans une
  vignette de la colonne, elles s'imprimaient à 3 ou 4 pt, et agrandies elles se chevauchaient (relecture NA2) ;
- le bandeau, les hypothèses et la conclusion : ceux de la note A4 du type, réemployés.

``T`` est la description d'un type (``note_a3.Type``) : sa note A4, son plan de principe, son développement, sa
synthèse, ses schémas, sa notation."""
import re
from dataclasses import replace

from acier.formats import F
from acier.assemblages import developpement as D
from acier.assemblages.developpement import Directions, Sub, Texte
from acier.assemblages.note_kit import masquer_taux, sans_taux, verdict
from acier.assemblages import note_a3_page as P
from acier.assemblages import note_a3_plan as PL

# les décimales d'un taux, partout dans la note A3 : blocs, récapitulatif, taux par élément du bandeau (décision du
# propriétaire du 10/12/2026 : « les taux gardent UNE décimale », le formateur du site — ``developpement.pct_vu``)
DECIMALES = 1

# un seuil écrit en pourcentage d'une grandeur (« 10 % de VEd ») : sans les taux, il s'écrit en fraction (« 0,1·VEd »)
_SEUIL = re.compile(r"(\d+(?:,\d+)?)\s*%\s+de\s+")


def masquer(texte, sans):
    """Un texte libre de la note SANS les taux : ses pourcentages retirés (``note_kit.masquer_taux``) et un seuil en
    pourcentage d'une grandeur écrit en fraction (« HEd > 10 % de VEd » → « HEd > 0,1·VEd ») — la note sans les taux
    n'écrit plus un seul « % » (décision du 10/12/2026)."""
    if not sans:
        return texte
    return _SEUIL.sub(lambda m: D.fmt(float(m.group(1).replace(",", ".")) / 100) + "·", masquer_taux(texte))


def _scinder(s, res):
    """« = 94,08 kN » → (« = 94,08 », « kN ») : l'unité de ``s`` (ou « % » d'un taux) dans sa propre colonne."""
    un = "%" if s.nd == -1 else (s.unit or "")
    if un and res.endswith(" " + un):
        return res[:-len(un) - 1], un
    return res, ""


def ligne(s):
    """La ligne d'une substitution : ``developpement.colonnes(s)``, l'unité à part."""
    g, m, r = D.colonnes(s)
    num, un = _scinder(s, r)
    return P.Ligne(g, m, num, un)


def lignes(dev, sans):
    """Les lignes d'un développement : substitutions, textes, tableau des deux directions. Sans les taux, une ligne
    qui écrirait un taux (« … % ») n'est pas imprimée."""
    out = []
    for x in dev.lignes:
        if isinstance(x, Sub):
            if not (sans and x.nd == -1):
                out.append(ligne(x))
        elif isinstance(x, Texte):
            out.append(P.Ligne(masquer(x.texte, sans), pleine=True))
        elif isinstance(x, Directions):
            out.append(P.Sens(tuple(x.titres), [(sym, (ligne(a), ligne(b))) for sym, a, b in x.lignes]))
    return out


def fin(f, sans):
    """La dernière ligne : « η = Ed/Rd = … = … % » (gras) ou, sans les taux, le sollicitant et le résistant."""
    if sans:
        return P.FinSansTaux(f.quoi, f.ed.nom + " " + D.colonnes(f.ed)[2], f.rd.nom + " " + D.colonnes(f.rd)[2])
    L = ligne(f.eta)
    L.gras = True
    return L


def _majuscule(t):
    return t[:1].upper() + t[1:]


def bloc(T, R, c, sans):
    """Le bloc d'une vérification active ``c`` : titre court, référence, taux (une décimale, la règle de l'écran du
    site), « où / quoi », lignes, dernière ligne ; Ed et Rd du récapitulatif : ceux de sa dernière ligne, tels quels."""
    dev = T.developpement.developpement(R, c)
    ref = T.ref(c.ref) + ("" if getattr(c, "nat", "EC") == "EC" else "  [" + c.nat + "]")
    return P.Bloc(cle=c.key, titre=T.synthese.court(c), ref=ref, eta=c.eta, ok=bool(c.ok),
                  taux="" if sans else D.pct_vu(c.eta, c.ok, DECIMALES), ed=D.resultat_a3(dev.fin.ed),
                  rd=D.resultat_a3(dev.fin.rd), ou=masquer(_majuscule(dev.ou), sans),
                  lignes=lignes(dev, sans), fin=fin(dev.fin, sans), gouverne=c is R.gov)


def groupes(T, R, sans):
    """Les blocs des vérifications ACTIVES, groupés par élément physique (``c.grp``) dans l'ordre de
    ``synthese.ELEMENTS`` — un élément qu'elle ne nomme pas vient ensuite, dans l'ordre du moteur — et numérotés
    à partir de 2 ; rend ``(groupes, numéro du récapitulatif)``."""
    ordre = [g for g, _court in T.synthese.ELEMENTS]
    par = {}
    for c in R.checks:
        if c.active:
            par.setdefault(c.grp, []).append(bloc(T, R, c, sans))
    noms = [g for g in ordre if g in par] + [g for g in par if g not in ordre]
    out, n = [], 2
    for g in noms:
        for b in par[g]:
            b.numero = n
            n += 1
        out.append(P.Groupe(g, par[g]))
    return out, n


def limites(lims):
    """« Limites » : les limites que le moteur calcule et nomme, rangées par pièce — (usage, « fy/γM0 = 355/1 »,
    « 355 ») ; l'unité dans l'en-tête quand toutes la partagent."""
    pieces, unites = [], set()
    for L in lims:
        g, m, r = D.colonnes(L.sub)
        num, un = _scinder(L.sub, r)
        unites.add(un)
        if not pieces or pieces[-1][0] != L.piece:
            pieces.append((L.piece, []))
        pieces[-1][1].append((L.usage, g + (" " + m if m else ""), num, un))
    commune = unites.pop() if len(unites) == 1 else ""
    return P.Limites([(p, [(u, cal, (num[2:] if num.startswith("= ") else num) + ("" if commune else " " + un))
                           for u, cal, num, un in us]) for p, us in pieces], commune)


def pinces(R, libelles=None):
    """Le Tableau 3.3 : les distances que le moteur contrôle (``R.dist``), avec leurs bornes."""
    if not R.dist:
        return None
    lib = libelles or {}
    return P.Tableau(["Distance", "valeur", "min", "max", ""],
                     [[lib.get(x.id, x.lab), F(x.val, 1), F(x.min, 1), "—" if x.max is None else F(x.max, 0),
                       verdict(x.ok)] for x in R.dist],
                     droite=(1, 2, 3, 4), largeurs=[0.52, 0.12, 0.12, 0.12, 0.12], etat=[x.ok for x in R.dist])


def recap(gr, sans):
    """Le récapitulatif : une ligne par bloc — N°, vérification, Ed, Rd, le taux (une décimale ; aucun sans les
    taux), le verdict."""
    blocs = [b for g in gr for b in g.blocs]
    if sans:
        return P.Tableau(["N°", "Vérification", "Ed", "Rd", ""],
                         [[str(b.numero), b.titre, b.ed, b.rd, verdict(b.ok)] for b in blocs],
                         droite=(0, 2, 3), largeurs=[0.07, 0.49, 0.16, 0.18, 0.10], etat=[b.ok for b in blocs])
    return P.Tableau(["N°", "Vérification", "Ed", "Rd", "taux", ""],
                     [[str(b.numero), b.titre, b.ed, b.rd, b.taux, verdict(b.ok)] for b in blocs],
                     droite=(0, 2, 3, 4), largeurs=[0.07, 0.42, 0.14, 0.16, 0.11, 0.10], etat=[b.ok for b in blocs])


def recap_fin(T, R, sans):
    """Les lignes qui ferment le récapitulatif : les pinces, la géométrie quand elle ne va pas, le taux maximal (aucun
    sans les taux) et la vérification dimensionnante, avec le verdict de l'assemblage."""
    out = []
    if R.dist:
        out.append(("Pinces et entraxes (EN 1993-1-8 Tab. 3.3)", bool(R.dist_ok)))
    if not R.geo_ok:
        out.append(("Géométrie de l'assemblage", False))
    if R.gov:
        out.append((("Dimensionnant : " if sans else "Taux maximal " + taux_max(R) + " — dimensionnant : ")
                    + T.synthese.court(R.gov), bool(R.verified)))
    return out


def taux_max(R):
    """Le taux maximal de l'assemblage, écrit comme ses blocs (``pct_vu`` : le verdict de la vérification qui
    gouverne)."""
    return D.pct_vu(R.eta_max, bool(R.gov.ok) if R.gov else bool(R.verified), DECIMALES)


def _vue(fabrique, R, opt):
    """Le dessin d'une vue tel que la colonne de gauche l'imprime : sans cotes (``lvl`` 0), à la taille de texte
    ``fs`` (mm de la scène ; 0 : celle de l'écran) — ``note_a3_page`` choisit ``fs`` pour des noms lisibles."""
    return lambda fs: PL.dessin_note(fabrique(R, replace(opt, lvl=0, fs_force=fs)))


def page(T, R, doc_meta):
    """La ``Page`` A3 d'un assemblage du type ``T``."""
    sans = sans_taux(doc_meta)
    a4 = T.note(R, doc_meta, "toutes")                 # le bandeau et la conclusion de la note A4, réemployés…
    a4.DECIMALES_ELEMENTS = DECIMALES                  # … ses taux à une décimale, par la règle des blocs…
    a4.taux = lambda eta, nd, ok=True: D.pct_vu(eta, ok, nd)
    a4.texte_libre = lambda txt: masquer(txt, sans)    # … et, sans les taux, ses seuils en fraction
    gr, n_recap = groupes(T, R, sans)
    opt = T.schemas.options_rapport()
    return P.Page(
        titre=T.titre, bandeau=a4.bandeau, conclusion=a4.conclusion,
        limites=limites(T.developpement.limites(R)),
        dessins=[("Élévation", _vue(T.schemas.elevation, R, opt)), ("Vue en plan", _vue(T.schemas.plan, R, opt))],
        peindre=T.peindre, pinces=pinces(R, T.pinces), hypotheses=[masquer(h, sans) for h in T.hypotheses(R)],
        groupes=gr, recap=recap(gr, sans), recap_fin=recap_fin(T, R, sans),
        pied=[T.legende, PL.notations(T.notations)], num_recap=n_recap, doc=doc_meta)

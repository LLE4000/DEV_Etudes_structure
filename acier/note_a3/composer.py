# -*- coding: utf-8 -*-
"""Le gabarit A3 des notes acier — la COMPOSITION (une responsabilité : du développement écrit par le moteur aux
chapitres de la page). Il CHOISIT, COMPOSE et FORMATE ; il ne recalcule rien :

- chaque ligne de calcul est ``developpement.colonnes(s)`` TEL QUEL — « symbole = formule » | « = valeurs
  remplacées » | « = résultat unité », le texte que l'évaluateur des tests ÉVALUE ; la note n'en sépare que l'unité,
  pour l'aligner dans sa colonne ;
- les limites (« fy/γM0 = 355/1,00 » | « 355,0 ») sont celles que le moteur calcule et nomme ; elles font le
  CHAPITRE 1, en tête de la deuxième colonne (décision du 12/12/2026) ;
- la dernière ligne : le taux (« η = FEd/FRd = 66,7/188,2 = 35,4 % ») ou, SANS les taux, le sollicitant et le
  résistant nommés — aucun pourcentage, pas même un seuil (« HEd > 0,1·VEd », ``sans_taux.masquer``) ;
- chaque taux s'écrit comme l'écran du site l'affiche, à une décimale (``taux.pct_vu``) ; le récapitulatif reprend
  les Ed et Rd de la dernière ligne de chaque chapitre, tels quels ;
- les chapitres sont NUMÉROTÉS dans l'ordre : les premiers (les limites, les pinces), puis les vérifications ; le
  récapitulatif ferme la liste (``numeroter``)."""
from acier.note_a3 import developpement as D
from acier.note_a3.developpement import Directions, Sub, Texte
from acier.note_a3.page import Bloc, FinSansTaux, Ligne, Limites, Sens, Tableau
from acier.note_a3.sans_taux import masquer, verdict
from acier.note_a3.taux import DECIMALES, pct_vu

TITRE_LIMITES = "Limites"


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
    return Ligne(g, m, num, un)


def lignes(dev, sans):
    """Les lignes d'un développement : substitutions, textes, tableau des deux directions. Sans les taux, une ligne
    qui écrirait un taux (« … % ») n'est pas imprimée."""
    out = []
    for x in dev.lignes:
        if isinstance(x, Sub):
            if not (sans and x.nd == -1):
                out.append(ligne(x))
        elif isinstance(x, Texte):
            out.append(Ligne(masquer(x.texte, sans), pleine=True))
        elif isinstance(x, Directions):
            out.append(Sens(tuple(x.titres), [(sym, (ligne(a), ligne(b))) for sym, a, b in x.lignes]))
    return out


def fin(f, sans):
    """La dernière ligne : « η = Ed/Rd = … = … % » (gras) ou, sans les taux, le sollicitant et le résistant."""
    if sans:
        return FinSansTaux(f.quoi, f.ed.nom + " " + D.colonnes(f.ed)[2], f.rd.nom + " " + D.colonnes(f.rd)[2])
    L = ligne(f.eta)
    L.gras = True
    return L


def majuscule(t):
    return t[:1].upper() + t[1:]


def taux(eta, ok):
    """Un taux écrit dans une note A3 : une décimale, par la règle de l'écran du site."""
    return pct_vu(eta, ok, DECIMALES)


def bloc(dev, cle, titre, ref, eta, ok, sans, gouverne=False):
    """Le chapitre d'une vérification active, de son développement ``dev`` (écrit par le moteur) : titre, référence,
    taux (aucun sans les taux), « où / quoi », lignes, dernière ligne ; Ed et Rd du récapitulatif : ceux de sa
    dernière ligne, tels quels."""
    return Bloc(cle=cle, titre=titre, ref=ref, eta=eta, ok=bool(ok), taux="" if sans else taux(eta, ok),
                ed=D.resultat_a3(dev.fin.ed), rd=D.resultat_a3(dev.fin.rd), ou=masquer(majuscule(dev.ou), sans),
                lignes=lignes(dev, sans), fin=fin(dev.fin, sans), gouverne=gouverne)


SEP_PIECES = " · "            # deux pièces aux mêmes limites partagent leurs lignes : « Cornières … · Poutre portée … »


def limites(lims):
    """« Limites » : les limites que le moteur calcule et nomme, rangées par pièce — (usage, « fy/γM0 = 355/1,00 »,
    « 355,0 ») ; l'unité dans l'en-tête quand toutes la partagent. Deux pièces dont les lignes sont IDENTIQUES
    (même usage, même calcul, même valeur : deux pièces de la même nuance et de la même classe d'épaisseur) n'en
    impriment qu'une fois, sous leurs deux noms (``SEP_PIECES``) — une information à un seul endroit."""
    pieces, unites = [], set()
    for L in lims:
        g, m, r = D.colonnes(L.sub)
        num, un = _scinder(L.sub, r)
        unites.add(un)
        if not pieces or pieces[-1][0] != L.piece:
            pieces.append((L.piece, []))
        pieces[-1][1].append((L.usage, g + (" " + m if m else ""), num, un))
    commune = unites.pop() if len(unites) == 1 else ""
    reunies = []
    for p, us in pieces:
        meme = next((r for r in reunies if r[1] == us), None)
        if meme:
            meme[0].append(p)
        else:
            reunies.append(([p], us))
    return Limites([(SEP_PIECES.join(ps), [(u, cal, (num[2:] if num.startswith("= ") else num)
                                            + ("" if commune else " " + un)) for u, cal, num, un in us])
                    for ps, us in reunies], commune)


def chapitre_limites(lims):
    """Le CHAPITRE 1 : les limites (``developpement.Limite`` du moteur), en tête de la deuxième colonne — pas de
    verdict à droite de son titre."""
    return Bloc(cle="limites", titre=TITRE_LIMITES, ref="", eta=None, ok=None, lignes=[limites(lims)])


def chapitre_tableau(cle, titre, ref, tableau, ok):
    """Un chapitre fait d'un tableau qui VÉRIFIE (les pinces et entraxes) : son verdict à droite du titre (OK /
    NON OK, jamais de taux), le tableau dessous."""
    return Bloc(cle=cle, titre=titre, ref=ref, eta=None, ok=bool(ok), lignes=[tableau])


def numeroter(chapitres, groupes):
    """Numérote les chapitres dans l'ordre d'impression — les premiers (``chapitres`` : limites, pinces), puis les
    vérifications de chaque groupe — et rend le numéro du récapitulatif, qui ferme la liste."""
    n = 1
    for b in list(chapitres) + [b for g in groupes for b in g.blocs]:
        b.numero = n
        n += 1
    return n


def recap(groupes, sans):
    """Le récapitulatif : une ligne par vérification — N°, vérification, Ed, Rd, le taux (une décimale ; aucun sans
    les taux), le verdict."""
    blocs = [b for g in groupes for b in g.blocs]
    if sans:
        return Tableau(["N°", "Vérification", "Ed", "Rd", ""],
                       [[str(b.numero), b.titre, b.ed, b.rd, verdict(b.ok)] for b in blocs],
                       droite=(0, 2, 3), largeurs=[0.07, 0.49, 0.16, 0.18, 0.10], etat=[b.ok for b in blocs])
    return Tableau(["N°", "Vérification", "Ed", "Rd", "taux", ""],
                   [[str(b.numero), b.titre, b.ed, b.rd, b.taux, verdict(b.ok)] for b in blocs],
                   droite=(0, 2, 3, 4), largeurs=[0.07, 0.42, 0.14, 0.16, 0.11, 0.10], etat=[b.ok for b in blocs])

# -*- coding: utf-8 -*-
"""La note de calcul A3 des cornières d'appui — les SECTIONS (une responsabilité : composer le groupe « Sections » —
les deux chapitres des ailes et leurs tableaux de calcul, la carte de von Mises — et les lignes des sections au
récapitulatif).

Demande du propriétaire du 13/12/2026 (NA5) : « deux tableaux distincts, aile horizontale, aile verticale … section 1,
2, 3, 4 qui se mettent correctement … les bras de levier, les moments, les W, tout ça, mais en un seul » ; et la carte
des contraintes de von Mises de l'écran, intégrée « de manière harmonieuse ». Ce module CHOISIT et COMPOSE ce que le
côté moteur écrit (``developpement_sections.py``) ; il ne calcule rien :

- un CHAPITRE par aile (« Aile horizontale », « Aile verticale ») : à droite du titre le verdict de l'aile (OK / NON OK,
  jamais un taux : chaque ligne porte le sien) et « dimensionnant » quand la vérification qui gouverne y est ; la
  combinaison du classeur en ligne « où / quoi » ; puis, pour chaque tableau, ses données, sa chaîne commune, le tableau
  (``page.TableauCalcul`` : une ligne par coupe, la formule de chaque grandeur dans l'en-tête), la ligne des lieux en
  petit, les lignes propres à une coupe (t(s), d0, bnet) ;
- la CARTE (groupe « Maillage ») : la vue « contraintes » de l'écran (``note_a3_plan.carte`` : mêmes mailles, même
  échelle de couleurs, la déformée), à la largeur de la colonne, en tête de la dernière colonne de la page — EN FACE
  des deux tableaux qu'elle montre (les ancrages les suivent dans leur colonne) ; ses nombres sont ceux des tableaux
  (``EtiquettesCarte`` : la même case, le même arrondi) ; dessous, la ligne de vérité : des contraintes de poutre sur
  un maillage, pas un calcul par éléments finis ;
- le RÉCAPITULATIF garde une ligne par vérification (comme avant), au numéro du chapitre de son aile.

Sans les taux : ni colonne η, ni graduation en % sur la carte (``EtiquettesCarte.pourcent``)."""
from acier.note_a3 import composer as CO
from acier.note_a3 import developpement as D
from acier.note_a3 import sans_taux as ST
from acier.note_a3.developpement import Sub
from acier.note_a3.page import Bloc, Colonne, Figure, Groupe, Ligne, Rangee, TableauCalcul
from . import note_a3_plan as PL
from . import developpement_sections as TB
from .statique import HORIZONTALE, VERTICALE

GROUPE_SECTIONS, GROUPE_CARTE = "Sections", "Maillage"
TITRES = {HORIZONTALE: "Aile horizontale", VERTICALE: "Aile verticale"}
CLE_CARTE = "carte"
# la carte à la largeur de sa colonne, au plus cette hauteur (pt) : elle laisse sa place au récapitulatif et à la
# conclusion, qu'elle précède dans la dernière colonne de la page
H_CARTE = 300.0
VERITE = ("Contraintes de poutre dans l'épaisseur (σ = M·ζ/W + N/A, ζ de −1 à 1 ; τ = V/A) aux nœuds d'un maillage de "
          "l'enveloppe des combinaisons, le coin par les sections 2 et 4 prolongées : pas un calcul par éléments finis.")


def nombre(s: Sub) -> str:
    """Le résultat d'une case tel que le tableau l'imprime : celui de la ligne de calcul (``developpement.resultat_a3``,
    quatre chiffres significatifs), sans son unité (elle est dans l'en-tête)."""
    r = D.resultat_a3(s)
    un = D.unite(s.unit or "")
    return r[:-len(un) - 1] if un and r.endswith(" " + un) else r


def tableau(g: TB.Groupe, gouvernant: str, sans: bool) -> TableauCalcul:
    """Le tableau de calcul d'un groupe de coupes : une colonne par grandeur (sa formule, son unité), une ligne par
    coupe (ses cases, son taux par la règle de l'écran, son verdict ; « hors verdict » pour une information)."""
    l0 = g.lignes[0]
    cols = [Colonne(k, TB._formule(l0.cellules[k]), D.unite(l0.cellules[k].unit or "")) for k in g.colonnes]
    rangees = [Rangee(TB.ETIQUETTES[ln.cle], [nombre(ln.cellules[k]) for k in g.colonnes],
                      "" if sans else CO.taux(ln.v["taux"], ln.v["ok"]), bool(ln.v["ok"]), bool(ln.v["verdict"]),
                      gouverne=ln.cle == gouvernant) for ln in g.lignes]
    return TableauCalcul(cols, rangees, entete="", taux="" if sans else D.colonnes(l0.fin.eta)[0])


def _ligne(x, sans):
    """Une ligne du chapitre : une substitution (formule | valeurs | résultat) ou un texte."""
    if isinstance(x, Sub):
        return CO.ligne(x)
    return Ligne(ST.masquer(x.texte, sans), pleine=True)


def chapitre(a: TB.Aile, gouvernant: str, sans: bool) -> Bloc:
    """Le chapitre d'une aile : son verdict, ses tableaux et ce qui les entoure (voir l'en-tête)."""
    lignes = []
    plusieurs = len({g.ou for g in a.groupes}) > 1            # (des tableaux de combinaisons différentes)
    for g in a.groupes:
        if plusieurs:
            lignes.append(Ligne(CO.majuscule(g.ou), pleine=True))
        if g.donnees:
            lignes.append(Ligne(" · ".join(t for _s, t in g.donnees), pleine=True))
        lignes += [_ligne(x, sans) for x in g.communes]
        lignes.append(tableau(g, gouvernant, sans))
        lignes.append(Ligne(g.lieux, note=True))
        lignes += [CO.ligne(p) for ln in g.lignes for p in ln.propres]
    en_verdict = [ln for ln in a.lignes if ln.v["verdict"]]
    return Bloc(cle=a.cle, titre=TITRES[a.aile], ref="", eta=None, ok=all(ln.v["ok"] for ln in en_verdict),
                ou="" if plusieurs else ST.masquer(CO.majuscule(a.groupes[0].ou), sans), lignes=lignes,
                gouverne=any(ln.cle == gouvernant for ln in a.lignes))


class EtiquettesCarte:
    """Ce que la note écrit sur la carte de von Mises (le contrat de ``schemas.contraintes(…, etiquettes)``) : les
    nombres de ses tableaux, à l'identique — σéq à côté de la pastille de chaque section, « σéq · s = … » au maximum ◉
    de chaque aile, le haut de la barre de couleur au plus grand des deux maxima (σéq et son taux) ; sous le dessin, la
    seule ligne de la déformée (la note écrit le reste dans sa ligne de vérité). Sans les taux, la barre n'est graduée
    qu'en N/mm²."""
    lignes = (2,)

    def __init__(self, ailes, sans):
        par = {ln.cle: ln for a in ailes for ln in a.lignes}
        self.pourcent = not sans
        self._sections = {int(k[1]): nombre(par[k].cellules["σéq"]) for k in ("S1", "S2", "S3", "S4") if k in par}
        self._maxima = {aile: f"{nombre(par[k].cellules['σéq'])} · s = {nombre(par[k].cellules['s'])}"
                        for aile, k in ((HORIZONTALE, "max_h"), (VERTICALE, "max_v")) if k in par}
        maxi = [par[k] for k in ("max_h", "max_v") if k in par]
        haut = max(maxi, key=lambda ln: ln.v["taux"]) if maxi else None
        self.haut = None if haut is None else (haut.v["taux"], nombre(haut.cellules["σéq"]),
                                               "" if sans else CO.taux(haut.v["taux"], haut.v["ok"]))

    def section(self, num):
        return self._sections.get(num)

    def maximum(self, aile):
        return self._maxima.get(aile, "")


def chapitre_carte(res, ailes, sans):
    """Le chapitre de la carte : la vue « contraintes » de l'écran aux nombres des tableaux, puis la ligne de vérité ;
    None quand l'écran ne sait pas la dessiner."""
    vue = PL.carte(res, EtiquettesCarte(ailes, sans))
    if vue is None:
        return None
    return Bloc(cle=CLE_CARTE, titre=PL.TITRE_CARTE, ref="", eta=None, ok=None,
                lignes=[Figure(vue, PL.dessinateur(), H_CARTE), Ligne(VERITE, note=True)])


def groupe(R, ailes, sans) -> Groupe:
    """Le groupe « Sections » : l'aile horizontale, l'aile verticale."""
    gv = R.res["gouvernant"]["cle"]
    return Groupe(GROUPE_SECTIONS, [chapitre(a, gv, sans) for a in ailes])


def groupe_carte(R, ailes, sans):
    """Le groupe « Maillage » : la carte de von Mises ; None quand l'écran ne sait pas la dessiner."""
    carte = chapitre_carte(R.res, ailes, sans)
    return None if carte is None else Groupe(GROUPE_CARTE, [carte])


def lignes_recap(ailes, blocs, sans, titre):
    """Les lignes des sections au récapitulatif — une par vérification, comme avant, au numéro du chapitre de son aile
    (après ``composer.numeroter``) ; ``titre`` : le titre d'une vérification (celui de l'écran)."""
    numeros = {b.cle: b.numero for b in blocs}
    out = []
    for a in ailes:
        for ln in a.lignes:
            v = ln.v
            out.append(Bloc(cle=v["cle"], titre=titre(v), ref="", eta=v["taux"], ok=bool(v["ok"]),
                            taux="" if sans else CO.taux(v["taux"], v["ok"]), ed=D.resultat_a3(ln.fin.ed),
                            rd=D.resultat_a3(ln.fin.rd), numero=numeros[a.cle], verdict=bool(v["verdict"])))
    return out

# -*- coding: utf-8 -*-
"""La note de calcul A3 PAYSAGE des assemblages — les TEXTES (une responsabilité : composer la page d'un assemblage
au gabarit A3 des notes acier).

Les assemblages sont un CLIENT du gabarit partagé (``acier/note_a3`` : sa mise en page, sa composition, son contrat).
Depuis le résultat du moteur ``R`` et le DÉVELOPPEMENT que le moteur de chaque type écrit (``<type>/developpement.py``,
contrat : ``acier/note_a3/developpement.py``), ce module compose la ``Page`` du gabarit. Il CHOISIT ce que
l'assemblage montre ; la forme est celle du kit (``composer``) :

- le dessin : la colonne de gauche montre deux vues de l'écran (``T.vues`` : l'élévation et la vue en plan ; le pied
  de poteau, sa vue en plan et sa coupe A-A), COTÉES (« cotations principales », ``lvl`` 1), refaites à la taille de
  texte que le gabarit demande (``fs_force`` : 7 pt imprimés) — la troisième vue reste au plan de principe, où les
  trois vues sont cotées pour la fabrication ;
- les chapitres : « 1 Limites » (``developpement.limites``), « 2 Pinces et entraxes » (EN 1993-1-8 Tab. 3.3,
  ``R.dist``, avec son verdict), les DONNÉES propres au type quand il en a (``T.donnees`` : les combinaisons du joint
  par éclisses), puis les vérifications ACTIVES groupées par élément physique (``c.grp``, dans l'ordre de
  ``synthese.ELEMENTS``), dans l'ordre du moteur ; titres courts : ceux de la synthèse de l'écran (``synthese.court``) ;
- le récapitulatif : une ligne par vérification, puis les pinces (avec leur numéro de chapitre), la géométrie quand
  elle ne va pas, et « Taux maximal … — dimensionnant : … » (``note_a3_verdict.recap_fin``) ;
- le bandeau de la note A4 du type, réemployé : son taux et sa dimensionnante sont ceux de l'ASSEMBLAGE
  (``note_a3_verdict`` : la règle de l'écran du site), ses alertes passent dans la conclusion ;
- les hypothèses sobres (``note_a3_mots.hypotheses``, nommées par chaque type) et la CONCLUSION — le verdict et les
  réserves ouvertes (``note_a3_verdict.conclusion``), posée par le kit sous le récapitulatif ;
- le vocabulaire de la note : la poutre portée et la poutre porteuse (``note_a3_mots.vocabulaire``) ; un renvoi à un
  autre chapitre se lit par son numéro (« § 4 », ``composer.renvoyer``).

``T`` est la description d'un type (``note_a3.Type``) : sa note A4, son plan de principe, son développement, sa
synthèse, ses schémas, sa notation."""
from dataclasses import replace

from acier.formats import F
from acier.note_a3 import composer as CO
from acier.note_a3 import sans_taux as ST
from acier.note_a3.page import Groupe, Page, Tableau, Vue
from acier.note_a3.taux import DECIMALES, pct_vu
from acier.assemblages import note_a3_plan as PL
from acier.assemblages import note_a3_verdict as VD
from acier.assemblages.note_a3_mots import groupe, vocabulaire
from acier.assemblages import ed_saisi as ES
from acier.note_a3.developpement import Sub, SubSaisie

TITRE_PINCES = "Pinces et entraxes"
REF_PINCES = "EN 1993-1-8 Tab. 3.3 (mm)"
VUES = (("Élévation", "elevation"), ("Vue en plan", "plan"))     # la colonne du dessin (les fonctions des schémas)


def ed_saisi_ecrit(dev, c):
    """(lot DH, étape 4, R10) Le développement d'une vérification dont le moteur nomme l'Ed saisi (``ed_saisi``) : la
    ligne qui CALCULE cet Ed (« NT = 2·nP·Ft,Ed = 2 × 4 × 37,52 = 300,125 kN » : son résultat VAUT la saisie, de la même
    unité) devient une ``SubSaisie`` — sa formule et ses valeurs remplacées gardées, son résultat écrit tel que saisi ;
    quatre chiffres significatifs écrivaient « 300,1 » sous le bandeau « NEd 300,125 kN ». Rendu tel quel sinon. (La note
    A3 seule : l'écran et l'API ne lisent pas les développements.)"""
    if not getattr(c, "ed_saisi", False):
        return dev
    for i, s in enumerate(dev.lignes):
        if (type(s) is Sub and (s.nd is None or s.nd >= 0) and (s.unit or "") == (c.unit or "")
                and ES.egal(s.res, c.Ed)):
            dev.lignes[i] = SubSaisie(s.nom, s.template, s.vals, s.res, s.unit, 0)
    return dev


def bloc(T, R, c, sans):
    """Le chapitre d'une vérification active ``c`` : titre court (``synthese.court``), référence (« [EC + COMP] »
    quand la règle n'est pas de l'EN seule), taux par la règle de l'écran du site, développement du moteur."""
    dev = ed_saisi_ecrit(T.developpement.developpement(R, c), c)
    ref = T.ref(c.ref) + ("" if getattr(c, "nat", "EC") == "EC" else "  [" + c.nat + "]")
    return CO.bloc(dev, c.key, vocabulaire(T.synthese.court(c)), ref, c.eta, c.ok, sans, gouverne=c is R.gov)


def groupes(T, R, sans):
    """Les chapitres des vérifications ACTIVES, groupés par élément physique (``c.grp``) dans l'ordre de
    ``synthese.ELEMENTS`` — un élément qu'elle ne nomme pas vient ensuite, dans l'ordre du moteur."""
    ordre = [g for g, _court in T.synthese.ELEMENTS]
    par = {}
    for c in R.checks:
        if c.active:
            par.setdefault(c.grp, []).append(bloc(T, R, c, sans))
    noms = [g for g in ordre if g in par] + [g for g in par if g not in ordre]
    return [Groupe(groupe(T.titre_groupe(R, g) if T.titre_groupe else g), par[g]) for g in noms]


def pinces(R, libelles=None):
    """Le Tableau 3.3 : les distances que le moteur contrôle (``R.dist``), avec leurs bornes et leur verdict."""
    if not R.dist:
        return None
    lib = libelles or {}
    return Tableau(["Distance", "valeur", "min", "max", ""],
                   [[vocabulaire(lib.get(x.id, x.lab)), ES.nombre(x.val, 1), F(x.min, 1), "—" if x.max is None else F(x.max, 0),
                     ST.verdict(x.ok)] for x in R.dist],
                   droite=(1, 2, 3, 4), largeurs=[0.52, 0.12, 0.12, 0.12, 0.12], etat=[x.ok for x in R.dist])


def chapitres(T, R, sans=False):
    """Les premiers chapitres : « Limites » (chapitre 1), « Pinces et entraxes », la vérification géométrique du
    Tableau 3.3, quand le moteur en contrôle, puis les données propres au type (``T.donnees``)."""
    out = [CO.chapitre_limites(T.developpement.limites(R))]
    if R.dist:
        out.append(CO.chapitre_tableau("pinces", TITRE_PINCES, REF_PINCES, pinces(R, T.pinces), R.dist_ok))
    if T.donnees:
        out += T.donnees(R, sans)
    return out


# le taux de l'assemblage et la fin du récapitulatif : ``note_a3_verdict`` (noms gardés pour les lecteurs)
taux_max = VD.taux_max
recap_fin = VD.recap_fin


def _vue(fabrique, R, opt):
    """Une vue de la colonne du dessin : COTÉE (``lvl`` 1, les cotations principales de l'écran), à la taille de
    texte ``fs`` (mm de la scène ; 0 : celle de l'écran) que le gabarit choisit pour l'imprimer à 7 pt."""
    return lambda fs: PL.dessin_note(fabrique(R, replace(opt, lvl=1, fs_force=fs)))


def page(T, R, doc_meta):
    """La ``Page`` A3 d'un assemblage du type ``T``."""
    sans = ST.sans_taux(doc_meta)
    a4 = T.note(R, doc_meta, "toutes")                 # le bandeau de la note A4, réemployé…
    conclusion = VD.conclusion(T, a4, R, sans)         # (ses alertes, lues avant que le bandeau ne les rende)
    a4.DECIMALES_ELEMENTS = DECIMALES                  # … ses taux à une décimale, par la règle des chapitres…
    a4.taux = lambda eta, nd, ok=True: pct_vu(eta, ok, nd)
    a4.taux_assemblage = lambda: VD.taux_max(R)        # … le taux et la dimensionnante de l'ASSEMBLAGE…
    dim_a4 = a4.dimensionnant
    a4.dimensionnant = lambda: VD.dimensionnant_bandeau(T, R, dim_a4())
    a4.alertes_bandeau = lambda R_: []                 # … ses alertes dans la conclusion, nommées une fois…
    a4.lignes_a_verifier = lambda R_: []
    entete = a4.entete
    a4.entete = lambda R_: tuple(vocabulaire(x) for x in entete(R_))
    a4.texte_libre = lambda txt: VD.bandeau_libre(T, R, txt, sans)   # … et, sans les taux, ses seuils en fraction
    gr = groupes(T, R, sans)
    ch = chapitres(T, R, sans)
    n_recap = CO.numeroter(ch, gr)
    CO.renvoyer(ch, gr)
    opt = T.schemas.options_rapport()
    return Page(
        titre=T.titre, bandeau=a4.bandeau, conclusion=conclusion,
        vues=[Vue(titre, _vue(getattr(T.schemas, f), R, opt)) for titre, f in (T.vues or VUES)],
        dessinateur=PL.DessinateurSchemas(T.peindre),
        hypotheses=[ST.masquer(h, sans) for h in T.hypotheses(R)],
        chapitres=ch, groupes=gr, recap=CO.recap(gr, sans),
        recap_fin=VD.recap_fin(T, R, sans, next((b.numero for b in ch if b.cle == "pinces"), None)),
        pied=[T.legende, PL.notations(T.notations)], num_recap=n_recap, doc=doc_meta)

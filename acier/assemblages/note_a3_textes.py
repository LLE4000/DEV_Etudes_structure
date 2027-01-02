# -*- coding: utf-8 -*-
"""La note de calcul A3 PAYSAGE des assemblages — les TEXTES (une responsabilité : composer la page d'un assemblage
au gabarit A3 des notes acier).

Les assemblages sont un CLIENT du gabarit partagé (``acier/note_a3`` : sa mise en page, sa composition, son contrat).
Depuis le résultat du moteur ``R`` et le DÉVELOPPEMENT que le moteur de chaque type écrit (``<type>/developpement.py``,
contrat : ``acier/note_a3/developpement.py``), ce module compose la ``Page`` du gabarit. Il CHOISIT ce que
l'assemblage montre ; la forme est celle du kit (``composer``) :

- le dessin : la colonne de gauche montre deux vues de l'écran (``T.vues`` : l'élévation et la vue en plan ; le pied
  de poteau, sa vue en plan et sa coupe A-A), COTÉES (« cotations principales », ``lvl`` 1), refaites à la taille de
  texte que le gabarit demande (``fs_force`` : 7 pt imprimés), l'effort à transmettre dessus — la troisième vue reste au
  plan de principe, où les trois vues sont cotées pour la fabrication ; dessous, les DONNÉES en tableau
  (``note_a3_donnees``, 02/01/2027) ;
- les chapitres : « 1 Limites » (``developpement.limites``), « 2 Pinces et entraxes » (EN 1993-1-8 Tab. 3.3,
  ``R.dist``, avec son verdict et les distances que le moteur calcule, ``geometrie``), les DONNÉES propres au type quand il en a
  (``T.donnees`` : les combinaisons du joint par éclisses), puis les vérifications ACTIVES groupées par élément physique (``c.grp``,
  dans l'ordre de ``synthese.ELEMENTS``), dans l'ordre du moteur, chaque calcul avant celui qui le reprend (``composition``) ; titres
  courts : ceux de la synthèse de l'écran (``synthese.court``) ; en fin de note, sans verdict, ce que la conclusion ou les hypothèses
  citent et qu'aucune vérification ne calcule (``developpement.informations``) ;
- la première page qui suffit (``Page.synthese``, 02/01/2027) : la vérification qui décide en grand, puis le tableau de
  toutes — une ligne chacune, les pinces (avec leur numéro de chapitre), la géométrie quand elle ne va pas
  (``note_a3_verdict.recap_fin``) — et la conclusion ; deux vérifications identiques n'ont qu'un chapitre
  (``composer.reunir`` : les ailes A et B d'une cornière) ;
- le bandeau du type (la ``Note`` de son ``note.py``), réemployé : son taux et sa dimensionnante sont ceux de l'ASSEMBLAGE
  (``note_a3_verdict`` : la règle de l'écran du site), ses alertes passent dans la conclusion ;
- les hypothèses sobres (``note_a3_mots.hypotheses``, nommées par chaque type) et la CONCLUSION — le verdict et les
  réserves ouvertes (``note_a3_verdict.conclusion``), posée par le kit au bas de la page 1 ;
- le vocabulaire de la note : la poutre portée et la poutre porteuse (``note_a3_mots.vocabulaire``) ; un renvoi à un
  autre chapitre se lit par son numéro (« § 4 », ``composer.renvoyer``).

``T`` est la description d'un type (``note_a3.Type``) : sa ``Note``, son plan de principe, son développement, sa
synthèse, ses schémas, sa notation."""
from dataclasses import replace
from types import SimpleNamespace

from acier.note_a3 import composer as CO
from acier.note_a3 import sans_taux as ST
from acier.note_a3.page import Bloc, Groupe, Page, Tableau, Vue
from acier.note_a3.taux import DECIMALES, pct_vu
from acier.assemblages import note_a3_donnees as DO
from acier.assemblages import note_a3_plan as PL
from acier.assemblages import note_a3_verdict as VD
from acier.assemblages.note_a3_mots import groupe, vocabulaire
from acier.assemblages import ed_saisi as ES
from acier.assemblages import taux_assemblage as TA
from acier.note_a3 import developpement as D_A3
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


# (lot DH, étape 4, K2.5 des assemblages) la RÉSISTANCE d'une interaction : sa dernière ligne compare une somme de rapports
# sans unité à sa limite — « D.fin(c, quoi, "Σ", LIMITE) », la forme que chaque moteur du module écrit (platine d'about,
# doubles cornières, éclisses, pied de poteau et son calcul manuel)
LIMITE = "limite"


def _sans_unite(s):
    """Une ligne de calcul SANS unité (un rapport, une somme de rapports, un coefficient), ni taux ni texte."""
    return isinstance(s, Sub) and s.nd != -1 and not (s.unit or "") and bool(s.template)


def interaction_sans(dev, c):
    """(lot DH, étape 4, K2.5 des assemblages — décision du bureau du 16/12/2026, « Somme sans sa valeur ») Le
    développement d'une INTERACTION (``LIMITE`` : sa dernière ligne compare une somme sans unité à sa limite), marqué
    pour la note SANS les taux par le contrat du gabarit A3 (``acier/note_a3/developpement.py``) :

    - la somme (la ligne qui porte le symbole et la valeur de l'Ed de la dernière ligne) : ``SubSomme`` — sa formule et
      sa substitution, puis la relation du MOTEUR à sa limite (« ≤ 1 ») ; ses termes qui sont des rapports, écrits en
      QUOTIENT (``sans_taux.en_quotient`` : « max(12,3/45,2 + … ; …) », un max de rapports s'écrit max des quotients) ;
    - les rapports qu'elle reprend (de proche en proche, par symbole et valeur : ΣEC3, ΣEN, βN, βV) : ``SubRapport`` —
      formule et substitution, sans valeur ; un rapport déjà marqué par son moteur (βN, βV, qui reprennent les taux de
      leurs chapitres) garde son quotient ;
    - une interaction dont la ligne de la somme n'est écrite que par son taux (les éclisses : « η = |VEd|/Veff,Rd ») :
      la somme que seule la note sans les taux écrit (``SubSomme.seulement_sans``), sa formule et sa substitution ;
    - ``Interaction`` : la somme, sa limite et la comparaison du MOTEUR (``c.ok``) — la dernière ligne « Σ ≤ 1 : OK »,
      au récapitulatif « Σ » et « 1 ».
    La note AVEC les taux ne change pas d'un caractère (chaque ligne marquée y est la ligne d'avant). Une vérification
    qui n'est pas une interaction : rendue telle quelle."""
    f = dev.fin
    if f.rd.nom != LIMITE or (c.unit or "") != "-":
        return dev
    somme = f.ed.nom
    par_valeur = {}                    # (symbole, valeur) → indice de la ligne sans unité qui la calcule
    for i, s in enumerate(dev.lignes):
        if _sans_unite(s):
            par_valeur.setdefault((s.nom, s.res), i)
    i_somme = next((i for i, s in enumerate(dev.lignes) if _sans_unite(s) and s.nom == somme and ES.egal(s.res, c.Ed)),
                   None)
    rapports, pile = set(), [i_somme] if i_somme is not None else []
    while pile:                                         # les rapports que la somme reprend, de proche en proche
        for v in dev.lignes[pile.pop()].vals.values():
            j = par_valeur.get((v[0], v[1]))
            if j is not None and j not in rapports and j != i_somme:
                rapports.add(j)
                pile.append(j)
    quotients, lignes = {}, []
    for i, s in enumerate(dev.lignes):
        if i != i_somme and i not in rapports:
            lignes.append(s)
            continue
        q = {k: quotients[(v[0], v[1])] for k, v in s.vals.items() if (v[0], v[1]) in quotients}
        champs = (s.nom, s.template, s.vals, s.res, s.unit, s.nd, getattr(s, "lit", ""))
        if i == i_somme:
            m = D_A3.SubSomme(*champs, sans=ST.en_quotient(s, q) if q else None)
        elif isinstance(s, D_A3.SubRapport):
            m = s
        else:
            m = D_A3.SubRapport(*champs, sans=ST.en_quotient(s, q) if q else None)
        quotients[(s.nom, s.res)] = m.sans if m.sans is not None else m
        lignes.append(m)
    if i_somme is None and f.eta.template and set(f.eta.vals) != {"Ed", "Rd"}:
        # la somme écrite par le seul taux (les éclisses) : la note sans les taux l'écrit, sans sa valeur
        lignes.append(D_A3.SubSomme(somme, f.eta.template, dict(f.eta.vals), c.Ed, "", 3, seulement_sans=True))
    inter = D_A3.Interaction(somme, D_A3.resultat_a3(f.rd), bool(c.ok))
    return replace(dev, lignes=lignes, interaction=inter)


def developpement(T, R, c):
    """Le développement que la note imprime pour la vérification active ``c`` (la SOURCE UNIQUE de la note et de ses
    contrôles, tests/test_note_a3.py et tests/test_note_a3_substitutions.py) : celui du moteur du type, l'Ed saisi
    écrit tel que saisi (R10, ``ed_saisi_ecrit``), une interaction marquée pour la note sans les taux (K2.5,
    ``interaction_sans``)."""
    return marquer(T.developpement.developpement(R, c), c)


def marquer(dev, c):
    """Le développement ``dev`` de ``c`` tel que la note l'imprime (``developpement``)."""
    return interaction_sans(ed_saisi_ecrit(dev, c), c)


def bloc(T, R, c, sans, dev):
    """Le chapitre d'une vérification active ``c`` : titre court (``synthese.court``), référence (« [EC + COMP] »
    quand la règle n'est pas de l'EN seule), taux par la règle de l'écran du site, développement du moteur. Quand une pince ou la
    géométrie gouverne (le bandeau la nomme), aucune vérification ne « décide »."""
    ref = T.ref(c.ref) + ("" if getattr(c, "nat", "EC") == "EC" else "  [" + c.nat + "]")
    b = CO.bloc(dev, c.key, vocabulaire(T.synthese.court(c)), ref, c.eta, c.ok, sans,
                gouverne=c is R.gov and not TA.pince_gouverne(R) and not TA.alerte_gouverne(R))
    b.detail = c.key in getattr(T.synthese, "DETAIL_SEUL", ())
    return b


def groupes(T, R, sans, devs=None):
    """Les chapitres des vérifications ACTIVES, groupés par élément physique (``c.grp``) dans l'ordre de
    ``synthese.ELEMENTS`` — un élément qu'elle ne nomme pas vient ensuite, dans l'ordre du moteur. ``devs`` : leurs développements."""
    ordre = [g for g, _court in T.synthese.ELEMENTS]
    par = {}
    for c in R.checks:
        if c.active:
            par.setdefault(c.grp, []).append(bloc(T, R, c, sans, devs[c.key] if devs else developpement(T, R, c)))
    noms = [g for g in ordre if g in par] + [g for g in par if g not in ordre]
    return [Groupe(groupe(T.titre_groupe(R, g) if T.titre_groupe else g), par[g]) for g in noms]


def geometrie(T, R, devs):
    """Les distances que le moteur calcule (``developpement.geometrie`` du type) et que la note LIT : dans une formule, dans une autre
    distance gardée, ou au tableau des pinces."""
    def terme(nom, valeur, *_):
        return nom.split(" (")[0], valeur
    lus = {terme(*v) for dev in devs for s in D_A3.substitutions(dev) for v in s.vals.values()}
    gardees = []
    for s in reversed(getattr(T.developpement, "geometrie", lambda R: [])(R)):
        nom = terme(s.nom, s.res)
        if nom in lus or any(nom[0].removesuffix(",min") in x.lab and x.val == s.res for x in R.dist):
            lus |= {terme(*v) for v in s.vals.values()}
            gardees.insert(0, s)
    return gardees


def bornes(x):
    """(02/01/2027) Le minimum et le maximum d'une distance, calcul compris (les règles de ``moteur_commun.pinces``, d0 et t relus de
    leurs résultats) : « 1,2 × 22 = 26,4 » ; « min(14 × 8,5 ; 200) = 119 » d'un entraxe, « 4 × 10 + 40 = 80 » d'une pince exposée."""
    n = lambda v: ES.nombre(v, 1)
    mini = f"{n(x.kmin)} × {n(x.min / x.kmin)} = {n(x.min)}"
    if x.max is None:
        return mini, "—"
    if x.rule.startswith("e"):
        return mini, f"4 × {n((x.max - 40) / 4)} + 40 = {n(x.max)}"
    return mini, f"min(14 × {n(x.max / 14) if x.max < 200 else 't'} ; 200) = {n(x.max)}"


def pinces(R, libelles=None):
    """Le Tableau 3.3 : les distances que le moteur contrôle (``R.dist``), avec leurs bornes et leur verdict."""
    if not R.dist:
        return None
    lib = libelles or {}
    return Tableau(["Distance", "valeur", "min = k·d0", "max", ""],
                   [[vocabulaire(lib.get(x.id, x.lab)), ES.nombre(x.val, 1), *bornes(x), ST.verdict(x.ok)] for x in R.dist],
                   droite=(1, 2, 3, 4), largeurs=[0.45, 0.08, 0.145, 0.245, 0.08], etat=[x.ok for x in R.dist])


def chapitres(T, R, sans=False, distances=()):
    """Les premiers chapitres : « Limites » (chapitre 1), « Pinces et entraxes », la vérification géométrique du Tableau 3.3, quand le
    moteur en contrôle — les ``distances`` qu'il calcule, puis le tableau —, puis les données propres au type (``T.donnees``)."""
    out = [CO.chapitre_limites(T.developpement.limites(R))]
    if R.dist:
        out.append(CO.chapitre_tableau("pinces", TITRE_PINCES, REF_PINCES, pinces(R, T.pinces), R.dist_ok))
        out[-1].lignes[:0] = [CO.ligne(s) for s in distances]
    if T.donnees:
        out += T.donnees(R, sans)
    return out


def informations(T, R, sans):
    """Les derniers chapitres, sans verdict : ce que la conclusion ou les hypothèses citent (``developpement.informations`` du type)."""
    return CO.informations([Bloc(cle=cle, titre=titre, ref=ref, eta=None, ok=None, ou=vocabulaire(ou),
                                 lignes=CO.lignes(SimpleNamespace(lignes=lignes), sans))
                            for cle, titre, ref, ou, lignes in getattr(T.developpement, "informations", lambda R: [])(R)])


def composition(T, R, sans=False):
    """Ce que la note calcule, dans l'ordre où elle l'imprime : (premiers chapitres, groupes des vérifications) — numérotés, renvois écrits,
    chaque calcul avant celui qui le reprend (``composer.ranger``)."""
    devs = {c.key: developpement(T, R, c) for c in R.checks if c.active}
    gr = CO.reunir(groupes(T, R, sans, devs))
    distances = geometrie(T, R, devs.values())
    ch = chapitres(T, R, sans, distances)
    CO.ranger(gr, devs, distances + [L.sub for L in T.developpement.limites(R)])
    gr += informations(T, R, sans)
    CO.numeroter(ch, gr, synthese=True)
    CO.renvoyer(ch, gr)
    return ch, gr


# le taux de l'assemblage : ``note_a3_verdict`` (nom gardé pour les lecteurs)
taux_max = VD.taux_max


def _vue(T, nom, R):
    """La vue ``nom`` des schémas de ``T``, pour la colonne du dessin : COTÉE (``lvl`` 1, les cotations principales de l'écran), à la
    taille de texte ``fs`` (mm de la scène ; 0 : celle de l'écran) que le gabarit choisit pour l'imprimer à 7 pt ; l'effort et les
    lettres dessus (``note_a3_donnees.vue``)."""
    opt = T.schemas.options_rapport()
    return lambda fs: PL.sur_gris(DO.vue(nom, PL.dessin_note(getattr(T.schemas, nom)(R, replace(opt, lvl=1, fs_force=fs))), R))


def page(T, R, doc_meta):
    """La ``Page`` A3 d'un assemblage du type ``T``."""
    sans = ST.sans_taux(doc_meta)
    note_type = T.note(R, doc_meta, "toutes")                 # le bandeau du type (son ``note.py``), réemployé…
    conclusion = VD.conclusion(T, note_type, R, sans)         # (ses alertes, lues avant que le bandeau ne les rende)
    note_type.DECIMALES_ELEMENTS = DECIMALES                  # … ses taux à une décimale, par la règle des chapitres…
    note_type.taux = lambda eta, nd, ok=True: pct_vu(eta, ok, nd)
    note_type.taux_assemblage = lambda: VD.taux_max(R)        # … le taux et la dimensionnante de l'ASSEMBLAGE…
    dim_type = note_type.dimensionnant
    note_type.dimensionnant = lambda: VD.dimensionnant_bandeau(T, R, dim_type())
    note_type.alertes_bandeau = lambda R_: []                 # … ses alertes dans la conclusion, nommées une fois…
    note_type.lignes_a_verifier = lambda R_: []
    entete = note_type.entete
    note_type.entete = lambda R_: tuple(vocabulaire(x) for x in entete(R_))
    note_type.texte_libre = lambda txt: VD.bandeau_libre(T, R, txt, sans)   # … et, sans les taux, ses seuils en fraction
    ch, gr = composition(T, R, sans)
    return Page(
        titre=T.titre, bandeau=note_type.bandeau, conclusion=conclusion,
        vues=[Vue(titre, _vue(T, f, R)) for titre, f in (T.vues or VUES)],
        dessinateur=PL.DessinateurSchemas(T.peindre),
        hypotheses=[ST.masquer(h, sans) for h in T.hypotheses(R)],
        chapitres=ch, groupes=gr, recap=CO.recap(gr, sans, synthese=True),
        recap_fin=VD.recap_fin(R, next((b.numero for b in ch if b.cle == "pinces"), None)),
        pied=[T.legende, PL.notations(T.notations)], doc=doc_meta,
        synthese=True, donnees=DO.tableau(note_type.entete(R)))

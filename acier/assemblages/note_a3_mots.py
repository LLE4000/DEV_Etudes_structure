# -*- coding: utf-8 -*-
"""La note de calcul A3 des assemblages — les MOTS (une responsabilité : un vocabulaire et des hypothèses sobres).

Relecture NA3 du 13/12/2026 (« pas de blabla, aucune répétition d'une même information ») :

- un VOCABULAIRE unique pour les huit types (et l'unité des contraintes, N/mm²) : la poutre PORTÉE et la poutre
  PORTEUSE — l'écran et le moteur disent
  aussi « secondaire » et « principale » ; dans une même note, la même poutre s'appelait « Poutre portée » dans les
  limites et « POUTRE SECONDAIRE » dans le titre de son groupe. ``vocabulaire`` l'applique aux textes que la note
  reprend du moteur ou de la note A4 (titres, en-tête, hypothèses, alertes) ; les ``developpement.py``, que seule la
  note lit, l'écrivent eux-mêmes ;
- des HYPOTHÈSES qui ne répètent pas le calcul : les segments de la note A4 (``segments_hypotheses`` de chaque type)
  sans les coefficients partiels que le chapitre des limites imprime (γM0, γM2, γM2,net) ni les valeurs que les
  chapitres calculent (« MS = VEd·z + |MEd| = 6,25 kNm », « Iw/I = 0,071 », « Aeff = 1294 cm² », « ΣT = 39 kN ») —
  l'hypothèse garde son modèle, le chiffre reste à son chapitre. La note A4 garde les siennes."""
import re

from acier.note_a3.composer import signe
from acier.assemblages.note_kit import empaqueter_au_mieux

# (le terme du moteur ou de l'écran, celui de la note A3) — la casse de chaque forme est écrite
VOCABULAIRE = (("Poutre principale", "Poutre porteuse"), ("poutre principale", "poutre porteuse"),
               ("POUTRE PRINCIPALE", "POUTRE PORTEUSE"), ("Poutre secondaire", "Poutre portée"),
               ("poutre secondaire", "poutre portée"), ("POUTRE SECONDAIRE", "POUTRE PORTÉE"),
               # les contraintes en N/mm² dans toute l'A3 (le kit écrit ainsi les résultats : developpement.unite)
               (" MPa", " N/mm²"))
# l'en-tête du bandeau (« Principale HEA 400 S355 | Secondaire HEA 300 S355 · grugée ») : le nom en tête d'un segment
_ENTETE = re.compile(r"(^|\|\s*)(Principale|Secondaire)(?= )")
# le titre d'un groupe (l'élément physique du moteur) : la platine d'about porte son nom entier dans les deux variantes
GROUPES = {"Platine": "Platine d'about"}


def vocabulaire(t):
    """``t`` avec le vocabulaire de la note A3 (``VOCABULAIRE``) et le signe moins typographique d'un nombre
    (« (-200 ; -200) », « NEd -150,0 kN » de l'en-tête : ``composer.signe``)."""
    if not t:
        return t
    for a, b in VOCABULAIRE:
        t = t.replace(a, b)
    return signe(_ENTETE.sub(lambda m: m.group(1) + {"Principale": "Porteuse", "Secondaire": "Portée"}[m.group(2)], t))


def groupe(g):
    """Le titre d'un groupe dans la note A3."""
    return vocabulaire(GROUPES.get(g, g))


# les coefficients partiels que le chapitre 1 (« Limites ») imprime déjà : « γM0 1,00 (ANB) », « γM2 1,25 (boulons,
# soudures, sections nettes) », « γM2,net 1,10 (nettes) »
_GAMMA_DES_LIMITES = re.compile(r"γM(?:0|2|2,net) [\d,]+(?: \([^)]*\))?")
# les valeurs que les chapitres calculent : le segment garde son modèle, sans le chiffre
_VALEURS_DU_CALCUL = ((re.compile(r"(MS = VEd·z \+ \|MEd\|) = [\d  ,]+ kNm"), r"\1"),
                      (re.compile(r" \(Iw/I = [\d,]+\)"), ""),
                      (re.compile(r" : c = [\d  ,]+ mm, Aeff = [\d  ,]+ cm², fjd = [\d,]+ MPa"), ""),
                      (re.compile(r", ΣT = [\d  ,]+ kN"), ""))


def _sobre(forme):
    """Une forme d'un segment d'hypothèse sans ce que la note imprime ailleurs ; "" s'il n'en reste rien."""
    if forme.startswith("γ"):
        forme = " · ".join(p for p in forme.split(" · ") if not _GAMMA_DES_LIMITES.fullmatch(p.strip()))
    for motif, par in _VALEURS_DU_CALCUL:
        forme = motif.sub(par, forme)
    return vocabulaire(forme.strip())


def segments_sobres(segments):
    """Les segments d'hypothèses de la note A4 (une forme, ou un tuple de formes de la plus longue à la plus courte)
    sans répétition du calcul (``_sobre``)."""
    out = []
    for s in segments:
        formes = s if isinstance(s, tuple) else (s,)
        formes = tuple(dict.fromkeys(f for f in (_sobre(x) for x in formes) if f))
        if formes:
            out.append(formes if len(formes) > 1 else formes[0])
    return out


def hypotheses(segments_hypotheses, une_fois=None):
    """Les hypothèses de la note A3 d'un type : ses segments (``segments_hypotheses(R)``) rendus sobres, empaquetés
    comme ceux de sa note A4 (trois lignes de 110 caractères au plus quand les formes courtes y tiennent)."""
    return lambda R: empaqueter_au_mieux(segments_sobres(segments_hypotheses(R)), n_max=3, larg=110, une_fois=une_fois)

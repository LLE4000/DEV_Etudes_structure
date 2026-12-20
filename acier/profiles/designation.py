# -*- coding: utf-8 -*-
"""L'ÉCRITURE d'une désignation de profilé (lot DH, K4.7 ; décision du bureau du 17/12/2026).

Le catalogue nomme ses profilés comme les tables des fabricants, au point et à la lettre x (« CHS 88.9x4 »,
« HD 260x54.1 », « RHS 50x25x2.5 (froid) ») : ce nom est une CLÉ (le catalogue, les fichiers enregistrés, les menus la
gardent). L'écran et la note l'ÉCRIVENT à la française : ``ecrite(nom)`` —
- « . » entre deux chiffres → « , » (« 88.9 » → « 88,9 ») ;
- « x » entre deux chiffres → « × » (« 260x54 » → « 260×54 »).
Rien d'autre ne bouge : « IPE 300 », « HE 300 A », « HL 1000 AA », « IPE A 80 » s'écrivent tels quels ; un tube nommé
« Tube Ø48.3x3.2 » s'écrit « Tube Ø48,3×3,2 » ; un PRS (« PRS 425x200x8x12.5 ») « PRS 425×200×8×12,5 ».

Elle ne reçoit qu'un NOM DE PROFILÉ (du catalogue ou d'un PRS) — jamais un message, jamais un boulon : « M20 8.8 »
y deviendrait « M20 8,8 », alors que la classe d'un boulon se lit « huit-huit » et s'écrit au point
(``tests/test_designation.py`` vérifie qu'aucun appelant ne lui en passe un).

Bibliothèque standard seule : le module tourne dans le navigateur (l'écran) et dans la note. Import DIRECT
(``from acier.profiles.designation import ecrite``) : ``acier/profiles/__init__.py`` ne le réexporte pas."""
import re

_POINT = re.compile(r"(?<=\d)\.(?=\d)")
_FOIS = re.compile(r"(?<=\d)x(?=\d)")


def ecrite(nom: str) -> str:
    """Le nom d'un profilé tel que l'écran et la note l'écrivent : « CHS 88.9x4 » → « CHS 88,9×4 »."""
    return _FOIS.sub("×", _POINT.sub(",", str(nom)))

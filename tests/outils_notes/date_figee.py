# -*- coding: utf-8 -*-
"""La DATE FIGÉE du corpus des notes (lot DH, G1 ; constat de relecture du 16/12/2026) : « aujourd'hui » vaut
``sources.DATE_FIXE`` pour la SONDE (les suites jouées) comme pour le RENDU — écrit une fois, ici.

Pourquoi les deux : une note ne dépend pas du jour (le rendu), et l'IDENTITÉ d'un document non plus — elle est l'empreinte
de ses entrées (``sonde.relever``) ; une suite qui passe « aujourd'hui » à un générateur (une date, ou une date écrite
« 16/12/2026 » par le code du site) changerait l'empreinte, donc le nom du document, chaque jour.

À importer AVANT tout module du dépôt (ils lisent la date figée) : ``date_figee.poser()``."""
import datetime as _dt

from outils_notes.sources import DATE_FIXE

_A, _M, _J = DATE_FIXE
DATE0, INSTANT0 = _dt.date, _dt.datetime          # les vraies classes (avant ``poser``)


class Jour(DATE0):
    @classmethod
    def today(cls):
        return cls(_A, _M, _J)


class Instant(INSTANT0):
    @classmethod
    def today(cls):
        return cls(_A, _M, _J, 12, 0, 0)

    @classmethod
    def now(cls, tz=None):
        return cls(_A, _M, _J, 12, 0, 0, tzinfo=tz)


def poser():
    """« Aujourd'hui » devient la date figée pour tout ce qui sera importé ensuite."""
    _dt.date, _dt.datetime = Jour, Instant


def fige(v):
    """Une date passée à un générateur (« aujourd'hui ») devient la date figée du corpus."""
    if isinstance(v, INSTANT0):
        return Instant(_A, _M, _J, 12, 0, 0)
    if isinstance(v, DATE0):
        return Jour(_A, _M, _J)
    return v

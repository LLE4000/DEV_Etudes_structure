# -*- coding: utf-8 -*-
"""Lire une note A3 d'assemblage — l'outil des suites des modules (29/12/2026, migration vers le seul site, étape 5 :
chacune lisait la note A4 de son module, que le site n'imprimait plus et qui est retirée).

``lire(N3, R, infos)`` génère la note que le site imprime (``<paquet>.note_a3.generer_note``) et rend ce qu'une suite
en contrôle : le texte de chaque page, ce que le générateur dit avoir imprimé, le format des pages."""
import pymupdf

A3_PAYSAGE = (1190.55, 841.89)                  # points (420 × 297 mm)
TITRE_PLAN = "PLAN DE PRINCIPE"


class NoteLue:
    """Une note A3 lue.

    - ``pages`` : le texte de chaque page, dans l'ordre de lecture de ses blocs (pymupdf — ``pdftotext -layout``
      entrelace les colonnes d'une page A3) ; ``calc`` : les pages de calcul en UNE ligne (espaces réduits) ;
      ``plan`` : la dernière page, le plan de principe ;
    - ``rendu`` : ce que le générateur a imprimé (``note.pages``, ``note.chapitres_imprimes``, ``plan.echelle``,
      ``plan.disposition``) ; ``avertissements`` : ses débordements ;
    - ``formats`` : (largeur, hauteur) de chaque page, en points."""

    def __init__(self, octets, rendu, avertissements):
        self.octets, self.rendu, self.avertissements = octets, rendu, list(avertissements)
        with pymupdf.open(stream=octets, filetype="pdf") as d:
            self.pages = [p.get_text().replace("\xa0", " ") for p in d]
            self.formats = [(p.rect.width, p.rect.height) for p in d]
        self.calc = " ".join(" ".join(self.pages[:-1]).split())
        self.plan = self.pages[-1]

    @property
    def chapitres(self):
        """Les clés des chapitres imprimés (celles des vérifications du moteur, « limites », « pinces », …)."""
        return {x[1] for x in self.rendu.note.chapitres_imprimes}

    def defauts(self):
        """Ce qui manque à la FORME de la note, en clair ([] : rien) : des pages de calcul puis UN plan de principe,
        à son échelle normalisée et dans sa disposition, tout en A3 paysage, sans débordement."""
        d = []
        if self.avertissements:
            d.append("débordement : " + str(self.avertissements[:2]))
        if self.rendu.note.pages < 1 or len(self.pages) != self.rendu.note.pages + 1:
            d.append(f"{len(self.pages)} pages pour {self.rendu.note.pages} de calcul")
        if TITRE_PLAN not in self.plan or TITRE_PLAN in " ".join(self.pages[:-1]):
            d.append("le plan de principe n'est pas la dernière page, seule")
        if not self.rendu.plan.echelle or not self.rendu.plan.disposition:
            d.append(f"échelle {self.rendu.plan.echelle!r}, disposition {self.rendu.plan.disposition!r}")
        if any(abs(w - A3_PAYSAGE[0]) > 1 or abs(h - A3_PAYSAGE[1]) > 1 for w, h in self.formats):
            d.append("format : " + str(self.formats[:2]))
        return d


def lire(N3, R, infos=None):
    """La note A3 de ``R`` par le générateur ``N3`` (le module ``note_a3`` du paquet), lue."""
    octets = N3.generer_note(R, infos or {})
    return NoteLue(octets, N3.dernier_rendu, N3.derniers_avertissements)

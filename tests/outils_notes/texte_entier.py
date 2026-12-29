# -*- coding: utf-8 -*-
"""Le TEXTE ENTIER d'un caractère lu (lot DH, étape 3, P0 — décision D8 b du 17/12/2026).

Les gardes du point décimal et des notes sans les taux JUGENT les lignes du PDF telles que l'œil les lit
(``lecture_pdf.lignes``) ; elles IDENTIFIENT une faute par son CONTEXTE dans le TEXTE ENTIER auquel elle appartient —
jamais par la ligne lue. La ligne lue change dès qu'un repli déplace un mot (une faute d'une autre correction devenait
« nouvelle » et son ancienne ligne « disparue » : 285 entrées du point et 84 des notes sans les taux renommées sur 467
notes re-rendues, sans qu'aucune faute ne change — vérification du plan de l'étape 3), et elle peut joindre deux
colonnes posées sur la même ligne.

Le texte entier d'un caractère lu, par le RELEVÉ du document (``ndc_pdf.releve_textes`` : les textes posés, les lignes
posées, les replis — ``replis.py`` relie de la même façon les lignes d'un repli à ce qui est posé) :
1. un texte posé qui est une ligne d'un repli POSÉ EN TEXTE (``replis.POSES_EN_TEXTE`` : ``Doc.wrap``, la formule
   repliée d'un en-tête de tableau A3, la légende des fondations de grue, le bandeau de la note A4) : les lignes du
   repli RECOLLÉES, une espace entre deux (``Doc.wrap`` ne coupe que sur l'espace) ;
2. un texte posé d'une ligne RICHE ou d'une FORMULE (``riche.dessiner``, ``riche.formule_calee`` : un jeton, un glyphe
   composé) : les lignes de son repli recollées, telles que l'œil les lit (``juge_coupures.visible`` : sans le balisage
   « $…$ ») — la ligne seule quand elle n'a pas de repli (``riche.texte`` sur une ligne, ``riche.ajuster``) ;
3. un texte posé d'un seul tenant hors de tout repli (``fonts.draw_text`` : une case, une étiquette, une cote) : ce
   texte ;
4. une ligne d'un ``Paragraph`` de reportlab (un filet : plus aucun générateur n'en pose depuis le 29/12/2026) quand la ligne
   lue EST une ligne du paragraphe : ses lignes recollées ;
5. sinon, le morceau du PDF écrit d'un trait qui porte le caractère (l'étiquette de ``lecture_pdf``).
La SORTE (``SORTES``) est dite pour les comptes ; elle n'entre pas dans l'identité d'une faute. Une faute dont aucune
source ne se lit serait identifiée par la LIGNE LUE (``LIGNE_LUE``, jamais vu au corpus) : les deux suites la comptent
et rougissent.

Un repli déplace un mot d'une ligne à l'autre : le texte entier ne change pas, la place du caractère dans ce texte non
plus — l'identité d'une faute ne dépend plus des coupures (la garde des coupures, elle, les juge).

Rien d'autre que la bibliothèque standard."""
import collections

from outils_notes.juge_coupures import visible
from outils_notes.replis import POSES_EN_TEXTE

SORTES = ("repli posé en texte", "ligne riche", "formule", "texte posé", "paragraphe", "morceau du PDF")
LIGNE_LUE = "ligne lue (aucune autre source)"
_TOL_BASE = 0.75             # (× la taille) un jeton d'une ligne riche : sa ligne de base, indices et exposants compris


def normal(s):
    """Les blancs d'un texte comme la lecture les écrit (une espace ; une insécable en est une : ``str.split``)."""
    return " ".join(s.split())


def place_normale(t, k):
    """La place du caractère ``t[k]`` (pas une espace) dans ``normal(t)``."""
    n, blanc, vu = 0, False, False
    for x, c in enumerate(t):
        if c.isspace():
            blanc = vu
            continue
        if blanc:
            n += 1
            blanc = False
        if x == k:
            return n
        n += 1
        vu = True
    return n


def carte(ln, E):
    """Pour chaque caractère de la ligne lue ``ln`` : (étiquette, rang dans son texte), ou None (une espace). None si
    la ligne ne se reconstruit pas à partir de ses étiquettes (jamais vu)."""
    t = ln[4]
    out = [None] * len(t)
    p = 0
    for j in ln[5]:
        for k, c in enumerate(E[j]["texte"]):
            if c.isspace():
                continue
            while p < len(t) and t[p] == " ":
                p += 1
            if p >= len(t) or t[p] != c:
                return None
            out[p] = (j, k)
            p += 1
    return out


class Textes:
    """Les textes entiers d'un document du corpus (``corpus.Document`` : son relevé et sa lecture)."""

    def __init__(self, doc):
        rel = doc.releve
        self.textes = rel.get("textes") or []
        self.replis = rel.get("replis") or []
        # 1. les lignes des replis posés en texte : texte → [(repli, rang)]
        self._lignes_repli = collections.defaultdict(list)
        # 4. les lignes des paragraphes (reportlab) : texte normalisé → [(repli, rang)]
        self._lignes_para = collections.defaultdict(list)
        for k, rp in enumerate(self.replis):
            if rp["sorte"] in POSES_EN_TEXTE:
                for i, a in enumerate(rp["lignes"]):
                    self._lignes_repli[a].append((k, i))
            elif rp["sorte"] == "paragraphe":
                for i, a in enumerate(rp["lignes"]):
                    self._lignes_para[normal(a)].append((k, i))
        # les textes posés, par page et par origine arrondie (y vers le haut, comme le relevé)
        self._par_origine = collections.defaultdict(list)
        self._par_page = collections.defaultdict(list)
        for q, t in enumerate(self.textes):
            self._par_origine[(t[0], round(t[1]), round(t[2]))].append(q)
            self._par_page[t[0]].append(q)
        # 2. les lignes riches et les formules posées, par page
        self._lignes_posees = collections.defaultdict(list)
        for li in rel.get("lignes") or ():
            if li.get("sorte") in ("riche", "formule"):
                self._lignes_posees[li["page"]].append(li)
        self._cartes, self._jetons, self._entiers = {}, {}, {}
        self.sortes = collections.Counter()

    # ------------------------------------------------------------------ le texte entier d'un repli
    def repli(self, k):
        """(texte entier du repli ``k``, début de chaque ligne dans ce texte) : ses lignes recollées — telles que posées
        (repli posé en texte), telles que l'œil les lit (riche, formule : ``visible``), aux blancs de la lecture
        (paragraphe)."""
        if k not in self._entiers:
            rp = self.replis[k]
            if rp["sorte"] in ("riche", "formule"):
                ls = [visible(x) for x in rp["lignes"]]
            elif rp["sorte"] == "paragraphe":
                ls = [normal(x) for x in rp["lignes"]]
            else:
                ls = list(rp["lignes"])
            debuts, n = [], 0
            for x in ls:
                debuts.append(n)
                n += len(x) + 1
            self._entiers[k] = (" ".join(ls), debuts)
        return self._entiers[k]

    def place_dans_repli(self, k, i, d):
        """La place, dans le texte entier du repli ``k``, du caractère ``d`` de sa ligne ``i`` telle que le relevé
        l'écrit (balisage compris)."""
        w, debuts = self.repli(k)
        brut = self.replis[k]["lignes"][i]
        if self.replis[k]["sorte"] in ("riche", "formule"):
            return debuts[i] + len(visible(brut[:d]))
        if self.replis[k]["sorte"] == "paragraphe":
            return debuts[i] + place_normale(brut, d)
        return debuts[i] + d

    # ------------------------------------------------------------------ le texte posé d'une étiquette
    def _poses(self, page, e, H):
        """Les textes posés qui FONT l'étiquette ``e`` (lecture) : le premier à son origine, puis ceux qui la continuent
        dans l'ordre du relevé (un repli de police, un indice collé) — [(indice, début dans le texte de l'étiquette)]."""
        ox, oy = e["origine"]
        te = e["texte"]
        cands = []
        for dx in (0, -1, 1):
            for dy in (0, -1, 1):
                for q in self._par_origine.get((page, round(ox) + dx, round(H - oy) + dy), ()):
                    t = self.textes[q]
                    if abs(t[1] - ox) < 0.8 and abs((H - t[2]) - oy) < 0.8 and t[5] and te.startswith(t[5][:1]):
                        cands.append(q)
        if not cands:
            return []
        cands.sort(key=lambda q: (not te.startswith(self.textes[q][5]), q))
        q = cands[0]
        out, debut = [(q, 0)], len(self.textes[q][5])
        while debut < len(te) and q + 1 < len(self.textes) and self.textes[q + 1][0] == page:
            q += 1
            s = self.textes[q][5]
            if not s or not te.startswith(s, debut):
                break
            out.append((q, debut))
            debut += len(s)
        return out

    # ------------------------------------------------------------------ 1. un repli posé en texte
    def _repli_en_texte(self, q, d):
        """(texte entier, place) du caractère ``d`` du texte posé ``q`` quand il est une ligne d'un repli posé en texte."""
        cands = self._lignes_repli.get(self.textes[q][5])
        if not cands:
            return None
        vus = {}
        for k, i in cands:
            w, _debuts = self.repli(k)
            vus.setdefault((w, self.place_dans_repli(k, i, d)), (k, i))
        if len(vus) > 1:                        # (la même ligne dans deux textes différents : celui dont une voisine
            t = self.textes[q]                  #  est posée juste au-dessus ou au-dessous)
            for cle, (k, i) in vus.items():
                ls = self.replis[k]["lignes"]
                voisines = ([ls[i - 1]] if i else []) + ([ls[i + 1]] if i + 1 < len(ls) else [])
                if any(self.textes[r][5] == v and abs(self.textes[r][1] - t[1]) < 0.6
                       and 0.5 * t[3] <= abs(self.textes[r][2] - t[2]) <= 2.6 * t[3]
                       for v in voisines for r in self._par_page[t[0]]):
                    return cle
        return next(iter(vus))

    # ------------------------------------------------------------------ 2. une ligne riche ou une formule
    def _ligne_posee(self, q):
        """La ligne riche (ou formule) posée dont le texte posé ``q`` est un jeton : celle de même ligne de base qui
        commence le plus près à sa gauche."""
        t = self.textes[q]
        best = None
        for li in self._lignes_posees.get(t[0], ()):
            if abs(li["y"] - t[2]) <= _TOL_BASE * max(li["taille"], t[3]) and li["x"] <= t[1] + 0.5:
                if best is None or li["x"] > best["x"]:
                    best = li
        return best

    def _jetons_de(self, li):
        """{texte posé: début dans le texte visible de la ligne ``li``} : ses jetons (les textes posés de sa ligne de
        base, de sa gauche à la ligne posée suivante), alignés dans l'ordre sur ce que l'œil lit (``visible``)."""
        cle = id(li)
        if cle in self._jetons:
            return self._jetons[cle][1]
        v = visible(li["texte"])
        tol = _TOL_BASE * li["taille"]
        fin = min((x["x"] for x in self._lignes_posees.get(li["page"], ())
                   if x is not li and abs(x["y"] - li["y"]) <= tol and x["x"] > li["x"] + 0.5), default=float("inf"))
        qs = sorted((q for q in self._par_page[li["page"]]
                     if abs(self.textes[q][2] - li["y"]) <= _TOL_BASE * max(li["taille"], self.textes[q][3])
                     and li["x"] - 0.5 <= self.textes[q][1] < fin - 0.5),
                    key=lambda q: (round(self.textes[q][1], 2), q))
        out, cur = {}, 0
        for q in qs:
            s = self.textes[q][5]
            if not s.strip():
                continue
            k = v.find(s, cur)
            if k < 0:
                k = v.find(s)
                if k < 0:
                    continue
            else:
                cur = k + len(s)
            out[q] = k
        self._jetons[cle] = (li, out)                    # (la ligne gardée : son identité ne resservira pas)
        return out

    def _riche(self, q, li, d):
        jets = self._jetons_de(li)
        if q not in jets:
            return None
        v = visible(li["texte"])
        k, i = li.get("repli"), li.get("rang")
        if k is not None and i is not None and 0 <= k < len(self.replis) and i < len(self.replis[k]["lignes"]) \
                and self.replis[k]["lignes"][i] == li["texte"]:
            w, debuts = self.repli(k)
            return w, debuts[i] + jets[q] + d
        return v, jets[q] + d

    # ------------------------------------------------------------------ le texte entier d'un caractère lu
    def _carte(self, page, ln):
        cle = (page["n"], id(ln))
        if cle not in self._cartes:
            self._cartes[cle] = (ln, carte(ln, page["etiquettes"]))     # (la ligne gardée : son identité ne resservira pas)
        return self._cartes[cle][1]

    def entier(self, page, ln, i):
        """(texte entier, place du caractère ``i`` de la ligne lue ``ln`` dans ce texte, sorte) — ``page`` : la page lue
        (``doc.lecture[n]``)."""
        cm = self._carte(page, ln)
        if cm is None or cm[i] is None:
            self.sortes[LIGNE_LUE] += 1
            return ln[4], i, LIGNE_LUE
        j, k = cm[i]
        e = page["etiquettes"][j]
        q, d = None, 0
        for qq, debut in self._poses(page["n"], e, page["h"]):
            if debut <= k < debut + len(self.textes[qq][5]):
                q, d = qq, k - debut
        if q is not None:
            r = self._repli_en_texte(q, d)
            if r is not None:
                return self._dit(r, SORTES[0])
            li = self._ligne_posee(q)
            if li is not None:
                r = self._riche(q, li, d)
                if r is not None:
                    return self._dit(r, SORTES[1] if li["sorte"] == "riche" else SORTES[2])
            return self._dit((self.textes[q][5], d), SORTES[3])
        para = self._lignes_para.get(ln[4])
        if para:
            k_, i_ = para[0]
            w, debuts = self.repli(k_)
            return self._dit((w, debuts[i_] + i), SORTES[4])
        return self._dit((normal(e["texte"]), place_normale(e["texte"], k)), SORTES[5])

    def _dit(self, r, sorte):
        self.sortes[sorte] += 1
        return r[0], r[1], sorte

    def cartouche(self, page, ln, i):
        """Le caractère ``i`` de la ligne lue ``ln`` est-il écrit dans le CARTOUCHE (la zone de son étiquette) ?"""
        cm = self._carte(page, ln)
        if cm is None or cm[i] is None:
            return any(page["etiquettes"][j]["zone"] == "cartouche" for j in ln[5])
        return page["etiquettes"][cm[i][0]]["zone"] == "cartouche"

    def zone(self, page, ln, i):
        """La zone de l'étiquette qui porte le caractère ``i`` de la ligne lue ``ln`` (« dessin », « cartouche »,
        « calcul ») ; None quand la ligne ne se reconstruit pas ou que le caractère est une espace."""
        cm = self._carte(page, ln)
        return None if cm is None or cm[i] is None else page["etiquettes"][cm[i][0]]["zone"]

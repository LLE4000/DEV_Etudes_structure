# -*- coding: utf-8 -*-
"""Le module « Rigidité du sol » du site : une note de FONDATIONS (chacune avec sa méthode : sondage CPT, profil saisi,
k = q / w, théories comparées, abaque des sols, plat en béton), les champs de saisie, l'import d'un essai (fichier GEF,
CSV, TXT ou tableau collé), le résultat (k encadré et zoné à encoder dans SCIA), les fenêtres de calcul et les dessins —
rendus en fragments HTML.

Le calcul est celui du moteur ``sol`` (sol/rigidite.py, extrait de l'écran Streamlit modules/rigidite_sol.py v5.0 dont
il reproduit chaque nombre — tests/test_sol_moteur.py). Ce fichier MET EN FORME : il ne calcule rien, sinon la
substitution des valeurs dans les formules affichées (contrôlée par tests/test_api_web_sol.py).

Une note : ``{"version": 1, "fondations": [fondation, …], "actif": 0}`` ; une fondation est celle du moteur (voir la
docstring de sol/rigidite.py), plus ``trace`` : l'indice du sondage dessiné (le menu « Sondage » des graphiques de
l'écran Streamlit).

L'écran est l'établi COMPACT (api_web/etabli_compact.py, la mise en forme des poutres — 12/11/2026) : à gauche la ligne
de la fondation ouverte (son nom, la liste, copier, supprimer) et ses rubriques en accordéon — « Fondation » (la méthode
et ce qu'elle demande : la semelle et sa charge, ou les champs du mode), « Sondages » et un sondage par rubrique, puis
les rubriques secondaires (options de calcul, fiche mémo) ; au centre les vues sous leur
en-tête technique ; à droite la tête, le k en grand, puis des blocs — « À encoder dans SCIA », « Zonage de la dalle »,
ou celui de la méthode. k n'est pas VÉRIFIÉ, il est calculé : une ligne dit une valeur, jamais un taux.

Ce fichier tient l'ÉTAT de la note, ce qu'une saisie écrit, le calcul et la réponse du module ; les mots et les nombres sont
dans api_web/sol_mots.py, l'essai importé dans sol_essais.py, le cadre Données dans sol_saisie.py, les résultats des six
méthodes dans sol_resultat.py.
"""
import copy
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from sol import cotes as CO
from sol import qc_seul as Q
from sol import rigidite as R

from . import commun as C
from . import dessin_sol as DS
from . import elements as EL
from . import etabli_compact as E
from . import sol_essais as SE
from . import sol_mots as SM
from . import sol_resultat as SR
from . import sol_saisie as SS

MODULE = "sol"
PAGE = "rigidite-sol"
GENRE = E.Genre("Fondations", "la fondation", "cette fondation", "une fondation")
# (25/12/2026, charte E27) l'avertissement de pré-dimensionnement, en TROIS phrases nommées : à l'écran, ce qu'il est et à
# quoi se référer restent lus ; le pourquoi (les corrélations) se replie sous « Hypothèses et limites ». ``PIED`` — la phrase
# entière, celle de la page de résultats que reprend le Générateur SAF — en reste la somme : une seule source.
PIED_QUOI = "Valeurs de pré-dimensionnement."
PIED_POURQUOI = ("Les modules déduits d'un CPT sont des corrélations : elles divergent d'un facteur 2 à 4 selon les auteurs, d'où "
                 "l'encadrement systématique.")
PIED_RENVOI = "Se référer au rapport géotechnique et à l'EN 1997 pour le dimensionnement final."
PIED = f"{PIED_QUOI} {PIED_POURQUOI} {PIED_RENVOI}"
PROPRES = ("trace", "qc_seul", "ouverte", "cotes")     # ce que le SITE ajoute à la fondation du moteur (qui ne les relit pas)
FACULTATIVES = ("modules",)    # (lot DH, D9 a) ce qu'il y ajoute quand il le faut : la nature des modules (``_relire_modules``)


# ------------------------------------------------------------------ l'état de la note : des fondations
def _fondation(nom: str) -> Dict:
    f = R.nouvelle_fondation(nom)
    f["trace"] = 0
    f["qc_seul"] = {"a_bas": Q.A_BAS, "a_haut": Q.A_HAUT}
    f["ouverte"] = None
    f["cotes"] = _cotes_neuves()
    return f


def _cotes_neuves() -> Dict:
    """L'assise en COTE, telle qu'une note neuve la porte : éteinte. ``assise`` : la cote de l'assise (None tant qu'elle n'a
    jamais été posée) ; ``terrains`` : la cote du terrain de chaque sondage, par son identifiant ; ``attente`` : celle
    qu'un tableau de laboratoire collé a donnée pour un essai qui attend d'être versé."""
    return {"actif": False, "assise": None, "terrains": {}, "attente": {}}


def _refuser_hors_borne(cle: str, v, nom: str = "") -> None:
    """UN champ hors de ses bornes, dit dans l'écriture du site (voir ``_refuser_hors_bornes``) ; ``nom`` : celui d'un champ qui
    emprunte les bornes d'un autre (le module HAUT d'une couche, celles de son module)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        return
    nom, (lo, hi) = nom or R.NOMS_CHAMPS.get(cle, cle), R.BORNES.get(cle, (None, None))
    if abs(v) > R.VRAISEMBLANCE:
        raise ValueError(f"{nom} : hors de toute vraisemblance, au plus {C.saisie(R.VRAISEMBLANCE)} dans l'unité du champ (saisi : {SM._saisi(v)})")
    if lo is not None and v < lo:
        raise ValueError(f"{nom} : au moins {C.saisie(lo)} (saisi : {SM._saisi(v)})")
    if hi is not None and v > hi:
        raise ValueError(f"{nom} : au plus {C.saisie(hi)} (saisi : {SM._saisi(v)})")


def _refuser_hors_bornes(f: Dict) -> None:
    """Les bornes des champs, dites AVANT le moteur (lot DH, étape 5, reliquat 57) : ``sol/rigidite.py`` les refuse lui-même, dans
    l'écriture de Python (« Largeur B : au moins 0,2 (saisi : -20) ») — son fichier ne change pas ; l'écran relit SES bornes, SES
    noms et SON plafond (``R.BORNES``, ``R.NOMS_CHAMPS``, ``R.VRAISEMBLANCE``) dans l'ordre où il les relit, et le dit dans
    l'écriture du site (« saisi : −20,5 »). Ce qui n'est pas un nombre reste au moteur. tests/test_api_web_sol.py lie les deux
    refus, champ par champ."""
    lire = _refuser_hors_borne
    for k in ("B", "L", "D", "q", "nappe", "nu"):
        lire(k, f.get(k))
    for s in f.get("sondages") if isinstance(f.get("sondages"), list) else []:
        s = s if isinstance(s, dict) else {}
        for c in s.get("couches") if isinstance(s.get("couches"), list) else []:
            for k in ("h", "qc", "rf", "M", "gamma"):
                lire(f"couche.{k}", c.get(k) if isinstance(c, dict) else None)
        imp = s.get("import") if isinstance(s.get("import"), dict) else {}
        for k in ("nappe", "seuil", "h_min"):
            lire(f"import.{k}", imp.get(k))
    for bloc in ("rapide", "theories", "abaque", "plat"):
        for k, v in (f.get(bloc) if isinstance(f.get(bloc), dict) else {}).items():
            lire(f"{bloc}.{k}", v)
    a = f.get("qc_seul") if isinstance(f.get("qc_seul"), dict) else {}
    for k, nom in RAPPORTS_QC:
        v = a.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and not Q.A_MIN <= v <= Q.A_MAX:
            raise ValueError(f"{nom} : entre {C.saisie(Q.A_MIN)} et {C.saisie(Q.A_MAX)} (saisi : {SM._saisi(v)})")


RAPPORTS_QC = (("a_bas", "Module bas / qc"), ("a_haut", "Module haut / qc"))   # les deux rapports M / qc d'un essai sans frottement


def _lire_cote(v, nom: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"{nom} : nombre attendu")
    if abs(float(v)) > SM.COTE_MAX:
        raise ValueError(f"{nom} : entre {C.saisie(-SM.COTE_MAX)} et {C.saisie(SM.COTE_MAX)} m (saisi : {SM._saisi(v)})")
    return round(float(v), 3)


def _relire_cotes(k, g: Dict) -> Dict:
    """Les cotes relues pour la fondation ``g`` (déjà relue par le moteur) : des nombres, et seulement pour des sondages
    qui existent — un terrain en attente, seulement si son essai attend encore. En cote, CHAQUE sondage a son terrain :
    celui qui n'en a pas reçoit celui du premier qui en a un, sinon la cote qui garde la profondeur de la fondation."""
    k = k if isinstance(k, dict) else {}
    ids = [str(s["id"]) for s in g["sondages"]]
    out = _cotes_neuves()
    out["actif"] = k.get("actif") is True
    if k.get("assise") is not None:
        out["assise"] = _lire_cote(k["assise"], "Cote de l'assise")
    for cle, nom in (("terrains", "Cote du terrain"), ("attente", "Cote du terrain")):
        d = k.get(cle) if isinstance(k.get(cle), dict) else {}
        out[cle] = {i: _lire_cote(d[i], nom) for i in ids if d.get(i) is not None}
    en_attente = {str(s["id"]) for s in g["sondages"] if s["import"] is not None}
    out["attente"] = {i: v for i, v in out["attente"].items() if i in en_attente}
    if out["actif"]:
        if out["assise"] is None:
            connus = [out["terrains"][i] for i in ids if i in out["terrains"]]
            out["assise"] = round((connus[0] if connus else 0.0) - g["D"], 3)
        defaut = next((out["terrains"][i] for i in ids if i in out["terrains"]), round(out["assise"] + g["D"], 3))
        for i in ids:
            out["terrains"].setdefault(i, defaut)
    return out


def nouvel_etat() -> Dict:
    return {"version": 1, "fondations": [_fondation("F1")], "actif": 0}


def _relire(f) -> Dict:
    """Une fondation relue par le moteur (bornes de l'écran, types connus…), puis ce que le site y ajoute : ``trace``
    ramené à un sondage existant ; ``qc_seul``, les deux rapports M / qc d'un essai sans frottement (1,5 et 2,25 pour une
    note d'avant) ; ``ouverte``, la couche dépliée dans la liste — [sondage, couche] si elle existe, sinon aucune."""
    if not isinstance(f, dict):
        raise ValueError("une fondation doit être un objet")
    t = f.get("trace", 0)
    _refuser_hors_bornes(f)
    g = R.normaliser({k: v for k, v in f.items() if k not in PROPRES and k not in FACULTATIVES})
    t = int(t) if isinstance(t, (int, float)) and not isinstance(t, bool) else 0
    g["trace"] = min(max(0, t), len(g["sondages"]) - 1)
    q = f.get("qc_seul") if isinstance(f.get("qc_seul"), dict) else {}
    g["qc_seul"] = {k: Q.lire_a(q.get(k, defaut), nom) for (k, nom), defaut in zip(RAPPORTS_QC, (Q.A_BAS, Q.A_HAUT))}
    o = f.get("ouverte")
    g["ouverte"] = None
    if (isinstance(o, (list, tuple)) and len(o) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in o)
            and 0 <= o[0] < len(g["sondages"]) and 0 <= o[1] < len(g["sondages"][o[0]]["couches"])):
        g["ouverte"] = [o[0], o[1]]
    g["cotes"] = _relire_cotes(f.get("cotes"), g)
    mods = _relire_modules(f.get("modules"), g)
    if mods:
        g["modules"] = mods
    return g


def _relire_modules(m, g: Dict) -> Dict:
    """{id du sondage : [True si le module de la couche est SAISI, …]} : les seules listes valides (de la longueur des
    couches) qui diffèrent de la nature par défaut."""
    m = m if isinstance(m, dict) else {}
    out = {}
    for s in g["sondages"]:
        v = m.get(str(s["id"]))
        if (isinstance(v, list) and len(v) == len(s["couches"]) and all(isinstance(x, bool) for x in v)
                and v != SM._natures_par_defaut(s)):
            out[str(s["id"])] = list(v)
    return out


def _hors_sol(f: Dict) -> List[Dict]:
    """Les sondages dont le terrain est SOUS la cote de l'assise : la fondation n'y serait pas dans le sol."""
    k = f["cotes"]
    if not k["actif"]:
        return []
    return [s for s in f["sondages"] if SM._terrain(f, s) is not None and CO.profondeur(SM._terrain(f, s), k["assise"]) is None]


LECTURE = 2            # la lecture d'un tableau collé (sol/lecture.py) : à relever quand sa règle change


def _relire_colles(brut: Dict, f: Dict) -> None:
    """Un essai collé et encore EN ATTENTE dans une note enregistrée est gardé avec son texte : s'il a été lu par une version d'avant
    (l'unité écrite y était effacée), il se relit, une fois ; ce que la lecture refuse aujourd'hui ne reste pas en attente — le
    refus s'écrit sous la zone de collage."""
    for avant, s in zip(brut["sondages"], f["sondages"]):
        imp = s["import"]
        if imp is None or imp["origine"] != "colle" or not s["colle"].strip():
            continue
        imp["lecture"] = LECTURE
        if avant["import"].get("lecture") == LECTURE:
            continue
        try:
            neuf = SE._lire_colle(s["colle"], imp["nom"], imp["nappe"])
        except ValueError:
            s["import"] = None
            f["cotes"]["attente"].pop(str(s["id"]), None)
            continue
        if neuf["points"] != imp["points"]:
            s["import"] = dict(neuf, lecture=LECTURE)
            SE._terrain_colle(f, s, s["colle"])


def normaliser(etat: Dict) -> Dict:
    """L'état reçu (navigateur, fichier .stab) relu par le moteur ; une fondation illisible lève une erreur claire."""
    fs = etat.get("fondations") if isinstance(etat, dict) else None
    if not fs:
        return nouvel_etat()
    if not isinstance(fs, list):
        raise ValueError("note abîmée : la liste des fondations est illisible")
    out = {"version": 1, "fondations": [_relire(f) for f in fs]}
    for brut, f in zip(fs, out["fondations"]):
        _relire_colles(brut, f)
    out["actif"] = EL.rang(etat.get("actif"), out["fondations"])
    return out


def gerer_elements(etat: Dict, action: str, index: Optional[int] = None) -> None:
    """Les fondations de la note : en ouvrir une, en ajouter, en copier une (``index`` ; sans : l'ouverte — la copie
    s'insère juste après), en supprimer une (jamais la dernière)."""
    EL.gerer(etat, "fondations", action, index, lambda fs: _fondation(f"F{len(fs) + 1}"), "Fondation")


# ------------------------------------------------------------------ la saisie
NOMBRES = {"B", "L", "D", "q", "nappe", "nu"}
CASES = {"nappe_active", "q_net"}
BLOCS = {"rapide", "theories", "abaque", "plat"}
CHAMPS_COUCHE = {"h", "qc", "rf", "M", "gamma"}
REGLAGES_IMPORT = {"nappe", "seuil", "h_min"}


def _nombre(valeur) -> float:
    x = C.lire_nombre(valeur)
    if x is None:
        raise ValueError(f"nombre illisible : « {valeur} »")
    return x


def _entier(valeur) -> int:
    x = _nombre(valeur)
    if x != int(x):
        raise ValueError(f"nombre entier attendu : « {valeur} »")
    return int(x)


def _case(valeur) -> bool:
    if isinstance(valeur, bool):
        return valeur
    if valeur in ("true", "1", 1):
        return True
    if valeur in ("false", "0", 0, "", None):
        return False
    raise ValueError("case : vrai ou faux attendu")


def modifier(etat: Dict, chemin: Sequence, valeur) -> Optional[str]:
    """Écrit une saisie dans la fondation ouverte, avec les effets de bord de l'écran Streamlit (le type d'une couche
    préremplit qc, Rf, M et γ ; « Remplir le tableau » reporte la nappe sur la fondation…). Le moteur relit la fondation :
    une valeur hors des bornes de l'écran est REFUSÉE avec un message (Streamlit la ramenait à la borne sans le dire) et la
    fondation reste intacte. Les boutons passent par le même chemin (« sondages/+ », « sondages/0/copie »,
    « sondages/0/import/valider »…)."""
    i = etat["actif"]
    f = etat["fondations"][i]
    avant = copy.deepcopy(f)
    ch = [int(c) if isinstance(c, str) and c.isdigit() else c for c in chemin]
    try:
        msg = _ecrire(f, ch, valeur)
        if msg:
            etat["fondations"][i] = avant
            return msg
        etat["fondations"][i] = _relire(f)
    except ValueError as e:
        etat["fondations"][i] = avant
        return f"Saisie refusée : {e}"
    # (un chemin ou une valeur forgés : le texte Python — « list index out of range », « unhashable type » — n'est pas un
    #  message ; audit du 28/11/2026, SOL-E02)
    except IndexError:
        etat["fondations"][i] = avant
        return "Saisie refusée : sondage ou couche inconnu"
    except KeyError:
        etat["fondations"][i] = avant
        return "Saisie refusée : champ inconnu"
    except TypeError:
        etat["fondations"][i] = avant
        return "Saisie refusée : valeur illisible"
    return None


def _ecrire(f: Dict, ch: List, valeur) -> Optional[str]:
    k0 = ch[0]
    if ch == ["nom"]:
        f["nom"] = str(valeur or "")
    elif ch == ["mode"]:
        if valeur not in R.LIBELLES_MODES:
            return f"Méthode inconnue : « {valeur} »"
        f["mode"] = valeur
    elif ch == ["critere"]:
        f["critere"] = _entier(valeur)
    elif ch == ["position"]:
        f["position"] = str(valeur)
    elif ch == ["trace"]:
        t = _entier(valeur)
        if not 0 <= t < len(f["sondages"]):
            return "Sondage inconnu"
        f["trace"] = t
    elif ch == ["ouverte"]:
        # la couche DÉPLIÉE de la liste (une seule à la fois) : « sondage/couche » ; la même une seconde fois, ou rien : repliée
        texte = str(valeur if valeur is not None else "").strip()
        if not texte:
            f["ouverte"] = None
            return None
        a, _, b = texte.partition("/")
        o = [_entier(a), _entier(b)]
        if not (0 <= o[0] < len(f["sondages"]) and 0 <= o[1] < len(f["sondages"][o[0]]["couches"])):
            return "Couche inconnue"
        f["ouverte"] = None if f.get("ouverte") == o else o
    elif len(ch) == 2 and k0 == "qc_seul" and ch[1] in ("a_bas", "a_haut"):
        f["qc_seul"][ch[1]] = _nombre(valeur)
    elif ch == ["cotes", "mode"]:
        # « sous le terrain » ou « en cote » ; la première fois, _relire pose l'assise à la cote qui GARDE la profondeur saisie
        if valeur not in ("profondeur", "cote"):
            return "Assise : « sous le terrain » ou « en cote »"
        f["cotes"]["actif"] = valeur == "cote"
    elif ch == ["cotes", "assise"]:
        f["cotes"]["assise"] = _nombre(valeur)
    elif len(ch) == 3 and ch[:2] == ["cotes", "terrains"]:
        if str(ch[2]) not in {str(s["id"]) for s in f["sondages"]}:
            return "Sondage inconnu"
        f["cotes"]["terrains"][str(ch[2])] = _nombre(valeur)
    elif len(ch) == 1 and k0 in NOMBRES:
        f[k0] = _nombre(valeur)
    elif len(ch) == 1 and k0 in CASES:
        f[k0] = _case(valeur)
    elif len(ch) == 2 and k0 in BLOCS and ch[1] in f[k0]:
        f[k0][ch[1]] = _case(valeur) if isinstance(f[k0][ch[1]], bool) else _nombre(valeur)
    elif k0 == "sondages":
        return _ecrire_sondage(f, ch[1:], valeur)
    else:
        return f"Champ inconnu : {'/'.join(map(str, ch))}"
    return None


def _ecrire_sondage(f: Dict, ch: List, valeur) -> Optional[str]:
    if ch == ["+"]:
        R.ajouter_sondage(f)
        return None
    i = ch[0]
    s = f["sondages"][i]
    reste = ch[1:]
    if reste == ["-"]:
        if not R.supprimer_sondage(f, i):
            return "Il faut au moins un sondage"
        if f["trace"] > i or f["trace"] >= len(f["sondages"]):
            f["trace"] = max(0, f["trace"] - 1)
        f["ouverte"] = None
    elif reste == ["copie"]:
        R.copier_sondage(f, i)
        if str(s["id"]) in f["cotes"]["terrains"]:                # la copie part du même terrain
            f["cotes"]["terrains"][str(f["sondages"][-1]["id"])] = f["cotes"]["terrains"][str(s["id"])]
    elif reste == ["nom"]:
        s["nom"] = str(valeur or "")
    elif reste == ["redecouper"]:
        # l'essai GARDÉ du sondage (ses mesures) revient à l'aperçu : ses réglages se revoient, et « Remplir le tableau »
        # le redécoupe pour la fondation du moment. « Abandonner » laisse les couches telles quelles.
        if not s["points"]:
            return "Ce sondage n'a pas d'essai à redécouper"
        s["import"] = SE._regler_qc_seul({
            "nom": s["nom"] or "CPT", "source": s["source"], "points": [list(x) for x in s["points"]],
            "avertissements": SE._avis_mesures(s["points"]),
            "nappe": float(s["nappe"] if s["nappe"] is not None else f["nappe"]), "seuil": R.IMPORT_DEFAUT["seuil"],
            "h_min": R.IMPORT_DEFAUT["h_min"], "origine": "fichier"})
        s["colle"] = ""
    elif reste == ["fichier"]:
        if not isinstance(valeur, dict) or "texte" not in valeur:
            return "Fichier illisible"
        nom_f = str(valeur.get("nom") or "essai")
        try:
            imp = SE._lire_fichier(nom_f, str(valeur["texte"]), f["nappe"])
        except ValueError as e:
            # le classeur d'un laboratoire enregistré en CSV ou TXT : l'analyseur de l'écran n'en reconnaît pas l'en-tête
            # (« D ; TAW / DNG ; qc ; Qt ») ; sa colonne de cotes le fait reconnaître
            if not Q.preparer_colle(str(valeur["texte"]))["reconnu"]:
                return f"Lecture impossible : {SM._dit(e)}"
            try:
                imp = SE._lire_colle(str(valeur["texte"]), re.sub(r"\.[^.]+$", "", nom_f) or "essai", f["nappe"])
            except ValueError as e2:                             # (la raison du tableau reconnu : une unité inconnue…)
                return f"Lecture impossible : {SM._dit(e2)}"
            imp["origine"] = "fichier"
            imp["source"] = imp["source"].replace("Tableau collé", "Tableau du laboratoire")
        s["import"] = imp
        s["colle"] = ""
        SE._terrain_colle(f, s, valeur["texte"])
    elif reste == ["colle"]:
        texte = str(valeur or "")
        if texte == s["colle"]:
            return None
        s["colle"] = texte
        en_attente = s["import"] is not None and s["import"].get("origine") == "colle"
        if not texte.strip():
            if en_attente:
                s["import"] = None
                f["cotes"]["attente"].pop(str(s["id"]), None)
            return None
        try:
            s["import"] = dict(SE._lire_colle(texte, s["nom"] or "Tableau", f["nappe"]), lecture=LECTURE)
            SE._terrain_colle(f, s, texte)
        except ValueError:
            if en_attente:
                s["import"] = None                       # l'erreur s'affiche sous la zone, le texte est gardé
                f["cotes"]["attente"].pop(str(s["id"]), None)
    elif reste and reste[0] == "import":
        imp = s["import"]
        if imp is None:
            return "Aucun essai en attente"
        if reste[1:] == ["valider"]:
            try:
                (SE._valider_qc_seul if SE._sans_fs(imp["points"]) else SE._valider_fs)(f, i)
            except ValueError as e:
                return f"Import impossible : {SM._dit(e)}"
            f["trace"] = i
            f["ouverte"] = None
        elif reste[1:] == ["annuler"]:
            if imp.get("origine") == "colle":
                s["colle"] = ""
            s["import"] = None
            f["cotes"]["attente"].pop(str(s["id"]), None)
        elif len(reste) == 2 and reste[1] in REGLAGES_IMPORT:
            imp[reste[1]] = _nombre(valeur)
        else:
            return "Réglage d'import inconnu"
    elif reste and reste[0] == "couches":
        if reste[1:] == ["+"]:
            nat = SM._natures(f, s)
            R.ajouter_couche(s)
            SM._fixer_natures(f, s, nat + [True])                   # son module sera tapé
            f["ouverte"] = [i, len(s["couches"]) - 1]            # la couche neuve s'ouvre : elle est à remplir
            return None
        j = reste[1]
        c = s["couches"][j]
        if reste[2:] == ["-"]:
            nat = SM._natures(f, s)
            if not R.supprimer_couche(s, j):
                return "Il faut au moins une couche"
            SM._fixer_natures(f, s, nat[:j] + nat[j + 1:])
            f["ouverte"] = None
        elif reste[2:] == ["type"]:
            if valeur not in R.TYPES:
                return f"Type de sol inconnu : « {valeur} »"
            R.appliquer_type(c, valeur)
        elif reste[2:] == ["prudent"]:
            # « M = 1,5 × qc » d'un geste : la valeur prudente des rapports de sondage belges (sol/qc_seul.A_BAS)
            m = Q.module_prudent(c.get("qc"))
            if m is None:
                return "Module prudent : saisir d'abord la pointe qc de la couche"
            c["M"] = round(m, 3)
            SM._fixer_natures(f, s, [x if k != j else False for k, x in enumerate(SM._natures(f, s))])   # M = 1,5 × qc : CALCULÉ
        elif reste[2:] == ["organique"]:
            # « M = 0,5 à 0,7 × qc » d'un geste : l'argile organique et la tourbe des rapports de sondage belges
            # (sol/qc_seul.A_ORGANIQUE) — la corrélation d'un essai à frottement y rend plusieurs fois plus
            q = float(c.get("qc") or 0.0)
            if q <= 0:
                return "Module d'un sol organique : saisir d'abord la pointe qc de la couche"
            nat = SM._natures(f, s)
            c["M"], c["M_haut"] = round(Q.A_ORGANIQUE[0] * q, 3), round(Q.A_ORGANIQUE[1] * q, 3)
            SM._fixer_natures(f, s, [x if k != j else False for k, x in enumerate(nat)])
        elif reste[2:] == ["M_haut"]:
            # la borne haute du module, saisie à la main (vide : pas d'encadrement) — jusque-là elle ne venait que d'un import
            # (27/12/2026, réunion de l'étape 5 — règles du signe et de la façon de Python) ses bornes sont celles du module, dites
            # ici d'abord : le moteur les redisait « saisi : -20,5 », « saisi : 1,23457e+06 »
            v = C.lire_auto(valeur)
            _refuser_hors_borne("couche.M", v, "Module haut")
            c["M_haut"] = None if v is None else R.lire_nombre(v, "couche.M", "Module haut")
        elif len(reste) == 3 and reste[2] in CHAMPS_COUCHE:
            c[reste[2]] = _nombre(valeur)
            if reste[2] == "M":
                SM._fixer_natures(f, s, [x if k != j else True for k, x in enumerate(SM._natures(f, s))])     # tapé : SAISI
        else:
            return "Champ de couche inconnu"
    else:
        return "Champ de sondage inconnu"
    return None


def choisir_section(etat: Dict, role: str, nom: str) -> None:
    """Pas de sélecteur dans ce module (aucun choix dans un catalogue à dimensionner) : sans effet."""
    return None


def selecteur(etat: Dict, role: str, familles=None, froid: bool = True) -> str:
    """Pas de sélecteur dans ce module : une liste vide, au format de la brique commune."""
    return C.selecteur(role, "Sans objet", "aucun choix dans un catalogue", "", [], 0, "")


def _sur_k_calcules(res: Dict) -> Dict:
    """Le résultat du moteur, l'enveloppe et le zonage lus sur les seuls k calculés (second audit du 23/12/2026). Le moteur ne
    compte à part que les couches sans module : un sondage qui s'arrête au-dessus de l'assise, ou dont la pression nette est
    nulle, sortait de l'« Enveloppe tous sondages » sans être nommé, et son zéro ouvrait chaque zone (« 0,00–22,64 »).
    Un k dont seule la borne HAUTE se calcule — le module M d'une couche effacé, son « module haut » resté — n'est pas calculé :
    ses deux bornes valent zéro (« 0,00–2,83 » se lisait comme une raideur, et ouvrait l'enveloppe)."""
    def deux(d, bas, haut):
        return d if d[bas] > 0 else dict(d, **{haut: 0.0})

    res = dict(res, scia=[deux(x, "k_bas", "k_haut") for x in res["scia"]],
               resultats=[dict(deux(r, "k_bas", "k_haut"), zones={p: deux(z, "k_bas_MNm3", "k_haut_MNm3") for p, z in r["zones"].items()}) for r in res["resultats"]])
    lus, m, env = SR._k_lus(res, res["position"]), len(res["resultats"]) + len(res["ecartes"]), None
    if lus:
        ks = [r["zones"][res["position"]][b] for b in ("k_bas_MNm3", "k_haut_MNm3") for r in lus]
        unique = max(ks) - min(ks) <= 1e-6
        env = {"libelle": "Enveloppe tous sondages" if len(lus) == m else f"Enveloppe des {len(lus)} sondages calculés sur {m}",
               "unique": unique, "k_min": ks[0] if unique else min(ks), "k_max": ks[0] if unique else max(ks)}
    zones = []
    for z in res["zonage"]:
        ks = [r["zones"][z["position"]] for r in SR._k_lus(res, z["position"])]
        zones.append(dict(z, k_bas=min((k["k_bas_MNm3"] for k in ks), default=0.0), k_haut=max((k["k_haut_MNm3"] for k in ks), default=0.0)))
    return dict(res, enveloppe=env, zonage=zones)


def _graves(f: Dict, res: Dict) -> List[Dict]:
    """LES messages graves d'un calcul de profil — ce qui met ses k en doute — en UNE liste, que lisent le niveau de la note,
    la colonne des résultats et ce qu'un autre module reprend (second audit du 23/12/2026 : chaque lecteur avait la sienne, et
    quatre causes sur huit y manquaient). Chacun : ``messages`` [(HTML, grave)] de l'écran ; ``reserve``, la même chose en une
    phrase de texte simple ; ``annexe`` : à redire dans la page reprise, dont aucune ligne ne le montre ; ``a_completer`` : la
    note l'est."""
    rs = res["resultats"]
    lus = SR._k_lus(res, f["position"])
    calcules = {r["index"] for r in lus}
    out = []

    def grave(messages, reserve="", annexe=True, a_completer=True):
        out.append({"messages": messages, "reserve": reserve, "annexe": annexe, "a_completer": a_completer})

    couvre = f" Les valeurs ci-dessous ne couvrent que {C.compte(len(lus), 'sondage')} sur {len(rs) + len(res['ecartes'])}." if lus else ""
    for s in _hors_sol(f):
        grave([(f"{C.esc(s['nom'])} : son terrain (cote {SM._c(SM._terrain(f, s))}) est SOUS l'assise (cote {SM._c(f['cotes']['assise'])}). "
                "Vérifier les deux cotes dans « Fondation » : ce sondage est calculé comme une fondation posée en surface.", True)],
              f"{s['nom']} : terrain sous l'assise.")
    if res["ecartes"]:
        noms = ", ".join(res["ecartes"])
        grave([(f"{C.esc(noms)} n'entre pas dans les résultats : aucune couche ne porte de module M.{couvre}", True)],
              f"{noms} n'entre pas dans les résultats : aucune couche ne porte de module M.")
    # (le moteur juge une couche sans module au CENTRE ; à l'angle, la diffusion descend moins bas : k peut y être calculé)
    for ou, noms in ((" au centre", {True}), ("", {False})):
        sans_module = [r for r in rs if "incomplet" in r["convergence"] and (r["index"] in calcules) in noms]
        if sans_module:
            grave([(f"{C.esc(r['nom'])} : k non calculable{ou}. {SM._conv(r['convergence'])}. Une couche sans module ne peut pas être "
                    "traitée comme incompressible — ce serait l'hypothèse la plus favorable possible, et elle surestime k. "
                    "Compléter la colonne M de cette couche.", True) for r in sans_module],
                  f"k non calculable{ou} pour {', '.join(r['nom'] for r in sans_module)} (une couche sans module M sous l'assise).", annexe=False)
    for r in rs:
        if lus and r["index"] not in calcules and "incomplet" not in r["convergence"]:
            grave([(f"{C.esc(r['nom'])} : k non calculable, {SM._conv(r['convergence'])}.{couvre}", True)],
                  f"k non calculable pour {r['nom']} : {SM._texte_fr(r['convergence'])}.", annexe=False)
    if not lus and f["q_net"] and rs and all("pression nette nulle" in str(r["convergence"]) for r in rs):
        grave([("La fondation pèse moins que les terres enlevées. Dans « Fondation », choisir « Calculer en pression "
                "brute » : k sort alors en valeur basse.", True)], a_completer=False)
    if res["courts"]:
        grave(_messages_courts(res), f"Profil trop court pour {', '.join(res['courts']['noms'])} : k est surestimé.",
              a_completer=any("épuisé" in r["convergence"] for r in rs))
    for r in lus:
        s = f["sondages"][r["index"]]
        e = SE._ecart_tableau(f, s)
        if e is not None and abs(e) > SS.ECART_ALERTE:
            grave([(f"{C.esc(r['nom'])} : ces couches ne résument plus l'essai pour cette fondation, k y sort {SS._signe(e)}. "
                    "« Redécouper l'essai » les refait.", True)],
                  f"Les couches de {r['nom']} ne résument plus l'essai pour cette fondation : k y sort {SS._signe(e)}.")
        for avis in SE._avis_mesures(s["points"]):
            grave([(f"{C.esc(r['nom'])} : {avis[0].lower()}{avis[1:]}", True)], f"{r['nom']} : {avis[0].lower()}{avis[1:]}")
    return out


def _messages_courts(res: Dict) -> List[Tuple[str, bool]]:
    """Les messages d'un profil trop court (HTML, grave) : celui de l'écran Streamlit, puis les deux précisions du site."""
    co = res["courts"]
    out = [(f"Profil trop court — k surestimé. Pour {C.esc(', '.join(co['noms']))}, l'intégration s'est arrêtée à "
            f"{SM._prof(co['manque'])} m sous l'assise parce que les couches saisies s'arrêtent là, et non parce que la "
            "contrainte était devenue négligeable. Le tassement est donc tronqué et le k affiché est trop élevé — c'est "
            "un écart du mauvais côté pour les moments de la dalle. Prolonger le profil : sous une fondation de "
            f"{C.fr(co['B'], 1)} m, il faut typiquement descendre à {C.fr(co['profondeur_conseillee'], 0)} m.", True)]
    if co["profondeur_conseillee_tn"] > co["profondeur_conseillee"] + 1e-9:
        out.append((f"Précision du site : ces {C.fr(co['profondeur_conseillee'], 0)} m (2,5·B) se comptent sous l'assise ; le "
                    "profil, saisi depuis le terrain naturel, doit donc descendre à au moins D + 2,5·B = "
                    f"{C.fr(co['profondeur_conseillee_tn'], 1)} m sous le TN.", False))
    plaf = [r["nom"] for r in res["resultats"] if "plafond" in r["convergence"]]
    if plaf:
        out.append((f"Précision du site : pour {C.esc(', '.join(plaf))}, l'arrêt vient du plafond de calcul 6·B, pas de la fin "
                    "du profil saisi ; le message repris ci-dessus le dit mal.", False))
    return out


def calculer(f: Dict) -> Dict:
    """Le moteur sur une fondation, selon sa méthode ; rend ``{"mode", "res" | "x", "niveau", "k"}`` — ``k`` : (bas, haut) du
    résumé, ou None — et, pour un profil, ``graves`` (``_graves``)."""
    m = f["mode"]
    if m in ("cpt", "profil"):
        # (sol/cotes.resultats : rigidite.resultats_profil, chaque sondage à SA profondeur d'assise — à profondeurs
        #  égales, le même dictionnaire, clé pour clé : tests/test_sol_cotes.py)
        res = _sur_k_calcules(CO.resultats(f, [SM._assise(f, s) for s in f["sondages"]]))
        env, graves = res["enveloppe"], _graves(f, res)
        if not res["resultats"] or any(g["a_completer"] for g in graves):
            niv = "c"                                            # à compléter (un profil épuisé : k surestimé)
        elif env is None:
            niv = "x"
        else:
            niv = "i"
        return {"mode": m, "res": res, "graves": graves, "niveau": niv, "k": (env["k_min"], env["k_max"]) if env else None}
    if m == "rapide":
        x = R.calcul_rapide(f["rapide"]["q"], f["rapide"]["w"])
        return {"mode": m, "x": x, "niveau": "i" if x["etat"] == "ok" else "x", "k": (x["k_MNm3"], x["k_MNm3"]) if x["k_MNm3"] > 0 else None}
    if m == "theories":
        x = R.theories(**f["theories"])
        if x["L"] != x["B"]:
            # (les deux formules élastiques gardent le coefficient de forme du CARRÉ, 0,88 et 1,12, quelle que soit la longueur :
            #  dit partout où leur domaine s'écrit — docs/sol/RIGIDITE_SOL_MOTEUR.md § 5, point 9)
            x["methodes"] = [dict(y, domaine=y["domaine"] + " · semelle carrée") if y["cle"] in ("rigide", "souple") else y for y in x["methodes"]]
        return {"mode": m, "x": x, "niveau": "i" if x["etat"] == "ok" else "x", "k": (x["k_retenu"], x["k_retenu"]) if x["k_retenu"] > 0 else None}
    if m == "abaque":
        x = R.abaque(**f["abaque"])
        return {"mode": m, "x": x, "niveau": "i", "k": None}
    x = R.plat(**f["plat"])
    return {"mode": m, "x": x, "niveau": "i" if x["etat"] == "ok" else "x", "k": (x["keq"] / 1000.0, x["keq"] / 1000.0) if x["keq"] > 0 else None}


def _resume_k(f: Dict, c: Dict) -> str:
    if c["mode"] == "abaque":
        return f"abaque · B = {C.nb(f['abaque']['B'])} m"
    if not c["k"]:
        return "k non calculé"
    kb, kh = c["k"]
    nd = 0 if c["mode"] == "plat" else 2
    return f"k = {SM._plage(kb, kh, nd)} MN/m³"


def resume_note(etat: Dict, calculs: List[Dict]) -> Dict:
    """Le résumé de la NOTE : une consultation (pas de taux) ; « à compléter » ou « calcul impossible » dès qu'une
    fondation l'est, la fondation nommée."""
    niv = C.pire_niveau(x["niveau"] for x in calculs)
    i = min(range(len(calculs)), key=lambda j: (calculs[j]["niveau"] != niv, j != etat["actif"]))
    f, c = etat["fondations"][i], calculs[i]
    pos = ""
    if c["mode"] in ("cpt", "profil") and c["k"]:
        pos = f" ({SM.ST.POSITIONS[f['position']].lower()})"
    return {"taux": None, "niveau": c["niveau"], "statut": C.STATUTS[c["niveau"]][1],
            "gouvernant": f"{f.get('nom') or 'Fondation'} · {_resume_k(f, c)}{pos}"}


def elements(etat: Dict, calculs: List[Dict]) -> str:
    """Rien : les fondations de la note sont la LIGNE de l'élément, en tête de la colonne de gauche (``arbre``)."""
    return ""


def arbre(etat: Dict, c: Dict, calculs: List[Dict]) -> str:
    """La colonne de gauche COMPACTE (api_web/etabli_compact.arbre_compact, la même que la poutre) : la ligne de la
    fondation ouverte (son nom, qu'un clic modifie ; la liste des fondations de la note ; copier, supprimer), que l'écran
    pose dans l'en-tête du panneau, puis ses rubriques."""
    noms = [(g.get("nom") or f"F{i + 1}", SS._dims(g, x), False) for i, (g, x) in enumerate(zip(etat["fondations"], calculs))]
    return E.arbre(GENRE, noms, etat["actif"], SS.formulaire(SM._f(etat), c), "fondationsol", compact=True)


def resultat(etat: Dict) -> Dict:
    """Le calcul de la fondation ouverte et sa mise en forme : la tête (le nom ; la méthode et ses données), le k en grand,
    les messages graves, les blocs, les autres messages, l'avertissement de pré-dimensionnement ; les fenêtres de calcul,
    les vues sous leur en-tête technique, la colonne de gauche, le résumé de la note."""
    f = SM._f(etat)
    calculs = [calculer(g) for g in etat["fondations"]]
    c = calculs[etat["actif"]]
    replis = []
    if f["mode"] in ("cpt", "profil"):
        r = SR._resultat_profil(f, c)
        html, volets, vues = r["html"], r["volets"], SR._vues_profil(f, c)
        replis = r.get("replis", [])
        phrase = SR._phrase(f, c["res"]["parametres"])
    else:
        fn = {"rapide": SR._resultat_rapide, "theories": SR._resultat_theories, "abaque": SR._resultat_abaque, "plat": SR._resultat_plat}[f["mode"]]
        html, volets, vues, phrase = fn(f, c)
    for v in vues:
        v["entete"] = SR._entete(f, c, v, phrase)
    tete = E.tete_resultats(C.esc(f.get("nom") or "Fondation"), f"{C.esc(SM.COURTS[f['mode']])} · {phrase}")
    # (25/11/2026 : plus de cadre au pied du résultat — ``commun.infos`` ; l'avertissement de pré-dimensionnement reste le
    #  dernier message du résultat, une seule fois. 25/12/2026, charte E27 : ce qu'il est et à quoi se référer restent lus ;
    #  son pourquoi et les explications du calcul se replient dessous, sous UNE ligne — commun.hypotheses)
    pied = ""
    avis = C.message(f"<b>{PIED_QUOI}</b> {PIED_RENVOI}")
    # le statut de la NOTE (dès deux fondations) : le moins bon de ses éléments ; seule, le résultat le dit déjà
    statut = C.statut(C.pire_niveau(x["niveau"] for x in calculs)) if len(calculs) > 1 else ""
    return {"resultat": f'<div class="pbody">{tete}{html}{avis}{C.hypotheses(replis + [PIED_POURQUOI])}</div>{pied}', "volets": volets,
            "vues": vues, "phrase": "",
            "statut_html": statut, "resume": resume_note(etat, calculs), "donnees": arbre(etat, c, calculs),
            "elements": elements(etat, calculs)}


# ------------------------------------------------------------------ ce qu'un autre module REPREND d'une note (le Générateur SAF)
def page_resultats(etat: Dict) -> Dict:
    """Ce qu'un AUTRE module reprend de la fondation OUVERTE d'une note de raideur du sol — le « Générateur SAF »
    (api_web/saf.py, bloc Sol, bouton « Reprendre » : cahier des charges de la fondation de grue, § 9) : ses valeurs de k
    et sa page de résultats, en TEXTE, jointe en annexe de la note de calcul de la fondation.

        {"fondation" (son nom), "methode", "mode", "phrase" (ses données, en une ligne), "k": [bas, haut] en MN/m³ ([] : k
         n'est pas calculé — l'abaque, une couche sans module ; un profil ÉPUISÉ, lui, donne un k, surestimé), "resume"
         (« k = 8,50 à 21,30 MN/m³ »), "niveau" et "statut" (ceux de la note : « c », « À compléter »…),
         "B", "L" (le petit et le grand côté de la semelle, m), "D" (sa profondeur d'assise, m ; None en cote quand elle change
         d'un sondage à l'autre), "q" (kPa), "position" (une clé de sol.theorie.POSITIONS) : ce POUR quoi ses k sont calculés,
         en nombres (None quand la méthode n'en dit rien) — un k ne vaut que pour sa semelle,
         "blocs": [{"titre", "sous", "lignes": [[nom, détail, valeur]]}], "messages": [texte…], "reserves" (ce qui met ses k en
         doute : la phrase de chaque message grave (``_graves``), un ordre de grandeur : le Générateur SAF les dit là où l'on
         décide, audit du 28/11/2026, SAF-E10 et SAFSOL-02), "moteur" (sa version)}

    Les nombres sont ceux de la colonne des résultats, écrits par les mêmes fonctions (``_plage``, ``_k``…) ; ce sont les
    lignes de ses blocs, sans leur habillage — tests/test_api_web_saf.py lie les deux (chaque valeur de la page se lit
    dans le résultat de l'écran)."""
    etat = normaliser(etat)
    f = SM._f(etat)
    c = calculer(f)
    mode = f["mode"]
    blocs, messages, reserves = [], [], []
    semelle = dict.fromkeys(("B", "L", "D", "q", "position"))
    if mode in ("cpt", "profil"):
        res = c["res"]
        p = res["parametres"]
        phrase = SR._phrase(f, p)
        semelle.update(B=p["B"], L=p["L"], D=res["assises"][0] if len(set(res["assises"])) == 1 else None, q=p["q"], position=f["position"])
        lab = SM.ST.POSITIONS[f["position"]]
        lignes = []
        for x, r in zip(res["scia"], res["resultats"]):
            if x["k_haut"] <= 0:
                lignes.append([x["nom"], SR.SANS_K, "—"])
            else:
                lignes.append([x["nom"], SR._detail_w(f, x, r), f"{SM._plage_courte(x['k_bas'], x['k_haut'])} MN/m³"])
        if lignes:
            blocs.append({"titre": "À encoder dans SCIA", "sous": f"{lab} · k = q_net / w · paramètre de sol C_1z", "lignes": lignes})
            blocs.append({"titre": "Zonage de la dalle", "sous": "par position : le plus petit k bas et le plus grand k haut des sondages",
                          "lignes": [[z["libelle"], *SR._k_zone(z)] for z in res["zonage"]]})
        env = res["enveloppe"]
        if env and not env["unique"]:
            messages.append(SR.DEUX_BORNES)
        messages += [g["reserve"] for g in c["graves"] if g["reserve"] and g["annexe"]]
        reserves += [g["reserve"] for g in c["graves"] if g["reserve"]]
        nd = 2
    elif mode == "rapide":
        x = c["x"]
        semelle.update(q=x["q"])                       # (le tassement vient d'un autre calcul : sa semelle n'est pas saisie)
        phrase = f"q = {C.nb(x['q'])} kPa · w = {C.nb(x['w'])} mm"
        blocs.append({"titre": "Loi de Winkler", "sous": "k = q / w", "lignes": [
            ["k", f"q / w = {SM._v(x['q'])} / {SM._v(x['w'] / 1000.0, DS.SAISIE + 3)} = {C.fr(x['k_kNm3'], 0)} kN/m³", f"{SM._k(x['k_MNm3'])} MN/m³"],
            ["Tassement", f"sous q = {C.nb(x['q'])} kPa", f"{C.nb(x['w'])} mm"]]})
        messages.append("Valable si w provient d'un vrai calcul de tassement, pour cette fondation et cette charge.")
        nd = 2
    elif mode == "theories":
        t = c["x"]
        phrase = f"E = {C.nb(t['E'])} MPa · {C.nb(t['B'])} × {C.nb(t['L'])} m · ν = {C.nb(t['nu'])}"
        semelle.update(B=min(t["B"], t["L"]), L=max(t["B"], t["L"]), D=0.0, q=t["q"], position="centre")
        if c["k"]:
            blocs.append({"titre": "Valeur retenue", "sous": "tassement calculé", "lignes": [
                ["k", f"tassement {C.fr(t['tassement']['w_mm'], 1)} mm, profondeur d'influence {C.fr(t['tassement']['z_influence'], 2)} m",
                 f"{SM._k(t['k_retenu'])} MN/m³"]]})
        messages.append("Sol homogène : un ordre de grandeur, jamais la valeur retenue d'un projet.")
        reserves.append(messages[-1])
        nd = 2
    elif mode == "abaque":
        phrase = f"B = {C.nb(f['abaque']['B'])} m"
        messages.append("L'abaque des sols ne donne pas une valeur de k à reprendre.")
        nd = 2
    else:
        x = c["x"]
        phrase = f"plat {C.nb(x['B'])} × {C.nb(x['L'])} mm · α = {C.nb(x['alpha'])} · E_c = {C.nb(x['E'])} GPa"
        if c["k"]:
            blocs.append({"titre": "Raideur du contact", "sous": "compression 1D du contact : k = E / h",
                          "lignes": [["Contact", "béton et mortier en série" if x["mortier"] else "béton seul", f"{C.fr(x['keq'] / 1000.0, 0)} MN/m³"]]})
        nd = 0
    k = [round(v, nd) for v in c["k"]] if c["k"] and mode != "abaque" else []
    return {"fondation": f.get("nom") or "Fondation", "methode": SM.COURTS[mode], "mode": mode, "phrase": phrase, "k": k,
            "resume": f"k = {SM._plage(k[0], k[1], nd)} MN/m³" if k else "k non calculé", "niveau": c["niveau"],
            "statut": C.STATUTS[c["niveau"]][1], **semelle, "blocs": blocs, "messages": messages + [PIED], "reserves": reserves,
            "moteur": R.VERSION}


# ------------------------------------------------------------------ le parcours propre (api_web/parcours.py)
def _essai_demo() -> str:
    """Un essai GEF de démonstration (limon puis sable dense, nappe à 2,4 m) : le parcours l'importe."""
    lignes = []
    for k in range(1, 121):
        z = k * 0.05
        qc = 1.6 + 0.2 * (k % 3) if z < 2.5 else (9.0 + 0.6 * (k % 4) if z < 4.5 else 3.0 + 0.2 * (k % 2))
        fs = qc * (32.0 if z < 2.5 else (6.0 if z < 4.5 else 40.0))
        lignes.append(f"{z:.3f};{qc:.3f};{fs / 1000:.5f}!")
    return ("#GEFID= 1,1,0\n#COLUMN= 3\n#COLUMNINFO= 1, m, Sondeerlengte, 1\n#COLUMNINFO= 2, MPa, Conusweerstand, 2\n"
            "#COLUMNINFO= 3, MPa, Wrijvingsweerstand, 3\n#COLUMNSEPARATOR= ;\n#RECORDSEPARATOR= !\n#TESTID= CPT-DEMO\n"
            "#MEASUREMENTVAR= 14, 2.40, m, grondwaterstand\n#EOH=\n" + "\n".join(lignes) + "\n")


ESSAI_DEMO = _essai_demo()


def _essai_qc_demo(laboratoire: bool = False) -> str:
    """Un essai SANS frottement de démonstration (cône mécanique, une mesure tous les 20 cm : préforage, limon, une couche
    molle de 3,8 à 7,2 m, sable dont la pointe croît) ; ``laboratoire`` : au format du classeur d'un laboratoire belge —
    profondeur, COTE, qc, effort total, séparés par des tabulations, deux lignes d'en-tête."""
    lignes = []
    for i in range(70):
        z = 1.21 + 0.2 * i
        qc = 0.01 if i == 0 else (2.0 + 0.1 * (i % 3) if z <= 3.8 else (0.6 if z <= 7.2 else 6.0 * 1.03 ** (i - 30)))
        lignes.append(f"{z:.2f}\t{52.40 - z:.2f}\t{qc:.2f}\t{2.7 * qc:.2f}" if laboratoire else f"{z:.2f};{qc:.2f}")
    return ("D\tTAW / DNG\tqc\tQt\nm\tm\tMPa\tKN\n" if laboratoire else "") + "\n".join(lignes).replace(".", ",") + "\n"


def _essai_fs_demo(variante: str = "croit") -> str:
    """Des essais À FROTTEMENT de démonstration, collés « profondeur ; qc ; fs » au pas de 20 cm, 10 m : ``croit``, une argile
    dont la pointe croît avec la profondeur (l'écran en fait UNE couche) ; ``prefore``, une première mesure à 1,20 m ;
    ``tourbe``, 1,4 m de sol organique sous 2 m de limon, puis un sable."""
    lignes = []
    for i in range(1, 51):
        z = round(0.2 * i, 2)
        if variante == "croit":
            qc, rf = 0.6 + 0.25 * z, 4.0
        elif variante == "prefore":
            z = round(z + 1.0, 2)
            qc, rf = (2.0, 3.0) if z <= 3.0 else (9.0, 0.7)
        else:
            qc, rf = (2.5, 2.5) if z <= 2.0 else ((0.25, 9.0) if z <= 3.4 else (8.0, 0.6))
        lignes.append(f"{z:.2f};{qc:.3f};{qc * 10.0 * rf:.1f}")
    return "Profondeur (m);qc (MPa);fs (kPa)\n" + "\n".join(lignes).replace(".", ",") + "\n"


def _etat_fs(variante: str = "croit", rempli: bool = False, **fondation) -> Dict:
    """Une note où un essai à frottement de démonstration est collé (en attente), ou déjà versé au tableau (``rempli``) ;
    ``fondation`` : des champs de la fondation posés ENSUITE (une taille changée après le découpage)."""
    e = nouvel_etat()
    modifier(e, ["sondages", "0", "colle"], _essai_fs_demo(variante))
    if rempli:
        modifier(e, ["sondages", "0", "import", "valider"], 1)
    for k, v in fondation.items():
        modifier(e, [k], v)
    return e


def _etat_avec_import() -> Dict:
    e = nouvel_etat()
    modifier(e, ["sondages", "0", "fichier"], {"nom": "CPT-DEMO.gef", "texte": ESSAI_DEMO})
    return e


def _etat_qc_seul(rempli: bool = False, **fondation) -> Dict:
    """Une note où l'essai sans frottement de démonstration est collé (en attente) sous une fondation assise à 2 m (sous
    le préforage), ou déjà versé au tableau (``rempli``) ; ``fondation`` : des champs de la fondation posés ENSUITE (une
    assise déplacée après le découpage, une charge plus légère que les terres enlevées)."""
    e = nouvel_etat()
    modifier(e, ["D"], "2")
    modifier(e, ["sondages", "0", "colle"], _essai_qc_demo())
    if rempli:
        modifier(e, ["sondages", "0", "import", "valider"], 1)
    for k, v in fondation.items():
        modifier(e, [k], v)
    return e


def _etat_cote() -> Dict:
    """Une note où le tableau du laboratoire de démonstration (terrain à la cote 52,40) est versé sous une fondation assise
    à 2 m, puis l'assise passée EN COTE : elle part de 50,40."""
    e = nouvel_etat()
    modifier(e, ["D"], "2")
    modifier(e, ["sondages", "0", "colle"], _essai_qc_demo(laboratoire=True))
    modifier(e, ["sondages", "0", "import", "valider"], 1)
    modifier(e, ["cotes", "mode"], "cote")
    return e


def _etat_deux_sondages() -> Dict:
    e = nouvel_etat()
    modifier(e, ["sondages", "+"], 1)
    modifier(e, ["sondages", "1", "couches", "2", "M"], 0)
    return e


PARCOURS = [
    {"action": "modifier", "chemin": ["sondages", "0", "fichier"], "valeur": {"nom": "CPT-DEMO.gef", "texte": ESSAI_DEMO}},
    {"action": "modifier", "chemin": ["sondages", "0", "fichier"], "valeur": {"nom": "faux.gef", "texte": "pas un essai"}},
    {"action": "modifier", "chemin": ["sondages", "0", "colle"], "valeur": "0,5;2,1;30\n1,0;2,4;35\n1,5;3,0;40\n2,0;5,2;41\n2,5;6,0;44\n3,0;8,0;50\n"},
    {"action": "modifier", "chemin": ["sondages", "0", "colle"], "valeur": "rien de lisible"},
    {"action": "modifier", "chemin": ["sondages", "0", "import", "valider"], "valeur": 1, "etat": _etat_avec_import()},
    {"action": "modifier", "chemin": ["sondages", "0", "import", "annuler"], "valeur": 1, "etat": _etat_avec_import()},
    {"action": "modifier", "chemin": ["sondages", "0", "import", "seuil"], "valeur": "0.1", "etat": _etat_avec_import()},
    {"action": "modifier", "chemin": ["sondages", "0", "import", "h_min"], "valeur": "2", "etat": _etat_avec_import()},
    {"action": "modifier", "chemin": ["trace"], "valeur": "1", "etat": _etat_deux_sondages()},
    {"action": "modifier", "chemin": ["sondages", "1", "-"], "valeur": 1, "etat": _etat_deux_sondages()},
    {"action": "modifier", "chemin": ["B"], "valeur": "0,1"},
    # (03/12/2026) l'essai sans frottement, le découpage vérifié, les couches en lignes, la pression brute
    {"action": "modifier", "chemin": ["sondages", "0", "colle"], "valeur": _essai_qc_demo()},
    {"action": "modifier", "chemin": ["sondages", "0", "colle"], "valeur": _essai_qc_demo(laboratoire=True)},
    {"action": "modifier", "chemin": ["sondages", "0", "fichier"], "valeur": {"nom": "S01.csv", "texte": _essai_qc_demo(laboratoire=True).replace("\t", ";")}},
    {"action": "modifier", "chemin": ["qc_seul", "a_bas"], "valeur": "2", "etat": _etat_qc_seul()},
    {"action": "modifier", "chemin": ["qc_seul", "a_haut"], "valeur": "12", "etat": _etat_qc_seul()},
    {"action": "modifier", "chemin": ["D"], "valeur": "3,9", "etat": _etat_qc_seul()},
    {"action": "modifier", "chemin": ["sondages", "0", "import", "valider"], "valeur": 1, "etat": _etat_qc_seul()},
    {"action": "modifier", "chemin": ["sondages", "0", "import", "annuler"], "valeur": 1, "etat": _etat_qc_seul()},
    {"action": "modifier", "chemin": ["ouverte"], "valeur": "0/2", "etat": _etat_qc_seul(rempli=True)},
    {"action": "modifier", "chemin": ["sondages", "0", "couches", "2", "prudent"], "valeur": 1, "etat": _etat_qc_seul(rempli=True)},
    {"action": "modifier", "chemin": ["sondages", "0", "couches", "2", "M_haut"], "valeur": "", "etat": _etat_qc_seul(rempli=True)},
    {"action": "modifier", "chemin": ["sondages", "0", "redecouper"], "valeur": 1, "etat": _etat_qc_seul(rempli=True)},
    {"action": "modifier", "chemin": ["sondages", "0", "redecouper"], "valeur": 1, "etat": _etat_qc_seul(rempli=True, B="0,6", L="0,6", D="7")},
    {"action": "modifier", "chemin": ["sondages", "0", "redecouper"], "valeur": 1},
    {"action": "modifier", "chemin": ["ouverte"], "valeur": "0/1"},
    {"action": "modifier", "chemin": ["sondages", "0", "couches", "1", "prudent"], "valeur": 1},
    {"action": "modifier", "chemin": ["q_net"], "valeur": "false", "etat": _etat_qc_seul(rempli=True, q="10")},
    # (03/12/2026) l'essai À frottement vérifié pour la fondation : la coupe à l'assise et l'affinage, la fondation qui
    # change, le préforage, le sol organique et son geste
    {"action": "modifier", "chemin": ["sondages", "0", "colle"], "valeur": _essai_fs_demo("croit")},
    {"action": "modifier", "chemin": ["sondages", "0", "import", "valider"], "valeur": 1, "etat": _etat_fs("croit")},
    {"action": "modifier", "chemin": ["sondages", "0", "redecouper"], "valeur": 1, "etat": _etat_fs("croit", rempli=True, B="6", L="17")},
    {"action": "modifier", "chemin": ["sondages", "0", "colle"], "valeur": _essai_fs_demo("prefore")},
    {"action": "modifier", "chemin": ["sondages", "0", "import", "valider"], "valeur": 1, "etat": _etat_fs("prefore", D="0,8")},
    {"action": "modifier", "chemin": ["sondages", "0", "colle"], "valeur": _essai_fs_demo("tourbe")},
    {"action": "modifier", "chemin": ["ouverte"], "valeur": "0/2", "etat": _etat_fs("tourbe", rempli=True)},
    {"action": "modifier", "chemin": ["sondages", "0", "couches", "2", "organique"], "valeur": 1, "etat": _etat_fs("tourbe", rempli=True)},
    # (03/12/2026) l'assise saisie en COTE : le choix, la cote de l'assise, celle d'un terrain (jusque sous l'assise), le retour
    {"action": "modifier", "chemin": ["cotes", "mode"], "valeur": "cote"},
    {"action": "modifier", "chemin": ["cotes", "assise"], "valeur": "50", "etat": _etat_cote()},
    {"action": "modifier", "chemin": ["cotes", "terrains", "1"], "valeur": "49", "etat": _etat_cote()},
    {"action": "modifier", "chemin": ["cotes", "assise"], "valeur": "20000", "etat": _etat_cote()},
    {"action": "modifier", "chemin": ["sondages", "0", "redecouper"], "valeur": 1, "etat": _etat_cote()},
    {"action": "modifier", "chemin": ["sondages", "0", "copie"], "valeur": 1, "etat": _etat_cote()},
    {"action": "modifier", "chemin": ["cotes", "mode"], "valeur": "profondeur", "etat": _etat_cote()},
]

# -*- coding: utf-8 -*-
"""Une MUTATION DE SOURCE pour les suites : une fonction d'un module est réécrite avec une phrase de son code changée
(la vraie erreur qu'on veut voir rougir), le temps d'un contrôle, puis remise. Ce n'est pas une suite.

    with muter(SCT, "_cotes_entaille", "0.5 * info[\\"theta\\"]", "info[\\"theta\\"]"):
        vu = not controle()          # le contrôle doit ROUGIR sous la mutation
"""
import contextlib
import inspect
import textwrap


@contextlib.contextmanager
def muter(module, nom: str, ancien: str, nouveau: str):
    """Réécrit ``module.nom`` avec ``ancien`` remplacé par ``nouveau`` (présent exactement une fois), puis le remet."""
    vraie = getattr(module, nom)
    source = textwrap.dedent(inspect.getsource(vraie))
    if source.count(ancien) != 1:
        raise AssertionError(f"mutation de {module.__name__}.{nom} : « {ancien} » attendu une fois, trouvé {source.count(ancien)} fois")
    espace = dict(module.__dict__)
    exec(compile(source.replace(ancien, nouveau), f"<mutation de {module.__name__}.{nom}>", "exec"), espace)
    setattr(module, nom, espace[nom])
    try:
        yield
    finally:
        setattr(module, nom, vraie)

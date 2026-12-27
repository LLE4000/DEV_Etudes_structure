#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Le témoin d'identité d'UN module, celui que le nom de ce fichier dit (tests/test_identite.py, docs/TESTS.md). Une suite
par module, toutes pareilles : le lanceur ne rejoue que celles dont le module a changé."""
import sys

from test_identite import suite_du_module

sys.exit(suite_du_module(__file__))

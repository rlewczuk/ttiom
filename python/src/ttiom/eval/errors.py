# SPDX-License-Identifier: Apache-2.0
"""The errors of ttiom-eval's runs, in a leaf module so that runs and its helpers (scope) both import it."""


class RunError(Exception):
    """A run the tool cannot report: a wrong number of rows, a bad position."""

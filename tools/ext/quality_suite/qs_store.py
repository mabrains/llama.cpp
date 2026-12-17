# SPDX-License-Identifier: MIT
# Part of the Basalt-derived quality suite; see LICENSE-basalt.
"""Store records of the suite's real measurements, through tools/optimizer/opt/store.py (imported, never edited)."""
import os

import qs_common


class StoreRefused(Exception):
    """The run has no measurements_store configured (give --no-store for tests and dry runs)."""


def record(work, config, bin_dir, model, argv, env, workload, results, ok=True, failure=None, log_path=None,
           store_mod=None, session_cls=None):
    """One store event: kind None, workload.kind "quality-suite". Returns the record, or None when the store is off.
    `store_mod` and `session_cls` are injection points for tests; by default opt.store and opt.steps.Session."""
    cfg = config
    if not cfg.get("measurements_store"):
        raise StoreRefused("the config has no measurements_store; pass --no-store to run without recording")
    if store_mod is None or session_cls is None:
        qs_common.ensure_optimizer_path()
        from opt import common, steps, store
        store_mod = store_mod or store
        session_cls = session_cls or steps.Session
        ui = common.UI(False)
    else:
        ui = None
    os.makedirs(work, exist_ok=True)
    w = dict(workload)
    w["kind"] = "quality-suite"
    w["tool"] = "llama-qsuite"
    store_mod.init(session_cls(work, cfg, ui))
    return store_mod.event(None, bin_dir, model, argv, env, w, results, ok=ok, failure=failure, log_path=log_path)

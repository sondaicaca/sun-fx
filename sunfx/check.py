r"""sunfx.check - one way to test: named checks, known positives, golden outputs, and the contract (signature) diff.

job: record pass/fail checks the same way everywhere; compare outputs with committed golden hashes; find breaking changes between two signature snapshots
provides: Run() -> .t(name, cond, detail="") / .known_positive(name, cond) / .ok / .done(label) -> 0|1 · golden(name, data, folder, update=False) -> (ok, note) · digest(data) -> str · signatures(module) -> dict · contract_diff(old, new) -> [breakage]
use: from sunfx import check; r = check.Run(); r.t("fits inside", ok); r.known_positive("bad input refused", refused); return r.done("mytool")
needs: -
"""
from __future__ import annotations
import hashlib, inspect, json
from pathlib import Path


class Run:
    """a list of named checks. Plain and local: make one per selftest, read .ok or call .done()."""
    def __init__(self, quiet=False):
        self.rows, self.quiet = [], quiet

    def t(self, name, cond, detail=""):
        ok = bool(cond); self.rows.append((name, ok, detail))
        if not self.quiet: print(("  ok   " if ok else "  FAIL ") + name + ("" if ok or not detail else f"  ({detail})"))
        return ok

    def known_positive(self, name, cond, detail=""):
        """a check that a BAD input is caught - without one, a test that can never fail looks the same as a pass."""
        return self.t("KNOWN POSITIVE: " + name, cond, detail)

    @property
    def ok(self): return all(r[1] for r in self.rows) and bool(self.rows)

    def done(self, label="selftest") -> int:
        print(f"{label}: " + ("PASS" if self.ok else "FAIL") + f" ({sum(r[1] for r in self.rows)}/{len(self.rows)})")
        return 0 if self.ok else 1


def digest(data) -> str:
    """PURE. sha256 of bytes / str / PIL image (mode + size + pixels) / anything json-able."""
    if hasattr(data, "tobytes") and hasattr(data, "mode"):
        data = f"{data.mode}{data.size}".encode() + data.tobytes()
    elif hasattr(data, "tobytes"): data = data.tobytes()
    elif isinstance(data, str): data = data.encode("utf-8")
    elif not isinstance(data, (bytes, bytearray)): data = json.dumps(data, sort_keys=True, default=str).encode()
    return hashlib.sha256(data).hexdigest()


def golden(name, data, folder, update=False):
    """compare DATA with the committed golden hash FOLDER/NAME.sha256 -> (ok, note). A missing golden FAILS unless
    update=True (the syrupy rule: accepting a new or changed output is a deliberate act, never a default)."""
    folder = Path(folder); f = folder / f"{name}.sha256"; h = digest(data)
    if update:
        folder.mkdir(parents=True, exist_ok=True); old = f.read_text().strip() if f.is_file() else None
        f.write_text(h + "\n"); return True, ("new" if old is None else "same" if old == h else "UPDATED")
    if not f.is_file(): return False, "no golden yet (run with --update-golden on purpose)"
    return (f.read_text().strip() == h), ("same" if f.read_text().strip() == h else "CHANGED")


def signatures(module) -> dict:
    """PURE-ish. Every public function / class of MODULE -> its parameters [(name, kind, has_default)]."""
    out = {}
    for n, obj in vars(module).items():
        if n.startswith("_") or getattr(obj, "__module__", None) != module.__name__: continue
        if not (inspect.isfunction(obj) or inspect.isclass(obj)): continue
        try: sig = inspect.signature(obj)
        except (TypeError, ValueError): continue
        out[n] = [[p.name, p.kind.name, p.default is not inspect.Parameter.empty] for p in sig.parameters.values()]
    return out


def contract_diff(old: dict, new: dict) -> list:
    """PURE. Breaking changes from OLD to NEW (backward mode = old callers keep working):
    a removed function, a removed parameter, a parameter that lost its default, a NEW parameter without a default,
    or positional parameters reordered. Adding functions or optional parameters is fine."""
    br = []
    for fn, ps in old.items():
        if fn not in new: br.append(f"{fn}: removed"); continue
        nps = {p[0]: p for p in new[fn]}; ops = {p[0]: p for p in ps}
        for p in ps:
            if p[0] not in nps: br.append(f"{fn}({p[0]}): parameter removed")
            elif p[2] and not nps[p[0]][2]: br.append(f"{fn}({p[0]}): default removed - old callers that skip it break")
        for p in new[fn]:
            if p[0] not in ops and not p[2] and p[1] not in ("VAR_POSITIONAL", "VAR_KEYWORD"):
                br.append(f"{fn}({p[0]}): NEW required parameter (breaking-required-addition)")
        pos = lambda L: [p[0] for p in L if p[1] in ("POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD")]
        old_pos = [n for n in pos(ps) if n in nps]; new_pos = [n for n in pos(new[fn]) if n in ops]
        if old_pos != new_pos: br.append(f"{fn}: positional order changed {old_pos} -> {new_pos}")
    return br


def golden_cases():
    return {"check-contract-diff": contract_diff({"f": [["a", "POSITIONAL_OR_KEYWORD", False]]},
                                                 {"f": [["a", "POSITIONAL_OR_KEYWORD", False], ["b", "POSITIONAL_OR_KEYWORD", False]]})}


def selftest() -> int:
    import tempfile
    r = Run()
    old = {"cut": [["img", "POSITIONAL_OR_KEYWORD", False], ["tol", "POSITIONAL_OR_KEYWORD", True]]}
    r.t("adding an OPTIONAL parameter is not a break",
        contract_diff(old, {"cut": old["cut"] + [["feather", "POSITIONAL_OR_KEYWORD", True]], "new_fn": []}) == [])
    r.known_positive("a NEW required parameter is caught", any("NEW required" in b for b in contract_diff(old, {"cut": old["cut"] + [["mode", "POSITIONAL_OR_KEYWORD", False]]})))
    r.known_positive("a removed parameter is caught", any("removed" in b for b in contract_diff(old, {"cut": old["cut"][:1]})))
    r.known_positive("a removed function is caught", contract_diff(old, {}) == ["cut: removed"])
    r.known_positive("a lost default is caught", any("default removed" in b for b in contract_diff(old, {"cut": [old["cut"][0], ["tol", "POSITIONAL_OR_KEYWORD", False]]})))
    r.known_positive("swapped positions are caught", any("order" in b for b in contract_diff(old, {"cut": [old["cut"][1], old["cut"][0]]})))
    with tempfile.TemporaryDirectory() as td:
        r.known_positive("a missing golden FAILS by default", golden("x", b"abc", td)[0] is False)
        golden("x", b"abc", td, update=True)
        r.t("the same output matches its golden", golden("x", b"abc", td) == (True, "same"))
        r.known_positive("a changed output is caught", golden("x", b"abd", td) == (False, "CHANGED"))
    q = Run(quiet=True); q.t("a", False)
    r.known_positive("a Run with a failing row is not ok", q.ok is False and Run(quiet=True).ok is False)
    return 0 if r.ok else 1

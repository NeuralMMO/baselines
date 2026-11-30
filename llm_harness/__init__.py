"""A System One decision-model harness for Neural MMO.

A decision model answers typed questions; it does not generate text. The
package is split so the fast test lane stays free of nmmo, torch and the
network:

- ``perception``: observation dataclasses, the JSON ``state`` and a prose view (pure).
- ``actions``: legal-action enumeration and action assembly (pure).
- ``questions``: builds the question battery from the legal menu, and composes
  the answers back into an action (pure).
- ``systemone``: stdlib HTTP client for TypeSafe's ``/v1/systemone``.
- ``policy``: deterministic survival rules, then the model.
- ``frame``: the JSON frames the live debug view displays (pure).
- ``debug_view``: loopback HTTP server and self-contained page for watching a
  live episode with its prompt, answer and latency.
- ``adapter`` and ``env``: the nmmo boundary; keep them out of the fast lane.
"""

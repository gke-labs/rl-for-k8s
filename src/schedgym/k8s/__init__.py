"""Run the learned policy as a real Kubernetes scheduler (DESIGN.md sec 12).

`adapter` converts live API objects (JSON dicts, as returned by
`kubectl get -o json` or `ApiClient.sanitize_for_serialization`) into the
schedgym data model; `scheduler` is the watch/batch/bind loop.
"""

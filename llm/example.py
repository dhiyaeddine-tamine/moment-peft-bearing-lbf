"""
End-to-end smoke test for the LLM layer using a synthetic but realistic
DiagnosticContext for an outer-race bearing fault.

Run from project root:

    python -m llm.example

This works today, before PI-LSTM exists, by hand-crafting the structured
output we expect the trained pipeline to emit. Once PI-LSTM is wired up,
swap synthetic_outer_race_context() for the real inference call; nothing
downstream changes.
"""
from __future__ import annotations

from .generate_report import generate_report
from .ollama_client import health, list_models
from .scenarios import outer_race_context


def main() -> int:
    if not health():
        print("Ollama is not reachable at http://localhost:11434")
        print("Start it with:  ollama serve   (in another terminal)")
        return 1

    models = list_models()
    print(f"Ollama up. Local models: {models or '(none yet)'}")

    ctx = outer_race_context()
    print("\n" + "=" * 72)
    print("INPUT  DiagnosticContext")
    print("=" * 72)
    print(ctx.model_dump_json(indent=2))

    print("\n" + "=" * 72)
    print("Calling LLM (10–40 s on M3 8 GB)...")
    print("=" * 72)
    report = generate_report(ctx)

    print("\n" + "=" * 72)
    print("OUTPUT  MaintenanceReport")
    print("=" * 72)
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

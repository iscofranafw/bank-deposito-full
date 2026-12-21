from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_compose_and_secret_hygiene():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    services = compose["services"]
    assert {"db", "mlflow", "bootstrap", "api", "pipeline", "training", "rag-ingest"} <= set(services)
    assert "profiles" not in services["bootstrap"]
    assert services["bootstrap"]["command"][-1] == "bank_deposito.bootstrap"
    assert services["api"]["depends_on"]["bootstrap"]["condition"] == "service_completed_successfully"
    assert services["pipeline"]["profiles"] == ["jobs"]
    assert services["training"]["profiles"] == ["jobs"]
    assert services["rag-ingest"]["profiles"] == ["jobs"]
    assert services["bootstrap"]["environment"]["DATABASE_URL"] == services["api"]["environment"]["DATABASE_URL"]
    assert "bank_deposito_local_dev" in services["db"]["environment"]["POSTGRES_PASSWORD"]
    assert "bank_deposito_local_dev" in services["bootstrap"]["environment"]["DATABASE_URL"]
    assert "API_BIND_HOST" in str(services["api"]["ports"])
    assert "MLFLOW_BIND_HOST" in str(services["mlflow"]["ports"])
    env_example = (ROOT / ".env.example").read_text()
    assert "LLM_PROVIDER=gemini" in env_example
    assert "LLM_MODEL=gemini-3.5-flash-lite" in env_example
    assert "LLM_API_KEY=" in env_example
    assert "LLM_BASE_URL=" in env_example
    assert "LLM_PROVIDER" in services["api"]["environment"]
    assert "LLM_MODEL" in services["api"]["environment"]
    assert ".env" in (ROOT / ".gitignore").read_text().splitlines()
    assert ";" not in (ROOT / "README.md").read_text()

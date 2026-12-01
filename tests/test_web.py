from asyncio import run
from csv import DictReader
from io import StringIO
from pathlib import Path

from httpx import ASGITransport, AsyncClient

from energy_llm_lab.web import WebPaths, create_app

BASE_URL = "http://localhost"


def test_run_mock_and_inspect_saved_results(tmp_path: Path) -> None:
    async def exercise() -> None:
        paths = WebPaths(results=tmp_path)
        async with AsyncClient(
            transport=ASGITransport(app=create_app(paths)), base_url=BASE_URL
        ) as client:
            assert (await client.get("/")).status_code == 200
            assert (await client.get("/assets/app.js")).status_code == 200
            assert (await client.get("/health")).json() == {"status": "ok"}
            assert (await client.get("/api/runs")).json() == []

            launched = await client.post("/api/runs", json={"mode": "mock", "split": "dev"})
            assert launched.status_code == 201, launched.text
            summary = launched.json()
            url = f"/api/runs/{summary['run_id']}"
            details = (await client.get(url)).json()
            assert len(details["scenarios"]) == 6
            assert len(details["cases"]) == 48
            aggregate = next(row for row in details["aggregates"] if row["method"] == "MOCK")
            assert (aggregate["n"], aggregate["n_parse_ok"], aggregate["n_feasible"]) == (
                36,
                18,
                12,
            )

            scenario = details["scenarios"][0]
            scenario_id = scenario["scenario_id"]
            trace_url = f"{url}/scenarios/{scenario_id}/trajectory"
            case = next(
                row
                for row in details["cases"]
                if row["scenario_id"] == scenario_id and row["method"] == "RULE"
            )
            trace = await client.get(trace_url, params={"method": "RULE", "replicate": 0})
            assert trace.status_code == 200
            assert trace.json()["times_s"][-1] == scenario["horizon_s"]
            assert trace.json()["energy_kwh"][-1] == case["E_candidate_kWh"]
            skipped = await client.get(trace_url, params={"method": "MOCK", "replicate": 4})
            assert skipped.status_code == 404

            csv = await client.get(f"{url}/artifacts/case_metrics.csv")
            assert csv.status_code == 200
            assert "attachment" in csv.headers["content-disposition"]
            assert len(list(DictReader(StringIO(csv.text)))) == len(details["cases"])
            assert (await client.get(f"{url}/artifacts/responses.jsonl")).status_code == 200

        async with AsyncClient(
            transport=ASGITransport(app=create_app(paths)), base_url=BASE_URL
        ) as reopened:
            assert (await reopened.get("/api/runs")).json() == [summary]

    run(exercise())


def test_baseline_run_uses_selected_split_and_rejects_unknown_controls(tmp_path: Path) -> None:
    async def exercise() -> None:
        async with AsyncClient(
            transport=ASGITransport(app=create_app(WebPaths(results=tmp_path))),
            base_url=BASE_URL,
        ) as client:
            for body in (
                {"mode": "unknown", "split": "dev"},
                {"mode": "baselines", "split": "unknown"},
                {"mode": "baselines", "split": "test", "output": "/tmp"},
            ):
                assert (await client.post("/api/runs", json=body)).status_code == 422
            launched = await client.post("/api/runs", json={"mode": "baselines", "split": "test"})
            assert launched.status_code == 201, launched.text
            url = f"/api/runs/{launched.json()['run_id']}"
            details = (await client.get(url)).json()
            assert len(details["scenarios"]) == 12
            assert len(details["cases"]) == 24
            assert {row["method"] for row in details["cases"]} == {"TH", "RULE"}
            assert {row["split"] for row in details["cases"]} == {"test"}
            assert (await client.get(f"{url}/artifacts/responses.jsonl")).status_code == 404
            assert (await client.get(f"{url}/artifacts/private")).status_code == 422

    run(exercise())

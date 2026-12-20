import os

from src.flows.guards import canary_ok, measure

MODEL = "churn"


def reload_service(client, champion, challenger=None):
    share = 0.05 if challenger else 0
    token = os.getenv("RELOAD_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    response = client.post("/reload", params={"canary_share": share}, headers=headers)
    response.raise_for_status()
    data = response.json()
    if data["model_version"] != f"registry:{champion}" or data["canary_share"] != share:
        raise RuntimeError("Unexpected champion or traffic share")
    if challenger and data["challenger_version"] != f"registry:{challenger}":
        raise RuntimeError("Unexpected challenger")


def route(registry, client, old, new, replay):
    if str(registry.get_model_version_by_alias(MODEL, "champion").version) != str(old):
        raise RuntimeError("Champion changed while training, retry with fresh metrics")
    registry.set_registered_model_alias(MODEL, "challenger", new)
    promoted = False
    switched = False
    try:
        reload_service(client, old, new)
        stats = measure(client, replay)
        if not canary_ok(stats):
            return False, stats
        if str(registry.get_model_version_by_alias(MODEL, "champion").version) != str(old):
            raise RuntimeError("Champion changed during canary")
        registry.set_registered_model_alias(MODEL, "champion", new)
        switched = True
        reload_service(client, new)
        registry.transition_model_version_stage(MODEL, new, "Production", archive_existing_versions=True)
        promoted = True
        return True, stats
    finally:
        if not promoted:
            current = str(registry.get_model_version_by_alias(MODEL, "champion").version)
            # Другой оператор мог поменять champion во время замера.
            if switched and current == str(new):
                registry.set_registered_model_alias(MODEL, "champion", old)
                current = str(old)
            reload_service(client, current)

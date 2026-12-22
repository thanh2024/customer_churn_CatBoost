"""Register the local stack and verify its MinIO artifact store end to end."""

from uuid import uuid4

from zenml.client import Client
from zenml.enums import StackComponentType

client = Client()
component_names = {
    StackComponentType.ORCHESTRATOR: "churn-local-orchestrator",
    StackComponentType.ARTIFACT_STORE: "churn-minio",
}
for component_type, name in component_names.items():
    if client.list_stack_components(name=name, type=component_type.value).items:
        continue
    if component_type == StackComponentType.ORCHESTRATOR:
        client.create_stack_component(name, "local", component_type, {})
    else:
        client.create_stack_component(
            name,
            "s3",
            component_type,
            {
                "path": "s3://mlops-artifacts/zenml",
                "client_kwargs": '{"endpoint_url":"http://minio:9000","region_name":"us-east-1"}',
            },
        )

stack_name = "churn-local"
if not client.list_stacks(name=stack_name).items:
    client.create_stack(stack_name, component_names)
client.activate_stack(stack_name)
store = client.active_stack.artifact_store
if store.path != "s3://mlops-artifacts/zenml":
    raise RuntimeError("ZenML stack points to an unexpected artifact path")
path = f"{store.path}/phase-2-smoke/{uuid4()}.txt"
payload = "churn-mlops phase 2"
with store.open(path, "w") as handle:
    handle.write(payload)
try:
    with store.open(path, "r") as handle:
        if handle.read() != payload:
            raise RuntimeError("ZenML artifact did not round-trip")
finally:
    store.remove(path)
print("OK ZenML -> MinIO: churn-local stack and artifact round-trip", flush=True)

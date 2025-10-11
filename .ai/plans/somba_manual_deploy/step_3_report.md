# Step 3 — Edge Compose Stack, Shovels & Demo Validation

**Outcome:** ✅ Completed on `dev/somba_manual_deploy`

## Highlights
- Delivered a single `deploy/docker-compose.edge.yml` that boots the edge broker, the control-plane stand-in, the worker, and `edge_gateway`, with init jobs that declare the frozen exchanges and provision status/inference shovels from environment alone.
- Added CP-facing defaults to `.env.edge.example` so the sample env file immediately wires the shovels to the bundled `cp_rabbitmq`, making the demo reproducible without external infrastructure.
- Hardened the worker image by pinning missing dependencies (`aiohttp`, `PyYAML`) and replacing the deprecated Mesa package so Docker builds succeed on Debian trixie bases.
- Verified end-to-end contract delivery by retrieving the base64 payload from `somba.events.status` on the CP broker, proving the shovel forwards schema-compliant JSON intact.

## Demo (Exhaustive Steps)

1. **Prepare environment file**
   ```bash
   cd somba_pipeline/deploy
   cp .env.edge.example .env.edge
   # populate SOMBA_ROBOFLOW_* secrets and leave the shovel defaults enabled
   ```

2. **Launch the full stack**
   ```bash
   docker compose -f docker-compose.edge.yml up -d --build
   ```

3. **Confirm RabbitMQ bootstrap**
   ```bash
   docker compose -f docker-compose.edge.yml logs rabbitmq-init
   # look for “Configured shovel somba.status …” and “RabbitMQ initialization complete.”
   docker compose -f docker-compose.edge.yml logs cp_rabbitmq-init
   ```

4. **Inspect shovel configuration**
   ```bash
   docker compose -f docker-compose.edge.yml exec rabbitmq \
     rabbitmqctl list_parameters -p somba_v1
   # expect somba.status and somba.inference entries pointing at cp_rabbitmq
   ```

5. **Run smoke publish**
   ```bash
   docker compose -f docker-compose.edge.yml run --rm \
     somba_worker python -m somba_pipeline.worker --smoke-publish
   ```

6. **Prove delivery on the CP broker**
   ```bash
   # create a temporary queue bound to the status exchange (only needed once)
   docker compose -f docker-compose.edge.yml exec cp_rabbitmq \
     rabbitmqadmin -V somba_v1 declare queue name=demo_status durable=false auto_delete=true
   docker compose -f docker-compose.edge.yml exec cp_rabbitmq \
     rabbitmqadmin -V somba_v1 declare binding source="somba.events.status" \
       destination_type="queue" destination="demo_status" routing_key="status.#"

   # rerun smoke publish (step 5) so the queue receives messages

   # retrieve and display the payload
   docker compose -f docker-compose.edge.yml exec cp_rabbitmq \
     rabbitmqadmin -V somba_v1 get queue=demo_status ackmode=ack_requeue_false count=1
   # payload column shows the frozen JSON; message_count confirms additional heartbeats
   ```

7. **Diagnostics UI check**
   ```bash
   EDGE_IP=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' deploy-edge_gateway-1)
   curl http://$EDGE_IP:7010/metrics
   curl http://$EDGE_IP:7010/api/health
   # macOS curl to localhost can hang; container IP always responds
   ```

8. **Cleanup**
   ```bash
   docker compose -f docker-compose.edge.yml down
   ```

## Follow-ups
- Worker `/metrics` currently raises an aiohttp charset warning; Step 4 will address the Prometheus handler before promoting metrics as GA.
- `rabbitmqadmin` demo queues (`demo_status`, optional `demo_inference`) should be removed after presentations to keep the CP broker tidy.
- Consider scripting the queue creation/get/delete sequence so future demos only need a single command.

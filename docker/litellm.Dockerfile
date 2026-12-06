# BlackwellQwen38 LiteLLM proxy image.
#
# Pure-Python overlay of the dkrisman/litellm fork onto the nearest official
# release image, with the litellm-claude-code-websearch plugin baked in.

ARG BASE_IMAGE=ghcr.io/berriai/litellm:v1.104.0-dev.2

FROM busybox AS fetch
ARG LITELLM_REPO=https://github.com/dkrisman/litellm.git
ARG LITELLM_REF=bq38-12
ARG PLUGIN_REPO=https://github.com/dkrisman/litellm-claude-code-websearch.git
ARG PLUGIN_REF=bq38-21
ADD ${LITELLM_REPO}#${LITELLM_REF} /litellm-src
ADD ${PLUGIN_REPO}#${PLUGIN_REF} /plugin

FROM ${BASE_IMAGE}
# v1.114 base images run as uid 65532; the hook layer writes root-owned mounts
# (chatgpt-auth 0700, request firehose), so keep the pre-v1.114 root user.
USER root
COPY --from=fetch /litellm-src/litellm/ /app/.venv/lib/python3.13/site-packages/litellm/
COPY --from=fetch /plugin /plugin
ENV PYTHONPATH=/plugin/src:/app

# Smoke test: fork feature present, plugin importable.
RUN /app/.venv/bin/python - <<'EOF'
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import (
    drops_mid_conversation_system,
)
from litellm.llms.hosted_vllm.chat.transformation import HostedVLLMChatConfig
assert callable(drops_mid_conversation_system)
import litellm_claude_code_websearch as m
import litellm_claude_code_websearch.search_cache as sc
assert not sc.cache_enabled() and callable(sc.tap_write)
print("smoke OK:", type(m.handler_instance).__name__)
EOF
